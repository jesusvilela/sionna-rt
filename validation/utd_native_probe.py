# SPDX-License-Identifier: Apache-2.0
"""Validation-only probe. Run from the repository root with native dependencies.

python validation/utd_native_probe.py --backend llvm
python validation/utd_native_probe.py --backend cuda

CUDA is explicit: there is no CPU fallback. The Jones reference uses detached
float64 quadrature values and analytic x-tangents, and applies only away from
poles at fixed wedge directions/material/wavenumber. It is not a new physical
diffraction model. The ray-tracing comparison is a regression, not a physical
ground-truth oracle or a GPU performance claim.
"""
import argparse
import ast
import importlib
import json
import platform
import subprocess
import time

import drjit as dr
import mitsuba as mi
import numpy as np
from scipy.special import roots_laguerre

UPSTREAM = "cbdf02ec92f8cccf1a36a67abb9e9f00d401dedc"
FIRST = "babce9b2b511d1bc075a332ca39858a5cbae3601"
SOURCE = "src/sionna/rt/utils/electromagnetics.py"


def old_helper(ref, em):
    """Load exactly the two historical functions in a separate namespace."""
    source = subprocess.check_output(["git", "show", f"{ref}:{SOURCE}"], text=True)
    names = {"f_utd", "cot_times_f_utd"}
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == 2
    scope = dict(vars(em))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), ref, "exec"), scope)
    return scope["cot_times_f_utd"]


def reference_helper():
    """Independent integral representation and its analytic first derivative."""
    nodes, weights = roots_laguerre(96)
    seen = []

    def evaluate(psi, x, n, kl):
        # The reference is intentionally limited to fixed psi, n, away from poles.
        # Neither psi nor n may carry a derivative for this oracle.
        assert not dr.grad_enabled(psi) and not dr.grad_enabled(n)
        xd, pd = np.broadcast_arrays(
            dr.detach(x).numpy().astype(np.float64),
            dr.detach(psi).numpy().astype(np.float64))
        assert np.min(xd) >= 32 and np.min(np.abs(np.sin(pd))) > .01
        seen.append((float(np.min(xd)), float(np.max(xd))))
        u = 1. - 1j * nodes[None, :] / xd[:, None]
        cot = 1. / np.tan(pd)
        value = cot * np.sum(weights[None, :] * u**(-.5), axis=1)
        slope = cot * (-.5j / xd**2) * np.sum(
            weights[None, :] * nodes[None, :] * u**(-1.5), axis=1)
        p = mi.Complex2f(mi.Float(value.real), mi.Float(value.imag))
        tangent = mi.Complex2f(mi.Float(slope.real), mi.Float(slope.imag))
        # Affine local model: exactly the reference primal and dQ/dx.
        # Multiplication by the zero-valued AD displacement preserves the
        # chain rule for x without differentiating NumPy or its quadrature.
        return p + tangent * (x - dr.detach(x))

    return evaluate, seen


def lanes(mat, count):
    a = mat.numpy().astype(np.float64)
    if a.shape == (4, 4, count):
        return np.moveaxis(a, -1, 0)
    assert a.shape == (count, 4, 4), a.shape
    return a


def matrix_probe(rt, rm, helpers):
    material = rt.RadioMaterial(
        name="utd-probe", relative_permittivity=5., conductivity=.01)
    ki = dr.normalize(mi.Vector3f(0., -.8, -.6))
    ko = dr.normalize(mi.Vector3f(0., .6, .8))
    # Stretch both distances with directions, material and frequency fixed.
    distances = np.array([10., 100., 1e4, 1e6, 1e7], dtype=np.float32)
    oracle, seen = reference_helper()

    def evaluate(helper):
        rm.cot_times_f_utd = helper
        s = mi.Float(distances)
        dr.enable_grad(s)
        si = mi.SurfaceInteraction3f()
        si.dn_du = mi.Vector3f(1., 0., 0.)
        si.dn_dv = mi.Vector3f(0., 1., 0.)
        si.dp_du = mi.Vector3f(s, 2. * s, mi.Float(0.))
        matrix = material._diffraction_matrix(
            mi.Matrix3f(1.), ki, ko, si, mi.Complex2f(5., -.1), mi.Float(100.))
        dr.forward(s)
        return lanes(matrix, len(distances)), lanes(dr.grad(matrix), len(distances))

    original = rm.cot_times_f_utd
    try:
        ref, ref_grad = evaluate(oracle)
        assert len(seen) == 4, seen
        print("ORACLE_ARGUMENT_RANGES", json.dumps(seen))
        axes = (1, 2)
        ref_norm = np.linalg.norm(ref, axis=axes)
        grad_norm = np.linalg.norm(ref_grad, axis=axes)
        assert np.all(np.isfinite(ref)) and np.all(np.isfinite(ref_grad))
        assert np.all(ref_norm > 0) and np.all(grad_norm > 0)
        all_err = {}
        for name, helper in helpers:
            got, grad = evaluate(helper)
            val_err = np.linalg.norm(got-ref, axis=axes) / ref_norm
            grad_err = np.linalg.norm(grad-ref_grad, axis=axes) / grad_norm
            assert np.all(np.isfinite(val_err)) and np.all(np.isfinite(grad_err))
            all_err[name] = grad_err
            for d, ve, ge, gn in zip(distances, val_err, grad_err, grad_norm):
                print(f"JONES {name} distance={d:g} value_rel={ve:.9e} "
                      f"grad_rel={ge:.9e} reference_grad_norm={gn:.9e}")
            if name == "composed":
                assert np.max(val_err) < 2e-5, val_err
                assert np.max(grad_err) < 5e-4, grad_err
        # Negative control: upstream should fail the new bound somewhere.
        assert np.max(all_err["upstream"]) > 5e-4, all_err["upstream"]
    finally:
        rm.cot_times_f_utd = original


def scene_probe(rt, rm, helpers):
    """Matched actual PathSolver outputs, plus warm synchronized wall time."""
    scene = rt.load_scene(rt.scene.simple_wedge, merge_shapes=False)
    scene.tx_array = rt.PlanarArray(
        num_cols=1, num_rows=1, pattern="iso", polarization="VH")
    scene.rx_array = rt.PlanarArray(
        num_cols=1, num_rows=1, pattern="iso", polarization="VH")
    scene.add(rt.Transmitter("tx", [-10., -10., 0.]))
    scene.add(rt.Receiver("rx", [10., -15., 9.]))
    solver = rt.PathSolver(deterministic=True)
    original = rm.cot_times_f_utd

    def solve(helper):
        rm.cot_times_f_utd = helper
        dr.sync_thread()
        start = time.perf_counter_ns()
        paths = solver(
            scene, max_depth=1, samples_per_src=200_000,
            max_num_paths_per_src=200_000, los=False,
            specular_reflection=False, diffuse_reflection=False,
            refraction=False, diffraction=True, edge_diffraction=True,
            synthetic_array=True, seed=42)
        a = paths.a[0].numpy() + 1j*paths.a[1].numpy()
        tau = paths.tau.numpy().reshape(-1)
        dr.sync_thread()
        elapsed = (time.perf_counter_ns() - start)*1e-6
        valid = tau >= 0
        assert np.any(valid), "No diffracted path in the fixture"
        assert a.shape[-1] == len(tau), (a.shape, tau.shape)
        order = np.argsort(tau[valid], kind="stable")
        return a[..., valid][..., order], tau[valid][order], elapsed

    def compare(result, ref):
        a, t, _ = result
        b, u, _ = ref
        assert a.shape == b.shape and t.shape == u.shape
        np.testing.assert_allclose(t, u, rtol=0., atol=1e-12)
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
        denom = np.linalg.norm(b)
        assert denom > 0.
        rel = np.linalg.norm(a-b)/denom
        energy_rel = abs(np.sum(np.abs(a)**2)-np.sum(np.abs(b)**2))/np.sum(np.abs(b)**2)
        return float(rel), float(energy_rel)

    try:
        for frequency in (3.5e9, 28e9, 60e9):
            scene.frequency = frequency
            # Warm every implementation; then pair timings in alternating order.
            warm = {name: solve(fn) for name, fn in helpers}
            base = warm["upstream"]
            for name in ("first", "composed"):
                err, energy = compare(warm[name], base)
                print(f"PATH {name} frequency_hz={frequency:g} paths={len(base[1])} "
                      f"field_rel={err:.9e} energy_rel={energy:.9e}")
                assert err < 5e-4 and energy < 1e-3
            fns = dict(helpers)
            pairs = []
            for i in range(6):
                order = ("upstream", "composed") if i % 2 == 0 else ("composed", "upstream")
                results = {name: solve(fns[name]) for name in order}
                err, energy = compare(results["composed"], results["upstream"])
                assert err < 5e-4 and energy < 1e-3
                pairs.append([results["upstream"][2], results["composed"][2]])
            p = np.asarray(pairs)
            p10, median, p90 = np.percentile(p[:, 1]/p[:, 0], [10, 50, 90])
            print(f"PATH_TIMING frequency_hz={frequency:g} upstream_ms={np.median(p[:,0]):.6f} "
                  f"composed_ms={np.median(p[:,1]):.6f} ratio_p10={p10:.4f} "
                  f"ratio_median={median:.4f} ratio_p90={p90:.4f}")
            print("PATH_PAIRS_MS", json.dumps(pairs))
    finally:
        rm.cot_times_f_utd = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("llvm", "cuda"), required=True)
    parser.add_argument("--skip-scenes", action="store_true")
    args = parser.parse_args()
    variant = args.backend + "_ad_mono_polarized"
    mi.set_variant(variant)
    assert mi.variant() == variant
    backend = dr.JitBackend.CUDA if args.backend == "cuda" else dr.JitBackend.LLVM
    assert dr.backend_v(mi.Float) == backend
    dr.eval(mi.Float(1.))
    dr.sync_thread()
    print("ENV", platform.platform(), "variant", mi.variant(),
          "Mitsuba", mi.__version__, "Dr.Jit", dr.__version__,
          "NumPy", np.__version__)
    import sionna.rt as rt
    em = importlib.import_module("sionna.rt.utils.electromagnetics")
    rm = importlib.import_module("sionna.rt.radio_materials.radio_material")
    helpers = [("upstream", old_helper(UPSTREAM, em)),
               ("first", old_helper(FIRST, em)),
               ("composed", em.cot_times_f_utd)]
    matrix_probe(rt, rm, helpers)
    if not args.skip_scenes:
        scene_probe(rt, rm, helpers)
    print("NATIVE_PROBE_PASS", variant)


if __name__ == "__main__":
    main()
