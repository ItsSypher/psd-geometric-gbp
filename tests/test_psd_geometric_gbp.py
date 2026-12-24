"""Deterministic verification and regression tests for Problem 8: PSD-GBP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from psd_geometric_gbp.baseline import (
    run_scalar_gbp,
    run_scalar_gbp_3d,
    run_simple_bp,
    run_simple_bp_3d,
)
from psd_geometric_gbp.experiment import (
    run_frontier_benchmark,
)
from psd_geometric_gbp.solver import (
    project_psd,
    riemannian_log_damp,
    run_psd_gbp,
    run_psd_gbp_3d,
    run_psd_gbp_loop,
)
from psd_geometric_gbp.verifier import (
    InferenceEstimate,
    bmps_peps_log_norm,
    exact_ket_statevector,
    exact_peps_3d_norm_and_marginals,
    exact_peps_norm_and_marginals,
    generate_deformed_aklt_peps,
    generate_product_state_peps,
    generate_random_signed_peps,
    generate_random_signed_peps_3d,
    verify_peps_3d_estimate,
    verify_peps_estimate,
)


def test_exact_verifier_matches_ket_statevector() -> None:
    """Independent sanity check: double-layer boundary contraction matches ket statevector."""
    for lx, ly, chi in ((3, 3, 2), (4, 4, 2), (3, 4, 3)):
        inst = generate_random_signed_peps(lx, ly, chi=chi, alpha=0.5, seed=17 + lx * 10 + chi)
        ref = exact_peps_norm_and_marginals(inst)
        psi = exact_ket_statevector(inst)
        ket_norm = float(np.vdot(psi, psi).real)

        assert ref.norm > 0.0
        assert ref.max_imag_norm < 1e-12
        assert abs(ref.norm - ket_norm) / ket_norm < 1e-12
        assert ref.min_rdm_eigenvalue >= -1e-12
        assert ref.max_hermiticity_err < 1e-12
        assert ref.max_trace_err < 1e-12

        # Cross-check a site's 1-site RDM from the statevector.
        psi_tensor = psi.reshape((inst.d_phys,) * (lx * ly))
        # Site (0, 0) corresponds to physical axis 0 (column-major site order in exact_ket_statevector).
        other_axes = tuple(range(1, lx * ly))
        rho_ket = np.tensordot(psi_tensor, np.conj(psi_tensor), axes=(other_axes, other_axes))
        rho_ket /= ket_norm
        assert np.allclose(ref.rdms[(0, 0)], rho_ket, atol=1e-12)


def test_product_state_chi1_exactness() -> None:
    """Analytical limit: chi=1 product states have norm 1 and exact 1-site pure RDMs."""
    inst = generate_product_state_peps(3, 3, seed=5)
    ref = exact_peps_norm_and_marginals(inst)
    assert abs(ref.norm - 1.0) < 1e-12
    assert abs(ref.log_norm) < 1e-12

    for fn in (run_simple_bp, run_scalar_gbp, run_psd_gbp, run_psd_gbp_loop):
        est = fn(inst)
        rep = verify_peps_estimate(inst, ref, est)
        assert rep.valid
        assert rep.converged
        assert rep.abs_log_norm_error < 1e-10
        assert rep.mean_trace_distance < 1e-10


def test_invalid_witness_rejection() -> None:
    """Verifier must explicitly reject non-positive norms, NaNs, and non-PSD RDMs."""
    inst = generate_random_signed_peps(3, 3, chi=2, alpha=0.5, seed=9)
    ref = exact_peps_norm_and_marginals(inst)
    good_rdms = {k: v.copy() for k, v in ref.rdms.items()}

    # 1. Non-positive norm
    bad_norm = InferenceEstimate(
        method="bad",
        converged=True,
        iterations=1,
        log_norm=float("nan"),
        norm=-1.0,
        rdms=good_rdms,
        min_rdm_eigenvalue=0.1,
        psd_valid=True,
        runtime_s=0.0,
    )
    rep1 = verify_peps_estimate(inst, ref, bad_norm)
    assert not rep1.valid
    assert any("non-positive" in r or "non-finite" in r for r in rep1.reasons)

    # 2. Non-PSD RDM (negative eigenvalue < -1e-6)
    bad_rdms = {k: v.copy() for k, v in ref.rdms.items()}
    bad_rdms[(1, 1)] = np.array([[1.2, 0.0], [0.0, -0.2]], dtype=np.complex128)
    bad_psd = InferenceEstimate(
        method="bad",
        converged=True,
        iterations=1,
        log_norm=ref.log_norm,
        norm=ref.norm,
        rdms=bad_rdms,
        min_rdm_eigenvalue=-0.2,
        psd_valid=False,
        runtime_s=0.0,
    )
    rep2 = verify_peps_estimate(inst, ref, bad_psd)
    assert not rep2.valid
    assert any("PSD violation" in r for r in rep2.reasons)

    # 3. Non-Hermitian RDM
    non_herm_rdms = {k: v.copy() for k, v in ref.rdms.items()}
    non_herm_rdms[(0, 1)] = np.array([[0.5, 0.4], [0.0, 0.5]], dtype=np.complex128)
    bad_herm = InferenceEstimate(
        method="bad",
        converged=True,
        iterations=1,
        log_norm=ref.log_norm,
        norm=ref.norm,
        rdms=non_herm_rdms,
        min_rdm_eigenvalue=0.3,
        psd_valid=True,
        runtime_s=0.0,
    )
    rep3 = verify_peps_estimate(inst, ref, bad_herm)
    assert not rep3.valid
    assert any("non-Hermitian" in r for r in rep3.reasons)

    # 4. Inconsistent norm vs exp(log_norm)
    bad_consistency = InferenceEstimate(
        method="bad",
        converged=True,
        iterations=1,
        log_norm=ref.log_norm,
        norm=ref.norm * 2.5,
        rdms=good_rdms,
        min_rdm_eigenvalue=0.1,
        psd_valid=True,
        runtime_s=0.0,
    )
    rep4 = verify_peps_estimate(inst, ref, bad_consistency)
    assert not rep4.valid
    assert any("inconsistent norm" in r for r in rep4.reasons)


def test_psd_cone_primitives_invariants() -> None:
    """Theorem 8.1 primitives strictly preserve Hermiticity, trace-1, and positive definiteness."""
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    p1 = project_psd(raw, eps=1e-8)
    assert np.allclose(p1, p1.conj().T, atol=1e-13)
    assert abs(np.trace(p1) - 1.0) < 1e-13
    assert float(np.min(np.linalg.eigvalsh(p1))) >= 0.0

    raw2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    damped = riemannian_log_damp(p1, raw2, eta=0.5, eps=1e-8)
    assert np.allclose(damped, damped.conj().T, atol=1e-13)
    assert abs(np.trace(damped) - 1.0) < 1e-13
    assert float(np.min(np.linalg.eigvalsh(damped))) > 0.0


def test_psd_gbp_exact_on_2x3_ladder() -> None:
    """PSD-GBP with 2-edge messages is exact on any 2x3 ladder (including signed alpha=0.5)."""
    inst = generate_random_signed_peps(2, 3, chi=2, alpha=0.5, seed=31)
    ref = exact_peps_norm_and_marginals(inst)
    est = run_psd_gbp(inst)
    rep = verify_peps_estimate(inst, ref, est)
    assert rep.valid
    assert rep.converged
    assert rep.rel_log_norm_error < 1e-12
    assert rep.mean_trace_distance < 1e-12


def test_psd_gbp_exact_on_1x3_tree() -> None:
    """PSD-GBP delegates 1xL / Lx1 trees to exact Simple-BP (exact to machine precision)."""
    inst = generate_random_signed_peps(1, 3, chi=2, alpha=0.5, seed=11)
    ref = exact_peps_norm_and_marginals(inst)
    est = run_psd_gbp(inst, tol=1e-12)
    rep = verify_peps_estimate(inst, ref, est)
    assert est.method == "PSD-GBP"
    assert rep.valid
    assert rep.converged
    assert rep.rel_log_norm_error < 1e-12
    assert rep.mean_trace_distance < 1e-12


def test_scalar_gbp_fails_at_alpha_0p5_while_psd_gbp_converges() -> None:
    """Reproduce Tindall et al. (arXiv:2604.24760) Scalar-GBP failure at alpha=0.5 vs PSD-GBP 100%."""
    scalar_conv = 0
    psd_conv = 0
    bp_errs: list[float] = []
    psd_errs: list[float] = []
    bp_tds: list[float] = []
    psd_tds: list[float] = []

    for s in range(8):
        inst = generate_random_signed_peps(3, 3, chi=2, alpha=0.5, seed=100 + s)
        ref = exact_peps_norm_and_marginals(inst)

        rep_bp = verify_peps_estimate(inst, ref, run_simple_bp(inst))
        rep_sc = verify_peps_estimate(inst, ref, run_scalar_gbp(inst))
        rep_psd = verify_peps_estimate(inst, ref, run_psd_gbp(inst))

        if rep_sc.converged and rep_sc.valid:
            scalar_conv += 1
        assert rep_psd.valid
        assert rep_psd.converged
        assert rep_psd.min_rdm_eigenvalue >= -1e-6
        psd_conv += 1

        bp_errs.append(rep_bp.rel_log_norm_error)
        psd_errs.append(rep_psd.rel_log_norm_error)
        bp_tds.append(rep_bp.mean_trace_distance)
        psd_tds.append(rep_psd.mean_trace_distance)

    assert scalar_conv == 0
    assert psd_conv == 8
    assert float(np.median(psd_errs)) < float(np.median(bp_errs))
    assert float(np.median(psd_tds)) < float(np.median(bp_tds))


@pytest.mark.parametrize("family", ["random_signed", "deformed_aklt"])
def test_4x4_psd_gbp_and_loop_improve_accuracy(family: str) -> None:
    """On 4x4 grids (chi=2), PSD-GBP and PSD-GBP+Loop converge validly and beat Simple-BP."""
    bp_errs, psd_errs, loop_errs = [], [], []
    bp_tds, psd_tds, loop_tds = [], [], []
    for s in range(4):
        if family == "random_signed":
            inst = generate_random_signed_peps(4, 4, chi=2, alpha=0.5, seed=200 + s)
        else:
            inst = generate_deformed_aklt_peps(4, 4, chi=2, deformation=0.35, seed=400 + s)
        ref = exact_peps_norm_and_marginals(inst)

        rep_bp = verify_peps_estimate(inst, ref, run_simple_bp(inst))
        rep_psd = verify_peps_estimate(inst, ref, run_psd_gbp(inst))
        rep_loop = verify_peps_estimate(inst, ref, run_psd_gbp_loop(inst))

        assert rep_psd.valid and rep_psd.converged
        assert rep_loop.valid and rep_loop.converged
        bp_errs.append(rep_bp.rel_log_norm_error)
        psd_errs.append(rep_psd.rel_log_norm_error)
        loop_errs.append(rep_loop.rel_log_norm_error)
        bp_tds.append(rep_bp.mean_trace_distance)
        psd_tds.append(rep_psd.mean_trace_distance)
        loop_tds.append(rep_loop.mean_trace_distance)

    assert float(np.median(psd_errs)) <= float(np.median(bp_errs))
    assert float(np.median(loop_errs)) <= float(np.median(psd_errs)) + 1e-6
    assert float(np.median(psd_tds)) <= float(np.median(bp_tds))
    assert float(np.median(loop_tds)) <= float(np.median(psd_tds)) + 1e-3


def test_bmps_matches_exact_peps_4x4_and_3x4() -> None:
    """Boundary-MPS reference matches exact contraction to < 1e-12 on 4x4 (chi=2) and 3x4 (chi=3)."""
    instances = [
        generate_random_signed_peps(4, 4, chi=2, alpha=0.5, seed=42),
        generate_random_signed_peps(3, 4, chi=3, alpha=0.5, seed=43),
        generate_deformed_aklt_peps(4, 4, chi=2, deformation=0.35, seed=44),
    ]
    for inst in instances:
        ref = exact_peps_norm_and_marginals(inst)
        bref = bmps_peps_log_norm(inst, chi_env=32)
        rel_err = abs(bref.log_norm - ref.log_norm) / max(abs(ref.log_norm), 1e-12)
        assert rel_err < 1e-12
        assert bref.max_truncation_error < 1e-12
        assert bref.max_imag_ratio < 1e-12


def test_3d_exact_ket_verifier_and_psd_gbp_3d_on_2x2x2() -> None:
    """On 2x2x2 (chi=2, alpha=0.5), exact 3D verifier matches double-layer and PSD-GBP-3D beats BP."""
    inst = generate_random_signed_peps_3d(2, 2, 2, chi=2, alpha=0.5, seed=42)
    ref = exact_peps_3d_norm_and_marginals(inst)

    # Independent double-layer contraction across the x=0 / x=1 cut of the 2x2x2 cube.
    w = [
        [[inst.double_layer_tensor(x, y, z) for z in range(2)] for y in range(2)]
        for x in range(2)
    ]
    layers = []
    for x in range(2):
        # Each 2x2 slice at fixed x has 4 sites with 4 open x-legs (xm for x=1, xp for x=0).
        w00 = w[x][0][0][0 if x == 0 else slice(None), slice(None) if x == 0 else 0, 0, :, 0, :]
        w01 = w[x][0][1][0 if x == 0 else slice(None), slice(None) if x == 0 else 0, 0, :, :, 0]
        w10 = w[x][1][0][0 if x == 0 else slice(None), slice(None) if x == 0 else 0, :, 0, 0, :]
        w11 = w[x][1][1][0 if x == 0 else slice(None), slice(None) if x == 0 else 0, :, 0, :, 0]
        # Shape of each: (D_x, D_y, D_z)
        slice_vec = np.einsum("ayz,byZ,cYz,dYZ->abcd", w00, w10, w01, w11, optimize=True)
        layers.append(slice_vec.reshape(-1))
    dl_norm = float(np.dot(layers[0], layers[1]).real)
    assert abs(dl_norm - ref.norm) / ref.norm < 1e-12

    rep_bp = verify_peps_3d_estimate(inst, run_simple_bp_3d(inst), reference=ref)
    rep_psd = verify_peps_3d_estimate(inst, run_psd_gbp_3d(inst), reference=ref)

    assert rep_bp.valid and rep_bp.converged
    assert rep_psd.valid and rep_psd.converged
    assert rep_psd.min_rdm_eigenvalue >= -1e-6
    assert rep_psd.rel_log_norm_error < rep_bp.rel_log_norm_error
    assert rep_psd.mean_trace_distance < rep_bp.mean_trace_distance


def test_3d_4x4x4_scalar_gbp_fails_while_psd_gbp_converges() -> None:
    """On 4x4x4 (chi=2, alpha=0.5), Scalar-GBP-3D fails while PSD-GBP-3D converges with PSD RDMs."""
    inst_pos = generate_random_signed_peps_3d(4, 4, 4, chi=2, alpha=0.0, seed=42)
    est_sc_pos = run_scalar_gbp_3d(inst_pos)
    est_psd_pos = run_psd_gbp_3d(inst_pos)
    rep_sc_pos = verify_peps_3d_estimate(inst_pos, est_sc_pos)
    rep_psd_pos = verify_peps_3d_estimate(inst_pos, est_psd_pos)
    assert rep_sc_pos.valid and rep_sc_pos.converged
    assert rep_psd_pos.valid and rep_psd_pos.converged
    assert abs(est_psd_pos.log_norm - est_sc_pos.log_norm) / abs(est_sc_pos.log_norm) < 1e-4

    inst_signed = generate_random_signed_peps_3d(4, 4, 4, chi=2, alpha=0.5, seed=42)
    est_sc = run_scalar_gbp_3d(inst_signed)
    est_psd = run_psd_gbp_3d(inst_signed)
    rep_sc = verify_peps_3d_estimate(inst_signed, est_sc)
    rep_psd = verify_peps_3d_estimate(inst_signed, est_psd)

    assert not (rep_sc.valid and rep_sc.converged)
    assert rep_psd.valid and rep_psd.converged
    assert rep_psd.min_rdm_eigenvalue >= -1e-6
    assert len(est_psd.rdms) == 64


def test_frontier_benchmark_smoke(tmp_path: Path) -> None:
    """Smoke test for --scale frontier pipeline writing summary.json and summary.txt."""
    payload = run_frontier_benchmark(seed=42, n_instances=1, chi_env=32, out_dir=tmp_path)
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.txt").exists()
    summary = payload["summary"]
    assert "10x10_chi3_alpha0.5" in summary
    assert "4x4x4_chi2_alpha0.5" in summary

    m_10 = summary["10x10_chi3_alpha0.5"]["methods"]
    assert m_10["Scalar-GBP"]["converged_count"] == 0
    assert m_10["PSD-GBP"]["converged_count"] == 1
    assert m_10["PSD-GBP"]["valid_count"] == 1
    assert m_10["PSD-GBP"]["median_rel_log_norm_error"] < m_10["Simple-BP"]["median_rel_log_norm_error"]

    m_3d = summary["4x4x4_chi2_alpha0.5"]["methods"]
    assert m_3d["Scalar-GBP-3D"]["converged_count"] == 0
    assert m_3d["PSD-GBP-3D"]["converged_count"] == 1
    assert m_3d["PSD-GBP-3D"]["valid_count"] == 1
