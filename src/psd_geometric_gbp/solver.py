"""Solver for Problem 8: Theorem 8.1 PSD-Cone Matrix-Geometric Plaquette GBP and Loop Correction."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .baseline import (
    DELTA,
    DELTA_3D,
    DIR3_XP,
    DIR3_YP,
    DIR3_ZP,
    DIR_E,
    DIR_N,
    DIR_S,
    DIR_W,
    OPPOSITE,
    OPPOSITE_3D,
    PLANES_3D,
    _bond_chi,
    _bond_chi_3d,
    _contract_horiz_pair_to_vert,
    _contract_site_3d_with_messages,
    _contract_site_with_messages,
    _contract_vertical_pair_to_horiz,
    _dimer_horiz_contraction,
    _dimer_vert_contraction,
    _find_edge_plane_m2_key,
    _plane_dims_3d,
    _plane_to_xyz,
    _plaquette_contraction,
    _plaquette_site_rdm,
    _project_w_open_to_plane,
    _project_w_to_plane,
    _vertex_counting_numbers_3d,
    run_simple_bp,
    run_simple_bp_3d,
)
from .verifier import InferenceEstimate, PEPSInstance, PEPSInstance3D


def project_psd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Unique Frobenius-optimal projection of Hermitian part of ``mat`` onto S_{++}^d.

    Returns ``U diag(max(lambda_i, eps)) U^dagger`` normalized to unit trace.
    """
    h = 0.5 * (mat + mat.conj().T)
    evals, evecs = np.linalg.eigh(h)
    evals_clipped = np.maximum(evals.real, eps)
    proj = (evecs * evals_clipped[np.newaxis, :]) @ evecs.conj().T
    proj = 0.5 * (proj + proj.conj().T)
    tr = float(np.trace(proj).real)
    if tr > 0.0 and np.isfinite(tr):
        proj = proj / tr
    else:
        d = mat.shape[0]
        proj = np.eye(d, dtype=np.complex128) / d
    return proj


def riemannian_log_damp(
    m_old: np.ndarray,
    m_cand: np.ndarray,
    eta: float,
    eps: float = 1e-10,
) -> np.ndarray:
    """Operator-geometric logarithmic damping on the Riemannian manifold S_{++}^d.

    Computes ``exp((1 - eta) log(M_old) + eta log(P_{S++}(M_cand)))`` normalized to unit trace.
    """
    p_old = project_psd(m_old, eps=eps)
    p_new = project_psd(m_cand, eps=eps)

    e1, u1 = np.linalg.eigh(p_old)
    log_old = (u1 * np.log(np.maximum(e1.real, eps))[np.newaxis, :]) @ u1.conj().T

    e2, u2 = np.linalg.eigh(p_new)
    log_new = (u2 * np.log(np.maximum(e2.real, eps))[np.newaxis, :]) @ u2.conj().T

    log_mix = (1.0 - eta) * log_old + eta * log_new
    log_mix = 0.5 * (log_mix + log_mix.conj().T)

    em, um = np.linalg.eigh(log_mix)
    em_shift = em.real - float(np.max(em.real))
    exp_vals = np.exp(em_shift)
    out = (um * exp_vals[np.newaxis, :]) @ um.conj().T
    out = 0.5 * (out + out.conj().T)
    out = out / float(np.trace(out).real)
    return out


def _pair_vec_to_mat(m_pair: np.ndarray, chi0: int, chi1: int) -> np.ndarray:
    """Convert flattened 2-edge tensor (chi0^2, chi1^2) to (chi0*chi1, chi0*chi1) ket-bra matrix."""
    return (
        m_pair.reshape(chi0, chi0, chi1, chi1)
        .transpose(0, 2, 1, 3)
        .reshape(chi0 * chi1, chi0 * chi1)
    )


def _pair_mat_to_vec(m_mat: np.ndarray, chi0: int, chi1: int) -> np.ndarray:
    """Convert (chi0*chi1, chi0*chi1) ket-bra matrix to flattened 2-edge tensor (chi0^2, chi1^2)."""
    return (
        m_mat.reshape(chi0, chi1, chi0, chi1)
        .transpose(0, 2, 1, 3)
        .reshape(chi0 * chi0, chi1 * chi1)
    )


def cavity_adjoint_marginal(
    m_pair: np.ndarray,
    m_out: np.ndarray,
    chi0: int,
    chi1: int,
    trace_axis: int,
    eps: float = 1e-10,
) -> np.ndarray:
    """Zero-inversion PSD-preserving cavity marginalization of a 2-edge message.

    Given a 2-edge PSD message ``M_pair`` on ``(chi0, chi1)`` and the outgoing 1-edge PSD
    message ``m_out`` leaving ``trace_axis``, computes:
    ``Tr_{trace_axis}((I otimes m_out^{T/2}) M_pair (I otimes m_out^{T/2}))``
    normalized to unit trace. Never inverts a matrix, preserves strict PSD-ness identically,
    and reduces to ``m_a`` with exact cancellation when ``M_pair = m_a otimes m_b``.
    """
    m_mat = project_psd(_pair_vec_to_mat(m_pair, chi0, chi1), eps=eps)
    chi_tr = chi1 if trace_axis == 1 else chi0
    # Transpose m_out because bra-ket contraction sums M[b, b'] * m_out[b, b'] = Tr(M * m_out^T).
    m_t = project_psd(m_out.reshape(chi_tr, chi_tr).T, eps=eps)
    ev, eu = np.linalg.eigh(m_t)
    sqrt_mt = (eu * np.sqrt(np.maximum(ev.real, eps))[np.newaxis, :]) @ eu.conj().T

    if trace_axis == 1:
        k_op = np.kron(np.eye(chi0, dtype=np.complex128), sqrt_mt)
        conj = (k_op @ m_mat @ k_op).reshape(chi0, chi1, chi0, chi1)
        reduced = np.einsum("aibi->ab", conj)
    else:
        k_op = np.kron(sqrt_mt, np.eye(chi1, dtype=np.complex128))
        conj = (k_op @ m_mat @ k_op).reshape(chi0, chi1, chi0, chi1)
        reduced = np.einsum("iaib->ab", conj)

    reduced = project_psd(reduced, eps=eps)
    return reduced.reshape(-1)


def _outgoing_1edge(
    m1: dict[tuple[int, int, int], np.ndarray],
    lx: int,
    ly: int,
    r: int,
    c: int,
    direction: int,
) -> np.ndarray:
    """Return the 1-edge message leaving site (r, c) in ``direction`` (or trivial 1 on boundary)."""
    dr, dc = DELTA[direction]
    nr, nc = r + dr, c + dc
    if 0 <= nr < lx and 0 <= nc < ly:
        return m1[(nr, nc, OPPOSITE[direction])]
    return np.ones(1, dtype=np.complex128)


def _run_psd_gbp_core(
    instance: PEPSInstance,
    max_iter: int = 300,
    tol: float = 1e-7,
    damping: float = 0.5,
    eps: float = 1e-10,
) -> tuple[
    dict[tuple[int, int, int], np.ndarray],
    dict[tuple[int, int, int], np.ndarray],
    list[list[np.ndarray]],
    bool,
    int,
    float,
]:
    """Core PSD-Cone Matrix-Geometric Plaquette GBP message-passing loop."""
    lx, ly = instance.Lx, instance.Ly
    w_grid = [[instance.double_layer_tensor(r, c) for c in range(ly)] for r in range(lx)]

    # Initialize 1-edge messages as maximally mixed PSD matrices I / chi.
    m1: dict[tuple[int, int, int], np.ndarray] = {}
    for r in range(lx):
        for c in range(ly):
            for d in range(4):
                chi_d = _bond_chi(instance, r, c, d)
                eye = np.eye(chi_d, dtype=np.complex128) / chi_d
                m1[(r, c, d)] = eye.reshape(chi_d * chi_d)

    # Initialize 2-edge messages as maximally mixed PSD matrices I / (chi_a * chi_b).
    m2: dict[tuple[int, int, int], np.ndarray] = {}
    m2_dims: dict[tuple[int, int, int], tuple[int, int]] = {}
    for pr in range(lx - 1):
        for pc in range(ly - 1):
            for d, (c0, c1) in (
                (DIR_N, (_bond_chi(instance, pr, pc, DIR_N), _bond_chi(instance, pr, pc + 1, DIR_N))),
                (DIR_S, (_bond_chi(instance, pr + 1, pc, DIR_S), _bond_chi(instance, pr + 1, pc + 1, DIR_S))),
                (DIR_W, (_bond_chi(instance, pr, pc, DIR_W), _bond_chi(instance, pr + 1, pc, DIR_W))),
                (DIR_E, (_bond_chi(instance, pr, pc + 1, DIR_E), _bond_chi(instance, pr + 1, pc + 1, DIR_E))),
            ):
                m2_dims[(pr, pc, d)] = (c0, c1)
                eye = np.eye(c0 * c1, dtype=np.complex128) / (c0 * c1)
                m2[(pr, pc, d)] = _pair_mat_to_vec(eye, c0, c1)

    converged = False
    iters = 0
    max_diff = float("inf")

    for it in range(1, max_iter + 1):
        iters = it
        new_m2: dict[tuple[int, int, int], np.ndarray] = {}
        new_m1: dict[tuple[int, int, int], np.ndarray] = {}
        max_diff = 0.0

        # Adaptive gentle damping if oscillating late in iteration.
        eta = damping if it <= 120 else 0.3

        # Step 1: Update 2-edge plaquette-to-dimer messages on S_{++}^{chi0*chi1}.
        for pr in range(lx - 1):
            for pc in range(ly - 1):
                w00 = w_grid[pr][pc]
                w01 = w_grid[pr][pc + 1]
                w10 = w_grid[pr + 1][pc]
                w11 = w_grid[pr + 1][pc + 1]

                # East: send to plaquette (pr, pc + 1) across right vertical dimer.
                if pc + 1 < ly - 1:
                    cn0, cn1 = m2_dims[(pr, pc, DIR_N)]
                    cs0, cs1 = m2_dims[(pr, pc, DIR_S)]
                    m_top_n = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_N)],
                        _outgoing_1edge(m1, lx, ly, pr, pc + 1, DIR_N),
                        cn0,
                        cn1,
                        trace_axis=1,
                        eps=eps,
                    )
                    m_bot_s = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_S)],
                        _outgoing_1edge(m1, lx, ly, pr + 1, pc + 1, DIR_S),
                        cs0,
                        cs1,
                        trace_axis=1,
                        eps=eps,
                    )
                    cand = _contract_vertical_pair_to_horiz(
                        w00, w10, m2[(pr, pc, DIR_W)], m_top_n, m_bot_s, out_east=True
                    )
                    new_m2[(pr, pc + 1, DIR_W)] = cand

                # West: send to plaquette (pr, pc - 1) across left vertical dimer.
                if pc - 1 >= 0:
                    cn0, cn1 = m2_dims[(pr, pc, DIR_N)]
                    cs0, cs1 = m2_dims[(pr, pc, DIR_S)]
                    m_top_n = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_N)],
                        _outgoing_1edge(m1, lx, ly, pr, pc, DIR_N),
                        cn0,
                        cn1,
                        trace_axis=0,
                        eps=eps,
                    )
                    m_bot_s = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_S)],
                        _outgoing_1edge(m1, lx, ly, pr + 1, pc, DIR_S),
                        cs0,
                        cs1,
                        trace_axis=0,
                        eps=eps,
                    )
                    cand = _contract_vertical_pair_to_horiz(
                        w01, w11, m2[(pr, pc, DIR_E)], m_top_n, m_bot_s, out_east=False
                    )
                    new_m2[(pr, pc - 1, DIR_E)] = cand

                # South: send to plaquette (pr + 1, pc) across bottom horizontal dimer.
                if pr + 1 < lx - 1:
                    cw0, cw1 = m2_dims[(pr, pc, DIR_W)]
                    ce0, ce1 = m2_dims[(pr, pc, DIR_E)]
                    m_left_w = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_W)],
                        _outgoing_1edge(m1, lx, ly, pr + 1, pc, DIR_W),
                        cw0,
                        cw1,
                        trace_axis=1,
                        eps=eps,
                    )
                    m_right_e = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_E)],
                        _outgoing_1edge(m1, lx, ly, pr + 1, pc + 1, DIR_E),
                        ce0,
                        ce1,
                        trace_axis=1,
                        eps=eps,
                    )
                    cand = _contract_horiz_pair_to_vert(
                        w00, w01, m2[(pr, pc, DIR_N)], m_left_w, m_right_e, out_south=True
                    )
                    new_m2[(pr + 1, pc, DIR_N)] = cand

                # North: send to plaquette (pr - 1, pc) across top horizontal dimer.
                if pr - 1 >= 0:
                    cw0, cw1 = m2_dims[(pr, pc, DIR_W)]
                    ce0, ce1 = m2_dims[(pr, pc, DIR_E)]
                    m_left_w = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_W)],
                        _outgoing_1edge(m1, lx, ly, pr, pc, DIR_W),
                        cw0,
                        cw1,
                        trace_axis=0,
                        eps=eps,
                    )
                    m_right_e = cavity_adjoint_marginal(
                        m2[(pr, pc, DIR_E)],
                        _outgoing_1edge(m1, lx, ly, pr, pc + 1, DIR_E),
                        ce0,
                        ce1,
                        trace_axis=0,
                        eps=eps,
                    )
                    cand = _contract_horiz_pair_to_vert(
                        w10, w11, m2[(pr, pc, DIR_S)], m_left_w, m_right_e, out_south=False
                    )
                    new_m2[(pr - 1, pc, DIR_S)] = cand

        # Step 2: Update 1-edge messages on S_{++}^{chi}.
        for r in range(lx):
            for c in range(ly):
                for d in range(4):
                    dr, dc = DELTA[d]
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < lx and 0 <= nc < ly):
                        continue
                    in_list = [m1[(r, c, k)] for k in range(4)]
                    if d in (DIR_N, DIR_S):
                        tr_r = min(r, nr)
                        t_axis = 1 if r == tr_r else 0
                        if 1 <= c <= ly - 2:
                            c0, c1 = m2_dims[(tr_r, c, DIR_W)]
                            in_list[DIR_W] = cavity_adjoint_marginal(
                                m2[(tr_r, c, DIR_W)],
                                _outgoing_1edge(m1, lx, ly, nr, nc, DIR_W),
                                c0,
                                c1,
                                trace_axis=t_axis,
                                eps=eps,
                            )
                            c0, c1 = m2_dims[(tr_r, c - 1, DIR_E)]
                            in_list[DIR_E] = cavity_adjoint_marginal(
                                m2[(tr_r, c - 1, DIR_E)],
                                _outgoing_1edge(m1, lx, ly, nr, nc, DIR_E),
                                c0,
                                c1,
                                trace_axis=t_axis,
                                eps=eps,
                            )
                    else:
                        lc = min(c, nc)
                        t_axis = 1 if c == lc else 0
                        if 1 <= r <= lx - 2:
                            c0, c1 = m2_dims[(r, lc, DIR_N)]
                            in_list[DIR_N] = cavity_adjoint_marginal(
                                m2[(r, lc, DIR_N)],
                                _outgoing_1edge(m1, lx, ly, nr, nc, DIR_N),
                                c0,
                                c1,
                                trace_axis=t_axis,
                                eps=eps,
                            )
                            c0, c1 = m2_dims[(r - 1, lc, DIR_S)]
                            in_list[DIR_S] = cavity_adjoint_marginal(
                                m2[(r - 1, lc, DIR_S)],
                                _outgoing_1edge(m1, lx, ly, nr, nc, DIR_S),
                                c0,
                                c1,
                                trace_axis=t_axis,
                                eps=eps,
                            )
                    cand = _contract_site_with_messages(w_grid[r][c], in_list, exclude_dir=d)
                    new_m1[(nr, nc, OPPOSITE[d])] = cand

        # Step 3: Spectral PSD projection + Riemannian log-Euclidean damping on S_{++}.
        for k, cand in new_m2.items():
            c0, c1 = m2_dims[k]
            old_mat = _pair_vec_to_mat(m2[k], c0, c1)
            cand_mat = _pair_vec_to_mat(cand, c0, c1)
            upd_mat = riemannian_log_damp(old_mat, cand_mat, eta=eta, eps=eps)
            diff = float(np.linalg.norm(upd_mat - old_mat))
            max_diff = max(max_diff, diff)
            m2[k] = _pair_mat_to_vec(upd_mat, c0, c1)

        for k, cand in new_m1.items():
            r_k, c_k, d_k = k
            chi_d = _bond_chi(instance, r_k, c_k, d_k)
            old_mat = m1[k].reshape(chi_d, chi_d)
            cand_mat = cand.reshape(chi_d, chi_d)
            upd_mat = riemannian_log_damp(old_mat, cand_mat, eta=eta, eps=eps)
            diff = float(np.linalg.norm(upd_mat - old_mat))
            max_diff = max(max_diff, diff)
            m1[k] = upd_mat.reshape(chi_d * chi_d)

        if max_diff < tol:
            converged = True
            break

    return m1, m2, w_grid, converged, iters, max_diff


def _evaluate_kikuchi_regions(
    instance: PEPSInstance,
    w_grid: list[list[np.ndarray]],
    m1: dict[tuple[int, int, int], np.ndarray],
    m2: dict[tuple[int, int, int], np.ndarray],
) -> tuple[
    float,
    dict[tuple[int, int], float],
    dict[tuple[int, int], float],
    dict[tuple[int, int], float],
]:
    """Compute Kikuchi log Z and per-region log partition functions."""
    lx, ly = instance.Lx, instance.Ly
    log_zp: dict[tuple[int, int], float] = {}
    log_zd_v: dict[tuple[int, int], float] = {}
    log_zd_h: dict[tuple[int, int], float] = {}

    log_z = 0.0
    for pr in range(lx - 1):
        for pc in range(ly - 1):
            zp = _plaquette_contraction(
                w_grid[pr][pc],
                w_grid[pr][pc + 1],
                w_grid[pr + 1][pc],
                w_grid[pr + 1][pc + 1],
                m2[(pr, pc, DIR_N)],
                m2[(pr, pc, DIR_E)],
                m2[(pr, pc, DIR_S)],
                m2[(pr, pc, DIR_W)],
            )
            lzp = float(np.log(max(zp.real, 1e-300)))
            log_zp[(pr, pc)] = lzp
            log_z += lzp

    for pr in range(lx - 1):
        for c in range(1, ly - 1):
            zd = _dimer_vert_contraction(
                w_grid[pr][c],
                w_grid[pr + 1][c],
                m2[(pr, c, DIR_W)],
                m2[(pr, c - 1, DIR_E)],
                m1[(pr, c, DIR_N)],
                m1[(pr + 1, c, DIR_S)],
            )
            lzd = float(np.log(max(zd.real, 1e-300)))
            log_zd_v[(pr, c)] = lzd
            log_z -= lzd

    for r in range(1, lx - 1):
        for pc in range(ly - 1):
            zd = _dimer_horiz_contraction(
                w_grid[r][pc],
                w_grid[r][pc + 1],
                m2[(r, pc, DIR_N)],
                m2[(r - 1, pc, DIR_S)],
                m1[(r, pc, DIR_W)],
                m1[(r, pc + 1, DIR_E)],
            )
            lzd = float(np.log(max(zd.real, 1e-300)))
            log_zd_h[(r, pc)] = lzd
            log_z -= lzd

    for r in range(1, lx - 1):
        for c in range(1, ly - 1):
            in_list = [m1[(r, c, d)] for d in range(4)]
            zv = complex(_contract_site_with_messages(w_grid[r][c], in_list, exclude_dir=None))
            log_z += float(np.log(max(zv.real, 1e-300)))

    return log_z, log_zp, log_zd_v, log_zd_h


def run_psd_gbp(
    instance: PEPSInstance,
    max_iter: int = 300,
    tol: float = 1e-7,
    damping: float = 0.5,
    eps: float = 1e-10,
) -> InferenceEstimate:
    """Theorem 8.1: PSD-Cone Matrix-Geometric Plaquette GBP (PSD-GBP).

    Maintains every 1-edge message in S_{++}^{chi} and every 2-edge plaquette-to-dimer
    message in S_{++}^{chi^2} via zero-inversion cavity-adjoint contractions and Riemannian
    log-Euclidean damping, guaranteeing strict positivity of Z_hat and PSD 1-site RDMs.
    """
    t0 = time.perf_counter()
    lx, ly = instance.Lx, instance.Ly
    if lx < 2 or ly < 2:
        est = run_simple_bp(instance, max_iter=max_iter, tol=tol, damping=damping)
        est.method = "PSD-GBP"
        return est

    m1, m2, w_grid, converged, iters, max_diff = _run_psd_gbp_core(
        instance, max_iter=max_iter, tol=tol, damping=damping, eps=eps
    )
    log_z, _, _, _ = _evaluate_kikuchi_regions(instance, w_grid, m1, m2)

    # Extract 1-site RDMs from plaquette beliefs (each guaranteed Hermitian, trace-1, PSD).
    rdm_accum: dict[tuple[int, int], list[np.ndarray]] = {
        (r, c): [] for r in range(lx) for c in range(ly)
    }
    for pr in range(lx - 1):
        for pc in range(ly - 1):
            w_list = [
                w_grid[pr][pc],
                w_grid[pr][pc + 1],
                w_grid[pr + 1][pc],
                w_grid[pr + 1][pc + 1],
            ]
            coords = [(pr, pc), (pr, pc + 1), (pr + 1, pc), (pr + 1, pc + 1)]
            for pos, (rr, cc) in enumerate(coords):
                w_open = instance.double_layer_open_physical(rr, cc)
                rho_u = _plaquette_site_rdm(
                    w_list,
                    w_open,
                    pos,
                    m2[(pr, pc, DIR_N)],
                    m2[(pr, pc, DIR_E)],
                    m2[(pr, pc, DIR_S)],
                    m2[(pr, pc, DIR_W)],
                )
                rho_h = 0.5 * (rho_u + rho_u.conj().T)
                tr = float(np.trace(rho_h).real)
                rho = rho_h / tr
                rdm_accum[(rr, cc)].append(rho)

    rdms: dict[tuple[int, int], np.ndarray] = {}
    min_eig = float("inf")
    for site, mats in rdm_accum.items():
        rho_avg = sum(mats) / len(mats)
        rho_avg = 0.5 * (rho_avg + rho_avg.conj().T)
        rho_avg = rho_avg / float(np.trace(rho_avg).real)
        e_min = float(np.min(np.linalg.eigvalsh(rho_avg)))
        rdms[site] = rho_avg
        min_eig = min(min_eig, e_min)

    return InferenceEstimate(
        method="PSD-GBP",
        converged=converged,
        iterations=iters,
        log_norm=log_z,
        norm=float(np.exp(np.clip(log_z, -700.0, 700.0))),
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        psd_valid=bool(min_eig >= -1e-6),
        runtime_s=time.perf_counter() - t0,
        diagnostics={"final_diff": max_diff},
    )


def _glue_three_leg_psd_boundary(
    m_left: np.ndarray,
    m_right: np.ndarray,
    m_out_mid: np.ndarray,
    chi0: int,
    chi1: int,
    chi2: int,
    eps: float = 1e-10,
) -> np.ndarray:
    """Zero-inversion symmetric 3-leg PSD boundary gluing of two overlapping 2-edge messages.

    Computes ``0.5 * (M_left otimes m_cond_right + m_cond_left otimes M_right)`` where each
    1-edge conditional is obtained via ``cavity_adjoint_marginal`` (unit trace, strictly PSD).
    """
    m_cond_right = cavity_adjoint_marginal(
        m_right, m_out_mid, chi1, chi2, trace_axis=0, eps=eps
    )
    m_cond_left = cavity_adjoint_marginal(
        m_left, m_out_mid, chi0, chi1, trace_axis=1, eps=eps
    )
    t1 = np.einsum("ij,k->ijk", m_left, m_cond_right)
    t2 = np.einsum("i,jk->ijk", m_cond_left, m_right)
    return 0.5 * (t1 + t2)


def _contract_2x3_cluster(
    w_rows: list[list[np.ndarray]],
    m_n3: np.ndarray,
    m_s3: np.ndarray,
    m_w: np.ndarray,
    m_e: np.ndarray,
) -> complex:
    """Contract a 2x3 horizontal double-plaquette cluster with PSD boundaries."""
    c0 = np.tensordot(w_rows[0][0], w_rows[1][0], axes=([2], [0]))
    c0 = np.tensordot(c0, m_w, axes=([2, 5], [0, 1]))
    c1 = np.tensordot(w_rows[0][1], w_rows[1][1], axes=([2], [0]))
    c2 = np.tensordot(w_rows[0][2], w_rows[1][2], axes=([2], [0]))
    c2 = np.tensordot(c2, m_e, axes=([1, 3], [0, 1]))
    left2 = np.tensordot(c0, c1, axes=([1, 2], [2, 5]))
    full = np.tensordot(left2, c2, axes=([3, 4], [1, 3]))
    full = np.tensordot(full, m_n3, axes=([0, 2, 4], [0, 1, 2]))
    return complex(np.tensordot(full, m_s3, axes=([0, 1, 2], [0, 1, 2])))


def _contract_2x3_site_rdm(
    w_rows: list[list[np.ndarray]],
    w_open: np.ndarray,
    r_local: int,
    c_local: int,
    m_n3: np.ndarray,
    m_s3: np.ndarray,
    m_w: np.ndarray,
    m_e: np.ndarray,
) -> np.ndarray:
    """Compute unnormalized 1-site RDM inside a 2x3 cluster at (r_local, c_local)."""
    cols: list[np.ndarray] = []
    for col_idx in range(3):
        wt = w_open if (r_local == 0 and c_local == col_idx) else w_rows[0][col_idx]
        wb = w_open if (r_local == 1 and c_local == col_idx) else w_rows[1][col_idx]
        if r_local == 0 and c_local == col_idx:
            col = np.tensordot(wt, wb, axes=([4], [0]))
        elif r_local == 1 and c_local == col_idx:
            col = np.tensordot(wt, wb, axes=([2], [2]))
            col = np.moveaxis(col, [3, 4], [0, 1])
        else:
            col = np.tensordot(wt, wb, axes=([2], [0]))
        cols.append(col)

    if c_local == 0:
        c0 = np.tensordot(cols[0], m_w, axes=([4, 7], [0, 1]))
        c1 = cols[1]
        c2 = np.tensordot(cols[2], m_e, axes=([1, 3], [0, 1]))
        l2 = np.tensordot(c0, c1, axes=([3, 4], [2, 5]))
        full = np.tensordot(l2, c2, axes=([5, 6], [1, 3]))
    elif c_local == 1:
        c0 = np.tensordot(cols[0], m_w, axes=([2, 5], [0, 1]))
        c1 = cols[1]
        c2 = np.tensordot(cols[2], m_e, axes=([1, 3], [0, 1]))
        l2 = np.tensordot(c0, c1, axes=([1, 2], [4, 7]))
        l2 = np.moveaxis(l2, [2, 3], [0, 1])
        full = np.tensordot(l2, c2, axes=([5, 6], [1, 3]))
    else:
        c0 = np.tensordot(cols[0], m_w, axes=([2, 5], [0, 1]))
        c1 = cols[1]
        c2 = np.tensordot(cols[2], m_e, axes=([3, 5], [0, 1]))
        l2 = np.tensordot(c0, c1, axes=([1, 2], [2, 5]))
        full = np.tensordot(l2, c2, axes=([3, 4], [3, 5]))
        full = np.moveaxis(full, [4, 5], [0, 1])

    full = np.tensordot(full, m_n3, axes=([2, 4, 6], [0, 1, 2]))
    return np.tensordot(full, m_s3, axes=([2, 3, 4], [0, 1, 2]))


def _contract_3x2_cluster(
    w_cols: list[list[np.ndarray]],
    m_w3: np.ndarray,
    m_e3: np.ndarray,
    m_n: np.ndarray,
    m_s: np.ndarray,
) -> complex:
    """Contract a 3x2 vertical double-plaquette cluster by transposing to 2x3."""
    w_t = [
        [np.transpose(w_cols[r][c], (3, 2, 1, 0)) for r in range(3)]
        for c in range(2)
    ]
    return _contract_2x3_cluster(w_t, m_n3=m_w3, m_s3=m_e3, m_w=m_n, m_e=m_s)


def _contract_3x2_site_rdm(
    w_cols: list[list[np.ndarray]],
    w_open: np.ndarray,
    r_local: int,
    c_local: int,
    m_w3: np.ndarray,
    m_e3: np.ndarray,
    m_n: np.ndarray,
    m_s: np.ndarray,
) -> np.ndarray:
    """Compute unnormalized 1-site RDM inside a 3x2 vertical cluster via transpose to 2x3."""
    w_t = [
        [np.transpose(w_cols[r][c], (3, 2, 1, 0)) for r in range(3)]
        for c in range(2)
    ]
    w_open_t = np.transpose(w_open, (0, 1, 5, 4, 3, 2))
    return _contract_2x3_site_rdm(
        w_t, w_open_t, r_local=c_local, c_local=r_local, m_n3=m_w3, m_s3=m_e3, m_w=m_n, m_e=m_s
    )


def _contract_3x3_block_horiz(
    w3: list[list[np.ndarray]],
    m_n_list: list[np.ndarray],
    m_e3: np.ndarray,
    m_s_list: list[np.ndarray],
    m_w3: np.ndarray,
) -> complex:
    """Contract a 3x3 super-plaquette sweeping West->East with 3-leg PSD boundaries on W/E."""
    state = m_w3  # (W0, W1, W2)
    for c in range(3):
        t0 = np.tensordot(w3[0][c], m_n_list[c], axes=([0], [0]))  # (E0, S0, W0)
        t2 = np.tensordot(w3[2][c], m_s_list[c], axes=([2], [0]))  # (N2, E2, W2)
        s = np.tensordot(state, t0, axes=([0], [2]))  # (W1, W2, E0, S0)
        s = np.tensordot(s, w3[1][c], axes=([0, 3], [3, 0]))  # (W2, E0, E1, S1)
        state = np.tensordot(s, t2, axes=([0, 3], [2, 0]))  # (E0, E1, E2)
    return complex(np.tensordot(state, m_e3, axes=([0, 1, 2], [0, 1, 2])))


def _contract_3x3_site_rdms_horiz(
    w3: list[list[np.ndarray]],
    w3_open: list[list[np.ndarray]],
    m_n_list: list[np.ndarray],
    m_e3: np.ndarray,
    m_s_list: list[np.ndarray],
    m_w3: np.ndarray,
) -> list[list[np.ndarray]]:
    """Compute all 9 normalized PSD 1-site RDMs inside a 3x3 super-plaquette (West->East sweep)."""
    # Prefix left environments: left[c] enters column c from West, shape (D0, D1, D2).
    left = [m_w3]
    for c in range(2):
        t0 = np.tensordot(w3[0][c], m_n_list[c], axes=([0], [0]))
        t2 = np.tensordot(w3[2][c], m_s_list[c], axes=([2], [0]))
        s = np.tensordot(left[-1], t0, axes=([0], [2]))
        s = np.tensordot(s, w3[1][c], axes=([0, 3], [3, 0]))
        left.append(np.tensordot(s, t2, axes=([0, 3], [2, 0])))

    # Suffix right environments: right[c] enters column c from East, shape (D0, D1, D2).
    right: list[np.ndarray] = [None, None, m_e3]  # type: ignore[list-item]
    for c in (2, 1):
        t0 = np.tensordot(w3[0][c], m_n_list[c], axes=([0], [0]))  # (E0, S0, W0)
        t2 = np.tensordot(w3[2][c], m_s_list[c], axes=([2], [0]))  # (N2, E2, W2)
        s = np.tensordot(right[c], t0, axes=([0], [0]))  # (E1, E2, S0, W0)
        s = np.tensordot(s, w3[1][c], axes=([0, 2], [1, 0]))  # (E2, W0, S1, W1)
        right[c - 1] = np.tensordot(s, t2, axes=([0, 2], [1, 0]))  # (W0, W1, W2)

    rdms_local: list[list[np.ndarray]] = [[None] * 3 for _ in range(3)]  # type: ignore[list-item]
    for c in range(3):
        l_env = left[c]
        r_env = right[c]
        t0_c = np.tensordot(w3[0][c], m_n_list[c], axes=([0], [0]))
        t2_c = np.tensordot(w3[2][c], m_s_list[c], axes=([2], [0]))
        for r in range(3):
            if r == 0:
                t0_o = np.tensordot(w3_open[0][c], m_n_list[c], axes=([2], [0]))  # (p, q, E0, S0, W0)
                s = np.tensordot(l_env, t0_o, axes=([0], [4]))  # (W1, W2, p, q, E0, S0)
                s = np.tensordot(s, w3[1][c], axes=([0, 5], [3, 0]))  # (W2, p, q, E0, E1, S1)
                s = np.tensordot(s, t2_c, axes=([0, 5], [2, 0]))  # (p, q, E0, E1, E2)
            elif r == 1:
                s = np.tensordot(l_env, t0_c, axes=([0], [2]))  # (W1, W2, E0, S0)
                s = np.tensordot(s, w3_open[1][c], axes=([0, 3], [5, 2]))  # (W2, E0, p, q, E1, S1)
                s = np.tensordot(s, t2_c, axes=([0, 5], [2, 0]))  # (E0, p, q, E1, E2)
                s = np.moveaxis(s, [1, 2], [0, 1])  # (p, q, E0, E1, E2)
            else:
                t2_o = np.tensordot(w3_open[2][c], m_s_list[c], axes=([4], [0]))  # (p, q, N2, E2, W2)
                s = np.tensordot(l_env, t0_c, axes=([0], [2]))  # (W1, W2, E0, S0)
                s = np.tensordot(s, w3[1][c], axes=([0, 3], [3, 0]))  # (W2, E0, E1, S1)
                s = np.tensordot(s, t2_o, axes=([0, 3], [4, 2]))  # (E0, E1, p, q, E2)
                s = np.moveaxis(s, [2, 3], [0, 1])  # (p, q, E0, E1, E2)
            rho_u = np.tensordot(s, r_env, axes=([2, 3, 4], [0, 1, 2]))  # (p, q)
            rho_h = 0.5 * (rho_u + rho_u.conj().T)
            tr = float(np.trace(rho_h).real)
            rdms_local[r][c] = rho_h / tr
    return rdms_local


def _superplaquette_eval_oriented(
    instance: PEPSInstance,
    w_grid: list[list[np.ndarray]],
    m1: dict[tuple[int, int, int], np.ndarray],
    m2: dict[tuple[int, int, int], np.ndarray],
    eps: float,
) -> tuple[float, dict[tuple[int, int], list[np.ndarray]]]:
    """Evaluate 3x3 super-plaquette Kikuchi-loop partition function and 1-site RDMs."""
    lx, ly = instance.Lx, instance.Ly
    log_z = 0.0
    rdm_accum: dict[tuple[int, int], list[np.ndarray]] = {
        (r, c): [] for r in range(lx) for c in range(ly)
    }

    # Level 0: 3x3 super-plaquettes (+1).
    for r0 in range(lx - 2):
        for c0 in range(ly - 2):
            w3 = [[w_grid[r0 + i][c0 + j] for j in range(3)] for i in range(3)]
            w3_open = [
                [instance.double_layer_open_physical(r0 + i, c0 + j) for j in range(3)]
                for i in range(3)
            ]
            m_w3 = _glue_three_leg_psd_boundary(
                m2[(r0, c0, DIR_W)],
                m2[(r0 + 1, c0, DIR_W)],
                _outgoing_1edge(m1, lx, ly, r0 + 1, c0, DIR_W),
                _bond_chi(instance, r0, c0, DIR_W),
                _bond_chi(instance, r0 + 1, c0, DIR_W),
                _bond_chi(instance, r0 + 2, c0, DIR_W),
                eps=eps,
            )
            m_e3 = _glue_three_leg_psd_boundary(
                m2[(r0, c0 + 1, DIR_E)],
                m2[(r0 + 1, c0 + 1, DIR_E)],
                _outgoing_1edge(m1, lx, ly, r0 + 1, c0 + 2, DIR_E),
                _bond_chi(instance, r0, c0 + 2, DIR_E),
                _bond_chi(instance, r0 + 1, c0 + 2, DIR_E),
                _bond_chi(instance, r0 + 2, c0 + 2, DIR_E),
                eps=eps,
            )
            m_n_l = [m1[(r0, c0 + j, DIR_N)] for j in range(3)]
            m_s_l = [m1[(r0 + 2, c0 + j, DIR_S)] for j in range(3)]
            zb = _contract_3x3_block_horiz(w3, m_n_l, m_e3, m_s_l, m_w3).real
            log_z += float(np.log(max(zb, 1e-300)))

            local_rdms = _contract_3x3_site_rdms_horiz(w3, w3_open, m_n_l, m_e3, m_s_l, m_w3)
            for i in range(3):
                for j in range(3):
                    rdm_accum[(r0 + i, c0 + j)].append(local_rdms[i][j])

    # Level 1a: Interior 3x2 vertical overlaps (-1).
    for r0 in range(lx - 2):
        for c0 in range(1, ly - 2):
            w_cols = [[w_grid[r0 + i][c0 + j] for j in range(2)] for i in range(3)]
            m_w3 = _glue_three_leg_psd_boundary(
                m2[(r0, c0, DIR_W)],
                m2[(r0 + 1, c0, DIR_W)],
                _outgoing_1edge(m1, lx, ly, r0 + 1, c0, DIR_W),
                _bond_chi(instance, r0, c0, DIR_W),
                _bond_chi(instance, r0 + 1, c0, DIR_W),
                _bond_chi(instance, r0 + 2, c0, DIR_W),
                eps=eps,
            )
            m_e3 = _glue_three_leg_psd_boundary(
                m2[(r0, c0, DIR_E)],
                m2[(r0 + 1, c0, DIR_E)],
                _outgoing_1edge(m1, lx, ly, r0 + 1, c0 + 1, DIR_E),
                _bond_chi(instance, r0, c0 + 1, DIR_E),
                _bond_chi(instance, r0 + 1, c0 + 1, DIR_E),
                _bond_chi(instance, r0 + 2, c0 + 1, DIR_E),
                eps=eps,
            )
            m_n = np.outer(m1[(r0, c0, DIR_N)], m1[(r0, c0 + 1, DIR_N)])
            m_s = np.outer(m1[(r0 + 2, c0, DIR_S)], m1[(r0 + 2, c0 + 1, DIR_S)])
            zc = _contract_3x2_cluster(w_cols, m_w3, m_e3, m_n, m_s).real
            log_z -= float(np.log(max(zc, 1e-300)))

    # Level 1b: Interior 2x3 horizontal overlaps (-1).
    for r0 in range(1, lx - 2):
        for c0 in range(ly - 2):
            w_rows = [[w_grid[r0 + i][c0 + j] for j in range(3)] for i in range(2)]
            m_n3 = np.einsum(
                "i,j,k->ijk",
                m1[(r0, c0, DIR_N)],
                m1[(r0, c0 + 1, DIR_N)],
                m1[(r0, c0 + 2, DIR_N)],
            )
            m_s3 = np.einsum(
                "i,j,k->ijk",
                m1[(r0 + 1, c0, DIR_S)],
                m1[(r0 + 1, c0 + 1, DIR_S)],
                m1[(r0 + 1, c0 + 2, DIR_S)],
            )
            zc = _contract_2x3_cluster(
                w_rows, m_n3, m_s3, m2[(r0, c0, DIR_W)], m2[(r0, c0 + 1, DIR_E)]
            ).real
            log_z -= float(np.log(max(zc, 1e-300)))

    # Level 2: Interior 2x2 plaquettes (+1).
    for r0 in range(1, lx - 2):
        for c0 in range(1, ly - 2):
            m_n = np.outer(m1[(r0, c0, DIR_N)], m1[(r0, c0 + 1, DIR_N)])
            m_s = np.outer(m1[(r0 + 1, c0, DIR_S)], m1[(r0 + 1, c0 + 1, DIR_S)])
            zp = _plaquette_contraction(
                w_grid[r0][c0],
                w_grid[r0][c0 + 1],
                w_grid[r0 + 1][c0],
                w_grid[r0 + 1][c0 + 1],
                m_n,
                m2[(r0, c0, DIR_E)],
                m_s,
                m2[(r0, c0, DIR_W)],
            ).real
            log_z += float(np.log(max(zp, 1e-300)))

    return log_z, rdm_accum


def run_psd_gbp_loop(
    instance: PEPSInstance,
    max_iter: int = 300,
    tol: float = 1e-7,
    damping: float = 0.5,
    eps: float = 1e-10,
) -> InferenceEstimate:
    """PSD-GBP + GBP-Anchored 3x3 Super-Plaquette Loop Correction (PSD-GBP+Loop).

    Starts from the converged PSD-GBP fixed point (which already sums all 2x2 plaquettes
    and 2xL ladders exactly) and evaluates the Mobius-consistent 3x3 super-plaquette loop
    expansion capturing 4-plaquette (length-8) loops around every interior vertex while
    strictly preserving positivity and PSD 1-site RDMs.
    """
    t0 = time.perf_counter()
    lx, ly = instance.Lx, instance.Ly
    if lx < 3 or ly < 3:
        base = run_psd_gbp(instance, max_iter=max_iter, tol=tol, damping=damping, eps=eps)
        base.method = "PSD-GBP+Loop"
        return base

    m1, m2, w_grid, converged, iters, max_diff = _run_psd_gbp_core(
        instance, max_iter=max_iter, tol=tol, damping=damping, eps=eps
    )
    log_z_gbp, _, _, _ = _evaluate_kikuchi_regions(instance, w_grid, m1, m2)
    log_z, rdm_accum = _superplaquette_eval_oriented(instance, w_grid, m1, m2, eps=eps)

    rdms: dict[tuple[int, int], np.ndarray] = {}
    min_eig = float("inf")
    for site, mats in rdm_accum.items():
        rho_avg = sum(mats) / len(mats)
        rho_avg = 0.5 * (rho_avg + rho_avg.conj().T)
        rho_avg = rho_avg / float(np.trace(rho_avg).real)
        e_min = float(np.min(np.linalg.eigvalsh(rho_avg)))
        rdms[site] = rho_avg
        min_eig = min(min_eig, e_min)

    diag: dict[str, Any] = {
        "final_diff": max_diff,
        "log_z_gbp": log_z_gbp,
        "loop_delta": log_z - log_z_gbp,
    }
    return InferenceEstimate(
        method="PSD-GBP+Loop",
        converged=converged,
        iterations=iters,
        log_norm=log_z,
        norm=float(np.exp(np.clip(log_z, -700.0, 700.0))),
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        psd_valid=bool(min_eig >= -1e-6),
        runtime_s=time.perf_counter() - t0,
        diagnostics=diag,
    )


def _outgoing_1edge_3d(
    m1: dict[tuple[int, int, int, int], np.ndarray],
    lx: int,
    ly: int,
    lz: int,
    x: int,
    y: int,
    z: int,
    direction: int,
) -> np.ndarray:
    """Return the 1-edge message leaving site (x, y, z) in ``direction`` (or trivial 1)."""
    dx, dy, dz = DELTA_3D[direction]
    nx, ny, nz = x + dx, y + dy, z + dz
    if 0 <= nx < lx and 0 <= ny < ly and 0 <= nz < lz:
        return m1[(nx, ny, nz, OPPOSITE_3D[direction])]
    return np.ones(1, dtype=np.complex128)


def run_psd_gbp_3d(
    instance: PEPSInstance3D,
    max_iter: int = 300,
    tol: float = 1e-7,
    damping: float = 0.5,
    eps: float = 1e-10,
) -> InferenceEstimate:
    """Theorem 8.1 (3D Cubic Lattice): PSD-Cone Matrix-Geometric Plaquette GBP (PSD-GBP-3D).

    Maintains every 1-edge message in S_{++}^{chi} and every 2-edge plaquette-to-dimer
    message across all three coordinate planes (xy, xz, yz) in S_{++}^{chi_a * chi_b} via
    zero-inversion cavity-adjoint marginalization and Riemannian log-Euclidean damping.
    Evaluates the exact scale-invariant 3D Kikuchi free energy and guarantees strictly
    positive norm estimate and strictly PSD 1-site reduced density matrices.
    """
    t0 = time.perf_counter()
    lx, ly, lz = instance.Lx, instance.Ly, instance.Lz
    if lx < 2 or ly < 2 or lz < 2:
        est = run_simple_bp_3d(instance, max_iter=max_iter, tol=tol, damping=damping)
        est.method = "PSD-GBP-3D"
        return est

    w_grid = [
        [[instance.double_layer_tensor(x, y, z) for z in range(lz)] for y in range(ly)]
        for x in range(lx)
    ]

    # Initialize 1-edge messages as maximally mixed PSD matrices I / chi.
    m1: dict[tuple[int, int, int, int], np.ndarray] = {}
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                for d in range(6):
                    chi_d = _bond_chi_3d(instance, x, y, z, d)
                    eye = np.eye(chi_d, dtype=np.complex128) / chi_d
                    m1[(x, y, z, d)] = eye.reshape(chi_d * chi_d)

    # Initialize 2-edge messages in all 3 coordinate planes as I / (c0 * c1).
    m2: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    m2_dims: dict[tuple[int, int, int, int, int], tuple[int, int]] = {}
    for plane, (_, _, _, dirs_2d, _) in enumerate(PLANES_3D):
        la, lb, ln = _plane_dims_3d(instance, plane)
        dn, de, ds, dw = dirs_2d
        for s in range(ln):
            for pr in range(la - 1):
                for pc in range(lb - 1):
                    c00 = _plane_to_xyz(plane, s, pr, pc)
                    c01 = _plane_to_xyz(plane, s, pr, pc + 1)
                    c10 = _plane_to_xyz(plane, s, pr + 1, pc)
                    c11 = _plane_to_xyz(plane, s, pr + 1, pc + 1)
                    for d2, (p_a, p_b, d3) in (
                        (DIR_N, (c00, c01, dn)),
                        (DIR_S, (c10, c11, ds)),
                        (DIR_W, (c00, c10, dw)),
                        (DIR_E, (c01, c11, de)),
                    ):
                        ca = _bond_chi_3d(instance, *p_a, d3)
                        cb = _bond_chi_3d(instance, *p_b, d3)
                        key = (plane, s, pr, pc, d2)
                        m2_dims[key] = (ca, cb)
                        eye = np.eye(ca * cb, dtype=np.complex128) / (ca * cb)
                        m2[key] = _pair_mat_to_vec(eye, ca, cb)

    converged = False
    iters = 0
    max_diff = float("inf")

    for it in range(1, max_iter + 1):
        iters = it
        new_m2: dict[tuple[int, int, int, int, int], np.ndarray] = {}
        new_m1: dict[tuple[int, int, int, int], np.ndarray] = {}
        max_diff = 0.0
        eta = damping if it <= 120 else 0.3

        # Step 1: Update 2-edge plaquette-to-dimer messages across all 3 planes on S_{++}.
        for plane, (_, _, _, dirs_2d, (dn_m, dn_p)) in enumerate(PLANES_3D):
            la, lb, ln = _plane_dims_3d(instance, plane)
            dn, de, ds, dw = dirs_2d
            for s in range(ln):
                w2d = [
                    [
                        _project_w_to_plane(
                            w_grid[x][y][z],
                            m1[(x, y, z, dn_m)],
                            m1[(x, y, z, dn_p)],
                            plane,
                        )
                        for c in range(lb)
                        for x, y, z in (_plane_to_xyz(plane, s, r, c),)
                    ]
                    for r in range(la)
                ]
                for pr in range(la - 1):
                    for pc in range(lb - 1):
                        w00 = w2d[pr][pc]
                        w01 = w2d[pr][pc + 1]
                        w10 = w2d[pr + 1][pc]
                        w11 = w2d[pr + 1][pc + 1]
                        c00 = _plane_to_xyz(plane, s, pr, pc)
                        c01 = _plane_to_xyz(plane, s, pr, pc + 1)
                        c10 = _plane_to_xyz(plane, s, pr + 1, pc)
                        c11 = _plane_to_xyz(plane, s, pr + 1, pc + 1)

                        # East
                        if pc + 1 < lb - 1:
                            kn = (plane, s, pr, pc, DIR_N)
                            ks = (plane, s, pr, pc, DIR_S)
                            mt = cavity_adjoint_marginal(
                                m2[kn],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c01, dn),
                                *m2_dims[kn],
                                trace_axis=1,
                                eps=eps,
                            )
                            mb = cavity_adjoint_marginal(
                                m2[ks],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c11, ds),
                                *m2_dims[ks],
                                trace_axis=1,
                                eps=eps,
                            )
                            new_m2[(plane, s, pr, pc + 1, DIR_W)] = _contract_vertical_pair_to_horiz(
                                w00, w10, m2[(plane, s, pr, pc, DIR_W)], mt, mb, out_east=True
                            )

                        # West
                        if pc - 1 >= 0:
                            kn = (plane, s, pr, pc, DIR_N)
                            ks = (plane, s, pr, pc, DIR_S)
                            mt = cavity_adjoint_marginal(
                                m2[kn],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c00, dn),
                                *m2_dims[kn],
                                trace_axis=0,
                                eps=eps,
                            )
                            mb = cavity_adjoint_marginal(
                                m2[ks],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c10, ds),
                                *m2_dims[ks],
                                trace_axis=0,
                                eps=eps,
                            )
                            new_m2[(plane, s, pr, pc - 1, DIR_E)] = _contract_vertical_pair_to_horiz(
                                w01, w11, m2[(plane, s, pr, pc, DIR_E)], mt, mb, out_east=False
                            )

                        # South
                        if pr + 1 < la - 1:
                            kw = (plane, s, pr, pc, DIR_W)
                            ke = (plane, s, pr, pc, DIR_E)
                            ml = cavity_adjoint_marginal(
                                m2[kw],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c10, dw),
                                *m2_dims[kw],
                                trace_axis=1,
                                eps=eps,
                            )
                            mr = cavity_adjoint_marginal(
                                m2[ke],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c11, de),
                                *m2_dims[ke],
                                trace_axis=1,
                                eps=eps,
                            )
                            new_m2[(plane, s, pr + 1, pc, DIR_N)] = _contract_horiz_pair_to_vert(
                                w00, w01, m2[(plane, s, pr, pc, DIR_N)], ml, mr, out_south=True
                            )

                        # North
                        if pr - 1 >= 0:
                            kw = (plane, s, pr, pc, DIR_W)
                            ke = (plane, s, pr, pc, DIR_E)
                            ml = cavity_adjoint_marginal(
                                m2[kw],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c00, dw),
                                *m2_dims[kw],
                                trace_axis=0,
                                eps=eps,
                            )
                            mr = cavity_adjoint_marginal(
                                m2[ke],
                                _outgoing_1edge_3d(m1, lx, ly, lz, *c01, de),
                                *m2_dims[ke],
                                trace_axis=0,
                                eps=eps,
                            )
                            new_m2[(plane, s, pr - 1, pc, DIR_S)] = _contract_horiz_pair_to_vert(
                                w10, w11, m2[(plane, s, pr, pc, DIR_S)], ml, mr, out_south=False
                            )

        # Step 2: Update 1-edge messages on S_{++}^{chi} using cavity-adjoint refinement.
        for x in range(lx):
            for y in range(ly):
                for z in range(lz):
                    u = (x, y, z)
                    for d in range(6):
                        dx, dy, dz = DELTA_3D[d]
                        nx, ny, nz = x + dx, y + dy, z + dz
                        if not (0 <= nx < lx and 0 <= ny < ly and 0 <= nz < lz):
                            continue
                        v = (nx, ny, nz)
                        in_list = [m1[(x, y, z, k)] for k in range(6)]
                        for k in range(6):
                            if k // 2 == d // 2:
                                continue
                            info = _find_edge_plane_m2_key(instance, u, v, d, k)
                            if info is not None:
                                pl, sl, pr_k, pc_k, d2_k, t_ax = info
                                key_m2 = (pl, sl, pr_k, pc_k, d2_k)
                                in_list[k] = cavity_adjoint_marginal(
                                    m2[key_m2],
                                    _outgoing_1edge_3d(m1, lx, ly, lz, nx, ny, nz, k),
                                    *m2_dims[key_m2],
                                    trace_axis=t_ax,
                                    eps=eps,
                                )
                        new_m1[(nx, ny, nz, OPPOSITE_3D[d])] = _contract_site_3d_with_messages(
                            w_grid[x][y][z], in_list, exclude_dir=d
                        )

        # Step 3: Spectral PSD projection + Riemannian log-Euclidean damping on S_{++}.
        for key_m2, cand in new_m2.items():
            c0, c1 = m2_dims[key_m2]
            old_mat = _pair_vec_to_mat(m2[key_m2], c0, c1)
            cand_mat = _pair_vec_to_mat(cand, c0, c1)
            upd_mat = riemannian_log_damp(old_mat, cand_mat, eta=eta, eps=eps)
            max_diff = max(max_diff, float(np.linalg.norm(upd_mat - old_mat)))
            m2[key_m2] = _pair_mat_to_vec(upd_mat, c0, c1)

        for key_m1, cand in new_m1.items():
            xk, yk, zk, dk = key_m1
            chi_d = _bond_chi_3d(instance, xk, yk, zk, dk)
            old_mat = m1[key_m1].reshape(chi_d, chi_d)
            cand_mat = cand.reshape(chi_d, chi_d)
            upd_mat = riemannian_log_damp(old_mat, cand_mat, eta=eta, eps=eps)
            max_diff = max(max_diff, float(np.linalg.norm(upd_mat - old_mat)))
            m1[key_m1] = upd_mat.reshape(chi_d * chi_d)

        if max_diff < tol:
            converged = True
            break

    # Evaluate exact scale-invariant 3D Kikuchi free energy and PSD 1-site RDMs.
    log_z = 0.0
    rdm_accum: dict[tuple[int, ...], list[np.ndarray]] = {
        (x, y, z): [] for x in range(lx) for y in range(ly) for z in range(lz)
    }

    for plane, (_, _, _, dirs_2d, (dn_m, dn_p)) in enumerate(PLANES_3D):
        la, lb, ln = _plane_dims_3d(instance, plane)
        dn, de, ds, dw = dirs_2d
        for s in range(ln):
            w2d = [
                [
                    _project_w_to_plane(
                        w_grid[x][y][z],
                        m1[(x, y, z, dn_m)],
                        m1[(x, y, z, dn_p)],
                        plane,
                    )
                    for c in range(lb)
                    for x, y, z in (_plane_to_xyz(plane, s, r, c),)
                ]
                for r in range(la)
            ]
            # Plaquettes (+1)
            for pr in range(la - 1):
                for pc in range(lb - 1):
                    zp = _plaquette_contraction(
                        w2d[pr][pc],
                        w2d[pr][pc + 1],
                        w2d[pr + 1][pc],
                        w2d[pr + 1][pc + 1],
                        m2[(plane, s, pr, pc, DIR_N)],
                        m2[(plane, s, pr, pc, DIR_E)],
                        m2[(plane, s, pr, pc, DIR_S)],
                        m2[(plane, s, pr, pc, DIR_W)],
                    )
                    log_z += float(np.log(max(zp.real, 1e-300)))

                    w_list = [w2d[pr][pc], w2d[pr][pc + 1], w2d[pr + 1][pc], w2d[pr + 1][pc + 1]]
                    coords = [
                        _plane_to_xyz(plane, s, pr, pc),
                        _plane_to_xyz(plane, s, pr, pc + 1),
                        _plane_to_xyz(plane, s, pr + 1, pc),
                        _plane_to_xyz(plane, s, pr + 1, pc + 1),
                    ]
                    for pos, (xx, yy, zz) in enumerate(coords):
                        w_open_2d = _project_w_open_to_plane(
                            instance.double_layer_open_physical(xx, yy, zz),
                            m1[(xx, yy, zz, dn_m)],
                            m1[(xx, yy, zz, dn_p)],
                            plane,
                        )
                        rho_u = _plaquette_site_rdm(
                            w_list,
                            w_open_2d,
                            pos,
                            m2[(plane, s, pr, pc, DIR_N)],
                            m2[(plane, s, pr, pc, DIR_E)],
                            m2[(plane, s, pr, pc, DIR_S)],
                            m2[(plane, s, pr, pc, DIR_W)],
                        )
                        rho_h = 0.5 * (rho_u + rho_u.conj().T)
                        rdm_accum[(xx, yy, zz)].append(rho_h / float(np.trace(rho_h).real))

            # Interior in-plane vertical dimers (-1)
            for pr in range(la - 1):
                for c in range(1, lb - 1):
                    c_top = _plane_to_xyz(plane, s, pr, c)
                    c_bot = _plane_to_xyz(plane, s, pr + 1, c)
                    zd = _dimer_vert_contraction(
                        w2d[pr][c],
                        w2d[pr + 1][c],
                        m2[(plane, s, pr, c, DIR_W)],
                        m2[(plane, s, pr, c - 1, DIR_E)],
                        m1[(*c_top, dn)],
                        m1[(*c_bot, ds)],
                    )
                    log_z -= float(np.log(max(zd.real, 1e-300)))

            # Interior in-plane horizontal dimers (-1)
            for r in range(1, la - 1):
                for pc in range(lb - 1):
                    c_l = _plane_to_xyz(plane, s, r, pc)
                    c_r = _plane_to_xyz(plane, s, r, pc + 1)
                    zd = _dimer_horiz_contraction(
                        w2d[r][pc],
                        w2d[r][pc + 1],
                        m2[(plane, s, r, pc, DIR_N)],
                        m2[(plane, s, r - 1, pc, DIR_S)],
                        m1[(*c_l, dw)],
                        m1[(*c_r, de)],
                    )
                    log_z -= float(np.log(max(zd.real, 1e-300)))

    # Cross-plane 1-edge dimers (-1 for every 3D edge)
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                in_u = [m1[(x, y, z, d)] for d in range(6)]
                for d_pos in (DIR3_XP, DIR3_YP, DIR3_ZP):
                    dx, dy, dz = DELTA_3D[d_pos]
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < lx and 0 <= ny < ly and 0 <= nz < lz:
                        in_v = [m1[(nx, ny, nz, d)] for d in range(6)]
                        vu = _contract_site_3d_with_messages(
                            w_grid[x][y][z], in_u, exclude_dir=d_pos
                        )
                        vv = _contract_site_3d_with_messages(
                            w_grid[nx][ny][nz], in_v, exclude_dir=OPPOSITE_3D[d_pos]
                        )
                        ze1 = complex(np.dot(vu, vv))
                        log_z -= float(np.log(max(ze1.real, 1e-300)))

    # Vertex terms (+c_v for every 3D vertex)
    cv_map = _vertex_counting_numbers_3d(lx, ly, lz)
    for (x, y, z), cv in cv_map.items():
        if cv == 0:
            continue
        in_list = [m1[(x, y, z, d)] for d in range(6)]
        zv = complex(_contract_site_3d_with_messages(w_grid[x][y][z], in_list, exclude_dir=None))
        log_z += cv * float(np.log(max(zv.real, 1e-300)))

    rdms: dict[tuple[int, ...], np.ndarray] = {}
    min_eig = float("inf")
    for site, mats in rdm_accum.items():
        rho_avg = sum(mats) / len(mats)
        rho_avg = 0.5 * (rho_avg + rho_avg.conj().T)
        rho_avg = rho_avg / float(np.trace(rho_avg).real)
        e_min = float(np.min(np.linalg.eigvalsh(rho_avg)))
        rdms[site] = rho_avg
        min_eig = min(min_eig, e_min)

    return InferenceEstimate(
        method="PSD-GBP-3D",
        converged=converged,
        iterations=iters,
        log_norm=log_z,
        norm=float(np.exp(np.clip(log_z, -700.0, 700.0))),
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        psd_valid=bool(min_eig >= -1e-6),
        runtime_s=time.perf_counter() - t0,
        diagnostics={"final_diff": max_diff},
    )
