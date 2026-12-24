"""Baselines for Problem 8: Simple Double-Layer BP and Classical Scalar-Mobius Plaquette GBP."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .verifier import InferenceEstimate, PEPSInstance, PEPSInstance3D

# Direction indices matching double_layer_tensor axes: (N, E, S, W)
DIR_N, DIR_E, DIR_S, DIR_W = 0, 1, 2, 3
OPPOSITE = {DIR_N: DIR_S, DIR_E: DIR_W, DIR_S: DIR_N, DIR_W: DIR_E}
DELTA = {DIR_N: (-1, 0), DIR_E: (0, 1), DIR_S: (1, 0), DIR_W: (0, -1)}


def _bond_chi(instance: PEPSInstance, r: int, c: int, direction: int) -> int:
    shape = instance.tensors[r][c].shape
    return int(shape[1 + direction])


def _contract_site_with_messages(
    w: np.ndarray,
    msgs: list[np.ndarray],
    exclude_dir: int | None = None,
) -> np.ndarray:
    """Contract W (D_N, D_E, D_S, D_W) with incoming 1-edge messages on all dirs except exclude_dir."""
    res = w
    # Contract from highest axis index down to 0 so axis indices stay valid.
    for d in (DIR_W, DIR_S, DIR_E, DIR_N):
        if d == exclude_dir:
            continue
        res = np.tensordot(res, msgs[d], axes=([d], [0]))
    return res


def _contract_site_open_phys(
    w_open: np.ndarray,
    msgs: list[np.ndarray],
) -> np.ndarray:
    """Contract W_open (d_p, d_p, D_N, D_E, D_S, D_W) with all 4 incoming 1-edge messages."""
    res = w_open
    for d in (DIR_W, DIR_S, DIR_E, DIR_N):
        res = np.tensordot(res, msgs[d], axes=([2 + d], [0]))
    return res


def _rdm_from_unnorm(rho_unnorm: np.ndarray) -> tuple[np.ndarray, float]:
    """Normalize an unnormalized 1-site RDM and compute its minimum Hermitian eigenvalue."""
    tr = complex(np.trace(rho_unnorm))
    if not np.isfinite(tr.real) or not np.isfinite(tr.imag) or abs(tr) < 1e-30:
        d = rho_unnorm.shape[0]
        return np.full((d, d), np.nan, dtype=np.complex128), float("-inf")
    rho = rho_unnorm / tr
    if not np.all(np.isfinite(rho)):
        return rho, float("-inf")
    rho_h = 0.5 * (rho + rho.conj().T)
    min_eig = float(np.min(np.linalg.eigvalsh(rho_h)))
    return rho, min_eig


def run_simple_bp(
    instance: PEPSInstance,
    max_iter: int = 200,
    tol: float = 1e-7,
    damping: float = 0.5,
) -> InferenceEstimate:
    """Standard double-layer tree-like edge-message BP on the 2D PEPS norm network."""
    t0 = time.perf_counter()
    lx, ly = instance.Lx, instance.Ly
    w_grid = [[instance.double_layer_tensor(r, c) for c in range(ly)] for r in range(lx)]

    # Messages keyed by (r, c, d): incoming message INTO site (r, c) from direction d.
    msgs: dict[tuple[int, int, int], np.ndarray] = {}
    for r in range(lx):
        for c in range(ly):
            for d in range(4):
                chi_d = _bond_chi(instance, r, c, d)
                eye = np.eye(chi_d, dtype=np.complex128) / max(1, chi_d)
                msgs[(r, c, d)] = eye.reshape(chi_d * chi_d)

    converged = False
    iters = 0
    max_diff = float("inf")

    for it in range(1, max_iter + 1):
        iters = it
        new_msgs: dict[tuple[int, int, int], np.ndarray] = {}
        max_diff = 0.0
        for r in range(lx):
            for c in range(ly):
                in_list = [msgs[(r, c, d)] for d in range(4)]
                for d in range(4):
                    dr, dc = DELTA[d]
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < lx and 0 <= nc < ly):
                        continue
                    cand = _contract_site_with_messages(w_grid[r][c], in_list, exclude_dir=d)
                    chi_d = _bond_chi(instance, r, c, d)
                    # Normalize by trace in matrix view (keeps positive scaling for PSD messages).
                    mat = cand.reshape(chi_d, chi_d)
                    tr = complex(np.trace(mat))
                    if abs(tr) > 1e-30:
                        cand = cand / tr
                    else:
                        nrm = float(np.linalg.norm(cand))
                        if nrm > 1e-30:
                            cand = cand / nrm
                    key = (nr, nc, OPPOSITE[d])
                    old = msgs[key]
                    updated = (1.0 - damping) * old + damping * cand
                    # Re-normalize after damping
                    tr_u = complex(np.trace(updated.reshape(chi_d, chi_d)))
                    if abs(tr_u) > 1e-30:
                        updated = updated / tr_u
                    diff = float(np.linalg.norm(updated - old))
                    max_diff = max(max_diff, diff)
                    new_msgs[key] = updated

        for k, v in new_msgs.items():
            msgs[k] = v

        if not np.isfinite(max_diff):
            break
        if max_diff < tol:
            converged = True
            break

    # Compute Bethe partition function: Z_Bethe = prod_v Z_v / prod_e Z_e
    log_z = 0.0
    valid_z = True
    for r in range(lx):
        for c in range(ly):
            in_list = [msgs[(r, c, d)] for d in range(4)]
            zv = complex(_contract_site_with_messages(w_grid[r][c], in_list, exclude_dir=None))
            if not np.isfinite(zv.real) or zv.real <= 0.0:
                valid_z = False
            else:
                log_z += float(np.log(zv.real))

    for r in range(lx):
        for c in range(ly):
            if c + 1 < ly:
                m_l = msgs[(r, c + 1, DIR_W)]
                m_r = msgs[(r, c, DIR_E)]
                ze = complex(np.dot(m_l, m_r))
                if not np.isfinite(ze.real) or ze.real <= 0.0:
                    valid_z = False
                else:
                    log_z -= float(np.log(ze.real))
            if r + 1 < lx:
                m_u = msgs[(r + 1, c, DIR_N)]
                m_d = msgs[(r, c, DIR_S)]
                ze = complex(np.dot(m_u, m_d))
                if not np.isfinite(ze.real) or ze.real <= 0.0:
                    valid_z = False
                else:
                    log_z -= float(np.log(ze.real))

    rdms: dict[tuple[int, int], np.ndarray] = {}
    min_eig = float("inf")
    for r in range(lx):
        for c in range(ly):
            w_open = instance.double_layer_open_physical(r, c)
            in_list = [msgs[(r, c, d)] for d in range(4)]
            rho_u = _contract_site_open_phys(w_open, in_list)
            rho, e_min = _rdm_from_unnorm(rho_u)
            rdms[(r, c)] = rho
            min_eig = min(min_eig, e_min)

    if not valid_z or not np.isfinite(log_z):
        log_z = float("nan")
        norm_val = float("nan")
    else:
        norm_val = float(np.exp(np.clip(log_z, -700.0, 700.0)))

    return InferenceEstimate(
        method="Simple-BP",
        converged=converged and valid_z,
        iterations=iters,
        log_norm=log_z,
        norm=norm_val,
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        psd_valid=bool(valid_z and np.isfinite(min_eig) and min_eig >= -1e-6),
        runtime_s=time.perf_counter() - t0,
        diagnostics={"final_diff": max_diff},
    )


def _scalar_conditional_divide(
    m_pair: np.ndarray,
    m_marg: np.ndarray,
    trace_axis: int,
    floor: float = 1e-8,
) -> np.ndarray:
    """Classical scalar-Mobius elementwise division on flattened (chi^2)-dim edge states.

    Given a 2-edge message ``m_pair`` of shape ``(D_0, D_1)`` and a 1-edge message ``m_marg``
    on ``trace_axis``, computes ``sum_j m_pair[i, j] / m_marg[j]`` elementwise (treating each
    flattened (b, b') component as an independent classical state).
    """
    denom = np.where(np.abs(m_marg) > floor, m_marg, np.where(m_marg.real >= 0, floor, -floor))
    if trace_axis == 1:
        out = np.sum(m_pair / denom[np.newaxis, :], axis=1)
    else:
        out = np.sum(m_pair / denom[:, np.newaxis], axis=0)
    return out


def _contract_vertical_pair_to_horiz(
    w_top: np.ndarray,
    w_bot: np.ndarray,
    m_side: np.ndarray,
    m_top_n: np.ndarray,
    m_bot_s: np.ndarray,
    out_east: bool,
) -> np.ndarray:
    """Contract vertical dimer {top, bot} with side 2-edge msg + N/S 1-edge msgs -> 2-edge msg.

    Returns array of shape ``(D_top_out, D_bot_out)``.
    """
    # w_top: (N, E, S, W), w_bot: (N, E, S, W)
    # Contract m_top_n into w_top[N], m_bot_s into w_bot[S].
    t = np.tensordot(w_top, m_top_n, axes=([0], [0]))  # (E, S, W)
    b = np.tensordot(w_bot, m_bot_s, axes=([2], [0]))  # (N, E, W)
    # Contract internal vertical edge: t[S] (axis 1) with b[N] (axis 0).
    pair = np.tensordot(t, b, axes=([1], [0]))  # (E_top, W_top, E_bot, W_bot)
    if out_east:
        # Incoming m_side is on (W_top, W_bot) = axes (1, 3).
        return np.tensordot(pair, m_side, axes=([1, 3], [0, 1]))  # (E_top, E_bot)
    # Incoming m_side is on (E_top, E_bot) = axes (0, 2).
    return np.tensordot(pair, m_side, axes=([0, 2], [0, 1]))  # (W_top, W_bot)


def _contract_horiz_pair_to_vert(
    w_left: np.ndarray,
    w_right: np.ndarray,
    m_side: np.ndarray,
    m_left_w: np.ndarray,
    m_right_e: np.ndarray,
    out_south: bool,
) -> np.ndarray:
    """Contract horizontal dimer {left, right} with side 2-edge msg + W/E 1-edge msgs -> 2-edge msg.

    Returns array of shape ``(D_left_out, D_right_out)``.
    """
    l_t = np.tensordot(w_left, m_left_w, axes=([3], [0]))  # (N, E, S)
    r_t = np.tensordot(w_right, m_right_e, axes=([1], [0]))  # (N, S, W)
    # Contract internal horizontal edge: l_t[E] (axis 1) with r_t[W] (axis 2).
    pair = np.tensordot(l_t, r_t, axes=([1], [2]))  # (N_left, S_left, N_right, S_right)
    if out_south:
        # Incoming m_side is on (N_left, N_right) = axes (0, 2).
        return np.tensordot(pair, m_side, axes=([0, 2], [0, 1]))  # (S_left, S_right)
    # Incoming m_side is on (S_left, S_right) = axes (1, 3).
    return np.tensordot(pair, m_side, axes=([1, 3], [0, 1]))  # (N_left, N_right)


def _plaquette_contraction(
    w00: np.ndarray,
    w01: np.ndarray,
    w10: np.ndarray,
    w11: np.ndarray,
    m_n: np.ndarray,
    m_e: np.ndarray,
    m_s: np.ndarray,
    m_w: np.ndarray,
) -> complex:
    """Contract a 2x2 plaquette with its 4 incoming 2-edge boundary messages."""
    # Left half: {w00, w10} with m_w on (W00, W10).
    # w00: (N00, E00, S00, W00), w10: (N10, E10, S10, W10)
    left = np.tensordot(w00, w10, axes=([2], [0]))  # (N00, E00, W00, E10, S10, W10)
    left = np.tensordot(left, m_w, axes=([2, 5], [0, 1]))  # (N00, E00, E10, S10)

    # Right half: {w01, w11} with m_e on (E01, E11).
    right = np.tensordot(w01, w11, axes=([2], [0]))  # (N01, E01, W01, E11, S11, W11)
    right = np.tensordot(right, m_e, axes=([1, 3], [0, 1]))  # (N01, W01, S11, W11)

    # Contract internal horizontal edges: left[E00, E10] (1, 2) with right[W01, W11] (1, 3).
    plaq = np.tensordot(left, right, axes=([1, 2], [1, 3]))  # (N00, S10, N01, S11)
    # Contract North (0, 2) with m_n and South (1, 3) with m_s.
    plaq = np.tensordot(plaq, m_n, axes=([0, 2], [0, 1]))  # (S10, S11)
    return complex(np.tensordot(plaq, m_s, axes=([0, 1], [0, 1])))


def _plaquette_site_rdm(
    w_list: list[np.ndarray],
    w_open: np.ndarray,
    pos: int,
    m_n: np.ndarray,
    m_e: np.ndarray,
    m_s: np.ndarray,
    m_w: np.ndarray,
) -> np.ndarray:
    """Compute unnormalized 1-site RDM at corner ``pos`` (0=NW, 1=NE, 2=SW, 3=SE) of a 2x2 plaquette."""
    w00, w01, w10, w11 = w_list
    if pos == 0:
        # w_open: (p, q, N00, E00, S00, W00)
        left = np.tensordot(w_open, w10, axes=([4], [0]))  # (p, q, N00, E00, W00, E10, S10, W10)
        left = np.tensordot(left, m_w, axes=([4, 7], [0, 1]))  # (p, q, N00, E00, E10, S10)
        right = np.tensordot(w01, w11, axes=([2], [0]))
        right = np.tensordot(right, m_e, axes=([1, 3], [0, 1]))  # (N01, W01, S11, W11)
        plaq = np.tensordot(left, right, axes=([3, 4], [1, 3]))  # (p, q, N00, S10, N01, S11)
    elif pos == 2:
        left = np.tensordot(w00, w_open, axes=([2], [2]))  # (N00, E00, W00, p, q, E10, S10, W10)
        left = np.tensordot(left, m_w, axes=([2, 7], [0, 1]))  # (N00, E00, p, q, E10, S10)
        left = np.moveaxis(left, [2, 3], [0, 1])  # (p, q, N00, E00, E10, S10)
        right = np.tensordot(w01, w11, axes=([2], [0]))
        right = np.tensordot(right, m_e, axes=([1, 3], [0, 1]))  # (N01, W01, S11, W11)
        plaq = np.tensordot(left, right, axes=([3, 4], [1, 3]))  # (p, q, N00, S10, N01, S11)
    elif pos == 1:
        left = np.tensordot(w00, w10, axes=([2], [0]))
        left = np.tensordot(left, m_w, axes=([2, 5], [0, 1]))  # (N00, E00, E10, S10)
        right = np.tensordot(w_open, w11, axes=([4], [0]))  # (p, q, N01, E01, W01, E11, S11, W11)
        right = np.tensordot(right, m_e, axes=([3, 5], [0, 1]))  # (p, q, N01, W01, S11, W11)
        plaq = np.tensordot(left, right, axes=([1, 2], [3, 5]))  # (N00, S10, p, q, N01, S11)
        plaq = np.moveaxis(plaq, [2, 3], [0, 1])  # (p, q, N00, S10, N01, S11)
    else:  # pos == 3
        left = np.tensordot(w00, w10, axes=([2], [0]))
        left = np.tensordot(left, m_w, axes=([2, 5], [0, 1]))  # (N00, E00, E10, S10)
        right = np.tensordot(w01, w_open, axes=([2], [2]))  # (N01, E01, W01, p, q, E11, S11, W11)
        right = np.tensordot(right, m_e, axes=([1, 5], [0, 1]))  # (N01, W01, p, q, S11, W11)
        right = np.moveaxis(right, [2, 3], [0, 1])  # (p, q, N01, W01, S11, W11)
        plaq = np.tensordot(left, right, axes=([1, 2], [3, 5]))  # (N00, S10, p, q, N01, S11)
        plaq = np.moveaxis(plaq, [2, 3], [0, 1])  # (p, q, N00, S10, N01, S11)

    plaq = np.tensordot(plaq, m_n, axes=([2, 4], [0, 1]))  # (p, q, S10, S11)
    return np.tensordot(plaq, m_s, axes=([2, 3], [0, 1]))  # (p, q)


def _dimer_vert_contraction(
    w_top: np.ndarray,
    w_bot: np.ndarray,
    m_w: np.ndarray,
    m_e: np.ndarray,
    m_n: np.ndarray,
    m_s: np.ndarray,
) -> complex:
    t = np.tensordot(w_top, m_n, axes=([0], [0]))  # (E, S, W)
    b = np.tensordot(w_bot, m_s, axes=([2], [0]))  # (N, E, W)
    pair = np.tensordot(t, b, axes=([1], [0]))  # (E_t, W_t, E_b, W_b)
    pair = np.tensordot(pair, m_w, axes=([1, 3], [0, 1]))  # (E_t, E_b)
    return complex(np.tensordot(pair, m_e, axes=([0, 1], [0, 1])))


def _dimer_horiz_contraction(
    w_left: np.ndarray,
    w_right: np.ndarray,
    m_n: np.ndarray,
    m_s: np.ndarray,
    m_w: np.ndarray,
    m_e: np.ndarray,
) -> complex:
    l_t = np.tensordot(w_left, m_w, axes=([3], [0]))  # (N, E, S)
    r_t = np.tensordot(w_right, m_e, axes=([1], [0]))  # (N, S, W)
    pair = np.tensordot(l_t, r_t, axes=([1], [2]))  # (N_l, S_l, N_r, S_r)
    pair = np.tensordot(pair, m_n, axes=([0, 2], [0, 1]))  # (S_l, S_r)
    return complex(np.tensordot(pair, m_s, axes=([0, 1], [0, 1])))


def run_scalar_gbp(
    instance: PEPSInstance,
    max_iter: int = 200,
    tol: float = 1e-7,
    damping: float = 0.5,
) -> InferenceEstimate:
    """Classical 2x2 Plaquette Kikuchi GBP using scalar elementwise Mobius division.

    Treats flattened (chi^2)-dim bra-ket edge states as unstructured classical scalars and
    computes conditional plaquette-to-dimer messages via elementwise scalar Mobius division.
    Reproduces the Tindall et al. (arXiv:2604.24760) PSD violation and divergence failure on
    signed PEPS norm networks at alpha = 0.5.
    """
    t0 = time.perf_counter()
    lx, ly = instance.Lx, instance.Ly
    if lx < 2 or ly < 2:
        return run_simple_bp(instance, max_iter=max_iter, tol=tol, damping=damping)

    w_grid = [[instance.double_layer_tensor(r, c) for c in range(ly)] for r in range(lx)]

    # 1-edge messages: m1[(r, c, d)] entering (r, c) from direction d.
    m1: dict[tuple[int, int, int], np.ndarray] = {}
    for r in range(lx):
        for c in range(ly):
            for d in range(4):
                chi_d = _bond_chi(instance, r, c, d)
                # Classical flat initialization (uniform positive vector on flattened states).
                vec = np.ones(chi_d * chi_d, dtype=np.complex128) / (chi_d * chi_d)
                m1[(r, c, d)] = vec

    # 2-edge messages entering plaquette (pr, pc) from direction d in {N, E, S, W}.
    # Shape: (D_a, D_b) where (a, b) is (left, right) for N/S and (top, bot) for E/W.
    m2: dict[tuple[int, int, int], np.ndarray] = {}
    for pr in range(lx - 1):
        for pc in range(ly - 1):
            d_n0 = _bond_chi(instance, pr, pc, DIR_N) ** 2
            d_n1 = _bond_chi(instance, pr, pc + 1, DIR_N) ** 2
            m2[(pr, pc, DIR_N)] = np.ones((d_n0, d_n1), dtype=np.complex128) / (d_n0 * d_n1)

            d_s0 = _bond_chi(instance, pr + 1, pc, DIR_S) ** 2
            d_s1 = _bond_chi(instance, pr + 1, pc + 1, DIR_S) ** 2
            m2[(pr, pc, DIR_S)] = np.ones((d_s0, d_s1), dtype=np.complex128) / (d_s0 * d_s1)

            d_w0 = _bond_chi(instance, pr, pc, DIR_W) ** 2
            d_w1 = _bond_chi(instance, pr + 1, pc, DIR_W) ** 2
            m2[(pr, pc, DIR_W)] = np.ones((d_w0, d_w1), dtype=np.complex128) / (d_w0 * d_w1)

            d_e0 = _bond_chi(instance, pr, pc + 1, DIR_E) ** 2
            d_e1 = _bond_chi(instance, pr + 1, pc + 1, DIR_E) ** 2
            m2[(pr, pc, DIR_E)] = np.ones((d_e0, d_e1), dtype=np.complex128) / (d_e0 * d_e1)

    converged = False
    iters = 0
    max_diff = float("inf")
    diverged = False

    for it in range(1, max_iter + 1):
        iters = it
        new_m2: dict[tuple[int, int, int], np.ndarray] = {}
        new_m1: dict[tuple[int, int, int], np.ndarray] = {}
        max_diff = 0.0

        # Step 1: Update 2-edge plaquette-to-dimer messages via scalar Mobius division.
        for pr in range(lx - 1):
            for pc in range(ly - 1):
                w00 = w_grid[pr][pc]
                w01 = w_grid[pr][pc + 1]
                w10 = w_grid[pr + 1][pc]
                w11 = w_grid[pr + 1][pc + 1]

                # Send East to plaquette (pr, pc + 1) across right vertical dimer.
                if pc + 1 < ly - 1:
                    m_top_n = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_N)], m1[(pr, pc + 1, DIR_N)], trace_axis=1
                    )
                    m_bot_s = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_S)], m1[(pr + 1, pc + 1, DIR_S)], trace_axis=1
                    )
                    cand = _contract_vertical_pair_to_horiz(
                        w00, w10, m2[(pr, pc, DIR_W)], m_top_n, m_bot_s, out_east=True
                    )
                    nrm = float(np.linalg.norm(cand))
                    if nrm > 1e-30:
                        cand = cand / nrm
                    new_m2[(pr, pc + 1, DIR_W)] = cand

                # Send West to plaquette (pr, pc - 1) across left vertical dimer.
                if pc - 1 >= 0:
                    m_top_n = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_N)], m1[(pr, pc, DIR_N)], trace_axis=0
                    )
                    m_bot_s = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_S)], m1[(pr + 1, pc, DIR_S)], trace_axis=0
                    )
                    cand = _contract_vertical_pair_to_horiz(
                        w01, w11, m2[(pr, pc, DIR_E)], m_top_n, m_bot_s, out_east=False
                    )
                    nrm = float(np.linalg.norm(cand))
                    if nrm > 1e-30:
                        cand = cand / nrm
                    new_m2[(pr, pc - 1, DIR_E)] = cand

                # Send South to plaquette (pr + 1, pc) across bottom horizontal dimer.
                if pr + 1 < lx - 1:
                    m_left_w = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_W)], m1[(pr + 1, pc, DIR_W)], trace_axis=1
                    )
                    m_right_e = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_E)], m1[(pr + 1, pc + 1, DIR_E)], trace_axis=1
                    )
                    cand = _contract_horiz_pair_to_vert(
                        w00, w01, m2[(pr, pc, DIR_N)], m_left_w, m_right_e, out_south=True
                    )
                    nrm = float(np.linalg.norm(cand))
                    if nrm > 1e-30:
                        cand = cand / nrm
                    new_m2[(pr + 1, pc, DIR_N)] = cand

                # Send North to plaquette (pr - 1, pc) across top horizontal dimer.
                if pr - 1 >= 0:
                    m_left_w = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_W)], m1[(pr, pc, DIR_W)], trace_axis=0
                    )
                    m_right_e = _scalar_conditional_divide(
                        m2[(pr, pc, DIR_E)], m1[(pr, pc + 1, DIR_E)], trace_axis=0
                    )
                    cand = _contract_horiz_pair_to_vert(
                        w10, w11, m2[(pr, pc, DIR_S)], m_left_w, m_right_e, out_south=False
                    )
                    nrm = float(np.linalg.norm(cand))
                    if nrm > 1e-30:
                        cand = cand / nrm
                    new_m2[(pr - 1, pc, DIR_S)] = cand

        # Step 2: Update 1-edge messages from interior dimers via scalar Mobius division.
        for r in range(lx):
            for c in range(ly):
                for d in range(4):
                    dr, dc = DELTA[d]
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < lx and 0 <= nc < ly):
                        continue
                    in_list = [m1[(r, c, k)] for k in range(4)]
                    # Refine side legs using incident 2-edge messages on interior dimers.
                    if d in (DIR_N, DIR_S):
                        # Vertical dimer at column c between rows tr_r and tr_r + 1.
                        tr_r = min(r, nr)
                        t_axis = 1 if r == tr_r else 0
                        if 1 <= c <= ly - 2:
                            in_list[DIR_W] = _scalar_conditional_divide(
                                m2[(tr_r, c, DIR_W)], m1[(nr, nc, DIR_W)], trace_axis=t_axis
                            )
                            in_list[DIR_E] = _scalar_conditional_divide(
                                m2[(tr_r, c - 1, DIR_E)], m1[(nr, nc, DIR_E)], trace_axis=t_axis
                            )
                    else:
                        # Horizontal dimer at row r between cols lc and lc + 1.
                        lc = min(c, nc)
                        t_axis = 1 if c == lc else 0
                        if 1 <= r <= lx - 2:
                            in_list[DIR_N] = _scalar_conditional_divide(
                                m2[(r, lc, DIR_N)], m1[(nr, nc, DIR_N)], trace_axis=t_axis
                            )
                            in_list[DIR_S] = _scalar_conditional_divide(
                                m2[(r - 1, lc, DIR_S)], m1[(nr, nc, DIR_S)], trace_axis=t_axis
                            )
                    cand = _contract_site_with_messages(w_grid[r][c], in_list, exclude_dir=d)
                    nrm = float(np.linalg.norm(cand))
                    if nrm > 1e-30:
                        cand = cand / nrm
                    new_m1[(nr, nc, OPPOSITE[d])] = cand

        # Apply classical scalar linear damping.
        for k, cand in new_m2.items():
            old = m2[k]
            upd = (1.0 - damping) * old + damping * cand
            nrm = float(np.linalg.norm(upd))
            if nrm > 1e-30:
                upd = upd / nrm
            max_diff = max(max_diff, float(np.linalg.norm(upd - old)))
            m2[k] = upd

        for k, cand in new_m1.items():
            old = m1[k]
            upd = (1.0 - damping) * old + damping * cand
            nrm = float(np.linalg.norm(upd))
            if nrm > 1e-30:
                upd = upd / nrm
            max_diff = max(max_diff, float(np.linalg.norm(upd - old)))
            m1[k] = upd

        if not np.isfinite(max_diff) or max_diff > 1e6:
            diverged = True
            break
        if max_diff < tol:
            converged = True
            break

    # Evaluate Kikuchi partition function: log Z = sum_p log Z_p - sum_d log Z_d + sum_v_int log Z_v
    log_z = 0.0
    valid_z = not diverged
    neg_region_count = 0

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
            if not np.isfinite(zp.real) or zp.real <= 0.0:
                valid_z = False
                neg_region_count += 1
            else:
                log_z += float(np.log(zp.real))

    # Interior vertical dimers: shared by plaquettes (pr, pc-1) and (pr, pc) for 1 <= pc <= ly-2.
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
            if not np.isfinite(zd.real) or zd.real <= 0.0:
                valid_z = False
                neg_region_count += 1
            else:
                log_z -= float(np.log(zd.real))

    # Interior horizontal dimers: shared by plaquettes (pr-1, pc) and (pr, pc) for 1 <= pr <= lx-2.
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
            if not np.isfinite(zd.real) or zd.real <= 0.0:
                valid_z = False
                neg_region_count += 1
            else:
                log_z -= float(np.log(zd.real))

    # Interior vertices: 1 <= r <= lx-2, 1 <= c <= ly-2.
    for r in range(1, lx - 1):
        for c in range(1, ly - 1):
            in_list = [m1[(r, c, d)] for d in range(4)]
            zv = complex(_contract_site_with_messages(w_grid[r][c], in_list, exclude_dir=None))
            if not np.isfinite(zv.real) or zv.real <= 0.0:
                valid_z = False
                neg_region_count += 1
            else:
                log_z += float(np.log(zv.real))

    # Compute 1-site RDMs averaged over plaquettes containing each site.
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
                rho, _ = _rdm_from_unnorm(rho_u)
                rdm_accum[(rr, cc)].append(rho)

    rdms: dict[tuple[int, int], np.ndarray] = {}
    min_eig = float("inf")
    for site, mats in rdm_accum.items():
        rho_avg = sum(mats) / len(mats)
        if not np.all(np.isfinite(rho_avg)):
            rdms[site] = rho_avg
            min_eig = float("-inf")
        else:
            rho_h = 0.5 * (rho_avg + rho_avg.conj().T)
            e_min = float(np.min(np.linalg.eigvalsh(rho_h)))
            rdms[site] = rho_avg
            min_eig = min(min_eig, e_min)

    if not valid_z or not np.isfinite(log_z):
        log_z = float("nan")
        norm_val = float("nan")
    else:
        norm_val = float(np.exp(np.clip(log_z, -700.0, 700.0)))

    diag: dict[str, Any] = {
        "final_diff": max_diff,
        "neg_region_count": neg_region_count,
        "diverged": diverged,
    }
    return InferenceEstimate(
        method="Scalar-GBP",
        converged=converged and valid_z,
        iterations=iters,
        log_norm=log_z,
        norm=norm_val,
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        psd_valid=bool(valid_z and np.isfinite(min_eig) and min_eig >= -1e-6),
        runtime_s=time.perf_counter() - t0,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# 3D Cubic Lattice Helpers & Baselines (Simple-BP-3D, Scalar-GBP-3D)
# ---------------------------------------------------------------------------

DIR3_XM, DIR3_XP, DIR3_YM, DIR3_YP, DIR3_ZM, DIR3_ZP = 0, 1, 2, 3, 4, 5
OPPOSITE_3D = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
DELTA_3D = {
    0: (-1, 0, 0),
    1: (1, 0, 0),
    2: (0, -1, 0),
    3: (0, 1, 0),
    4: (0, 0, -1),
    5: (0, 0, 1),
}

# Three coordinate planes in 3D:
# Each entry: (axis_a, axis_b, axis_normal, (dir_N, dir_E, dir_S, dir_W), (dir_norm_m, dir_norm_p))
PLANES_3D: tuple[tuple[int, int, int, tuple[int, int, int, int], tuple[int, int]], ...] = (
    (0, 1, 2, (DIR3_XM, DIR3_YP, DIR3_XP, DIR3_YM), (DIR3_ZM, DIR3_ZP)),  # xy plane
    (0, 2, 1, (DIR3_XM, DIR3_ZP, DIR3_XP, DIR3_ZM), (DIR3_YM, DIR3_YP)),  # xz plane
    (1, 2, 0, (DIR3_YM, DIR3_ZP, DIR3_YP, DIR3_ZM), (DIR3_XM, DIR3_XP)),  # yz plane
)


def _bond_chi_3d(instance: PEPSInstance3D, x: int, y: int, z: int, direction: int) -> int:
    return int(instance.tensors[x][y][z].shape[1 + direction])


def _plane_dims_3d(instance: PEPSInstance3D, plane: int) -> tuple[int, int, int]:
    """Return (L_a, L_b, L_normal) for a coordinate plane."""
    dims = (instance.Lx, instance.Ly, instance.Lz)
    ax_a, ax_b, ax_n, _, _ = PLANES_3D[plane]
    return dims[ax_a], dims[ax_b], dims[ax_n]


def _plane_to_xyz(plane: int, s: int, r: int, c: int) -> tuple[int, int, int]:
    """Map (plane, slice_s, row_r, col_c) to 3D lattice coordinates (x, y, z)."""
    if plane == 0:  # xy, normal=z
        return (r, c, s)
    if plane == 1:  # xz, normal=y
        return (r, s, c)
    return (s, r, c)  # yz, normal=x


def _contract_site_3d_with_messages(
    w: np.ndarray,
    msgs: list[np.ndarray],
    exclude_dir: int | None = None,
) -> np.ndarray:
    """Contract 6-leg W (D_0..D_5) with incoming 1-edge messages on all dirs except exclude_dir."""
    res = w
    for d in (5, 4, 3, 2, 1, 0):
        if d == exclude_dir:
            continue
        res = np.tensordot(res, msgs[d], axes=([d], [0]))
    return res


def _contract_site_3d_open_phys(
    w_open: np.ndarray,
    msgs: list[np.ndarray],
) -> np.ndarray:
    """Contract 8-leg W_open (d_p, d_p, D_0..D_5) with all 6 incoming 1-edge messages."""
    res = w_open
    for d in (5, 4, 3, 2, 1, 0):
        res = np.tensordot(res, msgs[d], axes=([2 + d], [0]))
    return res


def _project_w_to_plane(
    w: np.ndarray,
    m_norm_m: np.ndarray,
    m_norm_p: np.ndarray,
    plane: int,
) -> np.ndarray:
    """Contract normal-axis 1-edge messages into 6-leg W and reorder to 2D (N, E, S, W)."""
    _, _, _, dirs_2d, (dn_m, dn_p) = PLANES_3D[plane]
    # Contract higher normal axis first so lower axis index stays unchanged.
    res = np.tensordot(w, m_norm_p, axes=([dn_p], [0]))
    res = np.tensordot(res, m_norm_m, axes=([dn_m], [0]))
    # Remaining 4 axes correspond to sorted(dirs_2d).
    rem_dirs = [d for d in range(6) if d not in (dn_m, dn_p)]
    perm = tuple(rem_dirs.index(d) for d in dirs_2d)
    return np.transpose(res, perm)


def _project_w_open_to_plane(
    w_open: np.ndarray,
    m_norm_m: np.ndarray,
    m_norm_p: np.ndarray,
    plane: int,
) -> np.ndarray:
    """Contract normal-axis 1-edge messages into 8-leg W_open and reorder to (p, q, N, E, S, W)."""
    _, _, _, dirs_2d, (dn_m, dn_p) = PLANES_3D[plane]
    res = np.tensordot(w_open, m_norm_p, axes=([2 + dn_p], [0]))
    res = np.tensordot(res, m_norm_m, axes=([2 + dn_m], [0]))
    rem_dirs = [d for d in range(6) if d not in (dn_m, dn_p)]
    perm = (0, 1) + tuple(2 + rem_dirs.index(d) for d in dirs_2d)
    return np.transpose(res, perm)


def _vertex_counting_numbers_3d(lx: int, ly: int, lz: int) -> dict[tuple[int, int, int], int]:
    """Exact Kikuchi vertex counting numbers c_v for 2D plaquettes on an Lx x Ly x Lz cube."""
    # Count plaquettes per edge and per vertex.
    edge_np: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    vert_np: dict[tuple[int, int, int], int] = {
        (x, y, z): 0 for x in range(lx) for y in range(ly) for z in range(lz)
    }

    def _add_plaquette(v00: tuple[int, int, int], v01: tuple[int, int, int], v10: tuple[int, int, int], v11: tuple[int, int, int]) -> None:
        for v in (v00, v01, v10, v11):
            vert_np[v] += 1
        for u, w in ((v00, v01), (v00, v10), (v01, v11), (v10, v11)):
            e = (u, w) if u < w else (w, u)
            edge_np[e] = edge_np.get(e, 0) + 1

    for x in range(lx - 1):
        for y in range(ly - 1):
            for z in range(lz):
                _add_plaquette((x, y, z), (x, y + 1, z), (x + 1, y, z), (x + 1, y + 1, z))
    for x in range(lx - 1):
        for y in range(ly):
            for z in range(lz - 1):
                _add_plaquette((x, y, z), (x, y, z + 1), (x + 1, y, z), (x + 1, y, z + 1))
    for x in range(lx):
        for y in range(ly - 1):
            for z in range(lz - 1):
                _add_plaquette((x, y, z), (x, y, z + 1), (x, y + 1, z), (x, y + 1, z + 1))

    cv: dict[tuple[int, int, int], int] = {}
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                v = (x, y, z)
                sum_ce = 0
                for d in range(6):
                    dx, dy, dz = DELTA_3D[d]
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < lx and 0 <= ny < ly and 0 <= nz < lz:
                        nb = (nx, ny, nz)
                        e = (v, nb) if v < nb else (nb, v)
                        sum_ce += 1 - edge_np.get(e, 0)
                cv[v] = 1 - vert_np[v] - sum_ce
    return cv


def run_simple_bp_3d(
    instance: PEPSInstance3D,
    max_iter: int = 200,
    tol: float = 1e-7,
    damping: float = 0.5,
) -> InferenceEstimate:
    """Standard double-layer tree-like edge-message BP on a 3D cubic PEPS norm network."""
    t0 = time.perf_counter()
    lx, ly, lz = instance.Lx, instance.Ly, instance.Lz
    w_grid = [
        [[instance.double_layer_tensor(x, y, z) for z in range(lz)] for y in range(ly)]
        for x in range(lx)
    ]

    msgs: dict[tuple[int, int, int, int], np.ndarray] = {}
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                for d in range(6):
                    chi_d = _bond_chi_3d(instance, x, y, z, d)
                    eye = np.eye(chi_d, dtype=np.complex128) / max(1, chi_d)
                    msgs[(x, y, z, d)] = eye.reshape(chi_d * chi_d)

    converged = False
    iters = 0
    max_diff = float("inf")

    for it in range(1, max_iter + 1):
        iters = it
        new_msgs: dict[tuple[int, int, int, int], np.ndarray] = {}
        max_diff = 0.0
        for x in range(lx):
            for y in range(ly):
                for z in range(lz):
                    in_list = [msgs[(x, y, z, d)] for d in range(6)]
                    for d in range(6):
                        dx, dy, dz = DELTA_3D[d]
                        nx, ny, nz = x + dx, y + dy, z + dz
                        if not (0 <= nx < lx and 0 <= ny < ly and 0 <= nz < lz):
                            continue
                        cand = _contract_site_3d_with_messages(
                            w_grid[x][y][z], in_list, exclude_dir=d
                        )
                        chi_d = _bond_chi_3d(instance, x, y, z, d)
                        tr = complex(np.trace(cand.reshape(chi_d, chi_d)))
                        if abs(tr) > 1e-30:
                            cand = cand / tr
                        else:
                            nrm = float(np.linalg.norm(cand))
                            if nrm > 1e-30:
                                cand = cand / nrm
                        key = (nx, ny, nz, OPPOSITE_3D[d])
                        old = msgs[key]
                        updated = (1.0 - damping) * old + damping * cand
                        tr_u = complex(np.trace(updated.reshape(chi_d, chi_d)))
                        if abs(tr_u) > 1e-30:
                            updated = updated / tr_u
                        max_diff = max(max_diff, float(np.linalg.norm(updated - old)))
                        new_msgs[key] = updated

        for k, v in new_msgs.items():
            msgs[k] = v

        if not np.isfinite(max_diff):
            break
        if max_diff < tol:
            converged = True
            break

    log_z = 0.0
    valid_z = True
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                in_list = [msgs[(x, y, z, d)] for d in range(6)]
                zv = complex(
                    _contract_site_3d_with_messages(w_grid[x][y][z], in_list, exclude_dir=None)
                )
                if not np.isfinite(zv.real) or zv.real <= 0.0:
                    valid_z = False
                else:
                    log_z += float(np.log(zv.real))

    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                for d_pos in (DIR3_XP, DIR3_YP, DIR3_ZP):
                    dx, dy, dz = DELTA_3D[d_pos]
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < lx and 0 <= ny < ly and 0 <= nz < lz:
                        ze = complex(
                            np.dot(msgs[(nx, ny, nz, OPPOSITE_3D[d_pos])], msgs[(x, y, z, d_pos)])
                        )
                        if not np.isfinite(ze.real) or ze.real <= 0.0:
                            valid_z = False
                        else:
                            log_z -= float(np.log(ze.real))

    rdms: dict[tuple[int, ...], np.ndarray] = {}
    min_eig = float("inf")
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                w_open = instance.double_layer_open_physical(x, y, z)
                in_list = [msgs[(x, y, z, d)] for d in range(6)]
                rho_u = _contract_site_3d_open_phys(w_open, in_list)
                rho, e_min = _rdm_from_unnorm(rho_u)
                rdms[(x, y, z)] = rho
                min_eig = min(min_eig, e_min)

    if not valid_z or not np.isfinite(log_z):
        log_z = float("nan")
        norm_val = float("nan")
    else:
        norm_val = float(np.exp(np.clip(log_z, -700.0, 700.0)))

    return InferenceEstimate(
        method="Simple-BP-3D",
        converged=converged and valid_z,
        iterations=iters,
        log_norm=log_z,
        norm=norm_val,
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        psd_valid=bool(valid_z and np.isfinite(min_eig) and min_eig >= -1e-6),
        runtime_s=time.perf_counter() - t0,
        diagnostics={"final_diff": max_diff},
    )


def _find_edge_plane_m2_key(
    instance: PEPSInstance3D,
    u: tuple[int, int, int],
    v: tuple[int, int, int],
    d_edge: int,
    d_trans: int,
) -> tuple[int, int, int, int, int, int] | None:
    """For edge (u, v) along d_edge and transverse dir d_trans, return m2 key + trace_axis if interior.

    Returns ``(plane, s, pr, pc, d2, trace_axis)`` or ``None`` if the edge is on the boundary
    of that plane in direction ``d_trans``.
    """
    ax_edge = d_edge // 2
    ax_trans = d_trans // 2
    for plane, (ax_a, ax_b, ax_n, dirs_2d, _) in enumerate(PLANES_3D):
        if {ax_edge, ax_trans} != {ax_a, ax_b}:
            continue
        la, lb, _ = _plane_dims_3d(instance, plane)
        s = u[ax_n]
        ua, ub = u[ax_a], u[ax_b]
        va, vb = v[ax_a], v[ax_b]
        d2_trans = dirs_2d.index(d_trans)
        if ax_edge == ax_a:
            # Vertical dimer in plane (r0 = min(ua, va), col = ub).
            r0 = min(ua, va)
            c0 = ub
            t_axis = 1 if ua == r0 else 0
            if d2_trans == DIR_W and 1 <= c0 <= lb - 2:
                return (plane, s, r0, c0, DIR_W, t_axis)
            if d2_trans == DIR_E and 1 <= c0 <= lb - 2:
                return (plane, s, r0, c0 - 1, DIR_E, t_axis)
            return None
        # Horizontal dimer in plane (row = ua, c0 = min(ub, vb)).
        r0 = ua
        c0 = min(ub, vb)
        t_axis = 1 if ub == c0 else 0
        if d2_trans == DIR_N and 1 <= r0 <= la - 2:
            return (plane, s, r0, c0, DIR_N, t_axis)
        if d2_trans == DIR_S and 1 <= r0 <= la - 2:
            return (plane, s, r0 - 1, c0, DIR_S, t_axis)
        return None
    return None


def run_scalar_gbp_3d(
    instance: PEPSInstance3D,
    max_iter: int = 200,
    tol: float = 1e-7,
    damping: float = 0.5,
) -> InferenceEstimate:
    """Classical 2D-plaquette-in-3D Kikuchi GBP using scalar elementwise Mobius division.

    Reproduces the Tindall et al. (arXiv:2604.24760) 0% convergence failure on signed
    4x4x4 (chi=2) 3D cubic quantum norm networks at alpha = 0.5.
    """
    t0 = time.perf_counter()
    lx, ly, lz = instance.Lx, instance.Ly, instance.Lz
    if lx < 2 or ly < 2 or lz < 2:
        return run_simple_bp_3d(instance, max_iter=max_iter, tol=tol, damping=damping)

    w_grid = [
        [[instance.double_layer_tensor(x, y, z) for z in range(lz)] for y in range(ly)]
        for x in range(lx)
    ]

    m1: dict[tuple[int, int, int, int], np.ndarray] = {}
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                for d in range(6):
                    chi_d = _bond_chi_3d(instance, x, y, z, d)
                    m1[(x, y, z, d)] = np.ones(chi_d * chi_d, dtype=np.complex128) / (chi_d * chi_d)

    m2: dict[tuple[int, int, int, int, int], np.ndarray] = {}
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
                        da = _bond_chi_3d(instance, *p_a, d3) ** 2
                        db = _bond_chi_3d(instance, *p_b, d3) ** 2
                        m2[(plane, s, pr, pc, d2)] = np.ones((da, db), dtype=np.complex128) / (
                            da * db
                        )

    converged = False
    iters = 0
    max_diff = float("inf")
    diverged = False

    for it in range(1, max_iter + 1):
        iters = it
        new_m2: dict[tuple[int, int, int, int, int], np.ndarray] = {}
        new_m1: dict[tuple[int, int, int, int], np.ndarray] = {}
        max_diff = 0.0

        # Step 1: Update 2-edge plaquette-to-dimer messages in all 3 coordinate planes.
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

                        if pc + 1 < lb - 1:
                            mt = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_N)], m1[(*c01, dn)], trace_axis=1
                            )
                            mb = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_S)], m1[(*c11, ds)], trace_axis=1
                            )
                            cand = _contract_vertical_pair_to_horiz(
                                w00, w10, m2[(plane, s, pr, pc, DIR_W)], mt, mb, out_east=True
                            )
                            nrm = float(np.linalg.norm(cand))
                            if nrm > 1e-30:
                                cand = cand / nrm
                            new_m2[(plane, s, pr, pc + 1, DIR_W)] = cand

                        if pc - 1 >= 0:
                            mt = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_N)], m1[(*c00, dn)], trace_axis=0
                            )
                            mb = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_S)], m1[(*c10, ds)], trace_axis=0
                            )
                            cand = _contract_vertical_pair_to_horiz(
                                w01, w11, m2[(plane, s, pr, pc, DIR_E)], mt, mb, out_east=False
                            )
                            nrm = float(np.linalg.norm(cand))
                            if nrm > 1e-30:
                                cand = cand / nrm
                            new_m2[(plane, s, pr, pc - 1, DIR_E)] = cand

                        if pr + 1 < la - 1:
                            ml = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_W)], m1[(*c10, dw)], trace_axis=1
                            )
                            mr = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_E)], m1[(*c11, de)], trace_axis=1
                            )
                            cand = _contract_horiz_pair_to_vert(
                                w00, w01, m2[(plane, s, pr, pc, DIR_N)], ml, mr, out_south=True
                            )
                            nrm = float(np.linalg.norm(cand))
                            if nrm > 1e-30:
                                cand = cand / nrm
                            new_m2[(plane, s, pr + 1, pc, DIR_N)] = cand

                        if pr - 1 >= 0:
                            ml = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_W)], m1[(*c00, dw)], trace_axis=0
                            )
                            mr = _scalar_conditional_divide(
                                m2[(plane, s, pr, pc, DIR_E)], m1[(*c01, de)], trace_axis=0
                            )
                            cand = _contract_horiz_pair_to_vert(
                                w10, w11, m2[(plane, s, pr, pc, DIR_S)], ml, mr, out_south=False
                            )
                            nrm = float(np.linalg.norm(cand))
                            if nrm > 1e-30:
                                cand = cand / nrm
                            new_m2[(plane, s, pr - 1, pc, DIR_S)] = cand

        # Step 2: Update 1-edge messages using incident 2-edge messages via scalar division.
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
                                in_list[k] = _scalar_conditional_divide(
                                    m2[(pl, sl, pr_k, pc_k, d2_k)],
                                    m1[(nx, ny, nz, k)],
                                    trace_axis=t_ax,
                                )
                        cand = _contract_site_3d_with_messages(
                            w_grid[x][y][z], in_list, exclude_dir=d
                        )
                        nrm = float(np.linalg.norm(cand))
                        if nrm > 1e-30:
                            cand = cand / nrm
                        new_m1[(nx, ny, nz, OPPOSITE_3D[d])] = cand

        for k, cand in new_m2.items():
            old = m2[k]
            upd = (1.0 - damping) * old + damping * cand
            nrm = float(np.linalg.norm(upd))
            if nrm > 1e-30:
                upd = upd / nrm
            max_diff = max(max_diff, float(np.linalg.norm(upd - old)))
            m2[k] = upd

        for k, cand in new_m1.items():
            old = m1[k]
            upd = (1.0 - damping) * old + damping * cand
            nrm = float(np.linalg.norm(upd))
            if nrm > 1e-30:
                upd = upd / nrm
            max_diff = max(max_diff, float(np.linalg.norm(upd - old)))
            m1[k] = upd

        if not np.isfinite(max_diff) or max_diff > 1e6:
            diverged = True
            break
        if max_diff < tol:
            converged = True
            break

    # Evaluate exact scale-invariant 3D Kikuchi free energy and 1-site RDMs.
    log_z = 0.0
    valid_z = not diverged
    neg_region_count = 0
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
                    if not np.isfinite(zp.real) or zp.real <= 0.0:
                        valid_z = False
                        neg_region_count += 1
                    else:
                        log_z += float(np.log(zp.real))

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
                        rho, _ = _rdm_from_unnorm(rho_u)
                        rdm_accum[(xx, yy, zz)].append(rho)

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
                    if not np.isfinite(zd.real) or zd.real <= 0.0:
                        valid_z = False
                        neg_region_count += 1
                    else:
                        log_z -= float(np.log(zd.real))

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
                    if not np.isfinite(zd.real) or zd.real <= 0.0:
                        valid_z = False
                        neg_region_count += 1
                    else:
                        log_z -= float(np.log(zd.real))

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
                        if not np.isfinite(ze1.real) or ze1.real <= 0.0:
                            valid_z = False
                            neg_region_count += 1
                        else:
                            log_z -= float(np.log(ze1.real))

    # Vertex terms (+c_v for every 3D vertex)
    cv_map = _vertex_counting_numbers_3d(lx, ly, lz)
    for (x, y, z), cv in cv_map.items():
        if cv == 0:
            continue
        in_list = [m1[(x, y, z, d)] for d in range(6)]
        zv = complex(_contract_site_3d_with_messages(w_grid[x][y][z], in_list, exclude_dir=None))
        if not np.isfinite(zv.real) or zv.real <= 0.0:
            valid_z = False
            neg_region_count += 1
        else:
            log_z += cv * float(np.log(zv.real))

    rdms: dict[tuple[int, ...], np.ndarray] = {}
    min_eig = float("inf")
    for site, mats in rdm_accum.items():
        rho_avg = sum(mats) / len(mats)
        if not np.all(np.isfinite(rho_avg)):
            rdms[site] = rho_avg
            min_eig = float("-inf")
        else:
            rho_h = 0.5 * (rho_avg + rho_avg.conj().T)
            e_min = float(np.min(np.linalg.eigvalsh(rho_h)))
            rdms[site] = rho_avg
            min_eig = min(min_eig, e_min)

    if not valid_z or not np.isfinite(log_z):
        log_z = float("nan")
        norm_val = float("nan")
    else:
        norm_val = float(np.exp(np.clip(log_z, -700.0, 700.0)))

    return InferenceEstimate(
        method="Scalar-GBP-3D",
        converged=converged and valid_z,
        iterations=iters,
        log_norm=log_z,
        norm=norm_val,
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        psd_valid=bool(valid_z and np.isfinite(min_eig) and min_eig >= -1e-6),
        runtime_s=time.perf_counter() - t0,
        diagnostics={
            "final_diff": max_diff,
            "neg_region_count": neg_region_count,
            "diverged": diverged,
        },
    )
