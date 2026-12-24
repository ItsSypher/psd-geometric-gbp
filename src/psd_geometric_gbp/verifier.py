"""Exact 2D PEPS norm and 1-site reduced density matrix verifier for Problem 8."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PEPSInstance:
    """Open-boundary 2D PEPS state |psi> on an Lx x Ly grid.

    Each local tensor ``tensors[r][c]`` has shape ``(d_phys, chi_N, chi_E, chi_S, chi_W)``,
    where boundary legs have dimension 1 and interior legs have dimension ``chi``.
    """

    Lx: int
    Ly: int
    chi: int
    d_phys: int
    tensors: tuple[tuple[np.ndarray, ...], ...]
    family: str
    alpha: float
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def site_tensor(self, r: int, c: int) -> np.ndarray:
        return self.tensors[r][c]

    def double_layer_tensor(self, r: int, c: int) -> np.ndarray:
        """Return the contracted double-layer tensor W_v of shape (D_N, D_E, D_S, D_W).

        Each leg is flattened in row-major order ``b * chi + b_conj`` where ``b`` is the ket
        index and ``b_conj`` is the bra index.
        """
        t = self.tensors[r][c]
        _, c_n, c_e, c_s, c_w = t.shape
        w = np.einsum("pnesw,pNESW->nNeEsSwW", t, np.conj(t), optimize=True)
        return w.reshape(c_n * c_n, c_e * c_e, c_s * c_s, c_w * c_w)

    def double_layer_open_physical(self, r: int, c: int) -> np.ndarray:
        """Return open-physical double-layer tensor of shape (d_phys, d_phys, D_N, D_E, D_S, D_W)."""
        t = self.tensors[r][c]
        d_p, c_n, c_e, c_s, c_w = t.shape
        w = np.einsum("pnesw,qNESW->pqnNeEsSwW", t, np.conj(t), optimize=True)
        return w.reshape(d_p, d_p, c_n * c_n, c_e * c_e, c_s * c_s, c_w * c_w)


@dataclass(frozen=True)
class ExactPEPSReference:
    """Exact ground-truth norm and 1-site reduced density matrices for a PEPS instance."""

    norm: float
    log_norm: float
    rdms: dict[tuple[int, ...], np.ndarray]
    min_rdm_eigenvalue: float
    max_imag_norm: float
    max_hermiticity_err: float
    max_trace_err: float


@dataclass(frozen=True)
class BMPSReference:
    """High-bond-dimension boundary-MPS contraction reference with SVD truncation certificate."""

    norm: float
    log_norm: float
    chi_env: int
    max_truncation_error: float
    total_truncation_error: float
    max_imag_ratio: float
    runtime_s: float


@dataclass
class InferenceEstimate:
    """Output of a BP/GBP inference algorithm on a PEPS norm network."""

    method: str
    converged: bool
    iterations: int
    log_norm: float
    norm: float
    rdms: dict[tuple[int, ...], np.ndarray]
    min_rdm_eigenvalue: float
    psd_valid: bool
    runtime_s: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationReport:
    """Deterministic verification of an inference estimate against exact contraction."""

    valid: bool
    reasons: tuple[str, ...]
    rel_log_norm_error: float
    abs_log_norm_error: float
    mean_trace_distance: float
    max_trace_distance: float
    min_rdm_eigenvalue: float
    converged: bool


def _bond_dims(r: int, c: int, Lx: int, Ly: int, chi: int) -> tuple[int, int, int, int]:
    c_n = 1 if r == 0 else chi
    c_e = 1 if c == Ly - 1 else chi
    c_s = 1 if r == Lx - 1 else chi
    c_w = 1 if c == 0 else chi
    return c_n, c_e, c_s, c_w


def generate_product_state_peps(
    Lx: int,
    Ly: int,
    seed: int = 0,
    d_phys: int = 2,
) -> PEPSInstance:
    """Generate a chi=1 product-state PEPS with random complex local spinors."""
    rng = np.random.default_rng(seed)
    rows: list[tuple[np.ndarray, ...]] = []
    for _r in range(Lx):
        row: list[np.ndarray] = []
        for _c in range(Ly):
            vec = rng.normal(size=d_phys) + 1j * rng.normal(size=d_phys)
            vec = vec / np.linalg.norm(vec)
            row.append(vec.reshape(d_phys, 1, 1, 1, 1).astype(np.complex128))
        rows.append(tuple(row))
    return PEPSInstance(
        Lx=Lx,
        Ly=Ly,
        chi=1,
        d_phys=d_phys,
        tensors=tuple(rows),
        family="product_state",
        alpha=0.5,
        seed=seed,
    )


def generate_random_signed_peps(
    Lx: int,
    Ly: int,
    chi: int = 2,
    alpha: float = 0.5,
    seed: int = 0,
    d_phys: int = 2,
) -> PEPSInstance:
    """Generate a random signed real PEPS with negative entry fraction ``alpha`` in [0, 1].

    Each entry magnitude is drawn from |N(0, 1)| + 0.15 and independently negated with
    probability ``alpha``. At alpha = 0.0 (or 1.0), the double-layer tensor W_v is entrywise
    non-negative; at alpha = 0.5, W_v has maximal sign cancellations in off-diagonal bra-ket
    entries, reproducing the Tindall et al. (arXiv:2604.24760) sign-frustrated regime.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    rng = np.random.default_rng(seed)
    rows: list[tuple[np.ndarray, ...]] = []
    for r in range(Lx):
        row: list[np.ndarray] = []
        for c in range(Ly):
            c_n, c_e, c_s, c_w = _bond_dims(r, c, Lx, Ly, chi)
            shape = (d_phys, c_n, c_e, c_s, c_w)
            mag = np.abs(rng.normal(size=shape)) + 0.15
            signs = np.where(rng.random(size=shape) < alpha, -1.0, 1.0)
            t = (mag * signs).astype(np.complex128)
            t /= np.linalg.norm(t)
            row.append(t)
        rows.append(tuple(row))
    return PEPSInstance(
        Lx=Lx,
        Ly=Ly,
        chi=chi,
        d_phys=d_phys,
        tensors=tuple(rows),
        family="random_signed",
        alpha=float(alpha),
        seed=seed,
    )


def generate_deformed_aklt_peps(
    Lx: int,
    Ly: int,
    chi: int = 2,
    deformation: float = 0.35,
    seed: int = 0,
    d_phys: int = 2,
) -> PEPSInstance:
    """Generate a frustrated / deformed-AKLT-like PEPS with singlet bond projections.

    Constructs a local spin-1/2 (d_phys=2) projector onto virtual bonds of dimension ``chi``
    decorated with antisymmetric singlet matrices on East and South bonds, perturbed by a
    tunable deformation strength ``deformation`` for realistic 2D quantum loop frustration.
    """
    if d_phys != 2:
        raise ValueError("generate_deformed_aklt_peps currently requires d_phys=2")
    rng = np.random.default_rng(seed)

    # Antisymmetric singlet-like bond operator of size chi x chi.
    singlet = np.zeros((chi, chi), dtype=np.complex128)
    for i in range(chi):
        j = chi - 1 - i
        singlet[i, j] = 1.0 if (i % 2 == 0) else -1.0

    rows: list[tuple[np.ndarray, ...]] = []
    for r in range(Lx):
        row: list[np.ndarray] = []
        for c in range(Ly):
            c_n, c_e, c_s, c_w = _bond_dims(r, c, Lx, Ly, chi)
            t = np.zeros((d_phys, c_n, c_e, c_s, c_w), dtype=np.complex128)
            for n in range(c_n):
                for e in range(c_e):
                    for s in range(c_s):
                        for w in range(c_w):
                            total = n + e + s + w
                            # Parity-coupled valence-bond weight with alternating signs.
                            t[total % 2, n, e, s, w] += 1.0 if ((n + s) % 2 == 0) else -1.0
                            if chi >= 2:
                                t[(total + 1) % 2, n, e, s, w] += 0.45 * (
                                    1.0 if ((e + w) % 2 == 0) else -1.0
                                )
            # Apply antisymmetric singlet matrices on interior East and South bonds.
            if c_e == chi:
                t = np.einsum("pnesw,eE->pnEsw", t, singlet)
            if c_s == chi:
                t = np.einsum("pnesw,sS->pneSw", t, singlet)
            # Add controlled signed deformation breaking accidental symmetries.
            noise = rng.normal(size=t.shape)
            t = t + deformation * noise
            t /= np.linalg.norm(t)
            row.append(t)
        rows.append(tuple(row))
    return PEPSInstance(
        Lx=Lx,
        Ly=Ly,
        chi=chi,
        d_phys=d_phys,
        tensors=tuple(rows),
        family="deformed_aklt",
        alpha=0.5,
        seed=seed,
        metadata={"deformation": float(deformation)},
    )


def _contract_column_step(
    boundary: np.ndarray,
    col_tensors: list[np.ndarray],
    from_left: bool,
) -> np.ndarray:
    """Advance a 1D boundary vector across one column of Lx double-layer tensors.

    ``boundary`` has shape ``(D_0, D_1, ..., D_{Lx-1})`` where ``D_r`` is the horizontal
    double-layer bond dimension entering row ``r``.
    """
    lx = len(col_tensors)
    # Introduce a trivial vertical carry leg of size 1 at the top.
    state = boundary[..., np.newaxis]  # axes: 0..lx-1 are horiz legs, axis lx is carry_S
    for r in range(lx):
        w = col_tensors[r]  # (D_N, D_E, D_S, D_W)
        # If sweeping left->right, we contract W's West leg with state axis r and keep East.
        # If sweeping right->left, we contract W's East leg with state axis r and keep West.
        if from_left:
            # state: (..., h_r, ..., carry_N)  w: (D_N, D_E, D_S, D_W)
            # Contract state[r] with w[3] (W) and state[lx] with w[0] (N).
            state = np.tensordot(state, w, axes=([r, lx], [3, 0]))
            # New axes at the end are (D_E, D_S). Move D_E to position r, keep D_S at end.
            state = np.moveaxis(state, -2, r)
        else:
            # Contract state[r] with w[1] (E) and state[lx] with w[0] (N).
            state = np.tensordot(state, w, axes=([r, lx], [1, 0]))
            # New axes at the end are (D_S, D_W). Move D_W to position r, keep D_S at end.
            state = np.moveaxis(state, -1, r)
    # Bottom carry leg has size 1.
    return state[..., 0]


def _transpose_instance(instance: PEPSInstance) -> PEPSInstance:
    """Transpose an Lx x Ly PEPS into an Ly x Lx PEPS by swapping (r,c) and (N<->W, S<->E)."""
    rows: list[tuple[np.ndarray, ...]] = []
    for c in range(instance.Ly):
        row: list[np.ndarray] = []
        for r in range(instance.Lx):
            # Original axes: (p, N, E, S, W) -> Transposed axes: (p, W, S, E, N)
            t = np.transpose(instance.tensors[r][c], (0, 4, 3, 2, 1))
            row.append(t)
        rows.append(tuple(row))
    return PEPSInstance(
        Lx=instance.Ly,
        Ly=instance.Lx,
        chi=instance.chi,
        d_phys=instance.d_phys,
        tensors=tuple(rows),
        family=instance.family,
        alpha=instance.alpha,
        seed=instance.seed,
        metadata=dict(instance.metadata),
    )


def exact_peps_norm_and_marginals(instance: PEPSInstance) -> ExactPEPSReference:
    """Compute exact <psi|psi> and all 1-site RDMs via boundary-vector contraction.

    Automatically sweeps along the longer axis so the boundary vector has minimal dimension
    ``(chi^2)^min(Lx, Ly)``.
    """
    transposed = False
    work = instance
    if instance.Lx > instance.Ly:
        work = _transpose_instance(instance)
        transposed = True

    lx, ly = work.Lx, work.Ly
    w_grid = [[work.double_layer_tensor(r, c) for c in range(ly)] for r in range(lx)]

    # Left-to-right boundary environments: left_env[c] is the boundary entering column c.
    left_env: list[np.ndarray] = [np.ones((1,) * lx, dtype=np.complex128)]
    for c in range(ly):
        col_w = [w_grid[r][c] for r in range(lx)]
        left_env.append(_contract_column_step(left_env[-1], col_w, from_left=True))

    norm_complex = complex(left_env[-1].reshape(-1)[0])
    max_imag_norm = float(abs(norm_complex.imag))
    norm_val = float(norm_complex.real)
    if norm_val <= 0.0 or not np.isfinite(norm_val) or max_imag_norm > 1e-10 * max(1.0, abs(norm_val)):
        raise ValueError(
            f"Exact PEPS norm failed positivity check: norm={norm_complex!r}"
        )

    # Right-to-left boundary environments: right_env[c] is the boundary entering column c from right.
    right_env: list[np.ndarray] = [None] * (ly + 1)  # type: ignore[list-item]
    right_env[ly] = np.ones((1,) * lx, dtype=np.complex128)
    for c in range(ly - 1, -1, -1):
        col_w = [w_grid[r][c] for r in range(lx)]
        right_env[c] = _contract_column_step(right_env[c + 1], col_w, from_left=False)

    # Extract every 1-site RDM by contracting left_env[c], column c with site r open, and right_env[c+1].
    rdms: dict[tuple[int, int], np.ndarray] = {}
    min_eig = float("inf")
    max_herm_err = 0.0
    max_tr_err = 0.0

    for c in range(ly):
        l_vec = left_env[c]
        r_vec = right_env[c + 1]
        for r_target in range(lx):
            state = l_vec[..., np.newaxis]  # axes: 0..lx-1 horiz, lx is carry_S
            has_phys = False
            for r in range(lx):
                if r == r_target:
                    w_open = work.double_layer_open_physical(r, c)  # (p, q, N, E, S, W)
                    # Contract state[r] with W and state[lx] with N.
                    state = np.tensordot(state, w_open, axes=([r, lx], [5, 2]))
                    # Trailing axes are (p, q, E, S). Move E -> r, keep (p, q, S) at end.
                    state = np.moveaxis(state, -2, r)
                    # Axes now: 0..lx-1 horiz, lx: p, lx+1: q, lx+2: carry_S
                    has_phys = True
                else:
                    w = w_grid[r][c]  # (N, E, S, W)
                    carry_axis = lx + 2 if has_phys else lx
                    state = np.tensordot(state, w, axes=([r, carry_axis], [3, 0]))
                    # Trailing axes: (E, S). Move E -> r, keep S at end.
                    state = np.moveaxis(state, -2, r)
            # Drop bottom carry_S (dim 1): shape (D_0, ..., D_{lx-1}, d_p, d_p)
            state = state[..., 0]
            # Contract all lx horizontal legs with r_vec.
            rho_unnorm = np.tensordot(state, r_vec, axes=(list(range(lx)), list(range(lx))))
            rho = rho_unnorm / norm_complex

            herm_err = float(np.max(np.abs(rho - rho.conj().T)))
            tr_err = float(abs(np.trace(rho) - 1.0))
            rho_h = 0.5 * (rho + rho.conj().T)
            eigs = np.linalg.eigvalsh(rho_h)
            e_min = float(np.min(eigs))

            max_herm_err = max(max_herm_err, herm_err)
            max_tr_err = max(max_tr_err, tr_err)
            min_eig = min(min_eig, e_min)

            coord = (c, r_target) if transposed else (r_target, c)
            rdms[coord] = rho_h

    if min_eig < -1e-10:
        raise ValueError(f"Exact RDM failed PSD check: min_eig={min_eig:.3e}")

    return ExactPEPSReference(
        norm=norm_val,
        log_norm=float(np.log(norm_val)),
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        max_imag_norm=max_imag_norm,
        max_hermiticity_err=max_herm_err,
        max_trace_err=max_tr_err,
    )


def exact_ket_statevector(instance: PEPSInstance) -> np.ndarray:
    """Contract |psi> directly as a statevector in C^(d_phys^(Lx*Ly)) for independent verification."""
    lx, ly, d_p = instance.Lx, instance.Ly, instance.d_phys
    # Start with left boundary of shape (1, ..., 1) for the lx rows, plus 0 physical axes.
    # Keep physical axes at the front, horizontal boundary axes at the back.
    state = np.ones((1,) * lx, dtype=np.complex128)
    n_phys = 0
    for c in range(ly):
        # Append top vertical carry leg of size 1 at the end.
        state = state[..., np.newaxis]
        for r in range(lx):
            t = instance.tensors[r][c]  # (p, N, E, S, W)
            horiz_axis = n_phys + r
            carry_axis = n_phys + lx
            state = np.tensordot(state, t, axes=([horiz_axis, carry_axis], [4, 1]))
            # Trailing axes are (p, E, S). Move p to n_phys, E to horiz_axis, keep S at end.
            # After removing horiz_axis and carry_axis, remaining axes are:
            # 0..n_phys-1 (phys), n_phys..n_phys+lx-2 (other horiz), then (p, E, S).
            state = np.moveaxis(state, -3, n_phys)
            state = np.moveaxis(state, -2, n_phys + 1 + r)
            n_phys += 1
        state = state[..., 0]
    return state.reshape(d_p ** (lx * ly))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Compute the quantum trace distance 0.5 * ||rho - sigma||_1."""
    diff = rho - sigma
    svals = np.linalg.svd(diff, compute_uv=False)
    return float(0.5 * np.sum(svals))


def verify_peps_estimate(
    instance: PEPSInstance,
    reference: ExactPEPSReference,
    estimate: InferenceEstimate,
    psd_tol: float = 1e-6,
    herm_tol: float = 1e-5,
    trace_tol: float = 1e-5,
) -> VerificationReport:
    """Strictly verify an inference estimate against exact PEPS ground truth.

    Rejects witnesses with non-positive/non-finite norm, missing sites, non-Hermitian
    or non-unit-trace RDMs, or PSD violation ``lambda_min(rho_v) < -psd_tol``.
    """
    reasons: list[str] = []

    if not np.isfinite(estimate.log_norm):
        reasons.append(f"non-finite log_norm: {estimate.log_norm}")
    if not np.isfinite(estimate.norm) or estimate.norm <= 0.0:
        reasons.append(f"non-positive or non-finite norm: {estimate.norm}")
    elif np.isfinite(estimate.log_norm) and abs(float(estimate.log_norm)) < 700.0:
        log_diff = abs(float(np.log(estimate.norm)) - float(estimate.log_norm))
        if log_diff > 1e-4:
            reasons.append(f"inconsistent norm vs exp(log_norm) (diff={log_diff:.2e})")

    expected_sites = {(r, c) for r in range(instance.Lx) for c in range(instance.Ly)}
    missing = expected_sites - set(estimate.rdms.keys())
    if missing:
        reasons.append(f"missing RDM sites: {sorted(missing)[:4]}")

    min_eig = float("inf")
    tds: list[float] = []
    for site in sorted(expected_sites):
        if site not in estimate.rdms:
            continue
        rho = np.asarray(estimate.rdms[site], dtype=np.complex128)
        if rho.shape != (instance.d_phys, instance.d_phys):
            reasons.append(f"site {site} wrong RDM shape {rho.shape}")
            continue
        if not np.all(np.isfinite(rho)):
            reasons.append(f"site {site} non-finite RDM entries")
            continue
        herm_err = float(np.max(np.abs(rho - rho.conj().T)))
        if herm_err > herm_tol:
            reasons.append(f"site {site} non-Hermitian RDM (err={herm_err:.2e})")
        tr_err = float(abs(np.trace(rho) - 1.0))
        if tr_err > trace_tol:
            reasons.append(f"site {site} trace != 1 (err={tr_err:.2e})")
        eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
        e_min = float(np.min(eigs))
        min_eig = min(min_eig, e_min)
        if e_min < -psd_tol:
            reasons.append(f"site {site} PSD violation (min_eig={e_min:.2e})")
        tds.append(trace_distance(rho, reference.rdms[site]))

    if np.isfinite(estimate.log_norm):
        abs_err = float(abs(estimate.log_norm - reference.log_norm))
        denom = max(abs(reference.log_norm), 1e-12)
        rel_err = abs_err / denom
    else:
        abs_err = float("inf")
        rel_err = float("inf")

    mean_td = float(np.mean(tds)) if tds else float("inf")
    max_td = float(np.max(tds)) if tds else float("inf")

    return VerificationReport(
        valid=(len(reasons) == 0),
        reasons=tuple(reasons),
        rel_log_norm_error=rel_err,
        abs_log_norm_error=abs_err,
        mean_trace_distance=mean_td,
        max_trace_distance=max_td,
        min_rdm_eigenvalue=min_eig if np.isfinite(min_eig) else float("-inf"),
        converged=bool(estimate.converged),
    )


def bmps_peps_log_norm(
    instance: PEPSInstance,
    chi_env: int = 32,
    svd_cutoff: float = 1e-14,
) -> BMPSReference:
    """Contract <psi|psi> of a 2D PEPS via canonical boundary-MPS (bMPS) compression.

    Sweeps column-by-column along the longer axis, applying each double-layer column MPO
    followed by an exact QR canonicalization pass and a canonical SVD truncation pass
    capped at bond dimension ``chi_env``. Tracks the exact canonical Schmidt truncation
    error at every compressed bond as a numerical error certificate.
    """
    t0 = time.perf_counter()
    work = _transpose_instance(instance) if instance.Lx > instance.Ly else instance
    lx, ly = work.Lx, work.Ly

    is_real = all(
        np.all(work.tensors[r][c].imag == 0.0) for r in range(lx) for c in range(ly)
    )
    dtype = np.float64 if is_real else np.complex128
    w_grid = [
        [
            work.double_layer_tensor(r, c).real.astype(np.float64)
            if is_real
            else work.double_layer_tensor(r, c)
            for c in range(ly)
        ]
        for r in range(lx)
    ]

    # Boundary MPS tensors: mps[r] has shape (bond_up, phys_horiz, bond_down).
    mps: list[np.ndarray] = [np.ones((1, 1, 1), dtype=dtype) for _ in range(lx)]
    log_scale = 0.0
    max_trunc_err = 0.0
    total_trunc_err = 0.0

    for c in range(ly - 1):
        # Downward QR sweep: contract column c MPO into MPS and bring into left-canonical form.
        q_list: list[np.ndarray] = [None] * lx  # type: ignore[list-item]
        r_carry = np.ones((1, 1, 1), dtype=dtype)  # (r_prev, b_u_old, d_n)
        for r in range(lx):
            a = mps[r]  # (b_u, d_w, b_d)
            w = w_grid[r][c]  # (d_n, d_e, d_s, d_w)
            # Contract r_carry[1] (b_u) with a[0] (b_u) -> (r_prev, d_n, d_w, b_d)
            tmp = np.tensordot(r_carry, a, axes=([1], [0]))
            # Contract tmp[1, 2] (d_n, d_w) with w[0, 3] (d_n, d_w) -> (r_prev, b_d, d_e, d_s)
            tmp = np.tensordot(tmp, w, axes=([1, 2], [0, 3]))
            r_prev, b_d, d_e, d_s = tmp.shape
            tmp = tmp.transpose(0, 2, 1, 3)  # (r_prev, d_e, b_d, d_s)

            if r < lx - 1:
                mat = tmp.reshape(r_prev * d_e, b_d * d_s)
                q, r_mat = np.linalg.qr(mat, mode="reduced")
                r_norm = float(np.linalg.norm(r_mat))
                if r_norm > 0.0:
                    r_mat = r_mat / r_norm
                    log_scale += float(np.log(r_norm))
                r_new = q.shape[1]
                q_list[r] = q.reshape(r_prev, d_e, r_new)
                r_carry = r_mat.reshape(r_new, b_d, d_s)
            else:
                q_list[r] = tmp.reshape(r_prev, d_e, 1)

        # Upward canonical SVD sweep: compress each vertical bond to at most chi_env.
        new_mps: list[np.ndarray] = [None] * lx  # type: ignore[list-item]
        cur = q_list[lx - 1]
        for r in range(lx - 1, 0, -1):
            r_prev, d_e, b_d_new = cur.shape
            mat = cur.reshape(r_prev, d_e * b_d_new)
            u, s, vh = np.linalg.svd(mat, full_matrices=False)
            s2_total = float(np.sum(s * s))
            if s.size > 0 and s[0] > 0.0:
                k_cut = int(np.sum(s > svd_cutoff * s[0]))
            else:
                k_cut = 1
            k = max(1, min(chi_env, k_cut))
            if k < s.size and s2_total > 0.0:
                trunc_err = float(np.sqrt(np.sum(s[k:] * s[k:]) / s2_total))
                max_trunc_err = max(max_trunc_err, trunc_err)
                total_trunc_err += trunc_err

            s_kept = s[:k]
            s_norm = float(np.linalg.norm(s_kept))
            if s_norm > 0.0:
                s_kept = s_kept / s_norm
                log_scale += float(np.log(s_norm))

            new_mps[r] = vh[:k, :].reshape(k, d_e, b_d_new)
            us = u[:, :k] * s_kept[np.newaxis, :]
            cur = np.tensordot(q_list[r - 1], us, axes=([2], [0]))

        c_norm = float(np.linalg.norm(cur))
        if c_norm > 0.0:
            cur = cur / c_norm
            log_scale += float(np.log(c_norm))
        new_mps[0] = cur
        mps = new_mps

    # Contract boundary MPS with final column c = ly - 1 (where D_E = 1 at every row).
    vec = np.ones((1, 1), dtype=dtype)  # (b_u_mps, d_n_w)
    for r in range(lx):
        w_last = w_grid[r][ly - 1][:, 0, :, :]  # (d_n, d_s, d_w)
        # vec: (b_u, d_n), mps[r]: (b_u, d_w, b_d) -> (d_n, d_w, b_d)
        tmp = np.tensordot(vec, mps[r], axes=([0], [0]))
        # Contract (d_n, d_w) with w_last[0, 2] -> (b_d, d_s)
        vec = np.tensordot(tmp, w_last, axes=([0, 1], [0, 2]))
        if r < lx - 1:
            v_norm = float(np.linalg.norm(vec))
            if v_norm > 0.0:
                vec = vec / v_norm
                log_scale += float(np.log(v_norm))

    val = complex(vec[0, 0])
    max_imag_ratio = float(abs(val.imag) / max(abs(val.real), 1e-300))
    if not np.isfinite(val.real) or val.real <= 0.0:
        raise ValueError(
            f"bMPS contraction produced non-positive norm: val={val!r}, "
            f"max_trunc_err={max_trunc_err:.3e}"
        )

    log_norm = log_scale + float(np.log(val.real))
    norm_val = float(np.exp(np.clip(log_norm, -700.0, 700.0)))
    return BMPSReference(
        norm=norm_val,
        log_norm=log_norm,
        chi_env=chi_env,
        max_truncation_error=max_trunc_err,
        total_truncation_error=total_trunc_err,
        max_imag_ratio=max_imag_ratio,
        runtime_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 3D Cubic Lattice PEPS Data Structures, Generator, and Exact Small-Grid Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PEPSInstance3D:
    """Open-boundary 3D cubic PEPS state |psi> on an Lx x Ly x Lz grid.

    Each local tensor ``tensors[x][y][z]`` has shape
    ``(d_phys, chi_xm, chi_xp, chi_ym, chi_yp, chi_zm, chi_zp)``, where boundary legs
    have dimension 1 and interior legs have dimension ``chi``.
    """

    Lx: int
    Ly: int
    Lz: int
    chi: int
    d_phys: int
    tensors: tuple[tuple[tuple[np.ndarray, ...], ...], ...]
    family: str
    alpha: float
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def site_tensor(self, x: int, y: int, z: int) -> np.ndarray:
        return self.tensors[x][y][z]

    def double_layer_tensor(self, x: int, y: int, z: int) -> np.ndarray:
        """Return contracted double-layer tensor W_v of shape (D_xm, D_xp, D_ym, D_yp, D_zm, D_zp)."""
        t = self.tensors[x][y][z]
        _, c0, c1, c2, c3, c4, c5 = t.shape
        w = np.einsum("pabcdef,pABCDEF->aAbBcCdDeEfF", t, np.conj(t), optimize=True)
        return w.reshape(c0 * c0, c1 * c1, c2 * c2, c3 * c3, c4 * c4, c5 * c5)

    def double_layer_open_physical(self, x: int, y: int, z: int) -> np.ndarray:
        """Return open-physical double-layer tensor (d_p, d_p, D_xm, D_xp, D_ym, D_yp, D_zm, D_zp)."""
        t = self.tensors[x][y][z]
        d_p, c0, c1, c2, c3, c4, c5 = t.shape
        w = np.einsum("pabcdef,qABCDEF->pqaAbBcCdDeEfF", t, np.conj(t), optimize=True)
        return w.reshape(d_p, d_p, c0 * c0, c1 * c1, c2 * c2, c3 * c3, c4 * c4, c5 * c5)


def _bond_dims_3d(
    x: int, y: int, z: int, Lx: int, Ly: int, Lz: int, chi: int
) -> tuple[int, int, int, int, int, int]:
    return (
        1 if x == 0 else chi,
        1 if x == Lx - 1 else chi,
        1 if y == 0 else chi,
        1 if y == Ly - 1 else chi,
        1 if z == 0 else chi,
        1 if z == Lz - 1 else chi,
    )


def generate_random_signed_peps_3d(
    Lx: int,
    Ly: int,
    Lz: int,
    chi: int = 2,
    alpha: float = 0.5,
    seed: int = 0,
    d_phys: int = 2,
) -> PEPSInstance3D:
    """Generate a random signed real 3D cubic PEPS with negative entry fraction ``alpha``."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    rng = np.random.default_rng(seed)
    layers: list[tuple[tuple[np.ndarray, ...], ...]] = []
    for x in range(Lx):
        rows: list[tuple[np.ndarray, ...]] = []
        for y in range(Ly):
            cols: list[np.ndarray] = []
            for z in range(Lz):
                dims = _bond_dims_3d(x, y, z, Lx, Ly, Lz, chi)
                shape = (d_phys, *dims)
                mag = np.abs(rng.normal(size=shape)) + 0.15
                signs = np.where(rng.random(size=shape) < alpha, -1.0, 1.0)
                t = (mag * signs).astype(np.complex128)
                t /= np.linalg.norm(t)
                cols.append(t)
            rows.append(tuple(cols))
        layers.append(tuple(rows))
    return PEPSInstance3D(
        Lx=Lx,
        Ly=Ly,
        Lz=Lz,
        chi=chi,
        d_phys=d_phys,
        tensors=tuple(layers),
        family="random_signed_3d",
        alpha=float(alpha),
        seed=seed,
    )


def exact_ket_statevector_3d(instance: PEPSInstance3D) -> np.ndarray:
    """Contract |psi> of a small 3D cubic PEPS directly into a ket statevector."""
    lx, ly, lz, d_p = instance.Lx, instance.Ly, instance.Lz, instance.d_phys
    n_x_legs = ly * lz
    # Axes layout: [phys_0..phys_{n-1}, x_legs (ly*lz)]
    state = np.ones((1,) * n_x_legs, dtype=np.complex128)
    n_phys = 0
    for x in range(lx):
        # Append ly_carry legs (lz of them) at the end for +y bonds entering y=0 (size 1).
        state = state.reshape(*state.shape, *([1] * lz))
        for y in range(ly):
            # Append 1 z_carry leg at the end for +z bond entering z=0 (size 1).
            state = state[..., np.newaxis]
            for z in range(lz):
                t = instance.tensors[x][y][z]  # (p, xm, xp, ym, yp, zm, zp)
                x_ax = n_phys + y * lz + z
                y_ax = n_phys + n_x_legs + z
                z_ax = n_phys + n_x_legs + lz
                state = np.tensordot(state, t, axes=([x_ax, y_ax, z_ax], [1, 3, 5]))
                # Trailing axes are (p, xp, yp, zp).
                # Place p at n_phys, xp at x_ax+1, yp at y_ax+1, keep zp at end.
                state = np.moveaxis(state, -4, n_phys)
                state = np.moveaxis(state, -3, n_phys + 1 + y * lz + z)
                state = np.moveaxis(state, -2, n_phys + 1 + n_x_legs + z)
                n_phys += 1
            # Drop trailing zp leg (size 1 at z = lz - 1).
            state = state[..., 0]
        # Drop trailing lz yp legs (size 1 at y = ly - 1).
        state = state.reshape(state.shape[: n_phys + n_x_legs])
    return state.reshape(d_p ** (lx * ly * lz))


def exact_peps_3d_norm_and_marginals(instance: PEPSInstance3D) -> ExactPEPSReference:
    """Compute exact <psi|psi> and all 1-site RDMs for a small 3D PEPS via ket statevector."""
    psi = exact_ket_statevector_3d(instance)
    norm_val = float(np.vdot(psi, psi).real)
    if norm_val <= 0.0 or not np.isfinite(norm_val):
        raise ValueError(f"Exact 3D PEPS norm failed positivity check: norm={norm_val!r}")

    lx, ly, lz, d_p = instance.Lx, instance.Ly, instance.Lz, instance.d_phys
    n_sites = lx * ly * lz
    psi_t = psi.reshape((d_p,) * n_sites)
    rdms: dict[tuple[int, ...], np.ndarray] = {}
    min_eig = float("inf")
    max_herm_err = 0.0
    max_tr_err = 0.0

    site_idx = 0
    for x in range(lx):
        for y in range(ly):
            for z in range(lz):
                other = tuple(i for i in range(n_sites) if i != site_idx)
                rho = np.tensordot(psi_t, np.conj(psi_t), axes=(other, other)) / norm_val
                herm_err = float(np.max(np.abs(rho - rho.conj().T)))
                tr_err = float(abs(np.trace(rho) - 1.0))
                rho_h = 0.5 * (rho + rho.conj().T)
                e_min = float(np.min(np.linalg.eigvalsh(rho_h)))
                max_herm_err = max(max_herm_err, herm_err)
                max_tr_err = max(max_tr_err, tr_err)
                min_eig = min(min_eig, e_min)
                rdms[(x, y, z)] = rho_h
                site_idx += 1

    return ExactPEPSReference(
        norm=norm_val,
        log_norm=float(np.log(norm_val)),
        rdms=rdms,
        min_rdm_eigenvalue=min_eig,
        max_imag_norm=0.0,
        max_hermiticity_err=max_herm_err,
        max_trace_err=max_tr_err,
    )


def verify_peps_3d_estimate(
    instance: PEPSInstance3D,
    estimate: InferenceEstimate,
    reference: ExactPEPSReference | None = None,
    psd_tol: float = 1e-6,
    herm_tol: float = 1e-5,
    trace_tol: float = 1e-5,
) -> VerificationReport:
    """Strictly verify a 3D PEPS inference estimate (with optional exact small-grid reference)."""
    reasons: list[str] = []

    if not np.isfinite(estimate.log_norm):
        reasons.append(f"non-finite log_norm: {estimate.log_norm}")
    if not np.isfinite(estimate.norm) or estimate.norm <= 0.0:
        reasons.append(f"non-positive or non-finite norm: {estimate.norm}")
    elif np.isfinite(estimate.log_norm) and abs(float(estimate.log_norm)) < 700.0:
        log_diff = abs(float(np.log(estimate.norm)) - float(estimate.log_norm))
        if log_diff > 1e-4:
            reasons.append(f"inconsistent norm vs exp(log_norm) (diff={log_diff:.2e})")

    expected_sites = {
        (x, y, z)
        for x in range(instance.Lx)
        for y in range(instance.Ly)
        for z in range(instance.Lz)
    }
    missing = expected_sites - set(estimate.rdms.keys())
    if missing:
        reasons.append(f"missing RDM sites: {sorted(missing)[:4]}")

    min_eig = float("inf")
    tds: list[float] = []
    for site in sorted(expected_sites):
        if site not in estimate.rdms:
            continue
        rho = np.asarray(estimate.rdms[site], dtype=np.complex128)
        if rho.shape != (instance.d_phys, instance.d_phys):
            reasons.append(f"site {site} wrong RDM shape {rho.shape}")
            continue
        if not np.all(np.isfinite(rho)):
            reasons.append(f"site {site} non-finite RDM entries")
            continue
        herm_err = float(np.max(np.abs(rho - rho.conj().T)))
        if herm_err > herm_tol:
            reasons.append(f"site {site} non-Hermitian RDM (err={herm_err:.2e})")
        tr_err = float(abs(np.trace(rho) - 1.0))
        if tr_err > trace_tol:
            reasons.append(f"site {site} trace != 1 (err={tr_err:.2e})")
        eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
        e_min = float(np.min(eigs))
        min_eig = min(min_eig, e_min)
        if e_min < -psd_tol:
            reasons.append(f"site {site} PSD violation (min_eig={e_min:.2e})")
        if reference is not None and site in reference.rdms:
            tds.append(trace_distance(rho, reference.rdms[site]))

    if reference is not None and np.isfinite(estimate.log_norm):
        abs_err = float(abs(estimate.log_norm - reference.log_norm))
        denom = max(abs(reference.log_norm), 1e-12)
        rel_err = abs_err / denom
    else:
        abs_err = float("nan")
        rel_err = float("nan")

    mean_td = float(np.mean(tds)) if tds else float("nan")
    max_td = float(np.max(tds)) if tds else float("nan")

    return VerificationReport(
        valid=(len(reasons) == 0),
        reasons=tuple(reasons),
        rel_log_norm_error=rel_err,
        abs_log_norm_error=abs_err,
        mean_trace_distance=mean_td,
        max_trace_distance=max_td,
        min_rdm_eigenvalue=min_eig if np.isfinite(min_eig) else float("-inf"),
        converged=bool(estimate.converged),
    )
