"""CLI benchmark suite for Problem 8: PSD-Cone Matrix-Geometric Plaquette GBP."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from .baseline import (
    run_scalar_gbp,
    run_scalar_gbp_3d,
    run_simple_bp,
    run_simple_bp_3d,
)
from .solver import run_psd_gbp, run_psd_gbp_3d, run_psd_gbp_loop
from .verifier import (
    InferenceEstimate,
    PEPSInstance,
    bmps_peps_log_norm,
    exact_peps_norm_and_marginals,
    generate_deformed_aklt_peps,
    generate_random_signed_peps,
    generate_random_signed_peps_3d,
    verify_peps_3d_estimate,
    verify_peps_estimate,
)


@dataclass(frozen=True)
class BenchmarkTask:
    """Single PEPS instance benchmark specification."""

    suite: str
    family: str
    Lx: int
    Ly: int
    chi: int
    alpha: float
    seed: int
    deformation: float = 0.35


def _build_instance(task: BenchmarkTask) -> PEPSInstance:
    if task.family == "random_signed":
        return generate_random_signed_peps(
            Lx=task.Lx,
            Ly=task.Ly,
            chi=task.chi,
            alpha=task.alpha,
            seed=task.seed,
        )
    if task.family == "deformed_aklt":
        return generate_deformed_aklt_peps(
            Lx=task.Lx,
            Ly=task.Ly,
            chi=task.chi,
            deformation=task.deformation,
            seed=task.seed,
        )
    raise ValueError(f"Unknown PEPS family: {task.family}")


def _run_single_task(task: BenchmarkTask) -> dict[str, Any]:
    inst = _build_instance(task)
    ref = exact_peps_norm_and_marginals(inst)

    methods = [
        ("Simple-BP", run_simple_bp),
        ("Scalar-GBP", run_scalar_gbp),
        ("PSD-GBP", run_psd_gbp),
        ("PSD-GBP+Loop", run_psd_gbp_loop),
    ]
    rows: dict[str, dict[str, Any]] = {}
    for name, fn in methods:
        est = fn(inst)
        rep = verify_peps_estimate(inst, ref, est)
        rows[name] = {
            "converged": rep.converged,
            "valid": rep.valid,
            "psd_valid": est.psd_valid,
            "iterations": est.iterations,
            "rel_log_norm_error": rep.rel_log_norm_error if np.isfinite(rep.rel_log_norm_error) else None,
            "abs_log_norm_error": rep.abs_log_norm_error if np.isfinite(rep.abs_log_norm_error) else None,
            "mean_trace_distance": rep.mean_trace_distance if np.isfinite(rep.mean_trace_distance) else None,
            "max_trace_distance": rep.max_trace_distance if np.isfinite(rep.max_trace_distance) else None,
            "min_rdm_eigenvalue": rep.min_rdm_eigenvalue if np.isfinite(rep.min_rdm_eigenvalue) else None,
            "runtime_s": est.runtime_s,
            "reasons": list(rep.reasons),
        }

    return {
        "suite": task.suite,
        "family": task.family,
        "Lx": task.Lx,
        "Ly": task.Ly,
        "chi": task.chi,
        "alpha": task.alpha,
        "seed": task.seed,
        "exact_log_norm": ref.log_norm,
        "exact_min_rdm_eig": ref.min_rdm_eigenvalue,
        "methods": rows,
    }


def _build_tasks(seed: int, scale: str) -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []
    if scale == "local":
        n_signed_3x3 = 8
        n_signed_4x4 = 8
        n_aklt_4x4 = 8
        n_chi3 = 4
        chi3_alphas = (0.5,)
        include_chi3_aklt = False
    elif scale == "triton":
        n_signed_3x3 = 32
        n_signed_4x4 = 32
        n_aklt_4x4 = 32
        n_chi3 = 32
        chi3_alphas = (0.0, 0.2, 0.5, 1.0)
        include_chi3_aklt = True
    elif scale == "paper_stats":
        n_signed_3x3 = 64
        n_signed_4x4 = 64
        n_aklt_4x4 = 64
        n_chi3 = 64
        chi3_alphas = (0.0, 0.2, 0.5, 1.0)
        include_chi3_aklt = True
    else:
        raise ValueError(
            f"Unsupported scale: {scale!r} (expected 'local', 'triton', 'frontier', or 'paper_stats')"
        )

    for alpha in (0.0, 0.2, 0.5, 1.0):
        suite = f"3x3_chi2_alpha{alpha:.1f}"
        for idx in range(n_signed_3x3):
            tasks.append(
                BenchmarkTask(
                    suite=suite,
                    family="random_signed",
                    Lx=3,
                    Ly=3,
                    chi=2,
                    alpha=alpha,
                    seed=seed + 1000 * int(round(alpha * 10)) + idx,
                )
            )

    for alpha in (0.0, 0.2, 0.5, 1.0):
        suite = f"4x4_chi2_alpha{alpha:.1f}"
        for idx in range(n_signed_4x4):
            tasks.append(
                BenchmarkTask(
                    suite=suite,
                    family="random_signed",
                    Lx=4,
                    Ly=4,
                    chi=2,
                    alpha=alpha,
                    seed=seed + 20_000 + 1000 * int(round(alpha * 10)) + idx,
                )
            )

    for idx in range(n_aklt_4x4):
        tasks.append(
            BenchmarkTask(
                suite="4x4_chi2_deformed_aklt",
                family="deformed_aklt",
                Lx=4,
                Ly=4,
                chi=2,
                alpha=0.5,
                seed=seed + 40_000 + idx,
                deformation=0.35,
            )
        )

    for alpha in chi3_alphas:
        suite = f"3x4_chi3_alpha{alpha:.1f}"
        for idx in range(n_chi3):
            tasks.append(
                BenchmarkTask(
                    suite=suite,
                    family="random_signed",
                    Lx=3,
                    Ly=4,
                    chi=3,
                    alpha=alpha,
                    seed=seed + 60_000 + 1000 * int(round(alpha * 10)) + idx,
                )
            )

    if include_chi3_aklt:
        for idx in range(n_chi3):
            tasks.append(
                BenchmarkTask(
                    suite="3x4_chi3_deformed_aklt",
                    family="deformed_aklt",
                    Lx=3,
                    Ly=4,
                    chi=3,
                    alpha=0.5,
                    seed=seed + 80_000 + idx,
                    deformation=0.35,
                )
            )

    return tasks


def _bootstrap_median_ci(
    vals: list[float], n_boot: int = 10_000, seed: int = 0
) -> tuple[float | None, float | None]:
    if len(vals) < 2:
        return (None, None)
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return (float(lo), float(hi))


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def _paired_wilcoxon_p(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b) or len(a) < 6:
        return None
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.all(diff == 0.0):
        return 1.0
    res = stats.wilcoxon(diff, alternative="two-sided")
    return float(res.pvalue)


def _aggregate_suite(records: list[dict[str, Any]]) -> dict[str, Any]:
    suites_order: list[str] = []
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        s = rec["suite"]
        if s not in by_suite:
            suites_order.append(s)
            by_suite[s] = []
        by_suite[s].append(rec)

    summary: dict[str, Any] = {}
    for suite in suites_order:
        recs = by_suite[suite]
        n = len(recs)
        method_summary: dict[str, Any] = {}
        for m in ("Simple-BP", "Scalar-GBP", "PSD-GBP", "PSD-GBP+Loop"):
            convs = sum(1 for r in recs if r["methods"][m]["converged"])
            valids = sum(1 for r in recs if r["methods"][m]["valid"])
            psd_ok = sum(1 for r in recs if r["methods"][m]["psd_valid"])
            rerrs = [
                r["methods"][m]["rel_log_norm_error"]
                for r in recs
                if r["methods"][m]["valid"] and r["methods"][m]["rel_log_norm_error"] is not None
            ]
            tds = [
                r["methods"][m]["mean_trace_distance"]
                for r in recs
                if r["methods"][m]["valid"] and r["methods"][m]["mean_trace_distance"] is not None
            ]
            min_eigs = [
                r["methods"][m]["min_rdm_eigenvalue"]
                for r in recs
                if r["methods"][m]["min_rdm_eigenvalue"] is not None
            ]
            rts = [r["methods"][m]["runtime_s"] for r in recs]
            ci_lo, ci_hi = _bootstrap_median_ci(rerrs, seed=101)
            cp_lo, cp_hi = _clopper_pearson_ci(convs, n)
            paired_bp_err = [
                (r["methods"][m]["rel_log_norm_error"], r["methods"]["Simple-BP"]["rel_log_norm_error"])
                for r in recs
                if r["methods"][m]["valid"]
                and r["methods"]["Simple-BP"]["valid"]
                and r["methods"][m]["rel_log_norm_error"] is not None
                and r["methods"]["Simple-BP"]["rel_log_norm_error"] is not None
            ]
            wilcoxon_p = (
                _paired_wilcoxon_p(
                    [p[0] for p in paired_bp_err],
                    [p[1] for p in paired_bp_err],
                )
                if m != "Simple-BP"
                else None
            )
            method_summary[m] = {
                "n_instances": n,
                "converged_count": convs,
                "converged_rate": convs / n,
                "converged_ci95": [cp_lo, cp_hi],
                "valid_count": valids,
                "valid_rate": valids / n,
                "psd_valid_count": psd_ok,
                "median_rel_log_norm_error": float(np.median(rerrs)) if rerrs else None,
                "iqr_rel_log_norm_error": (
                    [float(np.percentile(rerrs, 25)), float(np.percentile(rerrs, 75))]
                    if rerrs
                    else None
                ),
                "median_rel_log_norm_ci95": [ci_lo, ci_hi] if ci_lo is not None else None,
                "mean_rel_log_norm_error": float(np.mean(rerrs)) if rerrs else None,
                "median_trace_distance": float(np.median(tds)) if tds else None,
                "mean_trace_distance": float(np.mean(tds)) if tds else None,
                "worst_min_rdm_eigenvalue": float(np.min(min_eigs)) if min_eigs else None,
                "wilcoxon_p_vs_simple_bp": wilcoxon_p,
                "mean_runtime_s": float(np.mean(rts)),
            }
        summary[suite] = method_summary
    return summary


@dataclass(frozen=True)
class FrontierTask:
    """Single Pillar-2 frontier benchmark specification (2D 10x10 or 3D 4x4x4)."""

    suite: str
    kind: str  # "peps_2d" or "peps_3d"
    dims: tuple[int, ...]
    chi: int
    alpha: float
    seed: int
    chi_env: int = 64


def _verify_2d_against_bmps(
    instance: PEPSInstance,
    bmps_log_norm: float,
    estimate: InferenceEstimate,
    psd_tol: float = 1e-6,
    herm_tol: float = 1e-5,
    trace_tol: float = 1e-5,
) -> dict[str, Any]:
    """Verify a 2D frontier estimate's physical validity and relative logZ error vs bMPS."""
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
    for site in sorted(expected_sites):
        if site not in estimate.rdms:
            continue
        rho = np.asarray(estimate.rdms[site], dtype=np.complex128)
        if rho.shape != (instance.d_phys, instance.d_phys) or not np.all(np.isfinite(rho)):
            reasons.append(f"site {site} invalid RDM")
            continue
        if float(np.max(np.abs(rho - rho.conj().T))) > herm_tol:
            reasons.append(f"site {site} non-Hermitian RDM")
        if float(abs(np.trace(rho) - 1.0)) > trace_tol:
            reasons.append(f"site {site} trace != 1")
        e_min = float(np.min(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))))
        min_eig = min(min_eig, e_min)
        if e_min < -psd_tol:
            reasons.append(f"site {site} PSD violation (min_eig={e_min:.2e})")

    if np.isfinite(estimate.log_norm):
        abs_err = float(abs(estimate.log_norm - bmps_log_norm))
        rel_err = abs_err / max(abs(bmps_log_norm), 1e-12)
    else:
        abs_err = float("inf")
        rel_err = float("inf")

    return {
        "converged": bool(estimate.converged),
        "valid": len(reasons) == 0,
        "psd_valid": bool(estimate.psd_valid),
        "iterations": estimate.iterations,
        "log_norm": float(estimate.log_norm) if np.isfinite(estimate.log_norm) else None,
        "rel_log_norm_error": rel_err if np.isfinite(rel_err) else None,
        "abs_log_norm_error": abs_err if np.isfinite(abs_err) else None,
        "min_rdm_eigenvalue": min_eig if np.isfinite(min_eig) else None,
        "runtime_s": estimate.runtime_s,
        "reasons": reasons[:8],
    }


def _run_single_frontier_task(task: FrontierTask) -> dict[str, Any]:
    if task.kind == "peps_2d":
        lx, ly = task.dims
        inst = generate_random_signed_peps(
            Lx=lx, Ly=ly, chi=task.chi, alpha=task.alpha, seed=task.seed
        )
        bref = bmps_peps_log_norm(inst, chi_env=task.chi_env)
        rows: dict[str, dict[str, Any]] = {}
        for name, fn in (
            ("Simple-BP", run_simple_bp),
            ("Scalar-GBP", run_scalar_gbp),
            ("PSD-GBP", run_psd_gbp),
        ):
            est = fn(inst)
            rows[name] = _verify_2d_against_bmps(inst, bref.log_norm, est)
        return {
            "suite": task.suite,
            "kind": task.kind,
            "dims": list(task.dims),
            "chi": task.chi,
            "alpha": task.alpha,
            "seed": task.seed,
            "bmps_chi_env": bref.chi_env,
            "bmps_log_norm": bref.log_norm,
            "bmps_max_truncation_error": bref.max_truncation_error,
            "bmps_total_truncation_error": bref.total_truncation_error,
            "bmps_runtime_s": bref.runtime_s,
            "methods": rows,
        }

    if task.kind == "peps_3d":
        lx, ly, lz = task.dims
        inst3 = generate_random_signed_peps_3d(
            Lx=lx, Ly=ly, Lz=lz, chi=task.chi, alpha=task.alpha, seed=task.seed
        )
        rows3: dict[str, dict[str, Any]] = {}
        for name, fn in (
            ("Simple-BP-3D", run_simple_bp_3d),
            ("Scalar-GBP-3D", run_scalar_gbp_3d),
            ("PSD-GBP-3D", run_psd_gbp_3d),
        ):
            est = fn(inst3)
            rep = verify_peps_3d_estimate(inst3, est)
            rows3[name] = {
                "converged": rep.converged,
                "valid": rep.valid,
                "psd_valid": bool(est.psd_valid),
                "iterations": est.iterations,
                "log_norm": float(est.log_norm) if np.isfinite(est.log_norm) else None,
                "rel_log_norm_error": None,
                "abs_log_norm_error": None,
                "min_rdm_eigenvalue": (
                    rep.min_rdm_eigenvalue if np.isfinite(rep.min_rdm_eigenvalue) else None
                ),
                "runtime_s": est.runtime_s,
                "reasons": list(rep.reasons[:8]),
            }
        return {
            "suite": task.suite,
            "kind": task.kind,
            "dims": list(task.dims),
            "chi": task.chi,
            "alpha": task.alpha,
            "seed": task.seed,
            "methods": rows3,
        }

    raise ValueError(f"Unknown frontier task kind: {task.kind}")


def _build_frontier_tasks(
    seed: int,
    n_instances: int = 16,
    chi_env: int = 64,
    alphas_2d: tuple[float, ...] = (0.0, 0.2, 0.5),
    alphas_3d: tuple[float, ...] = (0.0, 0.5),
) -> list[FrontierTask]:
    tasks: list[FrontierTask] = []
    for alpha in alphas_2d:
        alpha_tag = f"{alpha:.2f}".rstrip("0").rstrip(".")
        if "." not in alpha_tag:
            alpha_tag += ".0"
        suite = f"10x10_chi3_alpha{alpha_tag}"
        for idx in range(n_instances):
            tasks.append(
                FrontierTask(
                    suite=suite,
                    kind="peps_2d",
                    dims=(10, 10),
                    chi=3,
                    alpha=alpha,
                    seed=seed + 100_000 + 1000 * int(round(alpha * 100)) + idx,
                    chi_env=chi_env,
                )
            )
    for alpha in alphas_3d:
        alpha_tag = f"{alpha:.2f}".rstrip("0").rstrip(".")
        if "." not in alpha_tag:
            alpha_tag += ".0"
        suite = f"4x4x4_chi2_alpha{alpha_tag}"
        for idx in range(n_instances):
            tasks.append(
                FrontierTask(
                    suite=suite,
                    kind="peps_3d",
                    dims=(4, 4, 4),
                    chi=2,
                    alpha=alpha,
                    seed=seed + 200_000 + 1000 * int(round(alpha * 100)) + idx,
                )
            )
    return tasks


def _aggregate_frontier(records: list[dict[str, Any]]) -> dict[str, Any]:
    suites_order: list[str] = []
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        s = rec["suite"]
        if s not in by_suite:
            suites_order.append(s)
            by_suite[s] = []
        by_suite[s].append(rec)

    summary: dict[str, Any] = {}
    for suite in suites_order:
        recs = by_suite[suite]
        n = len(recs)
        kind = recs[0]["kind"]
        method_names = (
            ("Simple-BP", "Scalar-GBP", "PSD-GBP")
            if kind == "peps_2d"
            else ("Simple-BP-3D", "Scalar-GBP-3D", "PSD-GBP-3D")
        )
        method_summary: dict[str, Any] = {}
        for m in method_names:
            convs = sum(1 for r in recs if r["methods"][m]["converged"])
            valids = sum(1 for r in recs if r["methods"][m]["valid"])
            psd_ok = sum(1 for r in recs if r["methods"][m]["psd_valid"])
            rerrs = [
                r["methods"][m]["rel_log_norm_error"]
                for r in recs
                if r["methods"][m]["valid"] and r["methods"][m]["rel_log_norm_error"] is not None
            ]
            min_eigs = [
                r["methods"][m]["min_rdm_eigenvalue"]
                for r in recs
                if r["methods"][m]["min_rdm_eigenvalue"] is not None
            ]
            rts = [r["methods"][m]["runtime_s"] for r in recs]
            iters = [r["methods"][m]["iterations"] for r in recs]
            ci_lo, ci_hi = _bootstrap_median_ci(rerrs, seed=202)
            cp_lo, cp_hi = _clopper_pearson_ci(convs, n)
            bp_name = "Simple-BP" if kind == "peps_2d" else "Simple-BP-3D"
            paired_bp_err = [
                (r["methods"][m]["rel_log_norm_error"], r["methods"][bp_name]["rel_log_norm_error"])
                for r in recs
                if r["methods"][m]["valid"]
                and r["methods"][bp_name]["valid"]
                and r["methods"][m]["rel_log_norm_error"] is not None
                and r["methods"][bp_name]["rel_log_norm_error"] is not None
            ]
            wilcoxon_p = (
                _paired_wilcoxon_p(
                    [p[0] for p in paired_bp_err],
                    [p[1] for p in paired_bp_err],
                )
                if m != bp_name
                else None
            )
            method_summary[m] = {
                "n_instances": n,
                "converged_count": convs,
                "converged_rate": convs / n,
                "converged_ci95": [cp_lo, cp_hi],
                "valid_count": valids,
                "valid_rate": valids / n,
                "psd_valid_count": psd_ok,
                "median_rel_log_norm_error": float(np.median(rerrs)) if rerrs else None,
                "iqr_rel_log_norm_error": (
                    [float(np.percentile(rerrs, 25)), float(np.percentile(rerrs, 75))]
                    if rerrs
                    else None
                ),
                "median_rel_log_norm_ci95": [ci_lo, ci_hi] if ci_lo is not None else None,
                "mean_rel_log_norm_error": float(np.mean(rerrs)) if rerrs else None,
                "worst_min_rdm_eigenvalue": float(np.min(min_eigs)) if min_eigs else None,
                "wilcoxon_p_vs_simple_bp": wilcoxon_p,
                "mean_iterations": float(np.mean(iters)),
                "mean_runtime_s": float(np.mean(rts)),
            }
        suite_entry: dict[str, Any] = {"kind": kind, "methods": method_summary}
        if kind == "peps_2d":
            truncs = [r["bmps_max_truncation_error"] for r in recs]
            suite_entry["bmps_chi_env"] = recs[0]["bmps_chi_env"]
            suite_entry["bmps_median_max_trunc_err"] = float(np.median(truncs))
            suite_entry["bmps_worst_max_trunc_err"] = float(np.max(truncs))
        summary[suite] = suite_entry
    return summary


def _write_frontier_summary_table(path: Path, summary: dict[str, Any]) -> None:
    lines: list[str] = []
    header = (
        f"{'Suite':<22} | {'Method':<13} | {'Conv':>6} | {'Valid':>6} | "
        f"{'Med Rel logZ':>12} | {'Worst Min Eig':>13} | {'Mean Time':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for suite, entry in summary.items():
        for m_name, row in entry["methods"].items():
            n = row["n_instances"]
            conv_s = f"{row['converged_count']}/{n}"
            val_s = f"{row['valid_count']}/{n}"
            rel_s = (
                "N/A (3D)"
                if entry["kind"] == "peps_3d" and row["valid_count"] > 0
                else _fmt_sci(row["median_rel_log_norm_error"])
            )
            lines.append(
                f"{suite:<22} | {m_name:<13} | {conv_s:>6} | {val_s:>6} | "
                f"{rel_s:>12} | {_fmt_sci(row['worst_min_rdm_eigenvalue']):>13} | "
                f"{row['mean_runtime_s']:>8.2f}s"
            )
        if entry["kind"] == "peps_2d":
            lines.append(
                f"  [bMPS ref chi_env={entry['bmps_chi_env']}, "
                f"med max_trunc={entry['bmps_median_max_trunc_err']:.3e}, "
                f"worst max_trunc={entry['bmps_worst_max_trunc_err']:.3e}]"
            )
        lines.append("-" * len(header))
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    print(text, end="")


def run_frontier_benchmark(
    seed: int = 42,
    n_instances: int = 16,
    chi_env: int = 64,
    alphas_2d: tuple[float, ...] = (0.0, 0.2, 0.5),
    alphas_3d: tuple[float, ...] = (0.0, 0.5),
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Pillar-2 Frontier-Scale Benchmarks (10x10 chi=3 and 4x4x4 chi=2)."""
    tasks = _build_frontier_tasks(
        seed=seed,
        n_instances=n_instances,
        chi_env=chi_env,
        alphas_2d=alphas_2d,
        alphas_3d=alphas_3d,
    )
    jobs = max(1, int(os.environ.get("QE_JOBS", "1")))

    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            records = list(pool.map(_run_single_frontier_task, tasks))
    else:
        records = [_run_single_frontier_task(t) for t in tasks]

    summary = _aggregate_frontier(records)
    payload = {
        "problem": "p08_psd_geometric_gbp",
        "seed": seed,
        "scale": "frontier",
        "qe_jobs": jobs,
        "n_instances_per_suite": n_instances,
        "bmps_chi_env": chi_env,
        "num_instances": len(records),
        "summary": summary,
        "instances": records,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, indent=2) + "\n"
        (out_dir / "summary.json").write_text(encoded)
        (out_dir / "results.json").write_text(encoded)
        _write_frontier_summary_table(out_dir / "summary.txt", summary)

    return payload


def run_benchmark(
    seed: int = 42,
    scale: str = "local",
    out_dir: Path | None = None,
    suite_group: str = "all",
) -> dict[str, Any]:
    """Execute the Problem 8 benchmark suite and optionally write artifacts to ``out_dir``."""
    if scale == "frontier":
        return run_frontier_benchmark(seed=seed, n_instances=16, chi_env=64, out_dir=out_dir)

    if scale == "paper_stats":
        if suite_group == "frontier2d":
            return run_frontier_benchmark(
                seed=seed,
                n_instances=48,
                chi_env=96,
                alphas_2d=(0.0, 0.2, 0.35, 0.5, 0.65, 1.0),
                alphas_3d=(),
                out_dir=out_dir,
            )
        if suite_group == "frontier3d":
            return run_frontier_benchmark(
                seed=seed,
                n_instances=48,
                chi_env=96,
                alphas_2d=(),
                alphas_3d=(0.0, 0.2, 0.5, 1.0),
                out_dir=out_dir,
            )
        if suite_group == "frontier":
            return run_frontier_benchmark(
                seed=seed,
                n_instances=48,
                chi_env=96,
                alphas_2d=(0.0, 0.2, 0.35, 0.5, 0.65, 1.0),
                alphas_3d=(0.0, 0.2, 0.5, 1.0),
                out_dir=out_dir,
            )
        # Default / exact: 64 instances/suite across all 14 exact-verified 2D suites (896 total)
        tasks = _build_tasks(seed=seed, scale="paper_stats")
    else:
        tasks = _build_tasks(seed=seed, scale=scale)
    jobs = max(1, int(os.environ.get("QE_JOBS", "1")))

    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            records = list(pool.map(_run_single_task, tasks))
    else:
        records = [_run_single_task(t) for t in tasks]

    summary = _aggregate_suite(records)
    payload = {
        "problem": "p08_psd_geometric_gbp",
        "seed": seed,
        "scale": scale,
        "qe_jobs": jobs,
        "num_instances": len(records),
        "summary": summary,
        "instances": records,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        _write_summary_table(out_dir / "summary.txt", summary)

    return payload


def _fmt_sci(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "FAIL"
    return f"{val:.3e}"


def _write_summary_table(path: Path, summary: dict[str, Any]) -> None:
    lines: list[str] = []
    header = (
        f"{'Suite':<24} | {'Method':<13} | {'Conv':>6} | {'Valid':>6} | "
        f"{'Med Rel logZ':>12} | {'Med RDM TD':>12} | {'Min Eig':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for suite, methods in summary.items():
        for m_name in ("Simple-BP", "Scalar-GBP", "PSD-GBP", "PSD-GBP+Loop"):
            row = methods[m_name]
            n = row["n_instances"]
            conv_s = f"{row['converged_count']}/{n}"
            val_s = f"{row['valid_count']}/{n}"
            lines.append(
                f"{suite:<24} | {m_name:<13} | {conv_s:>6} | {val_s:>6} | "
                f"{_fmt_sci(row['median_rel_log_norm_error']):>12} | "
                f"{_fmt_sci(row['median_trace_distance']):>12} | "
                f"{_fmt_sci(row['worst_min_rdm_eigenvalue']):>10}"
            )
        lines.append("-" * len(header))
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    print(text, end="")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Problem 8: PSD-Cone Matrix-Geometric Plaquette GBP Benchmark"
    )
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument(
        "--scale",
        choices=("local", "triton", "frontier", "paper_stats"),
        default="local",
        help="Benchmark scale (local, triton, frontier, or paper_stats)",
    )
    parser.add_argument(
        "--suite-group",
        choices=("all", "exact", "frontier", "frontier2d", "frontier3d"),
        default="all",
        help="Sub-suite selector when --scale paper_stats is used",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("lab/artifacts/p08-psd-quantum-gbp"),
        help="Output artifact directory",
    )
    args = parser.parse_args()
    run_benchmark(
        seed=args.seed,
        scale=args.scale,
        out_dir=args.out,
        suite_group=args.suite_group,
    )


if __name__ == "__main__":
    main()
