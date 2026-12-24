"""Generate publication-quality figures for Paper 1 (PSD-GBP) from benchmark JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
EXACT_JSON = REPO_ROOT / "data" / "exact_2d_896.json"
F2D_JSON = REPO_ROOT / "data" / "frontier_2d_10x10_288.json"
F3D_JSON = REPO_ROOT / "data" / "frontier_3d_4x4x4_192.json"
FIG_DIR = Path(__file__).resolve().parent / "figures"

# Display labels (clean, human-readable, no internal code tags)
DISPLAY_NAMES = {
    "Simple-BP": "Tree BP",
    "Scalar-GBP": "Scalar GBP",
    "PSD-GBP": "PSD-GBP",
    "PSD-GBP+Loop": r"PSD-GBP ($3\times 3$ Loop)",
}

# Okabe-Ito colorblind-safe palette
COLORS = {
    "Simple-BP": "#0072B2",
    "Scalar-GBP": "#D55E00",
    "PSD-GBP": "#009E73",
    "PSD-GBP+Loop": "#CC79A7",
}
MARKERS = {
    "Simple-BP": "o",
    "Scalar-GBP": "X",
    "PSD-GBP": "s",
    "PSD-GBP+Loop": "^",
}
LINESTYLES = {
    "Simple-BP": "--",
    "Scalar-GBP": ":",
    "PSD-GBP": "-",
    "PSD-GBP+Loop": "-.",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
            "mathtext.fontset": "cm",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def _instance_metric_stats(
    instances: list[dict[str, Any]],
    suite: str,
    method: str,
    metric: str,
) -> tuple[float, float, float, int, int]:
    """Return (median, q25, q75, valid_count, n_total) for valid instances."""
    vals: list[float] = []
    n_total = 0
    for inst in instances:
        if inst["suite"] != suite:
            continue
        n_total += 1
        m = inst["methods"][method]
        if m.get("valid", False):
            v = m.get(metric)
            if v is not None and np.isfinite(v):
                vals.append(float(v))
    if not vals:
        return (float("nan"), float("nan"), float("nan"), 0, n_total)
    arr = np.asarray(vals, dtype=float)
    return (
        float(np.median(arr)),
        float(np.percentile(arr, 25)),
        float(np.percentile(arr, 75)),
        len(vals),
        n_total,
    )


def make_fig1_exact_2d_scaling(exact_data: dict[str, Any]) -> None:
    """2x2 panel: exact-verified 4x4 (chi=2) and 3x4 (chi=3) logZ error and RDM trace distance."""
    instances = exact_data["instances"]
    alphas = [0.0, 0.2, 0.5, 1.0]
    x_pos = np.arange(len(alphas), dtype=float)
    x_labels = [f"{a:.1f}" for a in alphas]
    methods = ["Simple-BP", "Scalar-GBP", "PSD-GBP", "PSD-GBP+Loop"]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), sharex=True)
    configs = [
        (0, "4x4_chi2", r"$4 \times 4$ PEPS ($\chi = 2$, $N = 64$/point)"),
        (1, "3x4_chi3", r"$3 \times 4$ PEPS ($\chi = 3$, $N = 64$/point)"),
    ]
    metrics = [
        (0, "rel_log_norm_error", r"Relative $|\Delta \log Z| / |\log Z|$"),
        (1, "mean_trace_distance", r"Mean 1-Site RDM Trace Distance"),
    ]

    offsets = {
        "Simple-BP": -0.09,
        "Scalar-GBP": -0.03,
        "PSD-GBP": 0.03,
        "PSD-GBP+Loop": 0.09,
    }

    for row_idx, prefix, row_title in configs:
        for col_idx, metric_key, ylabel in metrics:
            ax = axes[row_idx, col_idx]
            for method in methods:
                xs: list[float] = []
                meds: list[float] = []
                lows: list[float] = []
                highs: list[float] = []
                fail_xs: list[float] = []
                partial_notes: list[tuple[float, float, str]] = []

                for i, alpha in enumerate(alphas):
                    suite = f"{prefix}_alpha{alpha:.1f}"
                    med, q25, q75, n_valid, n_tot = _instance_metric_stats(
                        instances, suite, method, metric_key
                    )
                    xi = x_pos[i] + offsets[method]
                    xs.append(xi)
                    if n_valid == 0:
                        fail_xs.append(xi)
                        meds.append(float("nan"))
                        lows.append(float("nan"))
                        highs.append(float("nan"))
                    else:
                        meds.append(med)
                        lows.append(max(med - q25, 0.0))
                        highs.append(max(q75 - med, 0.0))
                        if method == "Scalar-GBP" and n_valid < n_tot:
                            partial_notes.append((xi, med, f"{n_valid}/{n_tot}"))

                if any(np.isfinite(meds)):
                    ax.errorbar(
                        xs,
                        meds,
                        yerr=[lows, highs],
                        color=COLORS[method],
                        marker=MARKERS[method],
                        linestyle=LINESTYLES[method],
                        linewidth=1.7,
                        markersize=5.8,
                        capsize=3.0,
                        label=DISPLAY_NAMES[method] if (row_idx == 0 and col_idx == 0) else None,
                        zorder=4 if "PSD" in method else 3,
                    )

                for xi, yi, note in partial_notes:
                    y_mult = 0.09 if col_idx == 0 else 0.22
                    ax.annotate(
                        f"valid {note}",
                        xy=(xi, yi),
                        xytext=(xi + 0.12, yi * y_mult),
                        fontsize=7.6,
                        color=COLORS["Scalar-GBP"],
                        fontweight="bold",
                        bbox={
                            "boxstyle": "round,pad=0.14",
                            "facecolor": "white",
                            "edgecolor": "none",
                            "alpha": 0.85,
                        },
                        arrowprops={"arrowstyle": "->", "color": COLORS["Scalar-GBP"], "lw": 0.8},
                    )

                if fail_xs:
                    for fx in fail_xs:
                        ax.axvline(
                            fx,
                            color=COLORS["Scalar-GBP"],
                            linestyle=":",
                            alpha=0.35,
                            linewidth=1.0,
                            zorder=1,
                        )

            ax.set_yscale("log")
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin * 0.45, ymax * 5.0)
            new_ymax = ax.get_ylim()[1]

            fail_x = x_pos[2] + offsets["Scalar-GBP"]
            ax.scatter(
                [fail_x],
                [new_ymax * 0.42],
                color=COLORS["Scalar-GBP"],
                marker="X",
                s=72,
                zorder=6,
            )
            ax.text(
                fail_x + 0.08,
                new_ymax * 0.42,
                "Scalar GBP\n0/64 FAIL",
                color=COLORS["Scalar-GBP"],
                fontsize=7.6,
                fontweight="bold",
                va="center",
                ha="left",
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "#FFF5F0",
                    "edgecolor": COLORS["Scalar-GBP"],
                    "lw": 0.7,
                },
            )

            panel_letter = chr(ord("a") + row_idx * 2 + col_idx)
            ax.set_title(f"({panel_letter}) {row_title}", loc="left", pad=6)
            ax.set_ylabel(ylabel)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels)
            if row_idx == 1:
                ax.set_xlabel(r"Negative-entry fraction $\alpha$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    _save_fig(fig, "fig1_exact_2d_scaling")


def make_fig2_frontier_10x10_3d(
    f2d_data: dict[str, Any],
    f3d_data: dict[str, Any],
) -> None:
    """3-panel frontier figure: 6-point 10x10 chi=3 curve, signed convergence, 3D 4x4x4 min eig."""
    f2d_sum = f2d_data["summary"]
    f2d_inst = f2d_data["instances"]
    f3d_sum = f3d_data["summary"]
    f3d_inst = f3d_data["instances"]

    fig, axes = plt.subplots(
        1, 3, figsize=(12.2, 4.0), gridspec_kw={"width_ratios": [1.18, 1.12, 0.95]}
    )

    # Panel (a): Full 6-point 10x10 chi=3 accuracy curve vs canonical bMPS (chi_env=96)
    ax0 = axes[0]
    alphas_2d = [0.0, 0.2, 0.35, 0.5, 0.65, 1.0]
    suite_keys_2d = [
        "10x10_chi3_alpha0.0",
        "10x10_chi3_alpha0.2",
        "10x10_chi3_alpha0.35",
        "10x10_chi3_alpha0.5",
        "10x10_chi3_alpha0.65",
        "10x10_chi3_alpha1.0",
    ]
    methods_2d = ["Simple-BP", "Scalar-GBP", "PSD-GBP"]

    # Shade Tindall et al. 0.34 <= alpha <= 0.66 standard GBP collapse band
    ax0.axvspan(0.34, 0.66, color="#FCE8DF", alpha=0.65, zorder=0)
    ax0.text(
        0.50,
        1.4e-2,
        "Standard GBP\ncollapse band\n" + r"($0.34 \leq \alpha \leq 0.66$)",
        fontsize=7.3,
        color="#A83200",
        ha="center",
        va="top",
        style="italic",
    )

    x_offsets = {"Simple-BP": -0.012, "Scalar-GBP": 0.0, "PSD-GBP": 0.012}
    for method in methods_2d:
        xs: list[float] = []
        meds: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for alpha, skey in zip(alphas_2d, suite_keys_2d, strict=True):
            med, q25, q75, n_valid, _ = _instance_metric_stats(
                f2d_inst, skey, method, "rel_log_norm_error"
            )
            xi = alpha + x_offsets[method]
            if n_valid > 0 and np.isfinite(med):
                xs.append(xi)
                meds.append(med)
                lows.append(max(med - q25, 0.0))
                highs.append(max(q75 - med, 0.0))
            else:
                xs.append(xi)
                meds.append(float("nan"))
                lows.append(float("nan"))
                highs.append(float("nan"))

        ax0.errorbar(
            xs,
            meds,
            yerr=[lows, highs],
            color=COLORS[method],
            marker=MARKERS[method],
            linestyle=LINESTYLES[method],
            linewidth=1.7,
            markersize=5.6,
            capsize=2.6,
            label=DISPLAY_NAMES[method],
            zorder=4 if method == "PSD-GBP" else 3,
        )

    # Mark Scalar GBP 0/48 failure across interior alphas (0.2, 0.35, 0.5, 0.65)
    fail_alphas = [0.2, 0.35, 0.5, 0.65]
    ax0.scatter(
        fail_alphas,
        [2.2e-8] * len(fail_alphas),
        color=COLORS["Scalar-GBP"],
        marker="X",
        s=52,
        zorder=5,
    )
    ax0.text(
        0.43,
        4.2e-8,
        "Scalar GBP: 0/48 FAIL",
        color=COLORS["Scalar-GBP"],
        fontsize=7.3,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.16",
            "facecolor": "#FFF5F0",
            "edgecolor": COLORS["Scalar-GBP"],
            "lw": 0.6,
        },
    )

    # Annotate 16x-18x PSD-GBP gain inside collapse band
    s_05 = f2d_sum["10x10_chi3_alpha0.5"]["methods"]
    y_psd_05 = s_05["PSD-GBP"]["median_rel_log_norm_error"]
    ax0.annotate(
        r"$16\times$–$18\times$" + "\nlower err",
        xy=(0.512, y_psd_05),
        xytext=(0.50, 9.0e-7),
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["PSD-GBP"],
        ha="center",
        arrowprops={"arrowstyle": "->", "color": COLORS["PSD-GBP"], "lw": 0.9},
    )

    ax0.set_yscale("log")
    ax0.set_ylim(5e-9, 2.2e-2)
    ax0.set_xlim(-0.07, 1.07)
    ax0.set_xticks(alphas_2d)
    ax0.set_xticklabels(["0.0", "0.2", "0.35", "0.5", "0.65", "1.0"])
    ax0.set_xlabel(r"Negative-entry fraction $\alpha$")
    ax0.set_ylabel(r"Median Rel. $|\Delta \log Z| / |\log Z|$ vs bMPS")
    ax0.set_title(r"(a) 2D $10\times 10$ ($\chi=3$, $\chi_{\mathrm{env}}=96$, $N=48$)", loc="left", pad=6)

    # Panel (b): Convergence rate (%) across all 6 signed frontier suites (N=48/suite)
    ax1 = axes[1]
    frontier_signed = [
        (f2d_sum["10x10_chi3_alpha0.2"]["methods"], "2D\n0.2", ("Simple-BP", "Scalar-GBP", "PSD-GBP")),
        (f2d_sum["10x10_chi3_alpha0.35"]["methods"], "2D\n0.35", ("Simple-BP", "Scalar-GBP", "PSD-GBP")),
        (f2d_sum["10x10_chi3_alpha0.5"]["methods"], "2D\n0.5", ("Simple-BP", "Scalar-GBP", "PSD-GBP")),
        (f2d_sum["10x10_chi3_alpha0.65"]["methods"], "2D\n0.65", ("Simple-BP", "Scalar-GBP", "PSD-GBP")),
        (f3d_sum["4x4x4_chi2_alpha0.2"]["methods"], "3D\n0.2", ("Simple-BP-3D", "Scalar-GBP-3D", "PSD-GBP-3D")),
        (f3d_sum["4x4x4_chi2_alpha0.5"]["methods"], "3D\n0.5", ("Simple-BP-3D", "Scalar-GBP-3D", "PSD-GBP-3D")),
    ]
    xb = np.arange(len(frontier_signed), dtype=float)
    bar_w = 0.25
    b_offsets = [-bar_w, 0.0, bar_w]
    base_names = ["Simple-BP", "Scalar-GBP", "PSD-GBP"]

    ax1.axvline(3.5, color="#555555", linestyle="--", linewidth=1.0, zorder=2)
    for m_idx, base_name in enumerate(base_names):
        rates = [
            100.0 * mdict[m_keys[m_idx]]["converged_rate"]
            for mdict, _, m_keys in frontier_signed
        ]
        bars = ax1.bar(
            xb + b_offsets[m_idx],
            rates,
            width=bar_w * 0.88,
            color=COLORS[base_name],
            alpha=0.88,
            edgecolor="black",
            linewidth=0.45,
            zorder=3,
        )
        for bar, r in zip(bars, rates, strict=True):
            if r == 0.0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    3.0,
                    "0%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color=COLORS["Scalar-GBP"],
                )

    ax1.text(1.5, 106.5, r"2D $10\times 10$ ($\chi=3$)", ha="center", fontsize=7.6, fontweight="bold", color="#333333")
    ax1.text(4.5, 106.5, r"3D $4\times 4\times 4$", ha="center", fontsize=7.6, fontweight="bold", color="#333333")
    ax1.set_ylim(0, 118)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([r[1] for r in frontier_signed])
    ax1.set_xlabel(r"Signed Frontier Suite ($\alpha$)")
    ax1.set_ylabel("Convergence Rate (%) [$N=48$/suite]")
    ax1.set_title("(b) Frontier Signed Convergence", loc="left", pad=6)

    # Panel (c): 3D 4x4x4 (chi=2, alpha=0.5, N=48) minimum 1-site RDM eigenvalue scatter
    ax2 = axes[2]
    m3d_list = [
        ("Simple-BP-3D", "Tree BP", "Simple-BP"),
        ("Scalar-GBP-3D", "Scalar GBP", "Scalar-GBP"),
        ("PSD-GBP-3D", "PSD-GBP", "PSD-GBP"),
    ]
    xc = np.arange(len(m3d_list), dtype=float)
    ax2.axhspan(0.0, 10.0, color="#E8F8F0", alpha=0.65, zorder=0)
    ax2.axhspan(-1.5e5, 0.0, color="#FDECEC", alpha=0.65, zorder=0)
    ax2.axhline(0.0, color="#333333", linewidth=1.0, linestyle="-", zorder=2)

    for idx, (m_key, _, base_name) in enumerate(m3d_list):
        eigs = [
            inst["methods"][m_key]["min_rdm_eigenvalue"]
            for inst in f3d_inst
            if inst["suite"] == "4x4x4_chi2_alpha0.5"
        ]
        worst = f3d_sum["4x4x4_chi2_alpha0.5"]["methods"][m_key]["worst_min_rdm_eigenvalue"]
        jitter = np.linspace(-0.16, 0.16, len(eigs))
        ax2.scatter(
            np.full(len(eigs), xc[idx]) + jitter,
            eigs,
            color=COLORS[base_name],
            alpha=0.45,
            s=16,
            zorder=3,
        )
        ax2.scatter(
            [xc[idx]],
            [worst],
            color=COLORS[base_name],
            edgecolor="black",
            linewidth=0.9,
            marker=MARKERS[base_name],
            s=62,
            zorder=5,
        )
        if worst >= 0:
            ax2.text(
                xc[idx],
                0.30,
                f"worst:\n{worst:+.4f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=COLORS[base_name],
            )
        else:
            ax2.text(
                xc[idx] + 0.15,
                worst,
                f"worst:\n{worst:.2e}",
                ha="left",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=COLORS[base_name],
            )

    ax2.set_yscale("symlog", linthresh=1e-2)
    ax2.set_ylim(-1.2e5, 6.0)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([m[1] for m in m3d_list])
    ax2.set_xlabel("Method (3D Cubic Lattice)")
    ax2.set_ylabel(r"Min. 1-Site RDM Eigenvalue $\lambda_{\min}$ (64 sites)")
    ax2.set_title(r"(c) 3D $4\times 4\times 4$ ($\chi=2, \alpha=0.5$, $N=48$)", loc="left", pad=6)
    ax2.text(1.0, 2.2, r"PSD cone ($\lambda_{\min} > 0$)", fontsize=7.5, color="#00664B", ha="center", style="italic")
    ax2.text(0.05, -2.2e3, "Unphysical\n" + r"($\lambda_{\min} < 0$)", fontsize=7.3, color="#A83200", ha="left", style="italic")

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    _save_fig(fig, "fig2_frontier_10x10_3d")


def make_fig3_psd_eigenvalue_spectrum(
    exact_data: dict[str, Any],
    f2d_data: dict[str, Any],
    f3d_data: dict[str, Any],
) -> None:
    """2-panel global audit across all 24 benchmark suites (1,376 total verified instances)."""
    exact_sum = exact_data["summary"]
    f2d_sum = f2d_data["summary"]
    f3d_sum = f3d_data["summary"]

    label_map = {
        "3x3_chi2_alpha0.0": r"$3\times 3$ ($\alpha=0.0$)",
        "3x3_chi2_alpha0.2": r"$3\times 3$ ($\alpha=0.2$)",
        "3x3_chi2_alpha0.5": r"$3\times 3$ ($\alpha=0.5$)",
        "3x3_chi2_alpha1.0": r"$3\times 3$ ($\alpha=1.0$)",
        "4x4_chi2_alpha0.0": r"$4\times 4$ ($\alpha=0.0$)",
        "4x4_chi2_alpha0.2": r"$4\times 4$ ($\alpha=0.2$)",
        "4x4_chi2_alpha0.5": r"$4\times 4$ ($\alpha=0.5$)",
        "4x4_chi2_alpha1.0": r"$4\times 4$ ($\alpha=1.0$)",
        "4x4_chi2_deformed_aklt": r"$4\times 4$ (AKLT)",
        "3x4_chi3_alpha0.0": r"$3\times 4, \chi=3$ ($\alpha=0.0$)",
        "3x4_chi3_alpha0.2": r"$3\times 4, \chi=3$ ($\alpha=0.2$)",
        "3x4_chi3_alpha0.5": r"$3\times 4, \chi=3$ ($\alpha=0.5$)",
        "3x4_chi3_alpha1.0": r"$3\times 4, \chi=3$ ($\alpha=1.0$)",
        "3x4_chi3_deformed_aklt": r"$3\times 4, \chi=3$ (AKLT)",
        "10x10_chi3_alpha0.0": r"$10\times 10$ ($\alpha=0.0$)*",
        "10x10_chi3_alpha0.2": r"$10\times 10$ ($\alpha=0.2$)*",
        "10x10_chi3_alpha0.35": r"$10\times 10$ ($\alpha=0.35$)*",
        "10x10_chi3_alpha0.5": r"$10\times 10$ ($\alpha=0.5$)*",
        "10x10_chi3_alpha0.65": r"$10\times 10$ ($\alpha=0.65$)*",
        "10x10_chi3_alpha1.0": r"$10\times 10$ ($\alpha=1.0$)*",
        "4x4x4_chi2_alpha0.0": r"3D $4^3$ ($\alpha=0.0$)*",
        "4x4x4_chi2_alpha0.2": r"3D $4^3$ ($\alpha=0.2$)*",
        "4x4x4_chi2_alpha0.5": r"3D $4^3$ ($\alpha=0.5$)*",
        "4x4x4_chi2_alpha1.0": r"3D $4^3$ ($\alpha=1.0$)*",
    }

    suite_rows: list[tuple[str, str, dict[str, Any]]] = []
    for k, v in exact_sum.items():
        suite_rows.append((k, label_map[k], v))
    for k, v in f2d_sum.items():
        suite_rows.append((k, label_map[k], v["methods"]))
    for k, v in f3d_sum.items():
        suite_rows.append((k, label_map[k], v["methods"]))

    n_suites = len(suite_rows)
    x = np.arange(n_suites, dtype=float)
    keys = [r[0] for r in suite_rows]
    labels = [r[1] for r in suite_rows]

    def _get(mdict: dict[str, Any], base: str, field: str) -> float:
        if base in mdict:
            return float(mdict[base][field])
        return float(mdict[f"{base}-3D"][field])

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12.0, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    # Top panel: Worst minimum RDM eigenvalue across all 24 suites
    ax_top.axhspan(0.0, 4.0, color="#E8F8F0", alpha=0.55, zorder=0)
    ax_top.axhspan(-2.0e5, 0.0, color="#FDECEC", alpha=0.55, zorder=0)
    ax_top.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax_top.axvline(13.5, color="#555555", linestyle="--", linewidth=1.1, zorder=2)
    ax_top.axvline(19.5, color="#555555", linestyle=":", linewidth=1.0, zorder=2)

    for base in ["Simple-BP", "Scalar-GBP", "PSD-GBP"]:
        ys = [_get(m, base, "worst_min_rdm_eigenvalue") for _, _, m in suite_rows]
        ax_top.plot(
            x,
            ys,
            color=COLORS[base],
            marker=MARKERS[base],
            linestyle=LINESTYLES[base],
            linewidth=1.55,
            markersize=5.4,
            label=DISPLAY_NAMES[base],
            zorder=4 if base == "PSD-GBP" else 3,
        )

    ax_top.set_yscale("symlog", linthresh=1e-4)
    ax_top.set_ylim(-1.6e5, 3.2)
    ax_top.set_ylabel(r"Worst Min. RDM Eigenvalue $\lambda_{\min}$")
    ax_top.set_title(
        "(a) Positivity Preservation Across All 24 Benchmark Suites (1,376 Verified Instances)",
        loc="left",
        pad=6,
    )
    ax_top.text(6.5, 0.65, "Exact-Verified 2D (896 instances)", ha="center", fontsize=8.2, fontweight="bold", color="#333333")
    ax_top.text(16.5, 0.65, "Frontier 2D* (288)", ha="center", fontsize=8.0, fontweight="bold", color="#333333")
    ax_top.text(21.5, 0.65, "3D* (192)", ha="center", fontsize=8.0, fontweight="bold", color="#333333")
    ax_top.text(0.0, -3.5e4, r"Unphysical RDM region ($\lambda_{\min} < 0$)", fontsize=8.1, color="#A83200", style="italic")

    # Annotate three extreme Scalar GBP violations
    aklt_idx = keys.index("4x4_chi2_deformed_aklt")
    aklt_val = _get(suite_rows[aklt_idx][2], "Scalar-GBP", "worst_min_rdm_eigenvalue")
    ax_top.annotate(
        f"{aklt_val:.2e}",
        xy=(aklt_idx, aklt_val),
        xytext=(aklt_idx - 2.4, -3.2e4),
        fontsize=7.4,
        fontweight="bold",
        color=COLORS["Scalar-GBP"],
        arrowprops={"arrowstyle": "->", "color": COLORS["Scalar-GBP"], "lw": 0.8},
    )
    f2_idx = keys.index("10x10_chi3_alpha0.5")
    f2_val = _get(suite_rows[f2_idx][2], "Scalar-GBP", "worst_min_rdm_eigenvalue")
    ax_top.annotate(
        f"{f2_val:.2e}",
        xy=(f2_idx, f2_val),
        xytext=(f2_idx - 2.3, -4.5e4),
        fontsize=7.4,
        fontweight="bold",
        color=COLORS["Scalar-GBP"],
        arrowprops={"arrowstyle": "->", "color": COLORS["Scalar-GBP"], "lw": 0.8},
    )
    d3_idx = keys.index("4x4x4_chi2_alpha0.5")
    d3_val = _get(suite_rows[d3_idx][2], "Scalar-GBP", "worst_min_rdm_eigenvalue")
    ax_top.annotate(
        f"{d3_val:.2e}",
        xy=(d3_idx, d3_val),
        xytext=(d3_idx - 3.3, -6.5e4),
        fontsize=7.4,
        fontweight="bold",
        color=COLORS["Scalar-GBP"],
        arrowprops={"arrowstyle": "->", "color": COLORS["Scalar-GBP"], "lw": 0.8},
    )

    # Bottom panel: Convergence rate (%) across all 24 suites
    ax_bot.axvline(13.5, color="#555555", linestyle="--", linewidth=1.1, zorder=2)
    ax_bot.axvline(19.5, color="#555555", linestyle=":", linewidth=1.0, zorder=2)
    bar_w = 0.26
    for idx, base in enumerate(["Simple-BP", "Scalar-GBP", "PSD-GBP"]):
        rates = [100.0 * _get(m, base, "converged_rate") for _, _, m in suite_rows]
        ax_bot.bar(
            x + (idx - 1) * bar_w,
            rates,
            width=bar_w * 0.9,
            color=COLORS[base],
            alpha=0.88,
            edgecolor="black",
            linewidth=0.35,
            zorder=3,
        )

    ax_bot.set_ylim(0, 114)
    ax_bot.set_ylabel("Convergence Rate (%)")
    ax_bot.set_title("(b) Fixed-Point Convergence Rate Across All 24 Suites (1,376/1,376 for PSD-GBP)", loc="left", pad=6)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.8)
    ax_bot.set_xlim(-0.7, n_suites - 0.3)

    handles, leg_labels = ax_top.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    _save_fig(fig, "fig3_psd_eigenvalue_spectrum")


def main() -> None:
    _configure_style()
    exact_data = _load_json(EXACT_JSON)
    f2d_data = _load_json(F2D_JSON)
    f3d_data = _load_json(F3D_JSON)
    make_fig1_exact_2d_scaling(exact_data)
    make_fig2_frontier_10x10_3d(f2d_data, f3d_data)
    make_fig3_psd_eigenvalue_spectrum(exact_data, f2d_data, f3d_data)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
