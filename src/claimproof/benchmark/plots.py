"""Publication-ready matplotlib figures for SilentSQL-AgentBench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def generate_all_figures(summary: dict[str, Any], output_dir: str | Path = "paper/figures") -> list[str]:
    """Generate all 3 publication-ready PDF + PNG figures from benchmark summary.json."""
    _configure_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    methods_data = summary["methods"]

    # ------------------------------------------------------------------
    # Figure 1: Baseline Comparison (Catch Rate vs False-Alarm Rate & F1)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    method_order = ["ExecutionOnly", "OutputSanity", "StaticSQLAST", "ClaimProofFull"]
    labels = ["Execution\nOnly", "Output\nSanity", "Static SQL\nAST Linter", "ClaimProof\n(Full)"]
    catch_rates = [methods_data[m]["silent_error_catch_rate"] * 100.0 for m in method_order]
    far_rates = [methods_data[m]["false_alarm_rate"] * 100.0 for m in method_order]
    f1_scores = [methods_data[m]["f1"] * 100.0 for m in method_order]

    x = np.arange(len(method_order))
    w = 0.26
    b1 = ax.bar(x - w, catch_rates, width=w, label="Silent-Error Catch Rate (TPR %)", color="#1f77b4")
    b2 = ax.bar(x, far_rates, width=w, label="False-Alarm Rate (FPR %, lower is better)", color="#d62728")
    b3 = ax.bar(x + w, f1_scores, width=w, label="F1 Score (%)", color="#2ca02c")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 115)
    ax.set_title("SilentSQL-AgentBench (n=240): Baselines vs. ClaimProof")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    for ext in ("pdf", "png"):
        p = out / f"fig1_baseline_comparison.{ext}"
        fig.savefig(p)
        generated.append(str(p))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Per-Hazard Catch Rate & Certificate-Guided Self-Correction
    # ------------------------------------------------------------------
    per_cat = summary["per_category"]
    cat_order = [
        ("join_fanout", "Join\nFan-Out"),
        ("null_attrition", "Null\nAttrition"),
        ("scd2_leakage", "SCD2\nLeakage"),
        ("duplicate_keys", "Duplicate\nKeys"),
        ("grain_mismatch", "Grain\nMismatch"),
        ("filter_sensitivity", "Filter\nSensitivity"),
        ("multi_hazard_hybrid", "Compound &\nHybrid ETL"),
    ]
    cat_labels = [lbl for _, lbl in cat_order]
    cat_catch = [per_cat[k]["catch_rate"] * 100.0 for k, _ in cat_order]
    cat_repair_after = [per_cat[k]["repair_exact_match_after"] * 100.0 for k, _ in cat_order]
    cat_unguided_after = [per_cat[k]["unguided_exact_match_after"] * 100.0 for k, _ in cat_order]

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    x = np.arange(len(cat_order))
    w = 0.25
    b1 = ax.bar(x - w - 0.02, cat_catch, width=w, label="ClaimProof Catch Rate (%)", color="#1f77b4")
    b2 = ax.bar(x, cat_repair_after, width=w, label="Post-Repair Exact Match (ClaimProof-Guided %)", color="#2ca02c")
    b3 = ax.bar(x + w + 0.02, cat_unguided_after, width=w, label="Post-Retry Exact Match (Unguided Baseline %)", color="#ff7f0e")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 116)
    ax.set_title("Per-Hazard Silent-Error Catch Rate & Certificate-Guided Self-Correction", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, framealpha=0.95)

    for ext in ("pdf", "png"):
        p = out / f"fig2_per_hazard_breakdown.{ext}"
        fig.savefig(p)
        generated.append(str(p))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Ablation Study (F1 & Catch Rate) + Latency Overhead
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    abl_order = [
        ("ClaimProofFull", "ClaimProof\n(Full)"),
        ("ClaimProof_NoMultiStepGraph", "No Multi-Step\nGraph"),
        ("ClaimProof_NoCounterfactual", "No Counter-\nfactual"),
        ("ClaimProof_NoRuntimeProfiling", "No Runtime\nProfiling"),
    ]
    abl_labels = [lbl for _, lbl in abl_order]
    abl_f1 = [methods_data[k]["f1"] * 100.0 for k, _ in abl_order]
    abl_tpr = [methods_data[k]["silent_error_catch_rate"] * 100.0 for k, _ in abl_order]

    x = np.arange(len(abl_order))
    w = 0.34
    r1 = ax1.bar(x - w / 2, abl_tpr, width=w, label="Catch Rate (%)", color="#1f77b4")
    r2 = ax1.bar(x + w / 2, abl_f1, width=w, label="F1 Score (%)", color="#2ca02c")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(abl_labels)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 115)
    ax1.set_title("(a) Ablation Study on SilentSQL-AgentBench")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel (b): Latency overhead (Median, Mean, P95 ms)
    raw_lat = methods_data["ExecutionOnly"]["latency_ms"]
    cp_lat = methods_data["ClaimProofFull"]["latency_ms"]
    stat_names = ["Median", "Mean", "P95"]
    raw_vals = [raw_lat["median"], raw_lat["mean"], raw_lat["p95"]]
    cp_vals = [cp_lat["median"], cp_lat["mean"], cp_lat["p95"]]

    xl = np.arange(len(stat_names))
    wl = 0.34
    l1 = ax2.bar(xl - wl / 2, raw_vals, width=wl, label="Raw DuckDB", color="#7f7f7f")
    l2 = ax2.bar(xl + wl / 2, cp_vals, width=wl, label="ClaimProof (Full)", color="#9467bd")
    for bars in (l1, l2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.set_xticks(xl)
    ax2.set_xticklabels(stat_names)
    ax2.set_ylabel("Latency (ms)")
    ax2.set_ylim(0, max(cp_vals) * 1.25 + 1.0)
    ax2.set_title("(b) End-to-End Execution Latency (ms)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = out / f"fig3_ablation_and_overhead.{ext}"
        fig.savefig(p)
        generated.append(str(p))
    plt.close(fig)

    return generated
