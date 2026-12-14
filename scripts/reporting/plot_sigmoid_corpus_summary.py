#!/usr/bin/env python3
"""Generate corpus-wide summary plot across all 96 bird species for Multi-Query Sigmoid."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger

NAVY = "#1B365D"


def _fmt_p(p: float) -> str:
    return f"p = {p:.2e} ***" if p < 1e-3 else (f"p = {p:.4f} *" if p < 0.05 else f"p = {p:.3f} (n.s.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    debug_active = is_debug_mode(args.debug)
    base = resolve_output_dir("embeddings_baseline", args.out_dir, debug=debug_active)
    logger = setup_logger("plot_sigmoid_corpus_summary", debug=debug_active)

    euc = pd.read_csv(base / "sigmoid_euclidean_multiq_best" / "sigmoid_summary.csv")
    cos = pd.read_csv(base / "sigmoid_cosine_similarity_multiq_best" / "sigmoid_summary.csv")
    df = pd.concat([euc, cos], ignore_index=True)
    n_sp = int(cos["species"].nunique())

    piv_pr = df.pivot(index="species", columns=["protocol", "version"], values="test_pr_auc")
    piv_f1 = df.pivot(index="species", columns=["protocol", "version"], values="test_f1_p80")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=210)
    fig.patch.set_facecolor("white")

    # Panel A: Box + Strip of PR-AUC across 4 conditions
    order_cols = [
        ("euclidean", "v2", "Euclidean (min)\nBirdNET v2.4", "#64748B"),
        ("euclidean", "v3", "Euclidean (min)\nBirdNET v3.0", "#94A3B8"),
        ("cosine_similarity", "v2", "Cosine (max)\nBirdNET v2.4", "#2B6CB0"),
        ("cosine_similarity", "v3", "Cosine (max)\nBirdNET v3.0", "#1F8A70"),
    ]
    rng = np.random.default_rng(42)
    for ax_idx, (piv, title_lbl, y_lbl) in enumerate([
        (piv_pr, f"A. Held-Out Test PR-AUC ({n_sp} Bird Species)", "Test PR-AUC (30% Held-Out)"),
        (piv_f1, f"B. Calibrated F1 @ p* = 0.80 ({n_sp} Bird Species)", "Test F1 Score @ Sigmoid p* = 0.80"),
    ]):
        ax = axes[ax_idx]
        vals_list = [piv[(p, v)].to_numpy() for p, v, _, _ in order_cols]
        bp = ax.boxplot(vals_list, positions=range(4), widths=0.46, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#111111", lw=2.0))
        for patch, (_, _, _, colr), arr in zip(bp["boxes"], order_cols, vals_list):
            patch.set_facecolor(colr)
            patch.set_alpha(0.35)
            patch.set_edgecolor(colr)
            patch.set_linewidth(1.5)
        for i, ((_, _, _, colr), arr) in enumerate(zip(order_cols, vals_list)):
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(arr)), arr, s=14, color=colr, alpha=0.65, edgecolors="none")
            ax.text(i, -0.09, f"mean={arr.mean():.3f}\nmed={np.median(arr):.3f}",
                    ha="center", va="top", fontsize=7.6, fontweight="bold", color=NAVY)

        # Significance brackets
        _, p_v3_proto = stats.wilcoxon(vals_list[3], vals_list[1])
        _, p_cos_ver = stats.wilcoxon(vals_list[3], vals_list[2])
        ax.plot([1, 1, 3, 3], [1.03, 1.06, 1.06, 1.03], color="#111111", lw=1.1)
        ax.text(2.0, 1.065, f"v3 Cosine vs Euc: {_fmt_p(p_v3_proto)}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.plot([2, 2, 3, 3], [1.12, 1.145, 1.145, 1.12], color="#1F8A70", lw=1.1)
        ax.text(2.5, 1.15, f"v3 vs v2 (Cosine): {_fmt_p(p_cos_ver)}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1F8A70")

        ax.set_xticks(range(4))
        ax.set_xticklabels([lbl for _, _, lbl, _ in order_cols], fontsize=8.2, fontweight="bold")
        ax.set_ylim(-0.18, 1.22)
        ax.set_ylabel(y_lbl, fontsize=9.2, fontweight="bold", color=NAVY)
        ax.set_title(title_lbl, fontsize=10.2, fontweight="bold", color=NAVY)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel C: Paired Per-Species Scatter (BirdNET v3.0: Cosine vs Euclidean PR-AUC)
    ax3 = axes[2]
    x_euc = piv_pr[("euclidean", "v3")].to_numpy()
    y_cos = piv_pr[("cosine_similarity", "v3")].to_numpy()
    wins = int((y_cos > x_euc + 1e-6).sum())
    losses = int((x_euc > y_cos + 1e-6).sum())
    ax3.plot([0, 1], [0, 1], ls="--", color="#64748B", lw=1.3, label="y = x (Equal PR-AUC)")
    ax3.scatter(x_euc, y_cos, s=30, color="#1F8A70", alpha=0.78, edgecolors="#111111", lw=0.5,
                label=f"Cosine > Euclidean: {wins}/{n_sp} species")
    ax3.set_xlim(-0.02, 1.03)
    ax3.set_ylim(-0.02, 1.03)
    ax3.set_xlabel("BirdNET v3.0 — Euclidean (min) PR-AUC", fontsize=9.2, fontweight="bold", color=NAVY)
    ax3.set_ylabel("BirdNET v3.0 — Cosine (max) PR-AUC", fontsize=9.2, fontweight="bold", color=NAVY)
    ax3.set_title(f"C. Per-Species Head-to-Head in v3.0 ({wins} vs {losses})", fontsize=10.2, fontweight="bold", color=NAVY)
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white")

    fig.suptitle(
        f"Multi-Query Sigmoid Calibration Across {n_sp} Bird Species (50,251-Clip Corpus, 30% Held-Out Test)",
        fontsize=12.4, fontweight="bold", color=NAVY, y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.14, wspace=0.22)
    out_png = base / "sigmoid_96species_summary.png"
    fig.savefig(out_png, dpi=210)
    plt.close(fig)
    logger.info("Saved 96-species summary plot to %s", out_png)


if __name__ == "__main__":
    main()
