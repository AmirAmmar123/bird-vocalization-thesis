#!/usr/bin/env python3
"""Generate BirdNET v2 vs v3 accuracy plots + paired statistical tests (test3).

Missing-label handling:
  - Folders lacking a label in v2 and/or v3 (in_v2_labels == False or in_v3_labels == False)
    are EXCLUDED from the paired box plot and significance tests (so the box plot evaluates
    pure classification accuracy on the 99 shared-vocabulary species).
  - On species_accuracies_v2_vs_v3.png, all 107 executed folders are shown, and missing-label
    0% entries (and their y-axis labels) are highlighted in RED.

Outputs in outputs/birds_to_begin_with/test3/comparison/:
  - boxplot_v2_vs_v3.png           : Paired box plots (shared vocabulary, n=99) with Wilcoxon p-values
  - species_accuracies_v2_vs_v3.png: All 107 executed folders in two colors (v2 blue, v3 teal, missing red)
"""
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from src.utils.logger import setup_logger

logger = setup_logger("plot_v2_v3_accuracies")
COMP_DIR = os.path.join(REPO_ROOT, "outputs", "birds_to_begin_with", "test3", "comparison")
SPECIES_CSV = os.path.join(COMP_DIR, "comparison_per_species.csv")

OUT_BOX = os.path.join(COMP_DIR, "boxplot_v2_vs_v3.png")
OUT_ALL = os.path.join(COMP_DIR, "species_accuracies_v2_vs_v3.png")

COLOR_V2 = "#2B6CB0"       # Blue
COLOR_V3 = "#1F8A70"       # Teal/Green (distinct from both blue and red)
COLOR_MISSING = "#D62728"  # Red (missing-label 0% entries)
NAVY = "#1B365D"


def fmt_p(p):
    if p < 0.001:
        return f"p = {p:.2e} ***"
    if p < 0.01:
        return f"p = {p:.4f} **"
    if p < 0.05:
        return f"p = {p:.4f} *"
    return f"p = {p:.4f} (n.s.)"


def paired_tests(a, b):
    """Return Wilcoxon signed-rank p-value and paired t-test p-value."""
    diff = b - a
    if np.allclose(diff, 0):
        return 1.0, 1.0
    _, w_p = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    _, t_p = stats.ttest_rel(a, b)
    return float(w_p), float(t_p)


def add_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, c="#333333")
    ax.text((x1 + x2) / 2, y + h + 0.9, text, ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color="#222222")


def pretty_name(folder):
    special = {
        "Great reed warbler_Acrocephalus arundinaceus": "Great Reed Warbler (500)",
        "great_reed_warbler_acrocephalus_arundinaceus": "Great Reed Warbler (39)",
        "short_toed_snake_eagle Circaetus_gallicus": "Short-toed Snake-Eagle",
        "short_toed_snake_eagle Circaetus_gallicus_2": "Short-toed Snake-Eagle (#2)",
        "white spectacled_bulbul_pycnonotus_xanthopygos": "White-spectacled Bulbul",
        "eurasian_sparrowhawk Accipiter_nisus": "Eurasian Sparrowhawk",
        "balkan_(eastern_bonelli_s)_warbler_phylloscopus_orientalis": "Eastern Bonelli's Warbler",
        "human_speech_human_vocal": "Human Speech",
        "canis_aureus_golden_jackal": "Golden Jackal (no v2 label)",
        "pygmy_cormorant_phalacrocorax_pygmeus": "Pygmy Cormorant (no v2 label)",
        "cetti_s_warbler_cettia_cetti": "Cetti's Warbler",
        "savi_s_warbler_locustella_luscinioides": "Savi's Warbler",
        "hooded_crow_corvus_corone_cornix": "Hooded Crow",
        "red_rumped_swallow_hirundo_daurica": "Red-rumped Swallow",
        "short_eared_owl_asio_flammeus": "Short-eared Owl",
        "nothing_nothing_nothing_nothing": "Nothing (no label)",
        "natural_noise_natural_noise": "Natural Noise (no label)",
        "anthropogenic_noise_anthropogenic_noise": "Anthropogenic Noise (no label)",
        "amphibian_amphibian": "Amphibian (no label)",
        "insect_insect": "Insect (no label)",
        "mammal_mammal": "Mammal (no label)",
    }
    if folder in special:
        return special[folder]
    toks = folder.strip().split("_")
    common = toks[:-2] if len(toks) > 2 else toks
    return " ".join(w.capitalize() for w in common)


def main():
    raw = pd.read_csv(SPECIES_CSV)
    sp = raw[raw["species"] != "MACRO MEAN"].copy()
    sp["in_v2_labels"] = sp["in_v2_labels"].astype(str).str.lower().eq("true")
    sp["in_v3_labels"] = sp["in_v3_labels"].astype(str).str.lower().eq("true")
    sp["missing_any_label"] = ~(sp["in_v2_labels"] & sp["in_v3_labels"])

    both = sp[~sp["missing_any_label"]].copy()
    n_excluded = int(sp["missing_any_label"].sum())
    n_miss_both = int((~sp["in_v2_labels"] & ~sp["in_v3_labels"]).sum())
    n_miss_v2_only = int((~sp["in_v2_labels"] & sp["in_v3_labels"]).sum())
    n_miss_v3_only = int((sp["in_v2_labels"] & ~sp["in_v3_labels"]).sum())

    w1, t1 = paired_tests(both["top1_v2"].values, both["top1_v3"].values)
    w5, t5 = paired_tests(both["top5_v2"].values, both["top5_v3"].values)
    st = {
        "n": len(both),
        "files": int(both["files_common"].sum()),
        "t1_v2_mean": both["top1_v2"].mean() * 100,
        "t1_v3_mean": both["top1_v3"].mean() * 100,
        "t1_v2_med": both["top1_v2"].median() * 100,
        "t1_v3_med": both["top1_v3"].median() * 100,
        "t1_w_p": w1,
        "t1_t_p": t1,
        "t5_v2_mean": both["top5_v2"].mean() * 100,
        "t5_v3_mean": both["top5_v3"].mean() * 100,
        "t5_v2_med": both["top5_v2"].median() * 100,
        "t5_v3_med": both["top5_v3"].median() * 100,
        "t5_w_p": w5,
        "t5_t_p": t5,
    }
    logger.info(
        "Shared vocabulary (n=%d, files=%d, excluded=%d: %d missing both, %d missing v2 only, %d missing v3 only):\n"
        "  Top-1: v2=%.2f%% (med %.1f%%) vs v3=%.2f%% (med %.1f%%) | Wilcoxon p=%.4g | t-test p=%.4g\n"
        "  Top-5: v2=%.2f%% (med %.1f%%) vs v3=%.2f%% (med %.1f%%) | Wilcoxon p=%.4g | t-test p=%.4g",
        st["n"], st["files"], n_excluded, n_miss_both, n_miss_v2_only, n_miss_v3_only,
        st["t1_v2_mean"], st["t1_v2_med"], st["t1_v3_mean"], st["t1_v3_med"], w1, t1,
        st["t5_v2_mean"], st["t5_v2_med"], st["t5_v3_mean"], st["t5_v3_med"], w5, t5,
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
    })

    # ==================== FIGURE 1: BOX PLOT (MISSING LABELS EXCLUDED) ====================
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=200)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(42)

    data = [
        both["top1_v2"].values * 100,
        both["top1_v3"].values * 100,
        both["top5_v2"].values * 100,
        both["top5_v3"].values * 100,
    ]
    positions = [1.0, 1.75, 3.15, 3.90]
    cols = [COLOR_V2, COLOR_V3, COLOR_V2, COLOR_V3]

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#111111", markersize=6.0, zorder=5),
        medianprops=dict(color="#111111", linewidth=1.8, zorder=4),
        whiskerprops=dict(color="#555555", linewidth=1.1),
        capprops=dict(color="#555555", linewidth=1.1),
    )
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.72)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(1.0)

    for pos, vals, c in zip(positions, data, cols):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(pos + jitter, vals, color=c, alpha=0.45, s=18, edgecolors="white", lw=0.35, zorder=3)

    add_sig_bracket(ax, 1.0, 1.75, 102.5, 2.2, f"Wilcoxon {fmt_p(st['t1_w_p'])}")
    add_sig_bracket(ax, 3.15, 3.90, 102.5, 2.2, f"Wilcoxon {fmt_p(st['t5_w_p'])}")

    ax.set_xticks([1.375, 3.525])
    ax.set_xticklabels([
        f"Top-1 Accuracy\n(v2: {st['t1_v2_mean']:.1f}% | v3: {st['t1_v3_mean']:.1f}%)",
        f"Top-5 Accuracy\n(v2: {st['t5_v2_mean']:.1f}% | v3: {st['t5_v3_mean']:.1f}%)",
    ], fontsize=9.8, fontweight="bold", color="#222222")
    ax.set_ylabel("Per-Species Accuracy (%)", fontsize=10.5, fontweight="bold", color="#222222")
    ax.set_ylim(-4, 114)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        patches.Patch(facecolor=COLOR_V2, alpha=0.78, edgecolor="#333333", label="BirdNET v2.4.0"),
        patches.Patch(facecolor=COLOR_V3, alpha=0.78, edgecolor="#333333", label="BirdNET v3.0 (ONNX)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
                   markeredgecolor="#111111", markersize=6, label="Mean (◆) / Median (line)"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.95)
    fig.suptitle(
        f"BirdNET v2.4.0 vs. v3.0 Accuracy Distributions (n = {st['n']} Shared-Vocabulary Species)",
        fontsize=12.2, fontweight="bold", color=NAVY, y=0.965,
    )
    fig.text(
        0.5, 0.912,
        f"{st['files']:,} identical audio files  |  Excluded {n_excluded} folders lacking model labels "
        f"({n_miss_both} absent in both, {n_miss_v2_only} absent in v2 only)",
        ha="center", fontsize=8.7, color="#555555",
    )
    fig.text(
        0.5, 0.02,
        f"Paired two-sided Wilcoxon signed-rank test across species. "
        f"Paired t-test: Top-1 p = {st['t1_t_p']:.4f}, Top-5 p = {st['t5_t_p']:.4f}.",
        ha="center", fontsize=8.0, color="#555555",
    )
    fig.subplots_adjust(left=0.10, right=0.96, top=0.86, bottom=0.15)
    fig.savefig(OUT_BOX, dpi=200)
    plt.close(fig)
    logger.info("Saved boxplot: %s", OUT_BOX)

    # ==================== FIGURE 2: ALL 107 FOLDERS (MISSING LABELS IN RED) ====================
    # Place missing-label folders grouped at the bottom, sorted by v3 accuracy
    sp_plot = sp.sort_values(
        ["missing_any_label", "top1_v3", "top1_v2"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    n_sp = len(sp_plot)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 19.8), dpi=180, sharey=True)
    fig.patch.set_facecolor("white")
    y = np.arange(n_sp)

    in2 = sp_plot["in_v2_labels"].values
    in3 = sp_plot["in_v3_labels"].values
    miss_any = sp_plot["missing_any_label"].values

    for ax, col_v2, col_v3, title in [
        (ax1, "top1_v2", "top1_v3", "Top-1 Accuracy per Species (%)"),
        (ax2, "top5_v2", "top5_v3", "Top-5 Accuracy per Species (%)"),
    ]:
        v2_vals = sp_plot[col_v2].values * 100
        v3_vals = sp_plot[col_v3].values * 100

        # Connecting segments
        for yi, a, b, m in zip(y, v2_vals, v3_vals, miss_any):
            if m:
                if abs(b - a) > 0.1:
                    ax.plot([a, b], [yi, yi], color="#F5B7B1", lw=1.1, ls="--", zorder=1)
            else:
                ax.plot([a, b], [yi, yi], color="#CBD5E1", lw=1.1, zorder=1)

        # Valid-label points (Blue = v2, Teal = v3)
        ax.scatter(v2_vals[in2], y[in2], color=COLOR_V2, s=30, edgecolors="white", lw=0.4, zorder=3)
        ax.scatter(v3_vals[in3], y[in3], color=COLOR_V3, s=30, edgecolors="white", lw=0.4, zorder=4)

        # Missing-label 0% points highlighted in RED with X marker
        miss2 = ~in2
        miss3 = ~in3
        if miss2.any():
            ax.scatter(v2_vals[miss2], y[miss2], color=COLOR_MISSING, marker="X", s=46,
                       edgecolors="white", lw=0.4, zorder=5)
        if miss3.any():
            ax.scatter(v3_vals[miss3], y[miss3], color=COLOR_MISSING, marker="X", s=46,
                       edgecolors="white", lw=0.4, zorder=6)

        # Subtle divider separating the excluded missing-label folders at bottom
        if n_excluded > 0:
            ax.axhline(n_excluded - 0.5, color=COLOR_MISSING, lw=0.9, ls="--", alpha=0.55)

        ax.set_xlim(-4, 104)
        ax.set_xlabel("Accuracy (%)", fontsize=10, fontweight="bold", color="#222222")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
        ax.grid(True, axis="x", linestyle=":", alpha=0.55)
        ax.grid(True, axis="y", linestyle="-", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_yticks(y)
    ax1.set_yticklabels([pretty_name(s) for s in sp_plot["species"]], fontsize=7.6)
    for tick_lbl, is_miss in zip(ax1.get_yticklabels(), miss_any):
        if is_miss:
            tick_lbl.set_color(COLOR_MISSING)
            tick_lbl.set_fontweight("bold")
        else:
            tick_lbl.set_color("#222222")
    ax1.set_ylim(-1.2, n_sp - 0.2)

    handles2 = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_V2, markersize=8,
                   label=f"BirdNET v2.4.0 (Shared 99 Macro Top-1: {st['t1_v2_mean']:.1f}%, Top-5: {st['t5_v2_mean']:.1f}%)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_V3, markersize=8,
                   label=f"BirdNET v3.0 (Shared 99 Macro Top-1: {st['t1_v3_mean']:.1f}%, Top-5: {st['t5_v3_mean']:.1f}%)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=COLOR_MISSING, markersize=8.5,
                   label=f"0% due to missing model label — excluded from box plot ({n_excluded} folders)"),
    ]
    fig.legend(handles=handles2, loc="upper center", bbox_to_anchor=(0.54, 0.968),
               ncol=1, fontsize=9.0, frameon=True, facecolor="white")
    fig.suptitle(
        f"BirdNET v2.4.0 vs. v3.0 Accuracies Across All {n_sp} Evaluated Folders (50,251 Audio Files)",
        fontsize=13.5, fontweight="bold", color=NAVY, y=0.988,
    )
    fig.subplots_adjust(left=0.23, right=0.98, top=0.905, bottom=0.035, wspace=0.06)
    fig.savefig(OUT_ALL, dpi=180)
    plt.close(fig)
    logger.info("Saved per-species plot: %s", OUT_ALL)


if __name__ == "__main__":
    main()
