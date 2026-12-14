#!/usr/bin/env python3
"""Plot ground-truth evaluation figures for the Sigmoid embedding experiment (v2 vs v3).

Reads saved predictions & model parameters from `outputs/embeddings_baseline/sigmoid/`
and produces three publication-ready figures per target species:
  1. `<species>_1_hist_and_sigmoid_v2_vs_v3.png`
     - Row 1: Confusion-colored distance histogram (TP / FP / FN / TN, symlog y-axis so rare
              TP/FP/FN bars and large TN background counts are both clearly visible)
     - Row 2: Paper Fig. 2B Sigmoid curve + 30% Test points + empirical binned precision + p*=0.80, 0.95 lines
  2. `<species>_2_pr_and_threshold_sweep_v2_vs_v3.png`
     - Panel A: Paper Fig. 6C Precision-Recall curve (v2 vs v3 head-to-head + p*=0.80, 0.95 operating points)
     - Panel B & C: Precision(d), Recall(d), and F1(d) threshold sweeps for v2 and v3
  3. `<species>_3_violin_and_confounders_v2_vs_v3.png`
     - Row 1: Paper Fig. 6A Violin + jitter separation (Target Class 1 vs Top-200 Closest Class 0 Confounders)
     - Row 2: Top-10 non-target species among the 100 closest false look-alikes (FP vs rejected TN)

Run:
    /home/amir/envs/bn24/bin/python scripts/reporting/plot_sigmoid_evaluation.py
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.sigmoid_calibrator import best_f1_sweep, compute_pr_curve_and_ap
from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger

NAVY = "#1B365D"
COLOR_V2 = "#2B6CB0"
COLOR_V3 = "#1F8A70"
COL_TP = "#1F8A70"   # Teal/Green
COL_FP = "#D62728"   # Red
COL_FN = "#E69F00"   # Amber/Orange
COL_TN = "#94A3B8"   # Slate Gray


def pretty_species(folder: str) -> str:
    special = {
        "white_throated_kingfisher_halcyon_smyrnensis": "White-throated Kingfisher (Halcyon smyrnensis)",
        "eurasian_wren_troglodytes_troglodytes": "Wren Folder (Troglodytes / Nannus hiemalis audio)",
        "Great reed warbler_Acrocephalus arundinaceus": "Great Reed Warbler",
        "great_reed_warbler_acrocephalus_arundinaceus": "Great Reed Warbler",
        "short_toed_snake_eagle Circaetus_gallicus": "Short-toed Snake-Eagle",
        "white spectacled_bulbul_pycnonotus_xanthopygos": "White-spectacled Bulbul",
        "eurasian_sparrowhawk Accipiter_nisus": "Eurasian Sparrowhawk",
        "balkan_(eastern_bonelli_s)_warbler_phylloscopus_orientalis": "Eastern Bonelli's Warbler",
        "hooded_crow_corvus_corone_cornix": "Hooded Crow",
        "cetti_s_warbler_cettia_cetti": "Cetti's Warbler",
        "human_speech_human_vocal": "Human Speech",
        "nothing_nothing_nothing_nothing": "Nothing (Noise)",
        "natural_noise_natural_noise": "Natural Noise",
        "anthropogenic_noise_anthropogenic_noise": "Anthropogenic Noise",
    }
    if folder in special:
        return special[folder]
    toks = folder.strip().split("_")
    common = toks[:-2] if len(toks) > 2 else toks
    return " ".join(w.capitalize() for w in common)


def _query_subtitle(meta_info: dict) -> str:
    n_refs = int(meta_info.get("n_reference_files", 1))
    agg = meta_info.get("aggregate", "single")
    if n_refs <= 1:
        return "N=1 Reference Query"
    return f"N={n_refs} Reference Queries (agg={agg})"


def _file_prefix(sp: str, proto: str, q_tag: str) -> str:
    proto_part = "" if proto == "euclidean" else f"__{proto}"
    return f"{sp}{proto_part}{q_tag}"


def _pretty_proto(proto: str) -> str:
    return proto.replace("_", " ").title()


def _draw_cutoff_lines(ax, meta_info: dict, *, compact: bool = False):
    thrs = meta_info["thresholds"]
    sym = "s*" if bool(meta_info.get("higher_is_better")) else "d*"
    styles = [
        ("0.95", "#1D4ED8", "-", "p*=0.95"),
        ("0.8", "#DC2626", "--", "p*=0.80"),
        ("0.80", "#DC2626", "--", "p*=0.80"),
    ]
    seen = set()
    for key, col, ls, lbl in styles:
        if key not in thrs or lbl in seen:
            continue
        seen.add(lbl)
        t = thrs[key]
        if t["reachable"] and t["cutoff"] is not None:
            c = float(t["cutoff"])
            txt = (
                f"{lbl} ({sym}={c:.3f})"
                if compact
                else f"{lbl}: {sym}={c:.3f} (P={t['test_precision'] or 0:.2f}, R={t['test_recall']:.2f})"
            )
            ax.axvline(c, color=col, linestyle=ls, lw=1.6, zorder=6, label=txt)


def plot_figure1_hist_and_sigmoid(sp: str, proto: str, data_by_v: dict, plots_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=190)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(42)

    for col_idx, v in enumerate(("v2", "v3")):
        info = data_by_v[v]["meta"]
        df = data_by_v[v]["test"]
        scores = df["score"].to_numpy(dtype=float)
        y_true = df["y_true"].to_numpy(dtype=int)
        hib = bool(info["higher_is_better"])
        sym = "s*" if hib else "d*"
        svar = "s" if hib else "d"
        p_label = _pretty_proto(proto)

        # Choose active threshold for TP/FP/FN/TN coloring (prefer p*=0.80 if reachable, else oracle best-F1 cutoff)
        t80 = info["thresholds"].get("0.8") or info["thresholds"].get("0.80")
        if t80 and t80["reachable"] and t80["cutoff"] is not None:
            active_cut = float(t80["cutoff"])
            cut_label = f"p*=0.80 cutoff ({sym}={active_cut:.3f})"
        else:
            active_cut = float(info["test_oracle_best_cutoff"])
            cut_label = f"Best-F1 cutoff ({sym}={active_cut:.3f}; p*=0.80 unreachable)"

        pred_mask = (scores >= active_cut) if hib else (scores <= active_cut)
        tp_s = scores[(y_true == 1) & pred_mask]
        fp_s = scores[(y_true == 0) & pred_mask]
        fn_s = scores[(y_true == 1) & (~pred_mask)]
        tn_s = scores[(y_true == 0) & (~pred_mask)]

        # Polarity-aware x-range: never clip positive matches!
        if not hib:
            x_lo = max(0.0, float(np.min(scores)) * 0.92)
            x_hi = float(np.percentile(scores, 99.5))
        else:
            x_lo = float(np.percentile(scores, 0.5))
            x_hi = min(1.01, max(float(np.max(scores)) + 0.02, 1.0))
        bins = np.linspace(x_lo, x_hi, 46)

        # ---- Top Row: Confusion-Colored Histogram (TP / FP / FN / TN) ----
        ax_h = axes[0, col_idx]
        ax_h.hist(
            [tn_s, fn_s, fp_s, tp_s],
            bins=bins,
            stacked=True,
            color=[COL_TN, COL_FN, COL_FP, COL_TP],
            alpha=0.88,
            edgecolor="white",
            linewidth=0.35,
            label=[
                f"TN ({len(tn_s):,})",
                f"FN ({len(fn_s)})",
                f"FP ({len(fp_s)})",
                f"TP ({len(tp_s)})",
            ],
        )
        ax_h.set_yscale("symlog", linthresh=10.0)
        y_top = ax_h.get_ylim()[1]
        ax_h.set_ylim(0, y_top * 2.2)
        _draw_cutoff_lines(ax_h, info)
        v_title = "BirdNET v2.4.0 (1,024-D)" if v == "v2" else "BirdNET v3.0 ONNX (1,280-D)"
        ax_h.set_title(f"{v_title}\nTest Score Histogram Colored at {cut_label}",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_h.set_xlabel(f"{p_label} Score", fontsize=9.0)
        ax_h.set_ylabel("Clip Count (symlog scale, linear ≤ 10)", fontsize=8.8)
        ax_h.set_xlim(x_lo, x_hi)
        ax_h.grid(True, linestyle=":", alpha=0.5)
        ax_h.spines["top"].set_visible(False)
        ax_h.spines["right"].set_visible(False)
        cut_rel = (active_cut - x_lo) / max(x_hi - x_lo, 1e-9)
        if hib:
            hist_leg_loc = "upper left" if cut_rel > 0.52 else "upper right"
        else:
            hist_leg_loc = "upper right" if cut_rel < 0.36 else "upper left"
        leg_h = ax_h.legend(loc=hist_leg_loc, fontsize=7.3, frameon=True, facecolor="white", framealpha=0.94)
        leg_h.set_zorder(10)

        # ---- Bottom Row: Paper Fig. 2B Sigmoid Fit + Empirical Calibration ----
        ax_s = axes[1, col_idx]
        xs = np.linspace(x_lo, x_hi, 400)
        ys_curve = expit(float(info["beta_0"]) + float(info["beta_1"]) * xs)

        # Jittered binary ground truth dots (subsample TN for clean visual rendering)
        pos_s = scores[y_true == 1]
        neg_s = scores[y_true == 0]
        neg_sub = neg_s if len(neg_s) <= 2500 else rng.choice(neg_s, size=2500, replace=False)

        ax_s.scatter(neg_sub, rng.uniform(-0.025, 0.025, size=len(neg_sub)),
                     s=10, color="#64748B", alpha=0.22, edgecolors="none", label="Test Class 0 (y=0)")
        ax_s.scatter(pos_s, 1.0 + rng.uniform(-0.025, 0.025, size=len(pos_s)),
                     s=18, color=COLOR_V2 if v == "v2" else COLOR_V3, alpha=0.65, edgecolors="none",
                     label=f"Test Class 1 (y=1, n={len(pos_s)})")

        ax_s.plot(xs, ys_curve, color="#111111", lw=2.2, label=f"70%-Train Sigmoid P(y=1 | {svar})", zorder=5)

        # Empirical binned test precision across transition zone
        if not hib:
            cal_bins = np.linspace(float(np.min(pos_s)), float(np.percentile(pos_s, 98)) * 1.15, 9)
        else:
            lo_b = max(x_lo, float(np.percentile(pos_s, 2)) - 0.15 * (x_hi - x_lo))
            cal_bins = np.linspace(lo_b, float(np.max(pos_s)) + 1e-6, 9)
        bin_x, bin_p = [], []
        for b0, b1 in zip(cal_bins[:-1], cal_bins[1:]):
            m = (scores >= b0) & (scores < b1)
            if m.sum() >= 5:
                bin_x.append(0.5 * (b0 + b1))
                bin_p.append(float(y_true[m].mean()))
        if bin_x:
            ax_s.scatter(bin_x, bin_p, marker="D", s=34, facecolor="#F59E0B", edgecolor="#111111",
                         lw=0.8, zorder=7, label="Empirical Test Bin P(y=1)")

        for key, col, ls, lbl in [("0.95", "#1D4ED8", "-", "p*=0.95"), ("0.8", "#DC2626", "--", "p*=0.80"), ("0.80", "#DC2626", "--", "p*=0.80")]:
            if key in info["thresholds"]:
                t = info["thresholds"][key]
                if t["reachable"] and t["cutoff"] is not None:
                    c = float(t["cutoff"])
                    p_val = float(key)
                    ax_s.plot([c, c], [0.0, p_val], color=col, linestyle=ls, lw=1.7, zorder=6)
                    ax_s.plot([x_lo, c], [p_val, p_val], color=col, linestyle=":", lw=1.1, alpha=0.7)
                elif key in ("0.95", "0.8"):
                    txt_x, ha_dir = (0.02, "left") if hib else (0.98, "right")
                    ax_s.text(txt_x, 0.55 if key == "0.95" else 0.46,
                              f"{lbl}: unreachable (max P={info['max_prob_at_origin']:.2f})",
                              transform=ax_s.transAxes, ha=ha_dir, fontsize=7.5, color=col,
                              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.85))

        ax_s.set_xlim(x_lo, x_hi)
        ax_s.set_ylim(-0.06, 1.08)
        ax_s.set_xlabel(f"{p_label} Score", fontsize=9.0)
        ax_s.set_ylabel(f"Predicted Probability P(y = 1 | {svar})", fontsize=8.8)
        ax_s.set_title(f"Paper Fig. 2B — Fitted Sigmoid vs. 30% Test Ground Truth ({v})",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_s.grid(True, linestyle=":", alpha=0.5)
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)
        ax_s.legend(loc="center left" if hib else "center right", fontsize=7.3, frameon=True, facecolor="white")

    q_info = data_by_v["v2"]["meta"]
    q_sub = _query_subtitle(q_info)
    prefix = _file_prefix(sp, proto, q_info.get("query_tag", ""))
    fig.suptitle(
        f"Sigmoid Calibration & Ground-Truth Distributions — {pretty_species(sp)} [{q_sub}]",
        fontsize=12.4, fontweight="bold", color=NAVY, y=0.985,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.07, hspace=0.32, wspace=0.18)
    out_p = plots_dir / f"{prefix}_1_hist_and_sigmoid_v2_vs_v3.png"
    fig.savefig(out_p, dpi=190)
    plt.close(fig)
    return out_p


def plot_figure2_pr_and_sweep(sp: str, proto: str, data_by_v: dict, plots_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=190)
    fig.patch.set_facecolor("white")

    # Panel A: Paper Fig. 6C Precision-Recall Curve (v2 vs v3)
    ax_pr = axes[0]
    for v, col, label_v in [("v2", COLOR_V2, "BirdNET v2.4.0"), ("v3", COLOR_V3, "BirdNET v3.0 ONNX")]:
        info = data_by_v[v]["meta"]
        df = data_by_v[v]["test"]
        s = df["score"].to_numpy(dtype=float)
        y = df["y_true"].to_numpy(dtype=int)
        rec, prec, ap = compute_pr_curve_and_ap(s, y, higher_is_better=bool(info["higher_is_better"]))
        ax_pr.plot(rec, prec, color=col, lw=2.2, label=f"{label_v} (PR-AUC = {ap:.3f})")

        # Mark p*=0.95 (star) and p*=0.80 (circle) operating points
        for key, marker, sz, mlabel in [("0.95", "*", 110, "p*=0.95"), ("0.8", "o", 52, "p*=0.80"), ("0.80", "o", 52, "p*=0.80")]:
            if key in info["thresholds"]:
                t = info["thresholds"][key]
                if t["reachable"] and t["test_precision"] is not None:
                    ax_pr.scatter([t["test_recall"]], [t["test_precision"]], marker=marker, s=sz,
                                  color=col, edgecolors="#111111", lw=0.9, zorder=6)
                    break_dup = True

    # Dummy legend entries for markers
    ax_pr.scatter([], [], marker="*", s=95, color="#555555", edgecolors="#111111", label="Sigmoid p* = 0.95 cutoff")
    ax_pr.scatter([], [], marker="o", s=45, color="#555555", edgecolors="#111111", label="Sigmoid p* = 0.80 cutoff")
    ax_pr.set_xlim(-0.02, 1.03)
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.set_xlabel("Recall (30% Held-Out Test)", fontsize=9.2, fontweight="bold")
    ax_pr.set_ylabel("Precision (30% Held-Out Test)", fontsize=9.2, fontweight="bold")
    ax_pr.set_title("Paper Fig. 6C — Precision–Recall (v2 vs. v3)", fontsize=10.2, fontweight="bold", color=NAVY)
    ax_pr.grid(True, linestyle=":", alpha=0.55)
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)
    ax_pr.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white")

    # Panels B & C: Precision / Recall / F1 vs Distance Sweep
    for idx, (v, v_title) in enumerate([("v2", "BirdNET v2.4.0"), ("v3", "BirdNET v3.0 ONNX")], start=1):
        ax = axes[idx]
        info = data_by_v[v]["meta"]
        df = data_by_v[v]["test"]
        s = df["score"].to_numpy(dtype=float)
        y = df["y_true"].to_numpy(dtype=int)
        hib = bool(info["higher_is_better"])
        thrs, prec, rec, f1, best_f1, best_t = best_f1_sweep(s, y, higher_is_better=hib)

        # Restrict sweep plot x-range to informative region around Class 1
        pos_s = s[y == 1]
        if not hib:
            x_max = float(np.percentile(pos_s, 99)) * 1.45
            x_min = max(0.0, float(np.min(s)) * 0.9)
        else:
            x_max = min(1.005, float(np.max(s)) + 0.015)
            x_min = max(float(np.percentile(s, 0.5)), float(np.percentile(pos_s, 1)) - 0.25)
        mask = (thrs >= x_min) & (thrs <= x_max)

        ax.plot(thrs[mask], prec[mask], color="#2B6CB0", lw=1.8, label="Precision")
        ax.plot(thrs[mask], rec[mask], color="#1F8A70", lw=1.8, label="Recall")
        ax.plot(thrs[mask], f1[mask], color="#7C3AED", lw=2.0, label=f"F1 (max={best_f1:.2f} @ {best_t:.3f})")
        ax.axvline(best_t, color="#7C3AED", ls=":", lw=1.3)
        _draw_cutoff_lines(ax, info, compact=True)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel(f"{_pretty_proto(proto)} Cutoff", fontsize=9.2, fontweight="bold")
        ax.set_title(f"{v_title} — Threshold Sweep", fontsize=10.2, fontweight="bold", color=NAVY)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="center left" if hib else "center right", fontsize=7.2, frameon=True, facecolor="white")

    q_info = data_by_v["v2"]["meta"]
    q_sub = _query_subtitle(q_info)
    prefix = _file_prefix(sp, proto, q_info.get("query_tag", ""))
    fig.suptitle(f"Precision–Recall & Threshold Trade-Offs — {pretty_species(sp)} [{q_sub}]",
                 fontsize=12.2, fontweight="bold", color=NAVY, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.14, wspace=0.20)
    out_p = plots_dir / f"{prefix}_2_pr_and_threshold_sweep_v2_vs_v3.png"
    fig.savefig(out_p, dpi=190)
    plt.close(fig)
    return out_p


def plot_figure3_violin_and_confounders(sp: str, proto: str, data_by_v: dict, plots_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=190)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(7)

    for col_idx, (v, v_title, v_col) in enumerate([
        ("v2", "BirdNET v2.4.0 (1,024-D)", COLOR_V2),
        ("v3", "BirdNET v3.0 ONNX (1,280-D)", COLOR_V3),
    ]):
        info = data_by_v[v]["meta"]
        df = data_by_v[v]["test"]
        hib = bool(info["higher_is_better"])

        pos_df = df[df["y_true"] == 1]
        neg_df = df[df["y_true"] == 0].sort_values("score", ascending=not hib)
        closest_neg = neg_df.head(200)

        # ---- Top Row: Paper Fig. 6A Violin + Jitter (Closest 200 Class 0 vs Class 1) ----
        ax_v = axes[0, col_idx]
        d0 = closest_neg["score"].to_numpy(dtype=float)
        d1 = pos_df["score"].to_numpy(dtype=float)

        parts = ax_v.violinplot([d0, d1], positions=[0, 1], widths=0.55, showextrema=False)
        for pc, c in zip(parts["bodies"], [COL_FP, v_col]):
            pc.set_facecolor(c)
            pc.set_edgecolor("#222222")
            pc.set_alpha(0.35)

        ax_v.scatter(0 + rng.uniform(-0.13, 0.13, size=len(d0)), d0, s=14, color=COL_FP, alpha=0.65, edgecolors="none")
        ax_v.scatter(1 + rng.uniform(-0.13, 0.13, size=len(d1)), d1, s=16, color=v_col, alpha=0.75, edgecolors="none")

        sym = "s*" if hib else "d*"
        for key, col, ls, lbl in [("0.95", "#1D4ED8", "-", "p*=0.95"), ("0.8", "#DC2626", "--", "p*=0.80"), ("0.80", "#DC2626", "--", "p*=0.80")]:
            if key in info["thresholds"] and info["thresholds"][key]["reachable"]:
                c = float(info["thresholds"][key]["cutoff"])
                ax_v.axhline(c, color=col, ls=ls, lw=1.5, label=f"{lbl} ({sym}={c:.3f})")

        if not hib:
            ax_v.invert_yaxis()  # Matches Paper Fig. 6A (closer to reference = higher up!)
        ax_v.set_xticks([0, 1])
        ax_v.set_xticklabels(["Closest 200 Class 0\n(Hardest Look-Alikes)", f"All Test Class 1\n(n = {len(d1)})"],
                             fontsize=8.8, fontweight="bold")
        ax_v.set_ylabel(f"{_pretty_proto(proto)} Score (closer = higher up)", fontsize=8.8)
        ax_v.set_title(f"{v_title}\nPaper Fig. 6A — Separation vs. Closest Non-Targets",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_v.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax_v.spines["top"].set_visible(False)
        ax_v.spines["right"].set_visible(False)
        if ax_v.get_legend_handles_labels()[0]:
            ax_v.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")

        # ---- Bottom Row: Top-10 Confounder Species in Top-100 Closest Non-Targets ----
        ax_c = axes[1, col_idx]
        top100_neg = neg_df.head(100).copy()
        top100_neg["species_clean"] = top100_neg["species"].map(pretty_species)
        fp_col = "pred_p80" if "pred_p80" in top100_neg.columns else None
        grp = top100_neg.groupby("species_clean").agg(
            total=("file", "count"),
            fp_count=(fp_col, "sum") if fp_col else ("file", lambda s: 0),
        ).sort_values("total", ascending=True).tail(10)

        y_idx = np.arange(len(grp))
        tn_part = grp["total"].to_numpy() - grp["fp_count"].to_numpy()
        fp_part = grp["fp_count"].to_numpy()

        rej_lbl = "Rejected < p*=0.80 (Close TN)" if hib else "Rejected > p*=0.80 (Close TN)"
        ax_c.barh(y_idx, fp_part, color=COL_FP, alpha=0.88, height=0.68, label="Crossed p*=0.80 (FP)")
        ax_c.barh(y_idx, tn_part, left=fp_part, color=COL_TN, alpha=0.85, height=0.68, label=rej_lbl)
        ax_c.set_yticks(y_idx)
        ax_c.set_yticklabels([str(s)[:28] for s in grp.index], fontsize=7.8)
        ax_c.set_xlabel("Clips Among Top-100 Closest Non-Targets (30% Test)", fontsize=8.8)
        ax_c.set_title(f"Top Acoustic Look-Alike Species in {v} Embedding Space",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_c.set_xlim(0, max(12, int(grp["total"].max()) + 4))
        for yi, tot, fpc in zip(y_idx, grp["total"], grp["fp_count"]):
            txt = f"{tot} ({fpc} FP)" if fpc > 0 else f"{tot}"
            ax_c.text(tot + 0.3, yi, txt, va="center", fontsize=7.5, color="#222222")
        ax_c.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        ax_c.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    q_info = data_by_v["v2"]["meta"]
    q_sub = _query_subtitle(q_info)
    prefix = _file_prefix(sp, proto, q_info.get("query_tag", ""))
    fig.suptitle(f"Embedding Separation & Closest Confounder Species — {pretty_species(sp)} [{q_sub}]",
                 fontsize=12.4, fontweight="bold", color=NAVY, y=0.985)
    fig.subplots_adjust(left=0.20, right=0.97, top=0.90, bottom=0.07, hspace=0.34, wspace=0.34)
    out_p = plots_dir / f"{prefix}_3_violin_and_confounders_v2_vs_v3.png"
    fig.savefig(out_p, dpi=190)
    plt.close(fig)
    return out_p


def _fmt_thr_summary(meta_info: dict, key: str, sym: str) -> str:
    t = meta_info["thresholds"].get(key)
    if not t or not t["reachable"] or t["cutoff"] is None:
        return f"לא בר־השגה (`max P = {meta_info['max_prob_at_origin']:.2f}`)"
    prec = t["test_precision"] if t["test_precision"] is not None else float("nan")
    return (
        f"`{sym} = {float(t['cutoff']):.3f}` | "
        f"`P = {prec:.3f}`, `R = {t['test_recall']:.3f}`, `F1 = {t['test_f1']:.3f}` "
        f"(`TP={t['test_tp']}`, `FP={t['test_fp']}`, `FN={t['test_fn']}`, `TN={t['test_tn']:,}`)"
    )


def _top_confounders_inline(df: pd.DataFrame, hib: bool, k: int = 5) -> str:
    neg_df = df[df["y_true"] == 0].sort_values("score", ascending=not hib).head(100).copy()
    neg_df["species_clean"] = neg_df["species"].map(pretty_species)
    grp = neg_df.groupby("species_clean")["file"].count().sort_values(ascending=False).head(k)
    return ", ".join(f"**{name}** (`{cnt}`)" for name, cnt in grp.items())


def write_plots_readme(
    sp: str,
    proto: str,
    data_by_v: dict,
    plots_dir: Path,
    p1: Path,
    p2: Path,
    p3: Path,
) -> Path:
    """Write a comprehensive Hebrew RTL/LTR visual guide (`README.md`) inside `<species>/plots/`."""
    m2 = data_by_v["v2"]["meta"]
    m3 = data_by_v["v3"]["meta"]
    df2 = data_by_v["v2"]["test"]
    df3 = data_by_v["v3"]["test"]

    hib = bool(m2["higher_is_better"])
    sym = "s*" if hib else "d*"
    svar = "s" if hib else "d"
    p_pretty = _pretty_proto(proto)
    n_pos = int((df2["y_true"] == 1).sum())
    n_neg_v2 = int((df2["y_true"] == 0).sum())
    n_neg_v3 = int((df3["y_true"] == 0).sum())
    refs_str = "; ".join(m2.get("reference_files", [m2.get("reference_file", "")]))
    n_refs = int(m2.get("n_reference_files", 1))
    agg_mode = m2.get("aggregate", "single")

    if hib:
        polarity_line = (
            f"במדד **`{p_pretty}`** (`higher_is_better=True`), ערך **גדול יותר** (קרוב ל־`1.0`) משמעו דומה/קרוב יותר לקטע הייחוס: "
            f"קטעי המטרה (`TP`) נמצאים **מימין**, ועקומת ה־`Sigmoid` עולה משמאל לימין ($\\beta_1 > 0$)."
        )
    else:
        polarity_line = (
            f"במדד **`{p_pretty}`** (`higher_is_better=False`), ערך **קטן יותר** (קרוב ל־`0.0`) משמעו קרוב יותר לקטע הייחוס: "
            f"קטעי המטרה (`TP`) נמצאים **משמאל**, ועקומת ה־`Sigmoid` יורדת משמאל לימין ($\\beta_1 < 0$)."
        )

    top_conf_v2 = _top_confounders_inline(df2, hib)
    top_conf_v3 = _top_confounders_inline(df3, hib)

    t80_v3 = m3["thresholds"].get("0.8") or m3["thresholds"].get("0.80")
    ex_cut_v3 = f"{float(t80_v3['cutoff']):.3f}" if (t80_v3 and t80_v3["reachable"] and t80_v3["cutoff"] is not None) else "N/A"

    content = f"""<div dir="rtl">

# מדריך קריאה והסבר מפורט לגרפים — {pretty_species(sp)}

- **תיקיית מין**: `{sp}`
- **מדד מרחק/דמיון (`Protocol`)**: `{proto}` (`{p_pretty}`)
- **קטעי ייחוס (`N = {n_refs}`, `aggregate = {agg_mode}`)**: `{refs_str}`
- **גודל סט הבדיקה המוחזק בצד (`30% Held-Out Test`)**: `{n_pos}` קטעי מטרה חיוביים (`y = 1`) מול `{n_neg_v2:,}` (`v2`) / `{n_neg_v3:,}` (`v3`) קטעים שליליים (`y = 0`), ללא זליגת הקלטות (`Zero Recording Leakage`).
- **כיווניות הציר האופקי**: {polarity_line}

---

## טבלת סיכום תוצאות לריצה זו (`v2` מול `v3`)

- **BirdNET v2.4.0 (`1,024`-D)**:
  - פרמטרי `Sigmoid` שנלמדו מ־`70%` אימון: `beta_0 = {m2['beta_0']:.3f}`, `beta_1 = {m2['beta_1']:.3f}`
  - איכות דירוג כללית (`30% Test`): `PR-AUC = {m2['test_pr_auc']:.3f}`, `ROC-AUC = {m2['test_roc_auc']:.3f}`, `Oracle Best-F1 = {m2['test_oracle_best_f1']:.3f}` (`@ {m2['test_oracle_best_cutoff']:.3f}`)
  - נקודת עבודה `p* = 0.80`: {_fmt_thr_summary(m2, '0.8', sym)}
  - נקודת עבודה `p* = 0.95`: {_fmt_thr_summary(m2, '0.95', sym)}
- **BirdNET v3.0 ONNX (`1,280`-D)**:
  - פרמטרי `Sigmoid` שנלמדו מ־`70%` אימון: `beta_0 = {m3['beta_0']:.3f}`, `beta_1 = {m3['beta_1']:.3f}`
  - איכות דירוג כללית (`30% Test`): `PR-AUC = {m3['test_pr_auc']:.3f}`, `ROC-AUC = {m3['test_roc_auc']:.3f}`, `Oracle Best-F1 = {m3['test_oracle_best_f1']:.3f}` (`@ {m3['test_oracle_best_cutoff']:.3f}`)
  - נקודת עבודה `p* = 0.80`: {_fmt_thr_summary(m3, '0.8', sym)}
  - נקודת עבודה `p* = 0.95`: {_fmt_thr_summary(m3, '0.95', sym)}

---

## גרף 1: היסטוגרמת ציונים (`TP / FP / FN / TN`) וכיול `Sigmoid` (`Paper Fig. 2B`)

![גרף 1 — היסטוגרמה וכיול Sigmoid](./{p1.name})

### א. שורה עליונה — היסטוגרמת ציונים צבועה לפי תוויות האמת בסט הבדיקה
- **למה הציר האנכי בסקאלת `symlog` (`linear <= 10`)**: מאחר שמספר הקטעים השליליים גדול פי יותר מ־`100` ממספר החיוביים, ציר ליניארי רגיל היה מוחק לחלוטין את עמודות המטרה. הסקאלה **ליניארית בטווח `0–10`** (כדי שאפילו שגיאת `FP` בודדת תיראה בבירור) ו**לוגריתמית מעל `10`** (כדי להציג במקביל את אלפי קטעי הרקע האפורים `TN`).
- **משמעות הצבעים (לפי חיתוך ב־`p* = 0.80`)**:
  - **טורקיז (`TP`)**: קטעי מטרה אמיתיים שעברו את הסף וזוהו בהצלחה.
  - **אדום (`FP`)**: קטעים ממינים אחרים או מרעש שחצו בטעות את הסף (אזעקות שווא).
  - **כתום (`FN`)**: קטעי מטרה אמיתיים שנשארו בצד הלא־נכון של הסף והוחמצו (לרוב סוגי קריאות משניים או הקלטות חלשות/מרוחקות).
  - **אפור (`TN`)**: קטעי רקע ומינים אחרים שנדחו נכון.

### ב. שורה תחתונה — איך נוצרים העקומה השחורה, קווי הסף והיהלומים הכתומים (`Paper Fig. 2B`)?
1. **העקומה השחורה (`70%-Train Sigmoid`)**:
   - מאומנת **אך ורק על `70%` סט האימון** באמצעות נראות מקסימלית (`Unregularized Logistic Regression` עם אופטימיזציית `BFGS`) לפי המשוואה:

$$P(y = 1 \\mid {svar}) = \\frac{{1}}{{1 + e^{{-(\\beta_0 + \\beta_1 {svar})}}}}$$

   - בציור הגרף דוגמים `400` נקודות רציפות לאורך ציר ה־`x`, מציבים בנוסחה עם ה־`beta_0` וה־`beta_1` שנלמדו באימון, ומחברים לקו שחור חלק — **מבלי להשתמש כלל בנתוני `30%` סט הבדיקה**.
2. **קווי הסף הכחולים (`p* = 0.95`) והאדומים (`p* = 0.80`)**:
   - הופכים מתמטית את משוואת ה־`Sigmoid` כדי למצוא באיזה ציון `{sym}` העקומה מגיעה להסתברות היעד `p*`:

$${svar}^* = \\frac{{\\ln\\!\\left(\\frac{{p^*}}{{1 - p^*}}\\right) - \\beta_0}}{{\\beta_1}}$$

   - לדוגמה, במודל `v3` בריצה זו (`beta_0 = {m3['beta_0']:.3f}`, `beta_1 = {m3['beta_1']:.3f}`), עבור `p* = 0.80` מתקבל סף החיתוך `{sym} = {ex_cut_v3}`.
   - הקו האופקי המנוקד יוצא מגובה ההסתברות `y = p*` בציר השמאלי עד למפגש עם העקומה השחורה, ומשם יורד קו אנכי אל ציר הציונים בנקודה `x = {sym}`.
3. **היהלומים הכתומים (`Empirical Test Bin P(y=1)`) — מבחן הכיול על סט הבדיקה**:
   - היהלומים בודקים האם ההסתברות שחזתה העקומה השחורה אכן מתקיימת בפועל על נתונים חדשים מתוך `30%` סט הבדיקה:
     1. מחלקים את אזור המעבר בציר ה־`x` ל־`8` תאי רוחב שווים (`bins`).
     2. בכל תא אוספים את כל קטעי **סט הבדיקה** שנפלו בתוכו (מציירים יהלום רק אם נפלו בתא **לפחות `5` קטעים**, למניעת רעש מקרי).
     3. אופקית (`x`), היהלום ממוקם באמצע התא; אנכית (`y`), גובה היהלום הוא השיעור האמפירי האמיתי של קטעי המטרה בתא (`y_true[bin].mean()`): מספר הקטעים החיוביים בתא חלקי סך כל הקטעים בתא.
   - **כיצד מפרשים זאת**: ככל שהיהלומים הכתומים צמודים יותר לעקומה השחורה, המודל **מכויל היטב מחוץ למדגם (`Well-Calibrated`)** ואינו סובל מ־`Overfitting`.
4. **הנקודות ב־`y = 1` וב־`y = 0`**:
   - מייצגות את הקטעים הבודדים בסט הבדיקה (`y = 1` עבור מין המטרה, `y = 0` עבור מינים אחרים), עם הזזה אנכית אקראית זעירה (`Jitter` של `±0.025`) אך ורק כדי שנקודות חופפות לא יסתירו זו את זו.

---

## גרף 2: עקומת דיוק–רגישות (`Paper Fig. 6C`) וסריקת ספים (`Threshold Sweep`)

![גרף 2 — עקומת Precision-Recall וסריקת ספים](./{p2.name})

- **פאנל שמאלי (`Paper Fig. 6C — Precision–Recall`)**:
  - משווה ראש־בראש את `BirdNET v2.4` (כחול, `PR-AUC = {m2['test_pr_auc']:.3f}`) מול `BirdNET v3.0` (ירוק, `PR-AUC = {m3['test_pr_auc']:.3f}`) על פני **כל ערכי הסף האפשריים** ללא תלות בכיול ספציפי.
  - סימני ה**כוכב (`p* = 0.95`)** וה**עיגול (`p* = 0.80`)** מראים היכן נוחתים הספים שנלמדו ב־`70%` האימון על גבי עקומת הבדיקה האמיתית.
- **פאנלים אמצעי וימני (`Threshold Sweep` עבור `v2` ו־`v3`)**:
  - מציגים כיצד `Precision` (כחול), `Recall` (ירוק) ו־`F1` (סגול) משתנים כאשר מזיזים את ערך הסף לאורך הציר האופקי.
  - **הקו הסגול המנוקד** מסמן את הסף שממקסם בדיעבד את ציון ה־`F1` על סט הבדיקה (`Oracle Best-F1`), ומאפשר לראות עד כמה קרובים אליו ספי ה־`Sigmoid` (`p* = 0.80` באדום מקווקו ו־`p* = 0.95` בכחול רציף).

---

## גרף 3: הפרדת התפלגויות (`Violin Plot`, `Paper Fig. 6A`) ומיני הציפורים המבלבלים ביותר (`Confounders`)

![גרף 3 — גרפי כינור ומינים מבלבלים](./{p3.name})

- **שורה עליונה — גרפי כינור (`Paper Fig. 6A`)**:
  - במקום להציג את כל אלפי הקטעים השליליים הקלים, הכינור האדום משמאל מבודד את **`200` השליליים הקרובים/מבלבלים ביותר** בכל סט הבדיקה (`Hardest Look-Alikes`), מול כל `{n_pos}` קטעי הבדיקה של מין המטרה מימין.
  - הציר האנכי מסודר תמיד כך ש**גבוה יותר = קרוב/דומה יותר לקטע הייחוס**. זנב תחתון בכינור של `Class 1` מייצג וריאציות קול אחרות של הציפור (קריאות קצרות/חלשות השונות מקטע הייחוס), וממחיש מדוע שאילתות מרובות (`N > 1`) או מסווג `Linear SVM` יכולים לשפר עוד יותר את ה־`Recall`.
- **שורה תחתונה — `10` המינים השכיחים ביותר מתוך `100` השליליים הקרובים ביותר**:
  - חושף אילו מינים (או סוגי רעש) יושבים הכי קרוב לקטע הייחוס במרחב ה־Embeddings של כל גרסת מודל, והאם מישהו מהם חצה את סף `p* = 0.80` והפך ל־`FP` (חלק אדום בעמודה) או נדחה בהצלחה כ־`Close TN` (חלק אפור בעמודה):
    - **המבלבלים המובילים ב־`v2`**: {top_conf_v2}.
    - **המבלבלים המובילים ב־`v3`**: {top_conf_v3}.

</div>
"""
    readme_path = plots_dir / "README.md"
    readme_path.write_text(content, encoding="utf-8")
    return readme_path


def _render_experiment_dir(
    sig_dir: Path,
    meta_json_override: str | None,
    species_filter: set[str] | None,
    skip_existing: bool,
    logger,
) -> None:
    # Support pointing --sig-dir directly at either <exp_dir> or <exp_dir>/<species>
    direct_species_dir = (sig_dir / "predictions").is_dir() and (sig_dir / "summary.csv").exists()
    base_exp_dir = sig_dir.parent if direct_species_dir else sig_dir

    meta_path = Path(meta_json_override) if meta_json_override else (sig_dir / "models_metadata.json")
    if not meta_path.is_absolute() and not meta_path.exists():
        meta_path = sig_dir / meta_path
    with open(meta_path, "r", encoding="utf-8") as f:
        models_meta = json.load(f)

    grouped: dict[tuple[str, str, str], dict] = {}
    for key, info in models_meta.items():
        sp, proto, v = info["species"], info["protocol"], info["version"]
        if species_filter and sp not in species_filter:
            continue
        q_tag = info.get("query_tag", "")
        rel_test = info.get("test_csv_relpath")
        if rel_test and (base_exp_dir / rel_test).exists():
            test_csv_path = base_exp_dir / rel_test
        elif (base_exp_dir / sp / "predictions" / f"{key}_test.csv").exists():
            test_csv_path = base_exp_dir / sp / "predictions" / f"{key}_test.csv"
        else:
            test_csv_path = sig_dir / "predictions" / f"{key}_test.csv"

        grouped.setdefault((sp, proto, q_tag), {})[v] = {"meta": info, "test_path": test_csv_path}

    for idx, ((sp, proto, q_tag), raw_by_v) in enumerate(grouped.items(), start=1):
        if "v2" not in raw_by_v or "v3" not in raw_by_v:
            continue
        sp_plots_dir = base_exp_dir / sp / "plots"
        if skip_existing and sp_plots_dir.is_dir() and len(list(sp_plots_dir.glob("*.png"))) >= 3 and (sp_plots_dir / "README.md").exists():
            continue
        sp_plots_dir.mkdir(parents=True, exist_ok=True)
        data_by_v = {
            v: {"meta": item["meta"], "test": pd.read_csv(item["test_path"])}
            for v, item in raw_by_v.items()
        }
        p1 = plot_figure1_hist_and_sigmoid(sp, proto, data_by_v, sp_plots_dir)
        p2 = plot_figure2_pr_and_sweep(sp, proto, data_by_v, sp_plots_dir)
        p3 = plot_figure3_violin_and_confounders(sp, proto, data_by_v, sp_plots_dir)
        readme_md = write_plots_readme(sp, proto, data_by_v, sp_plots_dir, p1, p2, p3)
        logger.info("[%s | %s] (%d/%d) Saved 3 evaluation plots + guide",
                    base_exp_dir.name, sp, idx, len(grouped))
        del data_by_v
        if idx % 15 == 0:
            plt.close("all")
            gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig-dir", default=None,
                    help="Specific test directory (or <test_dir>/<species>). "
                         "If omitted, plots all sigmoid_* directories under --out-dir.")
    ap.add_argument("--out-dir", default=None,
                    help="Base output directory (default: outputs/embeddings_baseline, "
                         "or outputs/debug/embeddings_baseline when running in debug mode)")
    ap.add_argument("--species", nargs="+", default=None,
                    help="Optional species folder name(s) to plot selectively")
    ap.add_argument("--meta-json", default=None,
                    help="Optional specific metadata JSON filename/path (defaults to models_metadata.json)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip species folders that already have all 3 PNG plots and README.md")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    debug_active = is_debug_mode(args.debug)
    out_base = resolve_output_dir("embeddings_baseline", args.out_dir, debug=debug_active)
    logger = setup_logger("plot_sigmoid_evaluation", debug=debug_active)
    if debug_active:
        logger.info("[DEBUG MODE ACTIVE] Using debug experiment directory: %s", args.sig_dir or out_base)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CCCCCC"})

    if args.sig_dir:
        exp_dirs = [Path(args.sig_dir)]
    else:
        exp_dirs = sorted(p for p in out_base.glob("sigmoid_*") if (p / "models_metadata.json").exists())

    if not exp_dirs:
        raise FileNotFoundError("No Sigmoid experiment directories with models_metadata.json found to plot.")

    sp_filter = set(args.species) if args.species else None
    for d in exp_dirs:
        _render_experiment_dir(d, args.meta_json, sp_filter, args.skip_existing, logger)


if __name__ == "__main__":
    main()
