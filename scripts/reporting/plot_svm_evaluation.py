#!/usr/bin/env python3
"""Plot ground-truth evaluation figures for the Linear SVM embedding classifier (v2 vs v3).

Replicates Allen-Ankins et al. (2025, *Front. Ecol. Evol.* 12:1409407, Case Study 3, Fig. 6B-C)
and overlays the Stage 1 Multi-Query Cosine Sigmoid baseline on the exact same 30% test split:
  1. `<species>__svm_<norm>_1_margin_hist_and_platt_v2_vs_v3.png`
     - Row 1: Confusion-colored SVM margin f(x) = w^T x + b histogram (TP/FP/FN/TN, symlog y-axis)
     - Row 2: Out-of-fold Platt probability calibration curve P(y=1|f(x)) + empirical test bin precision
  2. `<species>__svm_<norm>_2_pr_vs_sigmoid_and_sweep_v2_vs_v3.png`
     - Panel A: Paper Fig. 6C Precision-Recall curve (Linear SVM solid vs. Multi-Query Sigmoid dashed, v2 & v3)
     - Panels B & C: Precision(f), Recall(f), and F1(f) threshold sweeps for v2 and v3
  3. `<species>__svm_<norm>_3_confidence_violin_and_confounders_v2_vs_v3.png`
     - Row 1: Paper Fig. 6B Calibrated `Model confidence` [0, 1] violins (Hardest 200 Class 0 vs. Class 1)
     - Row 2: Top-10 non-target species among the 100 highest-scoring non-target clips (FP vs. Close TN)
"""
from __future__ import annotations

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

from scripts.reporting.plot_sigmoid_evaluation import (
    COL_FN,
    COL_FP,
    COL_TN,
    COL_TP,
    COLOR_V2,
    COLOR_V3,
    NAVY,
    pretty_species,
)
from src.models.sigmoid_calibrator import best_f1_sweep, compute_pr_curve_and_ap
from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger


def _draw_svm_cutoff_lines(ax, meta_info: dict, *, compact: bool = False) -> None:
    thrs = meta_info.get("thresholds", {})
    styles = [
        ("0.95", "#1D4ED8", "-", "p*=0.95"),
        ("0.8", "#DC2626", "--", "p*=0.80"),
        ("0.80", "#DC2626", "--", "p*=0.80"),
        ("0.5", "#D97706", "-.", "p*=0.50"),
        ("0.50", "#D97706", "-.", "p*=0.50"),
    ]
    seen = set()
    for key, col, ls, lbl in styles:
        if key not in thrs or lbl in seen:
            continue
        seen.add(lbl)
        t = thrs[key]
        if t.get("reachable") and t.get("cutoff") is not None:
            c = float(t["cutoff"])
            txt = (
                f"{lbl} (f*={c:.2f})"
                if compact
                else f"{lbl}: f*={c:.2f} (P={t['test_precision'] or 0:.2f}, R={t['test_recall']:.2f})"
            )
            ax.axvline(c, color=col, linestyle=ls, lw=1.55, zorder=6, label=txt)


def _svm_subtitle(meta_info: dict) -> str:
    norm = meta_info.get("feature_norm", "l2").upper()
    c_val = meta_info.get("selected_C", 1.0)
    cw = meta_info.get("class_weight", "none")
    cw_txt = ", balanced" if cw == "balanced" else ""
    return f"Linear SVM (norm={norm}, C={c_val:g}{cw_txt})"


def _load_sigmoid_baseline_for_species(
    sp: str,
    sig_compare_dir: Path | None,
) -> dict[str, dict] | None:
    """Optionally load saved Multi-Query Sigmoid test predictions for head-to-head Paper Fig. 6C overlay."""
    if sig_compare_dir is None or not sig_compare_dir.is_dir():
        return None
    sp_sig_dir = sig_compare_dir / sp
    meta_p = sp_sig_dir / "models_metadata.json"
    if not meta_p.exists():
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        out: dict[str, dict] = {}
        for key, info in meta.items():
            v = info.get("version")
            rel_p = info.get("test_csv_relpath")
            csv_p = (sig_compare_dir / rel_p) if rel_p else (sp_sig_dir / "predictions" / f"{key}_test.csv")
            if v in ("v2", "v3") and csv_p.exists():
                df_s = pd.read_csv(csv_p, usecols=["y_true", "score"])
                rec, prec, ap = compute_pr_curve_and_ap(
                    df_s["score"].to_numpy(dtype=float),
                    df_s["y_true"].to_numpy(dtype=int),
                    higher_is_better=bool(info.get("higher_is_better", True)),
                )
                out[v] = {
                    "rec": rec,
                    "prec": prec,
                    "ap": ap,
                    "protocol": info.get("protocol", "cosine_similarity"),
                    "n_refs": info.get("n_reference_files", 1),
                }
        return out if ("v2" in out and "v3" in out) else None
    except Exception:
        return None


def plot_svm_figure1_hist_and_platt(sp: str, norm_mode: str, data_by_v: dict, plots_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6), dpi=190)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(42)

    for col_idx, v in enumerate(("v2", "v3")):
        info = data_by_v[v]["meta"]
        df = data_by_v[v]["test"]
        margins = df["score"].to_numpy(dtype=float)
        y_true = df["y_true"].to_numpy(dtype=int)

        t80 = info["thresholds"].get("0.8") or info["thresholds"].get("0.80")
        if t80 and t80["reachable"] and t80["cutoff"] is not None:
            active_cut = float(t80["cutoff"])
            cut_label = f"p*=0.80 cutoff (f*={active_cut:.2f})"
        else:
            active_cut = float(info["test_oracle_best_cutoff"])
            cut_label = f"Best-F1 cutoff (f*={active_cut:.2f})"

        pred_mask = margins >= active_cut
        tp_s = margins[(y_true == 1) & pred_mask]
        fp_s = margins[(y_true == 0) & pred_mask]
        fn_s = margins[(y_true == 1) & (~pred_mask)]
        tn_s = margins[(y_true == 0) & (~pred_mask)]

        x_lo = float(min(np.percentile(margins, 0.5), np.min(margins[y_true == 1]) - 0.5))
        x_hi = float(np.max(margins) + 0.35)
        bins = np.linspace(x_lo, x_hi, 46)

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
        ax_h.set_ylim(0, ax_h.get_ylim()[1] * 2.3)
        _draw_svm_cutoff_lines(ax_h, info)
        v_title = "BirdNET v2.4.0 (1,024-D)" if v == "v2" else "BirdNET v3.0 ONNX (1,280-D)"
        ax_h.set_title(f"{v_title}\nTest SVM Margin Histogram Colored at {cut_label}",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_h.set_xlabel("Signed SVM Hyperplane Margin f(x) = w^T x + b", fontsize=9.0)
        ax_h.set_ylabel("Clip Count (symlog scale, linear ≤ 10)", fontsize=8.8)
        ax_h.set_xlim(x_lo, x_hi)
        ax_h.grid(True, linestyle=":", alpha=0.5)
        ax_h.spines["top"].set_visible(False)
        ax_h.spines["right"].set_visible(False)
        cut_rel = (active_cut - x_lo) / max(x_hi - x_lo, 1e-9)
        leg_loc = "upper left" if cut_rel > 0.50 else "upper right"
        ax_h.legend(loc=leg_loc, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94).set_zorder(10)

        # ---- Bottom Row: Out-of-Fold Platt Sigmoid Calibration vs 30% Test ----
        ax_s = axes[1, col_idx]
        xs = np.linspace(x_lo, x_hi, 400)
        ys_curve = expit(float(info["platt_beta_0"]) + float(info["platt_beta_1"]) * xs)

        pos_s = margins[y_true == 1]
        neg_s = margins[y_true == 0]
        neg_sub = neg_s if len(neg_s) <= 2500 else rng.choice(neg_s, size=2500, replace=False)

        ax_s.scatter(neg_sub, rng.uniform(-0.025, 0.025, size=len(neg_sub)),
                     s=10, color="#64748B", alpha=0.22, edgecolors="none", label="Test Class 0 (y=0)")
        ax_s.scatter(pos_s, 1.0 + rng.uniform(-0.025, 0.025, size=len(pos_s)),
                     s=18, color=COLOR_V2 if v == "v2" else COLOR_V3, alpha=0.65, edgecolors="none",
                     label=f"Test Class 1 (y=1, n={len(pos_s)})")
        ax_s.plot(xs, ys_curve, color="#111111", lw=2.2, label="OOF Platt Calibration P(y=1 | f(x))", zorder=5)

        lo_b = max(x_lo, float(np.percentile(pos_s, 2)) - 0.20 * (x_hi - x_lo))
        cal_bins = np.linspace(lo_b, float(np.max(pos_s)) + 1e-6, 9)
        bin_x, bin_p = [], []
        for b0, b1 in zip(cal_bins[:-1], cal_bins[1:]):
            m = (margins >= b0) & (margins < b1)
            if m.sum() >= 5:
                bin_x.append(0.5 * (b0 + b1))
                bin_p.append(float(y_true[m].mean()))
        if bin_x:
            ax_s.scatter(bin_x, bin_p, marker="D", s=34, facecolor="#F59E0B", edgecolor="#111111",
                         lw=0.8, zorder=7, label="Empirical Test Bin P(y=1)")

        for key, col, ls in [("0.95", "#1D4ED8", "-"), ("0.8", "#DC2626", "--"), ("0.80", "#DC2626", "--"), ("0.5", "#D97706", "-."), ("0.50", "#D97706", "-.")]:
            if key in info["thresholds"] and info["thresholds"][key]["reachable"]:
                c = float(info["thresholds"][key]["cutoff"])
                p_val = float(key)
                ax_s.plot([c, c], [0.0, p_val], color=col, linestyle=ls, lw=1.6, zorder=6)
                ax_s.plot([x_lo, c], [p_val, p_val], color=col, linestyle=":", lw=1.0, alpha=0.7)

        ax_s.set_xlim(x_lo, x_hi)
        ax_s.set_ylim(-0.06, 1.08)
        ax_s.set_xlabel("Signed SVM Hyperplane Margin f(x) = w^T x + b", fontsize=9.0)
        ax_s.set_ylabel("Model Confidence P(y = 1 | x)", fontsize=8.8)
        ax_s.set_title(f"Out-of-Fold Platt Calibration vs. 30% Test Ground Truth ({v})",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_s.grid(True, linestyle=":", alpha=0.5)
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)
        ax_s.legend(loc="center left", fontsize=7.3, frameon=True, facecolor="white")

    sub = _svm_subtitle(data_by_v["v2"]["meta"])
    fig.suptitle(
        f"Linear SVM Margin & Platt Confidence Calibration — {pretty_species(sp)} [{sub}]",
        fontsize=12.3, fontweight="bold", color=NAVY, y=0.985,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.07, hspace=0.32, wspace=0.18)
    out_p = plots_dir / f"{sp}__svm_{norm_mode}_1_margin_hist_and_platt_v2_vs_v3.png"
    fig.savefig(out_p, dpi=190)
    plt.close(fig)
    return out_p


def plot_svm_figure2_pr_and_sweep(
    sp: str,
    norm_mode: str,
    data_by_v: dict,
    sig_baseline: dict[str, dict] | None,
    plots_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=190)
    fig.patch.set_facecolor("white")

    # Panel A: Paper Fig. 6C Precision-Recall Curve (Linear SVM vs Multi-Query Sigmoid on identical 30% Test)
    ax_pr = axes[0]
    for v, col, label_v in [("v2", COLOR_V2, "BirdNET v2.4"), ("v3", COLOR_V3, "BirdNET v3.0")]:
        info = data_by_v[v]["meta"]
        df = data_by_v[v]["test"]
        s = df["score"].to_numpy(dtype=float)
        y = df["y_true"].to_numpy(dtype=int)
        rec, prec, ap = compute_pr_curve_and_ap(s, y, higher_is_better=True)
        ax_pr.plot(rec, prec, color=col, lw=2.3, label=f"{label_v} Linear SVM (AP={ap:.3f})", zorder=4)

        if sig_baseline and v in sig_baseline:
            sb = sig_baseline[v]
            ax_pr.plot(
                sb["rec"],
                sb["prec"],
                color=col,
                lw=1.55,
                ls="--",
                alpha=0.72,
                label=f"{label_v} Cosine Sigmoid N={sb['n_refs']} (AP={sb['ap']:.3f})",
                zorder=3,
            )

        seen_m = set()
        for key, marker, sz, mlbl in [
            ("0.95", "*", 115, "p*=0.95"),
            ("0.8", "o", 52, "p*=0.80"),
            ("0.80", "o", 52, "p*=0.80"),
            ("0.5", "D", 42, "p*=0.50"),
            ("0.50", "D", 42, "p*=0.50"),
        ]:
            if key in info["thresholds"] and mlbl not in seen_m:
                seen_m.add(mlbl)
                t = info["thresholds"][key]
                if t["reachable"] and t["test_precision"] is not None:
                    ax_pr.scatter([t["test_recall"]], [t["test_precision"]], marker=marker, s=sz,
                                  color=col, edgecolors="#111111", lw=0.85, zorder=6)

    ax_pr.scatter([], [], marker="*", s=95, color="#555555", edgecolors="#111111", label="SVM p*=0.95 / ● 0.80 / ◆ 0.50")
    ax_pr.set_xlim(-0.02, 1.03)
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.set_xlabel("Recall (30% Held-Out Test)", fontsize=9.2, fontweight="bold")
    ax_pr.set_ylabel("Precision (30% Held-Out Test)", fontsize=9.2, fontweight="bold")
    p_title = "Paper Fig. 6C — SVM vs. Cosine Sigmoid" if sig_baseline else "Paper Fig. 6C — Linear SVM Precision–Recall"
    ax_pr.set_title(p_title, fontsize=10.1, fontweight="bold", color=NAVY)
    ax_pr.grid(True, linestyle=":", alpha=0.55)
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)
    ax_pr.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white")

    # Panels B & C: Precision / Recall / F1 vs Margin Cutoff
    for idx, (v, v_title) in enumerate([("v2", "BirdNET v2.4.0"), ("v3", "BirdNET v3.0 ONNX")], start=1):
        ax = axes[idx]
        info = data_by_v[v]["meta"]
        df = data_by_v[v]["test"]
        s = df["score"].to_numpy(dtype=float)
        y = df["y_true"].to_numpy(dtype=int)
        thrs, prec, rec, f1, best_f1, best_t = best_f1_sweep(s, y, higher_is_better=True)

        pos_s = s[y == 1]
        x_max = float(np.max(s) + 0.15)
        x_min = float(max(np.percentile(s, 0.5), np.percentile(pos_s, 1) - 1.2))
        mask = (thrs >= x_min) & (thrs <= x_max)
        if mask.sum() < 3:
            mask = np.ones_like(thrs, dtype=bool)

        ax.plot(thrs[mask], prec[mask], color="#2B6CB0", lw=1.8, label="Precision")
        ax.plot(thrs[mask], rec[mask], color="#1F8A70", lw=1.8, label="Recall")
        ax.plot(thrs[mask], f1[mask], color="#7C3AED", lw=2.0, label=f"F1 (max={best_f1:.2f} @ {best_t:.2f})")
        ax.axvline(best_t, color="#7C3AED", ls=":", lw=1.3)
        _draw_svm_cutoff_lines(ax, info, compact=True)

        ax.set_xlim(float(thrs[mask].min()), float(thrs[mask].max()) + 1e-6)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("SVM Margin Cutoff f*", fontsize=9.2, fontweight="bold")
        ax.set_title(f"{v_title} — SVM Threshold Sweep", fontsize=10.1, fontweight="bold", color=NAVY)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white")

    sub = _svm_subtitle(data_by_v["v2"]["meta"])
    fig.suptitle(f"Precision–Recall (Paper Fig. 6C) & Threshold Trade-Offs — {pretty_species(sp)} [{sub}]",
                 fontsize=12.1, fontweight="bold", color=NAVY, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.14, wspace=0.20)
    out_p = plots_dir / f"{sp}__svm_{norm_mode}_2_pr_vs_sigmoid_and_sweep_v2_vs_v3.png"
    fig.savefig(out_p, dpi=190)
    plt.close(fig)
    return out_p


def plot_svm_figure3_confidence_violin_and_confounders(
    sp: str,
    norm_mode: str,
    data_by_v: dict,
    plots_dir: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.3), dpi=190)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(7)

    for col_idx, (v, v_title, v_col) in enumerate([
        ("v2", "BirdNET v2.4.0 (1,024-D)", COLOR_V2),
        ("v3", "BirdNET v3.0 ONNX (1,280-D)", COLOR_V3),
    ]):
        df = data_by_v[v]["test"]
        pos_df = df[df["y_true"] == 1]
        neg_df = df[df["y_true"] == 0].sort_values("score", ascending=False)
        closest_neg = neg_df.head(200)

        # ---- Top Row: Paper Fig. 6B Model Confidence [0, 1] Violin + Jitter ----
        ax_v = axes[0, col_idx]
        p0 = closest_neg["p_pred"].to_numpy(dtype=float)
        p1 = pos_df["p_pred"].to_numpy(dtype=float)

        parts = ax_v.violinplot([p0, p1], positions=[0, 1], widths=0.55, showextrema=False)
        for pc, c in zip(parts["bodies"], [COL_FP, v_col]):
            pc.set_facecolor(c)
            pc.set_edgecolor("#222222")
            pc.set_alpha(0.35)

        ax_v.scatter(0 + rng.uniform(-0.13, 0.13, size=len(p0)), p0, s=14, color=COL_FP, alpha=0.65, edgecolors="none")
        ax_v.scatter(1 + rng.uniform(-0.13, 0.13, size=len(p1)), p1, s=16, color=v_col, alpha=0.75, edgecolors="none")

        ax_v.axhline(0.95, color="#1D4ED8", ls="-", lw=1.4, label="p* = 0.95")
        ax_v.axhline(0.80, color="#DC2626", ls="--", lw=1.4, label="p* = 0.80")
        ax_v.axhline(0.50, color="#D97706", ls="-.", lw=1.3, label="p* = 0.50")

        ax_v.set_ylim(-0.04, 1.05)
        ax_v.set_xticks([0, 1])
        ax_v.set_xticklabels(["Hardest 200 Class 0\n(Highest Non-Target Margin)", f"All Test Class 1\n(n = {len(p1)})"],
                             fontsize=8.8, fontweight="bold")
        ax_v.set_ylabel("Model Confidence P(y = 1 | x)", fontsize=8.9)
        ax_v.set_title(f"{v_title}\nPaper Fig. 6B — Calibrated SVM Model Confidence",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_v.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax_v.spines["top"].set_visible(False)
        ax_v.spines["right"].set_visible(False)
        ax_v.legend(loc="center right", fontsize=7.5, frameon=True, facecolor="white")

        # ---- Bottom Row: Top-10 Confounder Species in Top-100 Highest-Margin Non-Targets ----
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

        ax_c.barh(y_idx, fp_part, color=COL_FP, alpha=0.88, height=0.68, label="Crossed p*=0.80 (FP)")
        ax_c.barh(y_idx, tn_part, left=fp_part, color=COL_TN, alpha=0.85, height=0.68, label="Rejected < p*=0.80 (Close TN)")
        ax_c.set_yticks(y_idx)
        ax_c.set_yticklabels([str(s)[:28] for s in grp.index], fontsize=7.8)
        ax_c.set_xlabel("Clips Among Top-100 Highest-Scoring Non-Targets (30% Test)", fontsize=8.8)
        ax_c.set_title(f"Closest Non-Target Species to {v} SVM Hyperplane",
                       fontsize=9.8, fontweight="bold", color=NAVY)
        ax_c.set_xlim(0, max(12, int(grp["total"].max()) + 4))
        for yi, tot, fpc in zip(y_idx, grp["total"], grp["fp_count"]):
            txt = f"{tot} ({fpc} FP)" if fpc > 0 else f"{tot}"
            ax_c.text(tot + 0.3, yi, txt, va="center", fontsize=7.5, color="#222222")
        ax_c.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        ax_c.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    sub = _svm_subtitle(data_by_v["v2"]["meta"])
    fig.suptitle(f"SVM Model Confidence Separation (Paper Fig. 6B) & Confounders — {pretty_species(sp)} [{sub}]",
                 fontsize=12.3, fontweight="bold", color=NAVY, y=0.985)
    fig.subplots_adjust(left=0.20, right=0.97, top=0.90, bottom=0.07, hspace=0.34, wspace=0.34)
    out_p = plots_dir / f"{sp}__svm_{norm_mode}_3_confidence_violin_and_confounders_v2_vs_v3.png"
    fig.savefig(out_p, dpi=190)
    plt.close(fig)
    return out_p


def _fmt_svm_thr(meta_info: dict, key: str) -> str:
    thrs = meta_info.get("thresholds", {})
    t = thrs.get(key) or thrs.get(f"{float(key):.2f}") or thrs.get(f"{float(key):g}")
    if not t or not t.get("reachable") or t.get("cutoff") is None:
        return "לא בר־השגה"
    prec = t["test_precision"] if t["test_precision"] is not None else float("nan")
    return (
        f"`f* = {float(t['cutoff']):.3f}` | "
        f"`P = {prec:.3f}`, `R = {t['test_recall']:.3f}`, `F1 = {t['test_f1']:.3f}` "
        f"(`TP={t['test_tp']}`, `FP={t['test_fp']}`, `FN={t['test_fn']}`, `TN={t['test_tn']:,}`)"
    )


def write_svm_plots_readme(
    sp: str,
    norm_mode: str,
    data_by_v: dict,
    sig_baseline: dict[str, dict] | None,
    plots_dir: Path,
    p1: Path,
    p2: Path,
    p3: Path,
) -> Path:
    m2 = data_by_v["v2"]["meta"]
    m3 = data_by_v["v3"]["meta"]
    df2 = data_by_v["v2"]["test"]
    df3 = data_by_v["v3"]["test"]
    n_pos = int((df2["y_true"] == 1).sum())
    n_neg2 = int((df2["y_true"] == 0).sum())
    n_neg3 = int((df3["y_true"] == 0).sum())

    sig_cmp_line = ""
    if sig_baseline:
        d2 = m2["test_pr_auc"] - sig_baseline["v2"]["ap"]
        d3 = m3["test_pr_auc"] - sig_baseline["v3"]["ap"]
        sig_cmp_line = (
            f"\n- **השוואה ישירה מול `Cosine Sigmoid` על אותו `30% Test` בדיוק (`Paper Fig. 6C`)**:\n"
            f"  - ב־`v2.4`: שיפור `PR-AUC` מ־`{sig_baseline['v2']['ap']:.3f}` ל־`{m2['test_pr_auc']:.3f}` (`{d2:+.3f}`).\n"
            f"  - ב־`v3.0`: שיפור `PR-AUC` מ־`{sig_baseline['v3']['ap']:.3f}` ל־`{m3['test_pr_auc']:.3f}` (`{d3:+.3f}`)."
        )

    content = f"""<div dir="rtl">

# מדריך קריאה והסבר לגרפי `Linear SVM` — {pretty_species(sp)}

- **תיקיית מין**: `{sp}` (`split = {m2.get('split_csv_name', 'split.csv')}`)
- **נרמול וקטורי Embeddings (`feature_norm`)**: `{norm_mode}`
- **רגולריזציה וכיול**: `C_v2 = {m2['selected_C']:g}`, `C_v3 = {m3['selected_C']:g}` | כיול הסתברויות `Platt Scaling` מחוץ־לקפל (`{m3['cv_strategy']}`) ללא זליגת הקלטות.
- **גודל סט הבדיקה (`30% Held-Out Test`)**: `{n_pos}` קטעי מטרה (`y = 1`) מול `{n_neg2:,}` (`v2`) / `{n_neg3:,}` (`v3`) קטעים שליליים (`y = 0`).{sig_cmp_line}

---

## טבלת סיכום ביצועי `Linear SVM` (`v2.4` מול `v3.0`)

- **BirdNET v2.4.0 (`1,024`-D)**:
  - `OOF PR-AUC = {m2['oof_pr_auc']:.3f}` | **`30% Test PR-AUC = {m2['test_pr_auc']:.3f}`** | `ROC-AUC = {m2['test_roc_auc']:.3f}` | `Oracle Best-F1 = {m2['test_oracle_best_f1']:.3f}`
  - סף `p* = 0.50`: {_fmt_svm_thr(m2, '0.5')}
  - סף `p* = 0.80`: {_fmt_svm_thr(m2, '0.8')}
  - סף `p* = 0.95`: {_fmt_svm_thr(m2, '0.95')}
- **BirdNET v3.0 ONNX (`1,280`-D)**:
  - `OOF PR-AUC = {m3['oof_pr_auc']:.3f}` | **`30% Test PR-AUC = {m3['test_pr_auc']:.3f}`** | `ROC-AUC = {m3['test_roc_auc']:.3f}` | `Oracle Best-F1 = {m3['test_oracle_best_f1']:.3f}`
  - סף `p* = 0.50`: {_fmt_svm_thr(m3, '0.5')}
  - סף `p* = 0.80`: {_fmt_svm_thr(m3, '0.8')}
  - סף `p* = 0.95`: {_fmt_svm_thr(m3, '0.95')}

---

## גרף 1: היסטוגרמת מרווחי מישור־העל $f(x) = w^\\top x + b$ וכיול `Platt`

![גרף 1 — מרווחי SVM וכיול Platt](./{p1.name})

- בניגוד למרחק איזוטרופי מנקודת ייחוס (שבו קיים חסם פיזיקלי ב־$d = 0$ או $\\cos = 1$), מסווג `Linear SVM` לומד משקולת ייעודית לכל אחת מ־`1,024` / `1,280` התכונות ומייצר מרווח סימני $f(x) \\in (-\\infty, +\\infty)$.
- כיול `Platt` מותאם על מרווחי `Out-of-Fold` (לפי קבוצות הקלטה `XC`) ומתרגם את המרווח להסתברות מכוילת `Model confidence` בטווח `[0, 1]`.

---

## גרף 2: עקומת `Precision–Recall` (`Paper Fig. 6C`) מול `Cosine Sigmoid` וסריקת ספים

![גרף 2 — Paper Fig. 6C וסריקת ספים](./{p2.name})

- משחזר ישירות את **איור `6C` מתוך Allen-Ankins et al. (2025)**: הקווים הרציפים מציגים את ה־`Linear SVM`, והקווים המקווקווים מציגים את חיפוש המרחק הרב־שאילתתי (`Multi-Query Cosine Sigmoid`) על **אותם קטעי `30% Test` בדיוק**.

---

## גרף 3: הפרדת `Model Confidence` (`Paper Fig. 6B`) ומינים קרובים למישור ההפרדה

![גרף 3 — Paper Fig. 6B ומינים מבלבלים](./{p3.name})

- משחזר את **איור `6B` מהמאמר**: הציר האנכי הוא רמת הביטחון המכוילת `Model confidence` (`[0, 1]`) של ה־`Linear SVM` עבור `200` הקטעים השליליים הקשים ביותר בסט הבדיקה מול כל `{n_pos}` קטעי המטרה.

</div>
"""
    readme_p = plots_dir / "README.md"
    readme_p.write_text(content, encoding="utf-8")
    return readme_p


def _render_svm_dir(
    svm_dir: Path,
    sig_compare_dir: Path | None,
    meta_json_override: str | None,
    species_filter: set[str] | None,
    skip_existing: bool,
    logger,
) -> None:
    direct_sp = (svm_dir / "predictions").is_dir() and (svm_dir / "summary.csv").exists()
    base_exp_dir = svm_dir.parent if direct_sp else svm_dir

    meta_path = Path(meta_json_override) if meta_json_override else (svm_dir / "models_metadata.json")
    if not meta_path.is_absolute() and not meta_path.exists():
        meta_path = svm_dir / meta_path
    with open(meta_path, "r", encoding="utf-8") as f:
        models_meta = json.load(f)

    grouped: dict[tuple[str, str], dict] = {}
    for key, info in models_meta.items():
        sp = info["species"]
        norm_mode = info.get("feature_norm", "l2")
        v = info["version"]
        if species_filter and sp not in species_filter:
            continue
        rel_test = info.get("test_csv_relpath")
        if rel_test and (base_exp_dir / rel_test).exists():
            test_csv_path = base_exp_dir / rel_test
        elif (base_exp_dir / sp / "predictions" / f"{key}_test.csv").exists():
            test_csv_path = base_exp_dir / sp / "predictions" / f"{key}_test.csv"
        else:
            test_csv_path = svm_dir / "predictions" / f"{key}_test.csv"
        grouped.setdefault((sp, norm_mode), {})[v] = {"meta": info, "test_path": test_csv_path}

    for idx, ((sp, norm_mode), raw_by_v) in enumerate(grouped.items(), start=1):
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
        sig_base = _load_sigmoid_baseline_for_species(sp, sig_compare_dir)
        p1 = plot_svm_figure1_hist_and_platt(sp, norm_mode, data_by_v, sp_plots_dir)
        p2 = plot_svm_figure2_pr_and_sweep(sp, norm_mode, data_by_v, sig_base, sp_plots_dir)
        p3 = plot_svm_figure3_confidence_violin_and_confounders(sp, norm_mode, data_by_v, sp_plots_dir)
        write_svm_plots_readme(sp, norm_mode, data_by_v, sig_base, sp_plots_dir, p1, p2, p3)
        logger.info("[%s | %s] (%d/%d) Saved 3 SVM evaluation plots + guide",
                    base_exp_dir.name, sp, idx, len(grouped))
        del data_by_v
        if idx % 15 == 0:
            plt.close("all")
            gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--svm-dir", default=None,
                    help="Specific SVM test directory (or <test_dir>/<species>). "
                         "If omitted, plots all svm_* directories under --out-dir.")
    ap.add_argument("--out-dir", default=None,
                    help="Base output directory (default: outputs/embeddings_baseline, "
                         "or outputs/debug/embeddings_baseline when running in debug mode)")
    ap.add_argument("--sig-compare-dir", default=None,
                    help="Optional Sigmoid directory for Paper Fig. 6C PR overlay "
                         "(default: auto-detect sigmoid_cosine_similarity_multiq_best)")
    ap.add_argument("--no-sigmoid-overlay", action="store_true",
                    help="Disable overlaying Multi-Query Cosine Sigmoid PR curves on Panel A")
    ap.add_argument("--species", nargs="+", default=None,
                    help="Optional species folder name(s) to plot selectively")
    ap.add_argument("--meta-json", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    debug_active = is_debug_mode(args.debug)
    out_base = resolve_output_dir("embeddings_baseline", args.out_dir, debug=debug_active)
    logger = setup_logger("plot_svm_evaluation", debug=debug_active)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CCCCCC"})

    if args.no_sigmoid_overlay:
        sig_cmp = None
    elif args.sig_compare_dir:
        sig_cmp = Path(args.sig_compare_dir)
    else:
        cand_local = out_base / "sigmoid_cosine_similarity_multiq_best"
        cand_prod = REPO_ROOT / "outputs" / "embeddings_baseline" / "sigmoid_cosine_similarity_multiq_best"
        sig_cmp = cand_local if cand_local.is_dir() else (cand_prod if cand_prod.is_dir() else None)

    if args.svm_dir:
        exp_dirs = [Path(args.svm_dir)]
    else:
        exp_dirs = sorted(p for p in out_base.glob("svm_*") if (p / "models_metadata.json").exists())

    if not exp_dirs:
        raise FileNotFoundError(f"No SVM experiment directories with models_metadata.json found under {out_base}.")

    sp_filter = set(args.species) if args.species else None
    for d in exp_dirs:
        _render_svm_dir(d, sig_cmp, args.meta_json, sp_filter, args.skip_existing, logger)


if __name__ == "__main__":
    main()
