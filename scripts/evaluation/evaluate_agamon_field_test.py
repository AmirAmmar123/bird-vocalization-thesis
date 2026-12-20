#!/usr/bin/env python3
"""Out-of-Domain Field Evaluation on Agamon Hula PAM Recordings (`data/agamon-embeddings`).

Evaluates ALL pre-trained models (zero retraining on Agamon!) trained on `Birds Israel filtered training set`:
  1. Stage 1A: Multi-Query Euclidean Sigmoid (`v2.4` & `v3.0`)
  2. Stage 1B: Multi-Query Cosine Sigmoid    (`v2.4` & `v3.0`)
  3. Stage 2 : Supervised Linear SVM (`L2` + 5-Fold OOF Platt, `v2.4` & `v3.0`)

Outputs under `outputs/agamon_field_test/`:
  - `agamon_all_models_results.csv`       (432 rows: 72 matched species x 3 methods x 2 BirdNET versions)
  - `agamon_72species_wide_comparison.csv`(72 rows: head-to-head Agamon vs In-Domain Xeno-Canto Test)
  - `agamon_protocol_summary.csv`         (6 rows: aggregated summary table across protocols & backbones)
  - `agamon_field_test_summary.png`       (4-panel publication figure)
"""
from __future__ import annotations

import argparse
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

from src.metrics import Protocol
from src.models import EmbeddingLinearSVM, SigmoidCalibrator
from src.models.sigmoid_calibrator import best_f1_sweep, compute_pr_curve_and_ap, compute_roc_auc

# Explicit folder-name aliases between `Birds Israel filtered training set` (key) and `Agamon` (value)
TRAIN_TO_AGAMON_ALIASES: dict[str, str] = {
    "white spectacled_bulbul_pycnonotus_xanthopygos": "spectacled_bulbul_pycnonotus_xanthopygos",
    "eurasian_wren_troglodytes_troglodytes": "wren_troglodytes_troglodytes",
}


def load_full_embedding_corpus(emb_root: Path, version: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Load all `<emb_root>/<version>/<folder>/{embeddings.npz, metadata.csv, _manifest.csv}` into one matrix."""
    v_dir = emb_root / version
    X_parts: list[np.ndarray] = []
    meta_parts: list[pd.DataFrame] = []

    for sp_dir in sorted(p for p in v_dir.iterdir() if p.is_dir()):
        npz_p = sp_dir / "embeddings.npz"
        meta_p = sp_dir / "metadata.csv"
        if not (npz_p.exists() and meta_p.exists()):
            continue
        with np.load(npz_p) as z:
            embs = np.asarray(z["embeddings"], dtype=np.float32)
        if len(embs) == 0:
            continue
        df = pd.read_csv(meta_p)
        df["agamon_folder"] = sp_dir.name

        man_p = sp_dir / "_manifest.csv"
        if man_p.exists():
            man_df = pd.read_csv(man_p)
            if "file" in man_df.columns and "md5" in man_df.columns:
                md5_map = dict(zip(man_df["file"].astype(str), man_df["md5"].astype(str)))
                df["md5"] = df["file"].astype(str).map(md5_map).fillna("")
            else:
                df["md5"] = ""
        else:
            df["md5"] = ""

        X_parts.append(embs)
        meta_parts.append(df)

    X_all = np.vstack(X_parts).astype(np.float32, copy=False)
    meta_all = pd.concat(meta_parts, ignore_index=True)
    return X_all, meta_all


def load_train_query_vectors(train_emb_root: Path, version: str, train_species: str, ref_files: list[str]) -> np.ndarray:
    """Load the exact held-out reference query embeddings used in Stage 1 Sigmoid models."""
    sp_dir = train_emb_root / version / train_species
    meta = pd.read_csv(sp_dir / "metadata.csv")
    with np.load(sp_dir / "embeddings.npz") as z:
        embs = np.asarray(z["embeddings"], dtype=np.float32)
    mask = meta["file"].astype(str).isin(set(str(f) for f in ref_files)).to_numpy()
    q_embs = embs[mask]
    if len(q_embs) == 0:
        raise RuntimeError(f"No query embeddings found for {train_species} ({version}) matching {ref_files[:2]}")
    return q_embs


def topk_prec(scores: np.ndarray, y: np.ndarray, k: int, *, higher_is_better: bool) -> float:
    if len(scores) == 0:
        return float("nan")
    k_eff = min(k, len(scores))
    order = np.argsort(-scores if higher_is_better else scores, kind="mergesort")[:k_eff]
    return float((y[order] == 1).mean())


def evaluate_binary_scores(
    scores: np.ndarray,
    y: np.ndarray,
    beta_0: float,
    beta_1: float,
    *,
    higher_is_better: bool,
    domain_min: float | None,
    domain_max: float | None,
    p_thresholds: tuple[float, ...] = (0.50, 0.80, 0.95),
) -> dict:
    _, _, ap = compute_pr_curve_and_ap(scores, y, higher_is_better=higher_is_better)
    roc = compute_roc_auc(scores, y, higher_is_better=higher_is_better)
    _, _, _, _, oracle_f1, oracle_thr = best_f1_sweep(scores, y, higher_is_better=higher_is_better)

    cal = SigmoidCalibrator(higher_is_better=higher_is_better)
    cal.beta_0 = float(beta_0)
    cal.beta_1 = float(beta_1)
    cal.converged_ = True

    out: dict = {
        "agamon_pr_auc": float(ap),
        "agamon_roc_auc": float(roc),
        "agamon_top1_prec": topk_prec(scores, y, 1, higher_is_better=higher_is_better),
        "agamon_top5_prec": topk_prec(scores, y, 5, higher_is_better=higher_is_better),
        "agamon_top10_prec": topk_prec(scores, y, 10, higher_is_better=higher_is_better),
        "agamon_oracle_best_f1": float(oracle_f1),
        "agamon_oracle_best_cutoff": float(oracle_thr),
    }

    for p_star in p_thresholds:
        tag = f"p{int(round(p_star * 100))}"
        res = cal.evaluate_threshold(
            scores,
            y,
            p_target=p_star,
            domain_min=domain_min,
            domain_max=domain_max,
        )
        out.update({
            f"cutoff_{tag}": res.cutoff,
            f"reachable_{tag}": res.reachable,
            f"agamon_prec_{tag}": res.precision,
            f"agamon_rec_{tag}": res.recall,
            f"agamon_f1_{tag}": res.f1,
            f"agamon_tp_{tag}": res.tp,
            f"agamon_fp_{tag}": res.fp,
            f"agamon_fn_{tag}": res.fn,
            f"agamon_tn_{tag}": res.tn,
        })
    return out


def make_summary_figure(all_df: pd.DataFrame, wide_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.2), dpi=180)

    # Panel A: Head-to-Head Agamon Field PR-AUC (Linear SVM vs Multi-Query Cosine Sigmoid)
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.4, label="Equal Performance (y = x)")
    for ver, col, mk, lbl in [
        ("v2", "#2563EB", "o", "BirdNET v2.4 (1,024-D)"),
        ("v3", "#059669", "^", "BirdNET v3.0 (1,280-D)"),
    ]:
        x_cos = wide_df[f"agamon_cosine_{ver}_ap"].to_numpy()
        y_svm = wide_df[f"agamon_svm_{ver}_ap"].to_numpy()
        wins = int(np.sum(y_svm > x_cos))
        d_mean = float(np.nanmean(y_svm - x_cos))
        ax.scatter(
            x_cos, y_svm, s=42, color=col, marker=mk, alpha=0.80,
            label=f"{lbl}: SVM wins {wins}/{len(wide_df)} (Δmean = {d_mean:+.3f})",
        )
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Stage 1: Multi-Query Cosine Sigmoid — Agamon PR-AUC", fontweight="bold")
    ax.set_ylabel("Stage 2: Linear SVM (L2 + OOF Platt) — Agamon PR-AUC", fontweight="bold")
    ax.set_title("A. Out-of-Domain Agamon Field Test: Linear SVM vs. Cosine Sigmoid", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.4)

    # Panel B: Boxplot Progression Across All 6 Protocols on Agamon Field Recordings
    ax = axes[0, 1]
    order_specs = [
        ("euclidean_sigmoid", "v2", "Euc-Sig\nv2.4", "#CBD5E1"),
        ("euclidean_sigmoid", "v3", "Euc-Sig\nv3.0", "#94A3B8"),
        ("cosine_sigmoid", "v2", "Cos-Sig\nv2.4", "#93C5FD"),
        ("cosine_sigmoid", "v3", "Cos-Sig\nv3.0", "#6EE7B7"),
        ("linear_svm_l2", "v2", "SVM-L2\nv2.4", "#2563EB"),
        ("linear_svm_l2", "v3", "SVM-L2\nv3.0", "#059669"),
    ]
    data_boxes = []
    labels_b = []
    colors_b = []
    for m_name, ver, lbl, col in order_specs:
        vals = all_df.loc[(all_df["method"] == m_name) & (all_df["version"] == ver), "agamon_pr_auc"].dropna().to_numpy()
        data_boxes.append(vals)
        labels_b.append(f"{lbl}\nμ={np.mean(vals):.3f}\nM={np.median(vals):.3f}")
        colors_b.append(col)

    bp = ax.boxplot(data_boxes, patch_artist=True, widths=0.52, medianprops=dict(color="#0F172A", lw=2.0))
    rng = np.random.default_rng(42)
    for idx, (patch, col, vals) in enumerate(zip(bp["boxes"], colors_b, data_boxes), start=1):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, s=14, color="#0F172A", alpha=0.45, zorder=4)
    ax.set_xticks(range(1, len(labels_b) + 1))
    ax.set_xticklabels(labels_b, fontsize=8.3, fontweight="bold")
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("Agamon Field Test PR-AUC (72 Matched Species)", fontweight="bold")
    ax.set_title("B. Agamon Field Generalization Across All 6 Pre-Trained Protocols", fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Panel C: Domain Shift Analysis (In-Domain Xeno-Canto 30% Test vs Out-of-Domain Agamon SM4 Field Test, SVM v3.0)
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.4, label="Zero Domain Gap (Agamon = Xeno-Canto)")
    xc_v3 = wide_df["indomain_svm_v3_ap"].to_numpy()
    ag_v3 = wide_df["agamon_svm_v3_ap"].to_numpy()
    xc_v2 = wide_df["indomain_svm_v2_ap"].to_numpy()
    ag_v2 = wide_df["agamon_svm_v2_ap"].to_numpy()
    ax.scatter(xc_v2, ag_v2, s=36, color="#2563EB", alpha=0.65, label=f"Linear SVM v2.4 (XC μ={np.mean(xc_v2):.3f} → Agamon μ={np.mean(ag_v2):.3f})")
    ax.scatter(xc_v3, ag_v3, s=42, marker="^", color="#059669", alpha=0.80, label=f"Linear SVM v3.0 (XC μ={np.mean(xc_v3):.3f} → Agamon μ={np.mean(ag_v3):.3f})")
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("In-Domain 30% Test PR-AUC (Birds Israel Filtered Set)", fontweight="bold")
    ax.set_ylabel("Out-of-Domain Agamon Hula Field PR-AUC", fontweight="bold")
    ax.set_title("C. Domain Generalization: Xeno-Canto vs. Agamon Field", fontweight="bold", fontsize=10.8)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.4)

    # Panel D: Recall at Calibrated Thresholds p* in {0.50, 0.80, 0.95} on Agamon (Meeting #4 Rare-Species Goal!)
    ax = axes[1, 1]
    methods_d = [
        ("euclidean_sigmoid", "v3", "Euclidean Sigmoid (v3.0)", "#94A3B8"),
        ("cosine_sigmoid", "v3", "Cosine Sigmoid (v3.0)", "#3B82F6"),
        ("linear_svm_l2", "v2", "Linear SVM L2 (v2.4)", "#6366F1"),
        ("linear_svm_l2", "v3", "Linear SVM L2 (v3.0)", "#059669"),
    ]
    x_pos = np.arange(3)
    width = 0.19
    for idx, (m_name, ver, lbl, col) in enumerate(methods_d):
        sub = all_df[(all_df["method"] == m_name) & (all_df["version"] == ver)]
        rec_means = [
            float(sub["agamon_rec_p50"].mean()),
            float(sub["agamon_rec_p80"].mean()),
            float(sub["agamon_rec_p95"].mean()),
        ]
        f1_means = [
            float(sub["agamon_f1_p50"].mean()),
            float(sub["agamon_f1_p80"].mean()),
            float(sub["agamon_f1_p95"].mean()),
        ]
        bars = ax.bar(x_pos + (idx - 1.5) * width, rec_means, width=width, color=col, alpha=0.88, label=lbl)
        for b_rect, r_v, f_v in zip(bars, rec_means, f1_means):
            ax.text(
                b_rect.get_x() + b_rect.get_width() / 2.0,
                b_rect.get_height() + 0.015,
                f"R={r_v:.2f}\n(F1={f_v:.2f})",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["p* = 0.50\n(High-Recall Mode)", "p* = 0.80\n(Balanced Mode)", "p* = 0.95\n(High-Precision Mode)"], fontweight="bold")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Mean Recall Across 72 Agamon Species", fontweight="bold")
    ax.set_title("D. Mean Agamon Recall & F1 at Pre-Calibrated Cutoffs", fontweight="bold", fontsize=10.8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        "Out-of-Domain Field Generalization on Agamon Hula PAM Recordings (72 Matched Species, 1,048 Audio Files)",
        fontsize=13.0, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agamon-emb-dir", default=str(REPO_ROOT / "data" / "agamon-embeddings"))
    ap.add_argument("--train-emb-dir", default=str(REPO_ROOT / "data" / "birdnet-embeddings"))
    ap.add_argument("--baseline-out-dir", default=str(REPO_ROOT / "outputs" / "embeddings_baseline"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "agamon_field_test"))
    args = ap.parse_args()

    agamon_emb_root = Path(args.agamon_emb_dir)
    train_emb_root = Path(args.train_emb_dir)
    base_out = Path(args.baseline_out_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    euc_meta_all = json.loads((base_out / "sigmoid_euclidean_multiq_best" / "models_metadata.json").read_text(encoding="utf-8"))
    cos_meta_all = json.loads((base_out / "sigmoid_cosine_similarity_multiq_best" / "models_metadata.json").read_text(encoding="utf-8"))
    svm_meta_all = json.loads((base_out / "svm_linear_l2_tuned" / "models_metadata.json").read_text(encoding="utf-8"))
    svm_dir = base_out / "svm_linear_l2_tuned"

    # Index Sigmoid metadata by (species, version)
    euc_by_sp_ver = {(m["species"], m["version"]): m for m in euc_meta_all.values()}
    cos_by_sp_ver = {(m["species"], m["version"]): m for m in cos_meta_all.values()}
    svm_by_sp_ver = {(m["species"], m["version"]): m for m in svm_meta_all.values()}

    # Load full Agamon embedding corpora for v2 and v3
    corpora = {}
    for ver in ("v2", "v3"):
        X_ag, meta_ag = load_full_embedding_corpus(agamon_emb_root, ver)
        corpora[ver] = (X_ag, meta_ag)
        print(f"Loaded Agamon {ver} corpus: shape={X_ag.shape} across {meta_ag['agamon_folder'].nunique()} folders", flush=True)

    agamon_folders_v2 = set(corpora["v2"][1]["agamon_folder"].unique())
    trained_species_96 = sorted({sp for (sp, ver) in svm_by_sp_ver.keys() if ver == "v3"})

    matched_pairs: list[tuple[str, str]] = []
    for train_sp in trained_species_96:
        ag_sp = TRAIN_TO_AGAMON_ALIASES.get(train_sp, train_sp)
        if ag_sp in agamon_folders_v2:
            matched_pairs.append((train_sp, ag_sp))

    print(f"Matched {len(matched_pairs)} / {len(trained_species_96)} trained bird species in Agamon!", flush=True)

    proto_euc = Protocol("euclidean")
    proto_cos = Protocol("cosine_similarity")

    all_rows: list[dict] = []
    wide_rows: list[dict] = []

    for train_sp, ag_sp in matched_pairs:
        w_row: dict = {
            "train_species": train_sp,
            "agamon_folder": ag_sp,
        }

        for ver in ("v2", "v3"):
            X_ag, meta_ag = corpora[ver]
            pos_mask = (meta_ag["agamon_folder"] == ag_sp).to_numpy()
            pos_md5s = set(meta_ag.loc[pos_mask, "md5"].tolist()) - {""}
            # Exclude any exact duplicate MD5 copy from Class 0 negatives (leak-free evaluation)
            dup_in_neg = (~pos_mask) & meta_ag["md5"].isin(pos_md5s).to_numpy()
            keep = ~dup_in_neg

            X_eval = X_ag[keep]
            y_eval = pos_mask[keep].astype(np.int64)
            n_pos = int((y_eval == 1).sum())
            n_neg = int((y_eval == 0).sum())
            w_row[f"agamon_pos_{ver}"] = n_pos
            w_row[f"agamon_neg_{ver}"] = n_neg

            # 1. Stage 1A: Multi-Query Euclidean Sigmoid
            m_euc = euc_by_sp_ver[(train_sp, ver)]
            q_vecs = load_train_query_vectors(train_emb_root, ver, train_sp, m_euc["reference_files"])
            s_euc = proto_euc.compute(q_vecs, X_eval, aggregate="best")
            # Stage 1 only evaluated p*=0.80, 0.95 originally; evaluate all 3 (0.50, 0.80, 0.95) smoothly!
            res_euc = evaluate_binary_scores(
                s_euc, y_eval, m_euc["beta_0"], m_euc["beta_1"],
                higher_is_better=False, domain_min=0.0, domain_max=None,
            )
            all_rows.append({
                "train_species": train_sp,
                "agamon_folder": ag_sp,
                "method": "euclidean_sigmoid",
                "version": ver,
                "agamon_pos": n_pos,
                "agamon_neg": n_neg,
                "indomain_test_pr_auc": float(m_euc["test_pr_auc"]),
                **res_euc,
            })
            w_row[f"indomain_euclidean_{ver}_ap"] = float(m_euc["test_pr_auc"])
            w_row[f"agamon_euclidean_{ver}_ap"] = res_euc["agamon_pr_auc"]

            # 2. Stage 1B: Multi-Query Cosine Sigmoid
            m_cos = cos_by_sp_ver[(train_sp, ver)]
            s_cos = proto_cos.compute(q_vecs, X_eval, aggregate="best")
            res_cos = evaluate_binary_scores(
                s_cos, y_eval, m_cos["beta_0"], m_cos["beta_1"],
                higher_is_better=True, domain_min=-1.0, domain_max=1.0,
            )
            all_rows.append({
                "train_species": train_sp,
                "agamon_folder": ag_sp,
                "method": "cosine_sigmoid",
                "version": ver,
                "agamon_pos": n_pos,
                "agamon_neg": n_neg,
                "indomain_test_pr_auc": float(m_cos["test_pr_auc"]),
                **res_cos,
            })
            w_row[f"indomain_cosine_{ver}_ap"] = float(m_cos["test_pr_auc"])
            w_row[f"agamon_cosine_{ver}_ap"] = res_cos["agamon_pr_auc"]

            # 3. Stage 2: Supervised Linear SVM (L2 + OOF Platt) loaded from saved .npz weights!
            m_svm = svm_by_sp_ver[(train_sp, ver)]
            ckpt_path = svm_dir / m_svm["weights_relpath"]
            clf_svm = EmbeddingLinearSVM.load(ckpt_path)
            f_svm = clf_svm.decision_function(X_eval)
            res_svm = evaluate_binary_scores(
                f_svm, y_eval, clf_svm.platt_beta_0_, clf_svm.platt_beta_1_,
                higher_is_better=True, domain_min=None, domain_max=None,
            )
            all_rows.append({
                "train_species": train_sp,
                "agamon_folder": ag_sp,
                "method": "linear_svm_l2",
                "version": ver,
                "agamon_pos": n_pos,
                "agamon_neg": n_neg,
                "indomain_test_pr_auc": float(m_svm["test_pr_auc"]),
                **res_svm,
            })
            w_row[f"indomain_svm_{ver}_ap"] = float(m_svm["test_pr_auc"])
            w_row[f"agamon_svm_{ver}_ap"] = res_svm["agamon_pr_auc"]
            w_row[f"agamon_svm_{ver}_delta_over_cosine"] = res_svm["agamon_pr_auc"] - res_cos["agamon_pr_auc"]

        wide_rows.append(w_row)

    all_df = pd.DataFrame(all_rows)
    wide_df = pd.DataFrame(wide_rows)
    all_df.to_csv(out_dir / "agamon_all_models_results.csv", index=False)
    wide_df.to_csv(out_dir / "agamon_72species_wide_comparison.csv", index=False)

    # Build clean 6-row protocol summary table
    summary_rows = []
    for method in ("euclidean_sigmoid", "cosine_sigmoid", "linear_svm_l2"):
        for ver in ("v2", "v3"):
            sub = all_df[(all_df["method"] == method) & (all_df["version"] == ver)]
            summary_rows.append({
                "method": method,
                "version": ver,
                "n_species": len(sub),
                "indomain_mean_pr_auc": float(sub["indomain_test_pr_auc"].mean()),
                "agamon_mean_pr_auc": float(sub["agamon_pr_auc"].mean()),
                "agamon_median_pr_auc": float(sub["agamon_pr_auc"].median()),
                "agamon_mean_roc_auc": float(sub["agamon_roc_auc"].mean()),
                "agamon_mean_rec_p50": float(sub["agamon_rec_p50"].mean()),
                "agamon_mean_f1_p50": float(sub["agamon_f1_p50"].mean()),
                "agamon_mean_rec_p80": float(sub["agamon_rec_p80"].mean()),
                "agamon_mean_f1_p80": float(sub["agamon_f1_p80"].mean()),
                "agamon_median_f1_p80": float(sub["agamon_f1_p80"].median()),
                "agamon_mean_prec_p95": float(sub["agamon_prec_p95"].dropna().mean()),
                "agamon_zero_f1_p80_count": int((sub["agamon_f1_p80"] == 0.0).sum()),
            })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "agamon_protocol_summary.csv", index=False)

    fig_path = out_dir / "agamon_field_test_summary.png"
    make_summary_figure(all_df, wide_df, fig_path)

    with pd.option_context("display.width", 240, "display.max_columns", None, "display.float_format", "{:.4f}".format):
        print("\n=== AGAMON HULA OUT-OF-DOMAIN FIELD TEST SUMMARY (72 MATCHED SPECIES) ===")
        print(sum_df.to_string(index=False))
    print(f"\nSaved all Agamon field test outputs & figure to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
