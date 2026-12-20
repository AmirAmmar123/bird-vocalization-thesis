#!/usr/bin/env python3
"""Run the Linear SVM embedding classifier experiment on BirdNET v2 (1,024-D) and v3 (1,280-D).

Implements the supervised embedding classification stage of Allen-Ankins et al. (2025,
*Front. Ecol. Evol.* 12:1409407, Case Study 3, Fig. 6B-C), reusing the exact leak-free
70:30 recording-grouped splits from Stage 1 (`outputs/embeddings_baseline/splits/<species>/`)
so Linear SVM and Multi-Query Sigmoid are evaluated head-to-head on 100% identical 30% test clips.

Directory layout:
    outputs/embeddings_baseline/
    ├── splits/<species>/split[.csv | _q<N>.csv]
    └── svm_linear_<norm>[_tuned][_balanced]/
        ├── svm_summary.csv              # Aggregated summary across all completed species
        ├── models_metadata.json         # Aggregated metadata across all completed species
        ├── run.log
        └── <species>/
            ├── summary.csv
            ├── models_metadata.json
            ├── predictions/
            │   ├── <key>_train.csv
            │   └── <key>_test.csv
            └── plots/                   # Populated by plot_svm_evaluation.py
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.embeddings.run_sigmoid_experiment import (
    DEFAULT_TARGETS,
    confusion_labels,
    discover_targets_from_ref_dir,
    parse_target_specs,
    topk_precision,
)
from src.data import DatasetSplitter
from src.models import EmbeddingLinearSVM, LinearSVMBank
from src.models.linear_svm import VALID_FEATURE_NORMS
from src.models.sigmoid_calibrator import best_f1_sweep, compute_pr_curve_and_ap, compute_roc_auc
from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger


def build_svm_exp_dir_name(
    feature_norm: str,
    *,
    tune_c: bool,
    c_val: float,
    class_weight: str | None,
    include_query_in_train: bool,
) -> str:
    parts = ["svm_linear", feature_norm]
    if tune_c:
        parts.append("tuned")
    elif not np.isclose(c_val, 1.0):
        parts.append(f"c{c_val:g}".replace(".", "p"))
    if class_weight == "balanced":
        parts.append("balanced")
    if include_query_in_train:
        parts.append("plusq")
    return "_".join(parts)


def rebuild_svm_aggregates(svm_dir: Path) -> pd.DataFrame:
    """Aggregate per-species `summary.csv` and `models_metadata.json` into top-level experiment files."""
    sp_summaries = []
    merged_meta: dict = {}
    for sp_dir in sorted(p for p in svm_dir.iterdir() if p.is_dir()):
        s_csv = sp_dir / "summary.csv"
        m_json = sp_dir / "models_metadata.json"
        if s_csv.exists():
            sp_summaries.append(pd.read_csv(s_csv))
        if m_json.exists():
            with open(m_json, "r", encoding="utf-8") as f:
                merged_meta.update(json.load(f))

    master_df = pd.concat(sp_summaries, ignore_index=True) if sp_summaries else pd.DataFrame()
    if len(master_df):
        master_df.to_csv(svm_dir / "svm_summary.csv", index=False)
    with open(svm_dir / "models_metadata.json", "w", encoding="utf-8") as f:
        json.dump(merged_meta, f, indent=2)

    # Also pack unified vectorized multi-species weight banks (svm_weights_v2.npz / svm_weights_v3.npz) when weights exist
    for version in ("v2", "v3"):
        sp_names: list[str] = []
        W_list: list[np.ndarray] = []
        b_list: list[float] = []
        b0_list: list[float] = []
        b1_list: list[float] = []
        c_list: list[float] = []
        prior_list: list[float] = []
        norm_seen: str | None = None

        for sp_dir in sorted(p for p in svm_dir.iterdir() if p.is_dir()):
            w_dir = sp_dir / "weights"
            if not w_dir.is_dir():
                continue
            matches = sorted(w_dir.glob(f"*__{version}.npz"))
            if not matches:
                continue
            clf = EmbeddingLinearSVM.load(matches[0])
            if clf.feature_norm not in ("l2", "none"):
                continue
            if norm_seen is None:
                norm_seen = clf.feature_norm
            elif norm_seen != clf.feature_norm:
                continue
            sp_names.append(sp_dir.name)
            W_list.append(clf.coef_.astype(np.float32))
            b_list.append(clf.intercept_)
            b0_list.append(clf.platt_beta_0_)
            b1_list.append(clf.platt_beta_1_)
            c_list.append(clf.C_)
            prior_list.append(clf.train_prior_)

        if W_list and norm_seen in ("l2", "none"):
            bank = LinearSVMBank(
                species=sp_names,
                version=version,
                feature_norm=norm_seen,  # type: ignore[arg-type]
                W=np.vstack(W_list),
                b=np.asarray(b_list, dtype=np.float64),
                platt_beta_0=np.asarray(b0_list, dtype=np.float64),
                platt_beta_1=np.asarray(b1_list, dtype=np.float64),
                selected_C=np.asarray(c_list, dtype=np.float64),
                train_prior=np.asarray(prior_list, dtype=np.float64),
            )
            bank.save(svm_dir / f"svm_weights_{version}.npz")

    return master_df


def _resolve_split_path(
    sp: str,
    ref_wavs: Sequence[str],
    splits_root: Path,
    prod_splits_root: Path,
    splitter: DatasetSplitter,
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    reuse_existing: bool = True,
) -> Path:
    """Locate or create the exact leak-free 70:30 split CSV matching `(sp, ref_wavs)`."""
    n_refs = len(ref_wavs)
    if n_refs == 0:
        split_fname = "split_noquery.csv"
    elif n_refs == 1:
        split_fname = "split.csv"
    else:
        split_fname = f"split_q{n_refs}.csv"

    local_path = splits_root / sp / split_fname
    if reuse_existing and local_path.exists():
        return local_path

    # In debug mode, reuse existing production split CSV read-only if present (keeps 100% identical 30% test split)
    prod_path = prod_splits_root / sp / split_fname
    if reuse_existing and prod_path.exists():
        return prod_path

    local_path.parent.mkdir(parents=True, exist_ok=True)
    split_df = splitter.make_binary_split(
        target_species=sp,
        reference_files=list(ref_wavs) if n_refs > 0 else None,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    splitter.save_split_csv(split_df, local_path)
    del split_df
    return local_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=str(REPO_ROOT / "data" / "birdnet-embeddings"))
    ap.add_argument("--out-dir", default=None,
                    help="Base output directory (default: outputs/embeddings_baseline, "
                         "or outputs/debug/embeddings_baseline when running in debug mode)")
    ap.add_argument("--exp-name", default=None,
                    help="Optional custom test folder under --out-dir (default: svm_linear_<norm>[_tuned])")
    ap.add_argument("--feature-norms", nargs="+", default=["l2"], choices=VALID_FEATURE_NORMS,
                    help="One or more embedding preprocessing modes: l2 (unit L2 vector), none (raw), standard (z-score)")
    ap.add_argument("--C", type=float, default=1.0,
                    help="Fixed LinearSVC regularization parameter C when --tune-c is not set (default: 1.0)")
    ap.add_argument("--tune-c", action="store_true",
                    help="Select C via recording-grouped inner K-fold CV maximizing out-of-fold PR-AUC")
    ap.add_argument("--c-grid", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0],
                    help="Candidate C values when --tune-c is active (default: 0.01 0.1 1.0 10.0)")
    ap.add_argument("--class-weight", choices=("none", "balanced"), default="none",
                    help="Optional class weighting in LinearSVC (default: none)")
    ap.add_argument("--calibration-folds", type=int, default=5,
                    help="Number of recording-grouped folds for out-of-fold Platt probability calibration (default: 5)")
    ap.add_argument("--include-query-in-train", action="store_true",
                    help="Append the N reference query clips to the 70%% training set (30%% test set stays identical)")
    ap.add_argument("--train-ratio", type=float, default=0.70)
    ap.add_argument("--val-ratio", type=float, default=0.0)
    ap.add_argument("--p-thresholds", nargs="+", type=float, default=[0.50, 0.80, 0.95],
                    help="Calibrated Model confidence thresholds p* in (0, 1) (default: 0.50 0.80 0.95)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-spec", action="append", default=None,
                    help="Override target(s): 'species_folder=ref1.wav;ref2.wav'")
    ap.add_argument("--from-ref-dir", action="store_true",
                    help="Auto-discover all species folders in --ref-dir containing .wav reference clips")
    ap.add_argument("--ref-dir", default=str(REPO_ROOT / "data" / "reference_calls"),
                    help="Root directory of per-species reference .wav folders (default: data/reference_calls)")
    ap.add_argument("--species", nargs="+", default=None,
                    help="Optional species folder name(s) to run selectively")
    ap.add_argument("--recompute-splits", action="store_true",
                    help="Force regenerating split CSVs instead of reusing existing saved splits")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip species whose summary.csv and models_metadata.json are already completed")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    debug_active = is_debug_mode(args.debug)
    out_base = resolve_output_dir("embeddings_baseline", args.out_dir, debug=debug_active)
    splits_root = out_base / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)
    prod_splits_root = REPO_ROOT / "outputs" / "embeddings_baseline" / "splits"

    main_logger = setup_logger("run_svm_experiment", debug=debug_active)
    if debug_active:
        main_logger.info("[DEBUG MODE ACTIVE] Routing Linear SVM outputs to isolated debug dir: %s", out_base)

    if args.target_spec:
        targets = parse_target_specs(args.target_spec)
    elif args.from_ref_dir:
        targets = discover_targets_from_ref_dir(args.ref_dir, species_filter=args.species)
        main_logger.info(
            "Discovered %d populated species folder(s) in %s",
            len(targets),
            args.ref_dir,
        )
    elif args.species:
        # If --species is passed without --from-ref-dir, check reference_calls first to match saved split_q<N>.csv
        ref_root = Path(args.ref_dir)
        targets = []
        for sp in args.species:
            sp_ref = ref_root / sp
            wavs = sorted(f.name for f in sp_ref.glob("*.wav")) if sp_ref.is_dir() else []
            targets.append((sp, wavs))
    else:
        targets = DEFAULT_TARGETS

    splitter = DatasetSplitter(emb_dir=args.emb_dir)
    cls_weight = "balanced" if args.class_weight == "balanced" else None
    c_grid = args.c_grid if args.tune_c else None

    # Locate or build split CSVs on disk (stores paths only so RAM stays flat across 96+ species)
    split_paths_by_species: dict[str, Path] = {}
    for sp, ref_wavs in targets:
        split_paths_by_species[sp] = _resolve_split_path(
            sp,
            ref_wavs,
            splits_root,
            prod_splits_root,
            splitter,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
            reuse_existing=not args.recompute_splits,
        )
    gc.collect()

    for norm_mode in args.feature_norms:
        if args.exp_name:
            exp_folder = args.exp_name if len(args.feature_norms) == 1 else f"{args.exp_name}_{norm_mode}"
        else:
            exp_folder = build_svm_exp_dir_name(
                norm_mode,
                tune_c=args.tune_c,
                c_val=args.C,
                class_weight=cls_weight,
                include_query_in_train=args.include_query_in_train,
            )

        svm_dir = out_base / exp_folder
        svm_dir.mkdir(parents=True, exist_ok=True)
        run_logger = setup_logger(f"svm.{exp_folder}", run_log_file=svm_dir / "run.log", debug=debug_active)

        for sp_idx, (sp, ref_wavs) in enumerate(targets, start=1):
            n_refs = len(ref_wavs)
            split_csv_path = split_paths_by_species[sp]
            sp_dir = svm_dir / sp
            sp_pred_dir = sp_dir / "predictions"
            sp_weights_dir = sp_dir / "weights"
            sp_plots_dir = sp_dir / "plots"

            if (
                args.skip_existing
                and (sp_dir / "summary.csv").exists()
                and (sp_dir / "models_metadata.json").exists()
                and sp_weights_dir.is_dir()
                and len(list(sp_weights_dir.glob("*.npz"))) >= 2
            ):
                try:
                    existing_meta = json.loads((sp_dir / "models_metadata.json").read_text(encoding="utf-8"))
                    if len(existing_meta) == 2 and all(
                        m.get("feature_norm") == norm_mode and m.get("split_csv_name") == split_csv_path.name
                        for m in existing_meta.values()
                    ):
                        run_logger.info("Skipping already-completed [%s | %s] (%d/%d)", exp_folder, sp, sp_idx, len(targets))
                        continue
                except Exception:
                    pass

            split_df = splitter.load_split_csv(split_csv_path)
            sp_pred_dir.mkdir(parents=True, exist_ok=True)
            sp_weights_dir.mkdir(parents=True, exist_ok=True)
            sp_plots_dir.mkdir(parents=True, exist_ok=True)

            run_logger.info(
                "=== [%s | %s] (%d/%d) split=%s | norm=%s | C=%s | weight=%s ===",
                exp_folder,
                sp,
                sp_idx,
                len(targets),
                split_csv_path.name,
                norm_mode,
                f"grid{list(c_grid)}" if c_grid else f"{args.C:g}",
                args.class_weight,
            )

            sp_rows = []
            sp_meta = {}

            for version in ("v2", "v3"):
                data = splitter.load_arrays(split_df, version=version)

                if args.include_query_in_train and len(data.query_X) > 0:
                    X_train = np.concatenate([data.train.X, data.query_X], axis=0)
                    y_train = np.concatenate([data.train.y, np.ones(len(data.query_X), dtype=np.int64)], axis=0)
                    q_meta_aligned = data.query_meta[data.train.meta.columns]
                    meta_train = pd.concat([data.train.meta, q_meta_aligned], ignore_index=True)
                else:
                    X_train = data.train.X
                    y_train = data.train.y
                    meta_train = data.train.meta

                groups_train = (
                    meta_train["species"].astype(str) + "::" + meta_train["recording_id"].astype(str)
                ).to_numpy()

                clf = EmbeddingLinearSVM(
                    C=args.C,
                    c_grid=c_grid,
                    feature_norm=norm_mode,  # type: ignore[arg-type]
                    class_weight=cls_weight,  # type: ignore[arg-type]
                    calibration_folds=args.calibration_folds,
                    seed=args.seed,
                )
                clf.fit(X_train, y_train, groups=groups_train)

                f_train = clf.decision_function(X_train)
                f_test = clf.decision_function(data.test.X)
                p_train = clf.predict_proba_from_margins(f_train)
                p_test = clf.predict_proba_from_margins(f_test)

                _, _, test_ap = compute_pr_curve_and_ap(f_test, data.test.y, higher_is_better=True)
                _, _, train_ap = compute_pr_curve_and_ap(f_train, y_train, higher_is_better=True)
                test_roc = compute_roc_auc(f_test, data.test.y, higher_is_better=True)
                _, _, _, _, best_f1_test, best_thr_test = best_f1_sweep(
                    f_test, data.test.y, higher_is_better=True
                )

                train_pos = int((y_train == 1).sum())
                train_neg = int((y_train == 0).sum())
                train_pos_recs = int(meta_train.loc[y_train == 1, "recording_id"].nunique())

                row = {
                    "experiment": exp_folder,
                    "species": sp,
                    "split_csv": split_csv_path.name,
                    "n_reference_files_heldout": n_refs,
                    "include_query_in_train": bool(args.include_query_in_train),
                    "feature_norm": norm_mode,
                    "class_weight": args.class_weight,
                    "tune_c": bool(args.tune_c),
                    "selected_C": clf.C_,
                    "cv_strategy": clf.cv_strategy_,
                    "oof_pr_auc": clf.oof_pr_auc_,
                    "version": version,
                    "embedding_dim": int(X_train.shape[1]),
                    "train_pos": train_pos,
                    "train_pos_recordings": train_pos_recs,
                    "train_neg": train_neg,
                    "test_pos": data.test.n_positives,
                    "test_neg": data.test.n_negatives,
                    "coef_norm": clf.coef_norm_,
                    "intercept": clf.intercept_,
                    "platt_beta_0": clf.platt_beta_0_,
                    "platt_beta_1": clf.platt_beta_1_,
                    "train_pr_auc": train_ap,
                    "test_pr_auc": test_ap,
                    "test_roc_auc": test_roc,
                    "test_top1_prec": topk_precision(f_test, data.test.y, 1, higher_is_better=True),
                    "test_top10_prec": topk_precision(f_test, data.test.y, 10, higher_is_better=True),
                    "test_top50_prec": topk_precision(f_test, data.test.y, 50, higher_is_better=True),
                    "test_oracle_best_f1": best_f1_test,
                    "test_oracle_best_margin": best_thr_test,
                }

                test_out = data.test.meta[["species", "file", "recording_id", "start_s", "end_s", "md5"]].copy()
                test_out["y_true"] = data.test.y
                test_out["score"] = f_test
                test_out["p_pred"] = p_test

                train_out = meta_train[["species", "file", "recording_id", "start_s", "end_s", "md5"]].copy()
                train_out["y_true"] = y_train
                train_out["score"] = f_train
                train_out["p_pred"] = p_train

                thr_dict = {}
                for p_star in args.p_thresholds:
                    tag = f"p{int(round(p_star * 100))}"
                    tr_res = clf.evaluate_threshold(f_train, y_train, p_star, precomputed_margins=True)
                    te_res = clf.evaluate_threshold(f_test, data.test.y, p_star, precomputed_margins=True)
                    thr_dict[str(p_star)] = {
                        "cutoff": te_res.cutoff if te_res.reachable else None,
                        "reachable": te_res.reachable,
                        "reason": te_res.reason,
                        "test_precision": None if np.isnan(te_res.precision) else te_res.precision,
                        "test_recall": te_res.recall,
                        "test_f1": te_res.f1,
                        "test_tp": te_res.tp,
                        "test_fp": te_res.fp,
                        "test_fn": te_res.fn,
                        "test_tn": te_res.tn,
                    }
                    row.update({
                        f"cutoff_{tag}": te_res.cutoff,
                        f"reachable_{tag}": te_res.reachable,
                        f"train_prec_{tag}": tr_res.precision,
                        f"train_rec_{tag}": tr_res.recall,
                        f"test_prec_{tag}": te_res.precision,
                        f"test_rec_{tag}": te_res.recall,
                        f"test_f1_{tag}": te_res.f1,
                        f"test_tp_{tag}": te_res.tp,
                        f"test_fp_{tag}": te_res.fp,
                        f"test_fn_{tag}": te_res.fn,
                        f"test_tn_{tag}": te_res.tn,
                    })

                    if te_res.reachable:
                        pred_te = f_test >= te_res.cutoff
                        pred_tr = f_train >= tr_res.cutoff
                    else:
                        pred_te = np.zeros(len(f_test), dtype=bool)
                        pred_tr = np.zeros(len(f_train), dtype=bool)
                    test_out[f"pred_{tag}"] = pred_te.astype(int)
                    test_out[f"outcome_{tag}"] = confusion_labels(data.test.y, pred_te)
                    train_out[f"pred_{tag}"] = pred_tr.astype(int)
                    train_out[f"outcome_{tag}"] = confusion_labels(y_train, pred_tr)

                key = f"{sp}__svm_{norm_mode}__{version}"
                rel_pred_test = f"{sp}/predictions/{key}_test.csv"
                rel_pred_train = f"{sp}/predictions/{key}_train.csv"
                rel_weights = f"{sp}/weights/{key}.npz"
                test_out.to_csv(sp_pred_dir / f"{key}_test.csv", index=False)
                train_out.to_csv(sp_pred_dir / f"{key}_train.csv", index=False)
                clf.save(
                    sp_weights_dir / f"{key}.npz",
                    metadata={"species": sp, "version": version, "experiment": exp_folder, "split_csv": split_csv_path.name},
                )

                sp_meta[key] = {
                    "experiment": exp_folder,
                    "species": sp,
                    "species_dir": sp,
                    "split_csv_name": split_csv_path.name,
                    "weights_relpath": rel_weights,
                    "test_csv_relpath": rel_pred_test,
                    "train_csv_relpath": rel_pred_train,
                    "n_reference_files_heldout": n_refs,
                    "reference_files": list(ref_wavs),
                    "include_query_in_train": bool(args.include_query_in_train),
                    "model_type": "linear_svm",
                    "feature_norm": norm_mode,
                    "class_weight": args.class_weight,
                    "tune_c": bool(args.tune_c),
                    "selected_C": clf.C_,
                    "c_grid_scores": clf.c_grid_scores_,
                    "cv_strategy": clf.cv_strategy_,
                    "oof_pr_auc": clf.oof_pr_auc_,
                    "higher_is_better": True,
                    "version": version,
                    "embedding_dim": int(X_train.shape[1]),
                    "coef_norm": clf.coef_norm_,
                    "intercept": clf.intercept_,
                    "platt_beta_0": clf.platt_beta_0_,
                    "platt_beta_1": clf.platt_beta_1_,
                    "test_pr_auc": test_ap,
                    "test_roc_auc": test_roc,
                    "test_oracle_best_f1": best_f1_test,
                    "test_oracle_best_cutoff": best_thr_test,
                    "thresholds": thr_dict,
                }
                sp_rows.append(row)
                run_logger.info(
                    "[%s | SVM-%s (C=%.3g) | %s] OOF=%.3f | Test PR-AUC=%.3f | Top10=%.2f | p50=(P=%.3f, R=%.3f, F1=%.3f) | p80=(P=%.3f, R=%.3f, F1=%.3f) | p95=(P=%.3f, R=%.3f, F1=%.3f)",
                    sp,
                    norm_mode,
                    clf.C_,
                    version,
                    clf.oof_pr_auc_,
                    test_ap,
                    row["test_top10_prec"],
                    row.get("test_prec_p50", float("nan")),
                    row.get("test_rec_p50", 0.0),
                    row.get("test_f1_p50", 0.0),
                    row.get("test_prec_p80", float("nan")),
                    row.get("test_rec_p80", 0.0),
                    row.get("test_f1_p80", 0.0),
                    row.get("test_prec_p95", float("nan")),
                    row.get("test_rec_p95", 0.0),
                    row.get("test_f1_p95", 0.0),
                )

            pd.DataFrame(sp_rows).to_csv(sp_dir / "summary.csv", index=False)
            with open(sp_dir / "models_metadata.json", "w", encoding="utf-8") as f:
                json.dump(sp_meta, f, indent=2)
            run_logger.info("Saved species SVM outputs to %s (%d/%d)", sp_dir, sp_idx, len(targets))
            del split_df
            if sp_idx % 15 == 0:
                gc.collect()

        master_df = rebuild_svm_aggregates(svm_dir)
        with pd.option_context("display.width", 260, "display.max_columns", None, "display.float_format", "{:.3f}".format):
            run_logger.info("SVM Summary table (%s, %d rows):\n%s", exp_folder, len(master_df), master_df.to_string(index=False))
        run_logger.info("Updated experiment master summary at %s", svm_dir / "svm_summary.csv")


if __name__ == "__main__":
    main()
