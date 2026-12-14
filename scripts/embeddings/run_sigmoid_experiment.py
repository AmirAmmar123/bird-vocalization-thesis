#!/usr/bin/env python3
"""Run the Sigmoid (1-D Logistic Regression) embedding experiment on BirdNET v2 and v3.

Supports both single-query (N=1, paper-exact Allen-Ankins et al., 2025, Fig. 2)
and multi-query (N >= 1 reference clips) retrieval & threshold calibration.

Directory layout (scales cleanly to all 107 species without mixing tests or species):
    outputs/embeddings_baseline/
    ├── splits/<species>/split[.csv | _q<N>.csv]
    └── sigmoid_<protocol>[_q<N>_<agg>]/
        ├── sigmoid_summary.csv          # Aggregated summary across all completed species in this test
        ├── models_metadata.json         # Aggregated metadata across all completed species in this test
        ├── run.log
        └── <species>/
            ├── summary.csv
            ├── models_metadata.json
            ├── predictions/
            │   ├── <key>_train.csv
            │   └── <key>_test.csv
            └── plots/                   # Populated by plot_sigmoid_evaluation.py
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import DatasetSplitter
from src.metrics import Protocol
from src.models import SigmoidCalibrator
from src.models.sigmoid_calibrator import best_f1_sweep, compute_pr_curve_and_ap, compute_roc_auc
from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger

DEFAULT_TARGETS: list[tuple[str, list[str]]] = [
    (
        "white_throated_kingfisher_halcyon_smyrnensis",
        ["XC845718 - White-throated Kingfisher - Halcyon smyrnensis fokiensis_80.wav"],
    ),
    (
        "eurasian_wren_troglodytes_troglodytes",
        ["XC424381 - Winter Wren - Troglodytes hiemalis_12.wav"],
    ),
]

AGGREGATE_CHOICES = ("best", "mean", "median", "centroid")


def confusion_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    out = np.empty(len(y_true), dtype=object)
    out[(y_true == 1) & y_pred] = "TP"
    out[(y_true == 0) & y_pred] = "FP"
    out[(y_true == 1) & (~y_pred)] = "FN"
    out[(y_true == 0) & (~y_pred)] = "TN"
    return out


def domain_bounds_for(proto: Protocol) -> tuple[float | None, float | None]:
    if proto.name in ("euclidean", "sqeuclidean", "l2_norm_euclidean", "manhattan"):
        return 0.0, None
    if proto.name == "cosine_distance":
        return 0.0, 2.0
    if proto.name == "cosine_similarity":
        return -1.0, 1.0
    return None, None


def topk_precision(scores: np.ndarray, y_true: np.ndarray, k: int, *, higher_is_better: bool) -> float:
    if len(y_true) == 0:
        return float("nan")
    order = np.argsort(-scores if higher_is_better else scores, kind="mergesort")[: min(k, len(y_true))]
    return float(np.mean(y_true[order] == 1))


def score_candidates(proto: Protocol, query_X: np.ndarray, cand_X: np.ndarray, aggregate: str) -> np.ndarray:
    """Compute 1-D score vector `(M,)` from `(N_q, D)` query embeddings and `(M, D)` candidate embeddings."""
    if query_X.ndim == 1:
        query_X = query_X[None, :]
    if query_X.shape[0] == 0:
        raise ValueError("query_X is empty; at least one reference embedding is required.")
    if query_X.shape[0] == 1:
        return proto.compute(query_X[0], cand_X)
    if aggregate == "centroid":
        centroid_vec = np.mean(query_X, axis=0)
        return proto.compute(centroid_vec, cand_X)
    if aggregate in ("best", "mean", "median"):
        return proto.compute(query_X, cand_X, aggregate=aggregate)
    raise ValueError(f"Unsupported aggregate={aggregate!r}; choose from {AGGREGATE_CHOICES}.")


def parse_target_specs(raw_specs: Sequence[str] | None) -> list[tuple[str, list[str]]]:
    """Parse `--target-spec` entries into `(species, [ref1, ref2, ...])`.

    Supports both `species=ref1.wav;ref2.wav` (or `|`-separated) and repeating
    `--target-spec species=refK.wav` across multiple flags (merged in order, deduplicated).
    """
    if not raw_specs:
        return DEFAULT_TARGETS
    merged: dict[str, list[str]] = {}
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --target-spec {spec!r}; expected 'species_folder=ref1.wav' or 'species_folder=ref1.wav;ref2.wav'."
            )
        sp, refs_raw = spec.split("=", 1)
        sp = sp.strip()
        sep = ";" if ";" in refs_raw else ("|" if "|" in refs_raw else None)
        refs = [r.strip() for r in (refs_raw.split(sep) if sep else [refs_raw]) if r.strip()]
        if not refs:
            raise ValueError(f"No reference .wav files provided in --target-spec {spec!r}.")
        bucket = merged.setdefault(sp, [])
        for r in refs:
            if r not in bucket:
                bucket.append(r)
    return list(merged.items())


def _natural_key(name: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def discover_targets_from_ref_dir(
    ref_dir: str | Path,
    species_filter: Sequence[str] | None = None,
) -> list[tuple[str, list[str]]]:
    """Auto-discover `(species_folder, [ref1.wav, ...])` from populated folders in `data/reference_calls/`."""
    root = Path(ref_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Reference calls directory not found: {root}")

    if species_filter:
        candidate_dirs = []
        for sp in species_filter:
            sp_path = root / sp
            if not sp_path.is_dir():
                raise FileNotFoundError(f"Species folder {sp!r} not found under {root}")
            candidate_dirs.append(sp_path)
    else:
        candidate_dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name)

    discovered: list[tuple[str, list[str]]] = []
    for sp_path in candidate_dirs:
        wavs = sorted(
            (f.name for f in sp_path.iterdir() if f.is_file() and f.suffix.lower() == ".wav"),
            key=_natural_key,
        )
        if wavs:
            discovered.append((sp_path.name, wavs))
        elif species_filter:
            raise ValueError(f"Requested species folder {sp_path.name!r} in {root} contains 0 .wav files.")

    if not discovered:
        raise ValueError(f"No populated species folders containing .wav files found in {root}.")
    return discovered


def build_experiment_tag(n_ref_files: int, aggregate: str) -> str:
    """Keep N=1 keys concise; tag multi-query runs with `__q{N}_{aggregate}`."""
    return "" if n_ref_files == 1 else f"__q{n_ref_files}_{aggregate}"


def default_exp_dir_name(proto_name: str, targets: Sequence[tuple[str, list[str]]], aggregate: str) -> str:
    """Build a dedicated directory name per test so different protocols / N-query runs never mix."""
    n_counts = sorted({len(refs) for _, refs in targets})
    if n_counts == [1]:
        return f"sigmoid_{proto_name}"
    if len(n_counts) == 1:
        return f"sigmoid_{proto_name}_q{n_counts[0]}_{aggregate}"
    return f"sigmoid_{proto_name}_multiq_{aggregate}"


def rebuild_experiment_aggregates(sig_dir: Path) -> pd.DataFrame:
    """Aggregate per-species `summary.csv` and `models_metadata.json` into top-level experiment files.

    Allows running 1 species now and 106 species later without ever overwriting earlier species!
    """
    sp_summaries = []
    merged_meta: dict = {}
    for sp_dir in sorted(p for p in sig_dir.iterdir() if p.is_dir()):
        s_csv = sp_dir / "summary.csv"
        m_json = sp_dir / "models_metadata.json"
        if s_csv.exists():
            sp_summaries.append(pd.read_csv(s_csv))
        if m_json.exists():
            with open(m_json, "r", encoding="utf-8") as f:
                merged_meta.update(json.load(f))

    master_df = pd.concat(sp_summaries, ignore_index=True) if sp_summaries else pd.DataFrame()
    if len(master_df):
        master_df.to_csv(sig_dir / "sigmoid_summary.csv", index=False)
    with open(sig_dir / "models_metadata.json", "w", encoding="utf-8") as f:
        json.dump(merged_meta, f, indent=2)
    return master_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=str(REPO_ROOT / "data" / "birdnet-embeddings"))
    ap.add_argument("--out-dir", default=None,
                    help="Base output directory (default: outputs/embeddings_baseline, "
                         "or outputs/debug/embeddings_baseline when running in debug mode)")
    ap.add_argument("--exp-name", default=None,
                    help="Optional custom test folder under --out-dir (default: sigmoid_<protocol>[_q<N>_<agg>])")
    ap.add_argument("--protocols", nargs="+", default=["euclidean"],
                    help="One or more Protocol metric names (e.g., euclidean cosine_similarity)")
    ap.add_argument("--aggregate", choices=AGGREGATE_CHOICES, default="best",
                    help="How to combine N >= 1 reference queries into a 1-D score (default: best = min dist / max sim)")
    ap.add_argument("--train-ratio", type=float, default=0.70)
    ap.add_argument("--val-ratio", type=float, default=0.0)
    ap.add_argument("--p-thresholds", nargs="+", type=float, default=[0.80, 0.95])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-spec", action="append", default=None,
                    help="Override target(s): 'species_folder=ref1.wav;ref2.wav' (use ';' or '|' for N > 1 files)")
    ap.add_argument("--from-ref-dir", action="store_true",
                    help="Auto-discover all species folders in --ref-dir that contain .wav reference clips")
    ap.add_argument("--ref-dir", default=str(REPO_ROOT / "data" / "reference_calls"),
                    help="Root directory of per-species reference .wav folders (default: data/reference_calls)")
    ap.add_argument("--species", nargs="+", default=None,
                    help="Optional species folder name(s) to run selectively when using --from-ref-dir")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip species whose summary.csv and models_metadata.json already match current reference_files")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    debug_active = is_debug_mode(args.debug)
    out_base = resolve_output_dir("embeddings_baseline", args.out_dir, debug=debug_active)
    splits_root = out_base / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)
    main_logger = setup_logger("run_sigmoid_experiment", debug=debug_active)
    if debug_active:
        main_logger.info("[DEBUG MODE ACTIVE] Routing experiment outputs to isolated debug dir: %s", out_base)

    if args.target_spec:
        targets = parse_target_specs(args.target_spec)
    elif args.from_ref_dir:
        targets = discover_targets_from_ref_dir(args.ref_dir, species_filter=args.species)
        main_logger.info(
            "Discovered %d populated species folder(s) in %s: %s",
            len(targets),
            args.ref_dir,
            [(sp, len(refs)) for sp, refs in targets],
        )
    else:
        targets = DEFAULT_TARGETS
    splitter = DatasetSplitter(emb_dir=args.emb_dir)

    # Pre-compute / save leak-free splits on disk (store paths only to keep peak RAM low across 96+ species)
    split_paths_by_species: dict[str, Path] = {}
    for sp, ref_wavs in targets:
        n_refs = len(ref_wavs)
        split_fname = "split.csv" if n_refs == 1 else f"split_q{n_refs}.csv"
        sp_split_dir = splits_root / sp
        sp_split_dir.mkdir(parents=True, exist_ok=True)
        split_path = sp_split_dir / split_fname

        if args.skip_existing and split_path.exists():
            split_paths_by_species[sp] = split_path
            continue

        split_df = splitter.make_binary_split(
            target_species=sp,
            reference_files=ref_wavs,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        splitter.save_split_csv(split_df, split_path)
        split_paths_by_species[sp] = split_path
        del split_df
    gc.collect()

    # Run each protocol into its own isolated test directory, and each species into <test_dir>/<species>/
    for proto_raw in args.protocols:
        proto = Protocol(proto_raw)
        d_min, d_max = domain_bounds_for(proto)

        if args.exp_name:
            exp_folder = args.exp_name if len(args.protocols) == 1 else f"{args.exp_name}_{proto.name}"
        else:
            exp_folder = default_exp_dir_name(proto.name, targets, args.aggregate)

        sig_dir = out_base / exp_folder
        sig_dir.mkdir(parents=True, exist_ok=True)
        run_logger = setup_logger(f"sigmoid.{exp_folder}", run_log_file=sig_dir / "run.log", debug=debug_active)

        for sp_idx, (sp, ref_wavs) in enumerate(targets, start=1):
            n_refs = len(ref_wavs)
            q_tag = build_experiment_tag(n_refs, args.aggregate)

            # Per-species directory inside the test directory
            sp_dir = sig_dir / sp
            sp_pred_dir = sp_dir / "predictions"
            sp_plots_dir = sp_dir / "plots"

            if args.skip_existing and (sp_dir / "summary.csv").exists() and (sp_dir / "models_metadata.json").exists():
                try:
                    existing_meta = json.loads((sp_dir / "models_metadata.json").read_text(encoding="utf-8"))
                    if len(existing_meta) == 2 and all(m.get("reference_files") == ref_wavs for m in existing_meta.values()):
                        run_logger.info("Skipping already-completed [%s | %s] (%d/%d)", exp_folder, sp, sp_idx, len(targets))
                        continue
                except Exception:
                    pass

            split_df = splitter.load_split_csv(split_paths_by_species[sp])
            sp_pred_dir.mkdir(parents=True, exist_ok=True)
            sp_plots_dir.mkdir(parents=True, exist_ok=True)

            run_logger.info("=== [%s | %s] N_refs=%d (%s) | aggregate=%s ===",
                            exp_folder, sp, n_refs, "; ".join(ref_wavs), args.aggregate)

            sp_rows = []
            sp_meta = {}

            for version in ("v2", "v3"):
                data = splitter.load_arrays(split_df, version=version)
                q_mat = data.query_X  # shape (N_segments, D)

                s_train = score_candidates(proto, q_mat, data.train.X, args.aggregate)
                s_test = score_candidates(proto, q_mat, data.test.X, args.aggregate)

                cal = SigmoidCalibrator(higher_is_better=proto.higher_is_better)
                cal.fit(s_train, data.train.y)

                _, _, test_ap = compute_pr_curve_and_ap(s_test, data.test.y, higher_is_better=proto.higher_is_better)
                _, _, train_ap = compute_pr_curve_and_ap(s_train, data.train.y, higher_is_better=proto.higher_is_better)
                test_roc = compute_roc_auc(s_test, data.test.y, higher_is_better=proto.higher_is_better)
                _, _, _, _, best_f1_test, best_thr_test = best_f1_sweep(
                    s_test, data.test.y, higher_is_better=proto.higher_is_better
                )

                eff_agg = "single" if q_mat.shape[0] == 1 else args.aggregate
                row = {
                    "experiment": exp_folder,
                    "species": sp,
                    "n_reference_files": n_refs,
                    "n_query_segments": int(q_mat.shape[0]),
                    "aggregate": eff_agg,
                    "reference_files": "; ".join(ref_wavs),
                    "protocol": proto.name,
                    "version": version,
                    "train_pos": data.train.n_positives,
                    "train_neg": data.train.n_negatives,
                    "test_pos": data.test.n_positives,
                    "test_neg": data.test.n_negatives,
                    "beta_0": cal.beta_0,
                    "beta_1": cal.beta_1,
                    "max_prob_at_origin": cal.max_theoretical_prob,
                    "train_pr_auc": train_ap,
                    "test_pr_auc": test_ap,
                    "test_roc_auc": test_roc,
                    "test_top1_prec": topk_precision(s_test, data.test.y, 1, higher_is_better=proto.higher_is_better),
                    "test_top10_prec": topk_precision(s_test, data.test.y, 10, higher_is_better=proto.higher_is_better),
                    "test_top50_prec": topk_precision(s_test, data.test.y, 50, higher_is_better=proto.higher_is_better),
                    "test_oracle_best_f1": best_f1_test,
                    "test_oracle_best_cutoff": best_thr_test,
                }

                test_out = data.test.meta[["species", "file", "recording_id", "start_s", "end_s", "md5"]].copy()
                test_out["y_true"] = data.test.y
                test_out["score"] = s_test
                test_out["p_pred"] = cal.predict_proba(s_test)

                train_out = data.train.meta[["species", "file", "recording_id", "start_s", "end_s", "md5"]].copy()
                train_out["y_true"] = data.train.y
                train_out["score"] = s_train
                train_out["p_pred"] = cal.predict_proba(s_train)

                thr_dict = {}
                for p_star in args.p_thresholds:
                    tag = f"p{int(round(p_star * 100))}"
                    tr_res = cal.evaluate_threshold(s_train, data.train.y, p_star, domain_min=d_min, domain_max=d_max)
                    te_res = cal.evaluate_threshold(s_test, data.test.y, p_star, domain_min=d_min, domain_max=d_max)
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
                        pred_te = proto.is_match(s_test, te_res.cutoff)
                        pred_tr = proto.is_match(s_train, te_res.cutoff)
                    else:
                        pred_te = np.zeros(len(s_test), dtype=bool)
                        pred_tr = np.zeros(len(s_train), dtype=bool)
                    test_out[f"pred_{tag}"] = pred_te.astype(int)
                    test_out[f"outcome_{tag}"] = confusion_labels(data.test.y, pred_te)
                    train_out[f"pred_{tag}"] = pred_tr.astype(int)
                    train_out[f"outcome_{tag}"] = confusion_labels(data.train.y, pred_tr)

                key = f"{sp}__{proto.name}{q_tag}__{version}"
                rel_pred_test = f"{sp}/predictions/{key}_test.csv"
                rel_pred_train = f"{sp}/predictions/{key}_train.csv"
                test_out.to_csv(sp_pred_dir / f"{key}_test.csv", index=False)
                train_out.to_csv(sp_pred_dir / f"{key}_train.csv", index=False)

                sp_meta[key] = {
                    "experiment": exp_folder,
                    "species": sp,
                    "species_dir": sp,
                    "test_csv_relpath": rel_pred_test,
                    "train_csv_relpath": rel_pred_train,
                    "n_reference_files": n_refs,
                    "n_query_segments": int(q_mat.shape[0]),
                    "aggregate": eff_agg,
                    "reference_files": ref_wavs,
                    "reference_file": ref_wavs[0] if n_refs == 1 else f"{n_refs} files ({args.aggregate})",
                    "query_tag": q_tag,
                    "protocol": proto.name,
                    "higher_is_better": proto.higher_is_better,
                    "version": version,
                    "beta_0": cal.beta_0,
                    "beta_1": cal.beta_1,
                    "max_prob_at_origin": cal.max_theoretical_prob,
                    "test_pr_auc": test_ap,
                    "test_roc_auc": test_roc,
                    "test_oracle_best_f1": best_f1_test,
                    "test_oracle_best_cutoff": best_thr_test,
                    "thresholds": thr_dict,
                }
                sp_rows.append(row)
                run_logger.info(
                    "[%s | N=%d (%s) | %s | %s] Test PR-AUC=%.3f | Top10=%.2f | p80=(s*=%.3f, P=%.3f, R=%.3f, F1=%.3f) | p95=(s*=%.3f, P=%.3f, R=%.3f, F1=%.3f)",
                    sp, n_refs, eff_agg, proto.name, version, test_ap, row["test_top10_prec"],
                    row.get("cutoff_p80", float("nan")), row.get("test_prec_p80", float("nan")),
                    row.get("test_rec_p80", 0.0), row.get("test_f1_p80", 0.0),
                    row.get("cutoff_p95", float("nan")), row.get("test_prec_p95", float("nan")),
                    row.get("test_rec_p95", 0.0), row.get("test_f1_p95", 0.0),
                )

            # Save species-level summary & metadata inside <sig_dir>/<species>/
            pd.DataFrame(sp_rows).to_csv(sp_dir / "summary.csv", index=False)
            with open(sp_dir / "models_metadata.json", "w", encoding="utf-8") as f:
                json.dump(sp_meta, f, indent=2)
            run_logger.info("Saved species outputs to %s (%d/%d)", sp_dir, sp_idx, len(targets))
            del split_df
            if sp_idx % 15 == 0:
                gc.collect()

        # Rebuild top-level experiment summary across all completed species subfolders
        master_df = rebuild_experiment_aggregates(sig_dir)
        with pd.option_context("display.width", 260, "display.max_columns", None, "display.float_format", "{:.3f}".format):
            run_logger.info("Summary table (%s, %d rows):\n%s", exp_folder, len(master_df), master_df.to_string(index=False))
        run_logger.info("Updated experiment master summary at %s", sig_dir / "sigmoid_summary.csv")


if __name__ == "__main__":
    main()
