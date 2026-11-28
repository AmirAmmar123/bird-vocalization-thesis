#!/usr/bin/env python3
"""Verify integrity & alignment of extracted BirdNET v2/v3 embeddings, and provide a loader helper.

Run:
    /home/amir/envs/bn3/bin/python scripts/embeddings/verify_embeddings.py
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import get_logger, setup_logger

DEFAULT_EMB_DIR = REPO_ROOT / "data" / "birdnet-embeddings"
EXPECTED_DIM = {"v2": 1024, "v3": 1280}
logger = get_logger("verify_embeddings")


def load_embeddings(emb_dir=DEFAULT_EMB_DIR, version="v3", species=None):
    """Load and stack embeddings + metadata across species into (X [N, D], meta_df).

    Args:
        emb_dir: Path to data/birdnet-embeddings.
        version: 'v2' or 'v3'.
        species: Optional iterable of species folder names (defaults to all sorted subfolders).
    """
    v_dir = Path(emb_dir) / version
    if species is None:
        species = sorted(p.name for p in v_dir.iterdir() if p.is_dir())

    arrays, frames = [], []
    for sp in species:
        sp_dir = v_dir / sp
        npz_path = sp_dir / "embeddings.npz"
        meta_path = sp_dir / "metadata.csv"
        if not npz_path.exists() or not meta_path.exists():
            continue
        with np.load(npz_path) as data:
            arr = data["embeddings"].astype(np.float32, copy=False)
        meta = pd.read_csv(meta_path)
        meta["species"] = sp
        arrays.append(arr)
        frames.append(meta)

    if not arrays:
        return np.empty((0, EXPECTED_DIM[version]), dtype=np.float32), pd.DataFrame()
    X = np.concatenate(arrays, axis=0)
    meta_df = pd.concat(frames, ignore_index=True)
    meta_df["global_idx"] = np.arange(len(meta_df), dtype=np.int64)
    return X, meta_df


def verify_version(emb_dir, version):
    v_dir = Path(emb_dir) / version
    if not v_dir.exists():
        logger.warning("[%s] directory not found: %s", version, v_dir)
        return {}

    exp_dim = EXPECTED_DIM[version]
    stats = {}
    issues = []
    total_segs, total_files, total_bytes = 0, 0, 0

    for sp_dir in sorted(p for p in v_dir.iterdir() if p.is_dir()):
        sp = sp_dir.name
        npz_path = sp_dir / "embeddings.npz"
        meta_path = sp_dir / "metadata.csv"
        man_path = sp_dir / "_manifest.csv"
        if not npz_path.exists() or not meta_path.exists():
            issues.append(f"{version}/{sp}: missing embeddings.npz or metadata.csv")
            continue

        with np.load(npz_path) as data:
            arr = data["embeddings"]
        meta = pd.read_csv(meta_path)

        if arr.ndim != 2 or arr.shape[1] != exp_dim:
            issues.append(f"{version}/{sp}: bad shape {arr.shape}, expected (*, {exp_dim})")
        if arr.dtype != np.float32:
            issues.append(f"{version}/{sp}: dtype {arr.dtype} != float32")
        if len(meta) != arr.shape[0]:
            issues.append(f"{version}/{sp}: meta rows ({len(meta)}) != emb rows ({arr.shape[0]})")
        if not np.isfinite(arr).all():
            issues.append(f"{version}/{sp}: contains NaN or Inf!")
        zero_rows = int((np.linalg.norm(arr, axis=1) == 0).sum()) if len(arr) else 0
        if zero_rows:
            issues.append(f"{version}/{sp}: {zero_rows} zero-norm embedding(s)")

        n_files = int(meta["file"].nunique())
        n_recs = int(meta["recording_id"].nunique()) if "recording_id" in meta.columns else -1
        total_segs += len(arr)
        total_files += n_files
        total_bytes += npz_path.stat().st_size

        md5_map = {}
        if man_path.exists():
            man = pd.read_csv(man_path)
            md5_map = dict(zip(man["file"], man["md5"]))

        stats[sp] = {"segments": len(arr), "files": n_files, "recordings": n_recs, "md5": md5_map}

    logger.info(
        "[%s] %d species | %s files | %s segments | %.1f MB compressed | issues=%d",
        version, len(stats), f"{total_files:,}", f"{total_segs:,}", total_bytes / 1e6, len(issues),
    )
    for msg in issues[:20]:
        logger.warning("  %s", msg)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=str(DEFAULT_EMB_DIR))
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    global logger
    logger = setup_logger("verify_embeddings", debug=args.debug)

    s2 = verify_version(args.emb_dir, "v2")
    s3 = verify_version(args.emb_dir, "v3")

    common = sorted(set(s2) & set(s3))
    md5_mismatches = 0
    count_diffs = []
    for sp in common:
        if s2[sp]["files"] != s3[sp]["files"] or s2[sp]["segments"] != s3[sp]["segments"]:
            count_diffs.append((sp, s2[sp]["files"], s3[sp]["files"], s2[sp]["segments"], s3[sp]["segments"]))
        shared_f = set(s2[sp]["md5"]) & set(s3[sp]["md5"])
        for f in shared_f:
            if s2[sp]["md5"][f] != s3[sp]["md5"][f]:
                md5_mismatches += 1

    log_fn = logger.error if md5_mismatches else logger.info
    log_fn("[v2 vs v3] %d common species | MD5 mismatches=%d | count diffs=%d", len(common), md5_mismatches, len(count_diffs))
    for d in count_diffs[:10]:
        logger.warning("  segment count diff: %s", d)


if __name__ == "__main__":
    main()
