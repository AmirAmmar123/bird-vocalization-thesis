#!/usr/bin/env python3
"""Batch helper run under bn24 (/home/amir/envs/bn24/bin/python) to extract BirdNET v2.4.0 embeddings.

Uses birdnet_analyzer's official `iterate_audio_chunks(..., embeddings=True)` directly, avoiding
the optional perch_hoplite / ml_collections database wrapper while producing bit-identical
1024-D float32 embeddings.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import birdnet_analyzer.config as cfg
from birdnet_analyzer.analyze.utils import iterate_audio_chunks
from birdnet_analyzer.utils import ensure_model_exists

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import setup_logger

EMB_DIM_V2 = 1024


def _worker_init(config_dict):
    cfg.set_config(config_dict)


def _process_one(fpath):
    fname = os.path.basename(fpath)
    rows = []
    try:
        for s_start, s_end, emb in iterate_audio_chunks(fpath, embeddings=True):
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            rows.append((fname, float(s_start), float(s_end), vec))
        return fname, rows, None
    except Exception as exc:
        return fname, [], repr(exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--files-json", required=True, help="JSON file containing list of file names to process")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-meta-csv", required=True)
    ap.add_argument("--out-status-json", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fmin", type=int, default=0)
    ap.add_argument("--fmax", type=int, default=15000)
    ap.add_argument("--overlap", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    logger = setup_logger("extract_v2_batch", debug=args.debug)
    with open(args.files_json, "r", encoding="utf-8") as f:
        names = json.load(f)
    logger.debug("Starting v2 batch extraction for %d files (threads=%d)", len(names), args.threads)

    ensure_model_exists()
    cfg.MODEL_PATH = cfg.BIRDNET_MODEL_PATH
    cfg.LABELS_FILE = cfg.BIRDNET_LABELS_FILE
    cfg.SAMPLE_RATE = cfg.BIRDNET_SAMPLE_RATE
    cfg.SIG_LENGTH = cfg.BIRDNET_SIG_LENGTH
    cfg.SIG_OVERLAP = max(0.0, min(2.9, float(args.overlap)))
    cfg.AUDIO_SPEED = max(0.01, float(args.speed))
    cfg.BANDPASS_FMIN = max(0, min(cfg.SIG_FMAX, int(args.fmin)))
    cfg.BANDPASS_FMAX = max(cfg.SIG_FMIN, min(cfg.SIG_FMAX, int(args.fmax)))
    cfg.BATCH_SIZE = max(1, int(args.batch_size))

    paths = [os.path.join(args.input_dir, n) for n in names]
    n_workers = max(1, min(int(args.threads), len(paths))) if paths else 1

    if n_workers > 1:
        cfg.CPU_THREADS = n_workers
        cfg.TFLITE_THREADS = 1
        config_dict = cfg.get_config()
        with mp.Pool(processes=n_workers, initializer=_worker_init, initargs=(config_dict,)) as pool:
            results = pool.map(_process_one, paths)
    else:
        cfg.CPU_THREADS = 1
        cfg.TFLITE_THREADS = max(1, int(args.threads))
        results = [_process_one(p) for p in paths]

    meta_rows = []
    embs = []
    unprocessable = []
    errors = {}

    for fname, seg_rows, err in results:
        if err is not None or not seg_rows:
            unprocessable.append(fname)
            if err is not None:
                errors[fname] = err
            continue
        for f_name, s_start, s_end, vec in seg_rows:
            meta_rows.append({"file": f_name, "start_s": s_start, "end_s": s_end})
            embs.append(vec)

    if embs:
        arr = np.stack(embs, axis=0).astype(np.float32, copy=False)
    else:
        arr = np.empty((0, EMB_DIM_V2), dtype=np.float32)

    np.savez_compressed(args.out_npz, embeddings=arr)
    pd.DataFrame(meta_rows, columns=["file", "start_s", "end_s"]).to_csv(args.out_meta_csv, index=False)
    with open(args.out_status_json, "w", encoding="utf-8") as f:
        json.dump({"unprocessable": unprocessable, "errors": errors, "n_segments": int(arr.shape[0])}, f)
    if unprocessable:
        logger.warning("v2 batch had %d unprocessable file(s): %s", len(unprocessable), unprocessable[:5])
    logger.debug("Finished v2 batch: %d segments saved to %s", arr.shape[0], args.out_npz)


if __name__ == "__main__":
    main()
