#!/usr/bin/env python3
"""Extract BirdNET v2.4.0 (1024-D) and BirdNET v3.0 (1280-D) embeddings in one pass.

Downloads each Google Drive batch ONCE, extracts both v2 (via bn24 helper) and v3 (in-process)
on identical local audio bytes, and stores compact float32 embeddings + metadata under:
    data/birdnet-embeddings/v2/<species>/{embeddings.npz, metadata.csv, _manifest.csv, _skipped.csv}
    data/birdnet-embeddings/v3/<species>/{embeddings.npz, metadata.csv, _manifest.csv, _skipped.csv}

Run under the bn3 environment:
    /home/amir/envs/bn3/bin/python scripts/embeddings/extract_embeddings_both.py --species-list data/birdnet-embeddings/pilot_14.txt
    /home/amir/envs/bn3/bin/python scripts/embeddings/extract_embeddings_both.py --species-list data/test/birds_to_begin_with/test3/test3.txt
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import google_auth_httplib2
import httplib2
import numpy as np
import pandas as pd
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

# ================= DEFAULTS =================
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import get_logger, setup_logger

ROOT = os.environ.get("THESIS_ROOT", str(REPO_ROOT))
KEY_FILE = os.environ.get(
    "GDRIVE_KEY_FILE",
    "/home/amir/Thesis/birdnet-google-service/striking-coil-513015-a3-988b405b11b4.json",
)
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

DEFAULT_OUT_DIR = os.path.join(ROOT, "data", "birdnet-embeddings")
DEFAULT_SPECIES_LIST = os.path.join(ROOT, "data", "test", "birds_to_begin_with", "test3", "test3.txt")
V2_BATCH_SCRIPT = str(Path(__file__).resolve().parent / "extract_v2_batch.py")

DOWNLOAD_TIMEOUT_S = 60
DOWNLOAD_RETRIES = 5
TRACKED_PKGS = ("birdnet_analyzer", "birdnet", "tensorflow", "onnxruntime", "numpy", "pandas")
META_COLUMNS = ["row_idx", "file", "recording_id", "start_s", "end_s"]
# ============================================

_thread_local = threading.local()
logger = get_logger("extract_embeddings_both")


def log(msg, level="info"):
    getattr(logger, level)(msg)


def parse_recording_id(filename):
    """Extract source recording ID for leak-free group splits.

    Examples:
      'XC841866 - Common Myna - Acridotheres tristis tristis_21.wav' -> 'XC841866'
      'siteA_20230501_12.wav'                                        -> 'siteA_20230501'
    """
    m = re.match(r"^(XC\d+)\b", str(filename).strip(), re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m_sm = re.search(r"([A-Z0-9]+_\d{8}_\d{6})", str(filename).strip(), re.IGNORECASE)
    if m_sm:
        return m_sm.group(1).upper()
    stem = os.path.splitext(os.path.basename(str(filename)))[0]
    return re.sub(r"_\d+$", "", stem)


def get_drive_service(creds):
    svc = getattr(_thread_local, "service", None)
    if svc is None:
        authed_http = google_auth_httplib2.AuthorizedHttp(
            creds, http=httplib2.Http(timeout=DOWNLOAD_TIMEOUT_S)
        )
        svc = build("drive", "v3", http=authed_http, cache_discovery=False)
        _thread_local.service = svc
    return svc


def md5_of(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(creds, file_id, file_name, dest):
    last_err = None
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        try:
            service = get_drive_service(creds)
            request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
            with io.FileIO(dest, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=DOWNLOAD_RETRIES)
            return {
                "file": file_name,
                "file_id": file_id,
                "md5": md5_of(dest),
                "bytes": os.path.getsize(dest),
            }
        except Exception as e:
            last_err = e
            if os.path.exists(dest):
                try:
                    os.remove(dest)
                except OSError:
                    pass
            _thread_local.service = None
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"download failed after {DOWNLOAD_RETRIES} attempts: {last_err!r}")


def upsert_csv(path, df, key="file"):
    if df is None or len(df) == 0:
        return
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old[key].isin(set(df[key]))]
        df = pd.concat([old, df], ignore_index=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def upsert_embeddings(npz_path, meta_path, new_embs, new_meta_df):
    """Atomically upsert (embeddings.npz, metadata.csv) keyed by 'file'."""
    if new_meta_df is None or len(new_meta_df) == 0:
        return

    new_embs = np.asarray(new_embs, dtype=np.float32)
    assert len(new_meta_df) == new_embs.shape[0], (
        f"meta/embedding row mismatch: {len(new_meta_df)} vs {new_embs.shape[0]}"
    )

    new_meta_df = new_meta_df.copy()
    if "recording_id" not in new_meta_df.columns:
        new_meta_df["recording_id"] = new_meta_df["file"].map(parse_recording_id)

    if os.path.exists(npz_path) and os.path.exists(meta_path):
        old_meta = pd.read_csv(meta_path)
        with np.load(npz_path) as data:
            old_embs = data["embeddings"].astype(np.float32, copy=False)
        keep_mask = ~old_meta["file"].isin(set(new_meta_df["file"])).values
        old_meta = old_meta.loc[keep_mask].reset_index(drop=True)
        old_embs = old_embs[keep_mask]
        merged_meta = pd.concat([old_meta[["file", "recording_id", "start_s", "end_s"]],
                                 new_meta_df[["file", "recording_id", "start_s", "end_s"]]],
                                ignore_index=True)
        merged_embs = np.concatenate([old_embs, new_embs], axis=0) if len(old_embs) else new_embs
    else:
        merged_meta = new_meta_df[["file", "recording_id", "start_s", "end_s"]].reset_index(drop=True)
        merged_embs = new_embs

    merged_meta.insert(0, "row_idx", np.arange(len(merged_meta), dtype=np.int64))

    # Note: np.savez_compressed appends '.npz' unless the path already ends with '.npz'.
    tmp_npz = npz_path[:-4] + ".tmp.npz"
    tmp_meta = meta_path + ".tmp"
    np.savez_compressed(tmp_npz, embeddings=merged_embs)
    merged_meta[META_COLUMNS].to_csv(tmp_meta, index=False)
    os.replace(tmp_npz, npz_path)
    os.replace(tmp_meta, meta_path)


def load_done_set(species_dir):
    done = set()
    for p in (os.path.join(species_dir, "metadata.csv"), os.path.join(species_dir, "_skipped.csv")):
        if os.path.exists(p):
            try:
                done |= set(pd.read_csv(p, usecols=["file"])["file"])
            except Exception:
                done |= set(pd.read_csv(p)["file"])
    return done


def find_matching_csvs(bird_query, csv_dir):
    q = bird_query.strip()
    exact = os.path.join(csv_dir, f"{q}.csv")
    if os.path.exists(exact):
        return [exact]

    tokens = [re.escape(tok) for tok in re.split(r"[\s_]+", q) if tok]
    regex = re.compile(r"[\s_]+".join(tokens), re.IGNORECASE)
    return sorted(
        os.path.join(csv_dir, fname)
        for fname in os.listdir(csv_dir)
        if fname.endswith(".csv") and regex.search(fname)
    )


def probe_env_info(python_exe, version_tag, emb_dim, args):
    code = (
        "import json, os, platform, sys; from importlib import metadata; "
        f"pkgs = {TRACKED_PKGS!r}; "
        "out = {'env_name': os.path.basename(sys.prefix), 'python': platform.python_version(), 'packages': {}};\n"
        "for n in pkgs:\n"
        "  try:\n    out['packages'][n] = metadata.version(n)\n"
        "  except metadata.PackageNotFoundError:\n    out['packages'][n] = None\n"
        "print(json.dumps(out))"
    )
    res = subprocess.run([python_exe, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(res.stdout.strip())
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "version_tag": version_tag,
        "env_name": info["env_name"],
        "python": info["python"],
        "embedding_dim": emb_dim,
        "dtype": "float32",
        "packages": info["packages"],
        "policy": {
            "segment_size_s": 3.0,
            "overlap_s": args.overlap,
            "bandpass_fmin": args.fmin,
            "bandpass_fmax": args.fmax,
            "speed": 1.0,
            "chunk_size": args.chunk_size,
            "v2_threads": args.v2_threads if version_tag == "v2" else None,
            "v2_batch_size": args.v2_batch_size if version_tag == "v2" else None,
            "v3_workers": args.v3_workers if version_tag == "v3" else None,
            "v3_batch_size": args.v3_batch_size if version_tag == "v3" else None,
        },
    }


def write_run_info(out_dir, info):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"run_info_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return path


def run_v2_embeddings(bn24_python, input_dir, names, args):
    """Run bn24 embedding batch helper -> (embeddings float32 [N,1024], meta DataFrame, unprocessable set)."""
    with tempfile.TemporaryDirectory(prefix="bn24_emb_") as td:
        files_json = os.path.join(td, "files.json")
        out_npz = os.path.join(td, "emb.npz")
        out_meta = os.path.join(td, "meta.csv")
        out_status = os.path.join(td, "status.json")
        with open(files_json, "w", encoding="utf-8") as f:
            json.dump(names, f)

        cmd = [
            bn24_python, V2_BATCH_SCRIPT,
            "--input-dir", input_dir,
            "--files-json", files_json,
            "--out-npz", out_npz,
            "--out-meta-csv", out_meta,
            "--out-status-json", out_status,
            "--threads", str(args.v2_threads),
            "--batch-size", str(args.v2_batch_size),
            "--fmin", str(args.fmin),
            "--fmax", str(args.fmax),
            "--overlap", str(args.overlap),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-20:])
            raise RuntimeError(f"BirdNET v2 embeddings failed (exit {res.returncode}):\n{tail}")

        with np.load(out_npz) as data:
            embs = data["embeddings"].astype(np.float32, copy=True)
        meta_df = pd.read_csv(out_meta)
        with open(out_status, "r", encoding="utf-8") as f:
            status = json.load(f)
        return embs, meta_df, set(status.get("unprocessable", []))


def run_v3_embeddings(v3_model, input_dir, names, args):
    """Run BirdNET v3.0 ONNX encoder in memory -> (embeddings float32 [N,1280], meta DataFrame, unprocessable set)."""
    paths = [os.path.join(input_dir, n) for n in names]
    enc = v3_model.encode(
        paths,
        n_workers=args.v3_workers,
        batch_size=args.v3_batch_size,
        overlap_duration_s=args.overlap,
        bandpass_fmin=args.fmin,
        bandpass_fmax=args.fmax,
        speed=1.0,
        segment_size_s=3.0,
    )
    sa = enc.to_structured_array()
    if len(sa) > 0:
        embs = np.asarray(sa["embedding"], dtype=np.float32)
        meta_df = pd.DataFrame({
            "file": [os.path.basename(str(x)) for x in sa["input"]],
            "start_s": sa["start_time"].astype(float),
            "end_s": sa["end_time"].astype(float),
        })
    else:
        embs = np.empty((0, v3_model.get_embeddings_dim()), dtype=np.float32)
        meta_df = pd.DataFrame(columns=["file", "start_s", "end_s"])

    unp_attr = enc.unprocessable_inputs
    unp_raw = unp_attr() if callable(unp_attr) else unp_attr
    unprocessable = {os.path.basename(str(p)) for p in unp_raw}
    return embs, meta_df, unprocessable


def save_version_batch(species_dir, batch_names, manifest_by_name, embs, meta_df, unprocessable):
    npz_path = os.path.join(species_dir, "embeddings.npz")
    meta_path = os.path.join(species_dir, "metadata.csv")
    skipped_csv = os.path.join(species_dir, "_skipped.csv")
    manifest_csv = os.path.join(species_dir, "_manifest.csv")

    found = set(meta_df["file"]) if len(meta_df) else set()
    skipped = [
        {"file": n, "reason": "unprocessable audio" if n in unprocessable else "no embeddings"}
        for n in batch_names if n not in found
    ]
    manifest_rows = [manifest_by_name[n] for n in batch_names]

    upsert_embeddings(npz_path, meta_path, embs, meta_df)
    upsert_csv(manifest_csv, pd.DataFrame(manifest_rows))
    upsert_csv(skipped_csv, pd.DataFrame(skipped))
    return len(found), len(skipped), int(embs.shape[0])


def process_species(creds, csv_path, temp_species_dir, out_base, species_name, versions, v3_model, args):
    with open(csv_path, mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    done_by_v = {}
    dir_by_v = {}
    for v in versions:
        d = os.path.join(out_base, v, species_name)
        os.makedirs(d, exist_ok=True)
        dir_by_v[v] = d
        done_by_v[v] = load_done_set(d)

    todo = [r for r in rows if any(r["File Name"] not in done_by_v[v] for v in versions)]
    n_batches = (len(todo) + args.chunk_size - 1) // args.chunk_size
    done_counts = ", ".join(f"{v}:{len(done_by_v[v])}/{len(rows)}" for v in versions)
    log(f"  {species_name}: {len(rows)} files ({done_counts}), {len(todo)} to download in {n_batches} batch(es)")

    if not todo:
        return {"listed": len(rows), "todo": 0, "download_failed": 0}

    download_failed = []
    for b, i in enumerate(range(0, len(todo), args.chunk_size), start=1):
        chunk = todo[i : i + args.chunk_size]
        t0 = time.monotonic()
        os.makedirs(temp_species_dir, exist_ok=True)
        try:
            manifest_by_name = {}
            with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
                futs = {
                    pool.submit(
                        download_one,
                        creds,
                        row["File ID"],
                        row["File Name"],
                        os.path.join(temp_species_dir, row["File Name"]),
                    ): row["File Name"]
                    for row in chunk
                }
                for fut in as_completed(futs):
                    fname = futs[fut]
                    try:
                        manifest_by_name[fname] = fut.result()
                    except Exception as e:
                        download_failed.append((fname, str(e)))

            t_dl = time.monotonic() - t0
            ok_names = [row["File Name"] for row in chunk if row["File Name"] in manifest_by_name]
            if not ok_names:
                logger.error("Batch %d/%d: all %d downloads failed!", b, n_batches, len(chunk))
                continue

            v_timings = []
            if "v2" in versions:
                need_v2 = [n for n in ok_names if n not in done_by_v["v2"]]
                if need_v2:
                    t1 = time.monotonic()
                    e2, m2, u2 = run_v2_embeddings(args.bn24_python, temp_species_dir, need_v2, args)
                    p2, s2, seg2 = save_version_batch(dir_by_v["v2"], need_v2, manifest_by_name, e2, m2, u2)
                    done_by_v["v2"].update(need_v2)
                    v_timings.append(f"v2:{time.monotonic() - t1:.1f}s({p2}f/{seg2}seg/{s2}sk)")

            if "v3" in versions:
                need_v3 = [n for n in ok_names if n not in done_by_v["v3"]]
                if need_v3:
                    t1 = time.monotonic()
                    e3, m3, u3 = run_v3_embeddings(v3_model, temp_species_dir, need_v3, args)
                    p3, s3, seg3 = save_version_batch(dir_by_v["v3"], need_v3, manifest_by_name, e3, m3, u3)
                    done_by_v["v3"].update(need_v3)
                    v_timings.append(f"v3:{time.monotonic() - t1:.1f}s({p3}f/{seg3}seg/{s3}sk)")

            log(
                f"    Batch {b}/{n_batches} ({len(ok_names)} files): "
                f"dl:{t_dl:.1f}s | {' | '.join(v_timings)} | total:{time.monotonic() - t0:.1f}s"
            )
        finally:
            if os.path.exists(temp_species_dir):
                shutil.rmtree(temp_species_dir, ignore_errors=True)

    if download_failed:
        logger.warning("%d download(s) failed for %s: %s", len(download_failed), species_name, download_failed[:3])
    return {"listed": len(rows), "todo": len(todo), "download_failed": len(download_failed)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species-list", default=DEFAULT_SPECIES_LIST,
                    help="Text file with one species query/stem per line (default: test3.txt)")
    ap.add_argument("--csv-dir", default=os.path.join(ROOT, "data", "Birds Israel filtered training set"),
                    help="Directory containing per-folder Drive CSV manifests")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="Root output directory containing v2/ and v3/ (default: data/birdnet-embeddings)")
    ap.add_argument("--versions", choices=["both", "v2", "v3"], default="both")
    ap.add_argument("--chunk-size", type=int, default=100)
    ap.add_argument("--download-workers", type=int, default=6)
    ap.add_argument("--v2-threads", type=int, default=8)
    ap.add_argument("--v2-batch-size", type=int, default=32)
    ap.add_argument("--v3-workers", type=int, default=4)
    ap.add_argument("--v3-batch-size", type=int, default=16)
    ap.add_argument("--fmin", type=int, default=0)
    ap.add_argument("--fmax", type=int, default=15000)
    ap.add_argument("--overlap", type=float, default=0.0)
    ap.add_argument("--bn24-python", default="/home/amir/envs/bn24/bin/python")
    ap.add_argument("--limit-species", type=int, default=None, help="Only process first N species")
    ap.add_argument("--log-file", default=None, help="Per-run log path (default: <out-dir>/run.log)")
    ap.add_argument("--debug", action="store_true", help="Enable DEBUG logging on console")
    args = ap.parse_args()

    versions = ["v2", "v3"] if args.versions == "both" else [args.versions]
    csv_dir = args.csv_dir
    temp_root = os.path.join(ROOT, "data", "temp_audio_staging", "embeddings")
    os.makedirs(args.out_dir, exist_ok=True)

    global logger
    log_path = args.log_file or os.path.join(args.out_dir, "run.log")
    logger = setup_logger("extract_embeddings_both", run_log_file=log_path, debug=args.debug)

    log(f"Starting BirdNET embeddings pipeline | out={args.out_dir} | versions={versions} | chunk={args.chunk_size}")

    if "v2" in versions:
        info_v2 = probe_env_info(args.bn24_python, "v2", 1024, args)
        p2 = write_run_info(os.path.join(args.out_dir, "v2"), info_v2)
        log(f"v2 env={info_v2['env_name']} dim=1024 pkgs={info_v2['packages']} -> {p2}")

    v3_model = None
    if "v3" in versions:
        import birdnet
        log("Loading BirdNET v3.0 (onnx) model into memory...")
        v3_model = birdnet.load("acoustic", "3.0", "onnx")
        emb_dim_v3 = int(v3_model.get_embeddings_dim())
        info_v3 = probe_env_info(sys.executable, "v3", emb_dim_v3, args)
        p3 = write_run_info(os.path.join(args.out_dir, "v3"), info_v3)
        log(f"v3 env={info_v3['env_name']} dim={emb_dim_v3} pkgs={info_v3['packages']} -> {p3}")

    log("Authenticating with Google Drive service account...")
    creds = service_account.Credentials.from_service_account_file(KEY_FILE, scopes=SCOPES)
    log("Authentication ready.")

    with open(args.species_list, "r", encoding="utf-8") as f:
        queries = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    if args.limit_species is not None:
        queries = queries[: args.limit_species]
    log(f"Loaded {len(queries)} species from {args.species_list}")

    t_start = time.monotonic()
    total_files_done = 0
    unmatched = []

    for idx, query in enumerate(queries, start=1):
        matched = find_matching_csvs(query, csv_dir)
        if not matched:
            log(f"[{idx}/{len(queries)}] [!] No CSV matched '{query}', skipping.")
            unmatched.append(query)
            continue

        for csv_path in matched:
            sp = os.path.splitext(os.path.basename(csv_path))[0]
            log(f"[{idx}/{len(queries)}] === {sp} ===")
            res = process_species(
                creds=creds,
                csv_path=csv_path,
                temp_species_dir=os.path.join(temp_root, sp),
                out_base=args.out_dir,
                species_name=sp,
                versions=versions,
                v3_model=v3_model,
                args=args,
            )
            total_files_done += res["todo"]
            elapsed = time.monotonic() - t_start
            if total_files_done > 0:
                rate = total_files_done / elapsed
                log(f"  Progress: {idx}/{len(queries)} species | {total_files_done} new files in {elapsed/60:.1f} min ({rate:.2f} files/s)")

    shutil.rmtree(temp_root, ignore_errors=True)
    log(f"Finished all {len(queries)} species in {(time.monotonic() - t_start)/60:.1f} min! Unmatched: {unmatched}")


if __name__ == "__main__":
    main()
