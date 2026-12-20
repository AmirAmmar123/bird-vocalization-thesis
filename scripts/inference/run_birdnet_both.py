#!/usr/bin/env python3
"""Run BirdNET v2 (bn24) and v3 (bn3) over a test set, downloading each Drive audio batch ONCE.

Run with the bn3 environment (so BirdNET v3 stays loaded in memory while v2 runs via bn24):
    /home/amir/envs/bn3/bin/python scripts/inference/run_birdnet_both.py --test test3

Produces the exact same directory layout as scripts/inference/birds_to_begin_with.ipynb:
    outputs/<experiment>/<test>/{v2,v3}/<species>/{<species>.csv, _manifest.csv, _skipped.csv}
    outputs/<experiment>/<test>/{v2,v3}/run_info_<timestamp>.json
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from importlib import metadata
from pathlib import Path

import google_auth_httplib2
import httplib2
import pandas as pd
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import get_logger, setup_logger

# ================= DEFAULTS =================
ROOT = os.environ.get("THESIS_ROOT", str(REPO_ROOT))
KEY_FILE = os.environ.get(
    "GDRIVE_KEY_FILE",
    "/home/amir/Thesis/birdnet-google-service/striking-coil-513015-a3-988b405b11b4.json",
)
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

MIN_CONF = 0.0
TOP_N = 5
DOWNLOAD_TIMEOUT_S = 60
DOWNLOAD_RETRIES = 5
RESULT_SUFFIX = ".BirdNET.results.csv"
EMPTY_COLUMNS = ["file", "start_s", "end_s", "label", "confidence"]
TRACKED_PKGS = ("birdnet_analyzer", "birdnet", "tensorflow", "onnxruntime", "numpy", "pandas")
# ============================================

_thread_local = threading.local()
logger = get_logger("run_birdnet_both")


def log(msg, level="info"):
    getattr(logger, level)(msg)


def get_drive_service(creds):
    """One Drive service + httplib2.Http per worker thread (httplib2 is not thread-safe)."""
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
    """Download one Drive file with timeout + exponential backoff retries."""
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
            # Reset thread-local HTTP connection in case the socket went stale
            _thread_local.service = None
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"download failed after {DOWNLOAD_RETRIES} attempts: {last_err!r}")


def upsert_csv(path, df, key="file"):
    """Atomic, idempotent upsert by key column."""
    if df is None or len(df) == 0:
        return
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old[key].isin(set(df[key]))]
        df = pd.concat([old, df], ignore_index=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_done_set(output_species_dir, species_name):
    done = set()
    for p in (
        os.path.join(output_species_dir, f"{species_name}.csv"),
        os.path.join(output_species_dir, "_skipped.csv"),
    ):
        if os.path.exists(p):
            try:
                done |= set(pd.read_csv(p, usecols=["file"])["file"])
            except Exception:
                done |= set(pd.read_csv(p)["file"])
    return done


def find_matching_csvs(bird_query, csv_dir):
    """Exact stem match first, then escaped regex fallback."""
    q = bird_query.strip()
    exact = os.path.join(csv_dir, f"{q}.csv")
    if os.path.exists(exact):
        return [exact]

    tokens = [re.escape(tok) for tok in re.split(r"[\s_]+", q) if tok]
    flexible_pattern = r"[\s_]+".join(tokens)
    regex = re.compile(flexible_pattern, re.IGNORECASE)
    return sorted(
        os.path.join(csv_dir, fname)
        for fname in os.listdir(csv_dir)
        if fname.endswith(".csv") and regex.search(fname)
    )


def probe_env_info(python_exe, version_tag, chunk_size, v2_threads, v3_workers, v3_batch_size):
    """Query Python and package versions from the given interpreter."""
    code = (
        "import json, os, platform, sys; from importlib import metadata; "
        f"pkgs = {TRACKED_PKGS!r}; "
        "ver = lambda n: (metadata.version(n) if n in {d.metadata['Name'].lower().replace('-', '_') for d in metadata.distributions()} else None); "
        "out = {'env_name': os.path.basename(sys.prefix), 'python': platform.python_version(), 'packages': {}}; "
        "\nfor n in pkgs:\n"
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
        "packages": info["packages"],
        "policy": {
            "min_conf": MIN_CONF,
            "top_n": TOP_N,
            "chunk_size": chunk_size,
            "v2_threads": v2_threads if version_tag == "v2" else None,
            "v3_workers": v3_workers if version_tag == "v3" else None,
            "v3_batch_size": v3_batch_size if version_tag == "v3" else None,
        },
    }


def write_run_info(out_dir, info):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"run_info_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return path


def run_v2(bn24_python, input_dir, names, temp_out_dir, threads):
    """Run birdnet_analyzer 2.4.0 via bn24 python on the requested file names in input_dir."""
    os.makedirs(temp_out_dir, exist_ok=True)
    subset_dir = None
    try:
        # If only a subset of files in input_dir need v2, stage hardlinks/symlinks in a temp subdir.
        all_files = set(os.listdir(input_dir))
        if set(names) != all_files:
            subset_dir = temp_out_dir + "_in"
            os.makedirs(subset_dir, exist_ok=True)
            for n in names:
                src = os.path.join(input_dir, n)
                dst = os.path.join(subset_dir, n)
                try:
                    os.link(src, dst)
                except OSError:
                    os.symlink(src, dst)
            analyze_dir = subset_dir
        else:
            analyze_dir = input_dir

        cmd = [
            bn24_python, "-m", "birdnet_analyzer.analyze", analyze_dir,
            "-o", temp_out_dir,
            "-t", str(threads),
            "--min_conf", str(MIN_CONF),
            "--top_n", str(TOP_N),
            "--rtype", "csv",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-15:])
            raise RuntimeError(f"BirdNET v2 failed (exit {result.returncode}):\n{tail}")

        stem_to_name = {os.path.splitext(n)[0]: n for n in names}
        frames = []
        for path in glob.glob(os.path.join(temp_out_dir, "**", "*" + RESULT_SUFFIX), recursive=True):
            stem = os.path.basename(path)[: -len(RESULT_SUFFIX)]
            df = pd.read_csv(path)
            if df.empty:
                continue
            sci, com = df["Scientific name"].astype(str), df["Common name"].astype(str)
            frames.append(pd.DataFrame({
                "file": stem_to_name.get(stem, stem),
                "start_s": df["Start (s)"],
                "end_s": df["End (s)"],
                "label": sci + "_" + com,
                "confidence": df["Confidence"],
                "scientific_name": sci,
                "common_name": com,
            }))
        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EMPTY_COLUMNS)
        return out, set()
    finally:
        shutil.rmtree(temp_out_dir, ignore_errors=True)
        if subset_dir:
            shutil.rmtree(subset_dir, ignore_errors=True)


def run_v3(v3_model, input_dir, names, n_workers, batch_size):
    """Run BirdNET v3.0 ONNX model in memory on the requested file names."""
    paths = [os.path.join(input_dir, n) for n in names]
    preds = v3_model.predict(
        paths,
        top_k=TOP_N,
        default_confidence_threshold=MIN_CONF,
        n_workers=n_workers,
        batch_size=batch_size,
    )
    arr = preds.to_structured_array()
    df = pd.DataFrame({
        "file": [os.path.basename(str(x)) for x in arr["input"]],
        "start_s": arr["start_time"].astype(float),
        "end_s": arr["end_time"].astype(float),
        "label": arr["species_name"],
        "confidence": arr["confidence"].astype(float),
    })
    unprocessable = {os.path.basename(str(p)) for p in preds.unprocessable_inputs}
    return df, unprocessable


def save_version_batch(output_species_dir, species_name, batch_names, manifest_by_name, df, unprocessable):
    final_csv = os.path.join(output_species_dir, f"{species_name}.csv")
    skipped_csv = os.path.join(output_species_dir, "_skipped.csv")
    manifest_csv = os.path.join(output_species_dir, "_manifest.csv")

    found = set(df["file"]) if len(df) else set()
    skipped = [
        {"file": n, "reason": "unprocessable audio" if n in unprocessable else "no predictions"}
        for n in batch_names if n not in found
    ]
    manifest_rows = [manifest_by_name[n] for n in batch_names]

    upsert_csv(final_csv, df)
    upsert_csv(manifest_csv, pd.DataFrame(manifest_rows))
    upsert_csv(skipped_csv, pd.DataFrame(skipped))
    return len(found), len(skipped)


def process_species(
    creds,
    csv_path,
    temp_species_dir,
    out_base,
    species_name,
    versions,
    bn24_python,
    v3_model,
    chunk_size,
    download_workers,
    v2_threads,
    v3_workers,
    v3_batch_size,
):
    with open(csv_path, mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    done_by_v = {}
    out_dir_by_v = {}
    for v in versions:
        d = os.path.join(out_base, v, species_name)
        os.makedirs(d, exist_ok=True)
        out_dir_by_v[v] = d
        done_by_v[v] = load_done_set(d, species_name)

    todo = [r for r in rows if any(r["File Name"] not in done_by_v[v] for v in versions)]
    n_batches = (len(todo) + chunk_size - 1) // chunk_size
    done_counts = ", ".join(f"{v}:{len(done_by_v[v])}/{len(rows)}" for v in versions)
    log(f"  {species_name}: {len(rows)} files ({done_counts}), {len(todo)} to download in {n_batches} batch(es)")

    if not todo:
        return {"listed": len(rows), "todo": 0, "download_failed": 0}

    download_failed = []
    stats = {v: {"processed": 0, "skipped": 0} for v in versions}

    for b, i in enumerate(range(0, len(todo), chunk_size), start=1):
        chunk = todo[i : i + chunk_size]
        t0 = time.monotonic()
        os.makedirs(temp_species_dir, exist_ok=True)
        try:
            manifest_by_name = {}
            with ThreadPoolExecutor(max_workers=download_workers) as pool:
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
                        m = fut.result()
                        manifest_by_name[fname] = m
                    except Exception as e:
                        download_failed.append((fname, str(e)))

            t_dl = time.monotonic() - t0
            ok_names = [row["File Name"] for row in chunk if row["File Name"] in manifest_by_name]
            if not ok_names:
                log(f"    Batch {b}/{n_batches}: all {len(chunk)} downloads failed!")
                continue

            v_timings = []
            if "v2" in versions:
                need_v2 = [n for n in ok_names if n not in done_by_v["v2"]]
                if need_v2:
                    t1 = time.monotonic()
                    df2, unp2 = run_v2(
                        bn24_python,
                        temp_species_dir,
                        need_v2,
                        os.path.join(out_dir_by_v["v2"], "_temp_v2_batch"),
                        v2_threads,
                    )
                    p2, s2 = save_version_batch(
                        out_dir_by_v["v2"], species_name, need_v2, manifest_by_name, df2, unp2
                    )
                    stats["v2"]["processed"] += p2
                    stats["v2"]["skipped"] += s2
                    done_by_v["v2"].update(need_v2)
                    v_timings.append(f"v2:{time.monotonic() - t1:.1f}s({p2}ok/{s2}sk)")

            if "v3" in versions:
                need_v3 = [n for n in ok_names if n not in done_by_v["v3"]]
                if need_v3:
                    t1 = time.monotonic()
                    df3, unp3 = run_v3(v3_model, temp_species_dir, need_v3, v3_workers, v3_batch_size)
                    p3, s3 = save_version_batch(
                        out_dir_by_v["v3"], species_name, need_v3, manifest_by_name, df3, unp3
                    )
                    stats["v3"]["processed"] += p3
                    stats["v3"]["skipped"] += s3
                    done_by_v["v3"].update(need_v3)
                    v_timings.append(f"v3:{time.monotonic() - t1:.1f}s({p3}ok/{s3}sk)")

            log(
                f"    Batch {b}/{n_batches} ({len(ok_names)} files): "
                f"dl:{t_dl:.1f}s | {' | '.join(v_timings)} | total:{time.monotonic() - t0:.1f}s"
            )
        finally:
            if os.path.exists(temp_species_dir):
                shutil.rmtree(temp_species_dir, ignore_errors=True)

    if download_failed:
        logger.warning("%d download(s) failed for %s: %s", len(download_failed), species_name, download_failed[:3])
    return {"listed": len(rows), "todo": len(todo), "download_failed": len(download_failed), **stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="birds_to_begin_with")
    ap.add_argument("--test", default="test3")
    ap.add_argument("--versions", choices=["both", "v2", "v3"], default="both")
    ap.add_argument("--chunk-size", type=int, default=100)
    ap.add_argument("--download-workers", type=int, default=6)
    ap.add_argument("--v2-threads", type=int, default=8)
    ap.add_argument("--v3-workers", type=int, default=4)
    ap.add_argument("--v3-batch-size", type=int, default=16)
    ap.add_argument("--bn24-python", default="/home/amir/envs/bn24/bin/python")
    ap.add_argument("--limit-species", type=int, default=None, help="only process first N species (for testing)")
    ap.add_argument("--log-file", default=None, help="per-run log file path (default: <out_base>/run.log)")
    ap.add_argument("--debug", action="store_true", help="enable DEBUG logging on console")
    args = ap.parse_args()

    versions = ["v2", "v3"] if args.versions == "both" else [args.versions]
    test_txt = os.path.join(ROOT, "data", "test", args.experiment, args.test, f"{args.test}.txt")
    csv_dir = os.path.join(ROOT, "data", "Birds Israel filtered training set")
    out_base = os.path.join(ROOT, "outputs", args.experiment, args.test)
    temp_root = os.path.join(ROOT, "data", "temp_audio_staging", args.test)
    os.makedirs(out_base, exist_ok=True)

    global logger
    log_path = args.log_file or os.path.join(out_base, "run.log")
    logger = setup_logger("run_birdnet_both", run_log_file=log_path, debug=args.debug)

    log(f"Starting BirdNET pipeline | test={args.test} | versions={versions} | chunk={args.chunk_size}")

    # Record run_info for each active version
    if "v2" in versions:
        info_v2 = probe_env_info(
            args.bn24_python, "v2", args.chunk_size, args.v2_threads, args.v3_workers, args.v3_batch_size
        )
        p2 = write_run_info(os.path.join(out_base, "v2"), info_v2)
        log(f"v2 env={info_v2['env_name']} pkgs={info_v2['packages']} -> {p2}")

    v3_model = None
    if "v3" in versions:
        info_v3 = probe_env_info(
            sys.executable, "v3", args.chunk_size, args.v2_threads, args.v3_workers, args.v3_batch_size
        )
        p3 = write_run_info(os.path.join(out_base, "v3"), info_v3)
        log(f"v3 env={info_v3['env_name']} pkgs={info_v3['packages']} -> {p3}")
        import birdnet
        log("Loading BirdNET v3.0 (onnx) model into memory...")
        v3_model = birdnet.load("acoustic", "3.0", "onnx")
        log(f"BirdNET v3.0 loaded ({len(v3_model.species_list)} species).")

    log("Authenticating with Google Drive service account...")
    creds = service_account.Credentials.from_service_account_file(KEY_FILE, scopes=SCOPES)
    log("Authentication ready.")

    with open(test_txt, "r", encoding="utf-8") as f:
        queries = [line.strip() for line in f if line.strip()]
    if args.limit_species is not None:
        queries = queries[: args.limit_species]
    log(f"Loaded {len(queries)} species from {test_txt}")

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
                out_base=out_base,
                species_name=sp,
                versions=versions,
                bn24_python=args.bn24_python,
                v3_model=v3_model,
                chunk_size=args.chunk_size,
                download_workers=args.download_workers,
                v2_threads=args.v2_threads,
                v3_workers=args.v3_workers,
                v3_batch_size=args.v3_batch_size,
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
