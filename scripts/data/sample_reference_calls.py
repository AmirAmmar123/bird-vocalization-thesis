#!/usr/bin/env python3
"""Sample and download 3–5 clean reference calls per bird species into `data/reference_calls/`.

Selection rules per bird species:
  1. Target count `N`:
       - `N = 3` calls if the species folder has `< 300` clips
       - `N = 5` calls if the species folder has `>= 300` clips
       - Capped at `max(1, n_recordings - 2)` so at least 2 independent recordings always remain
         for the 70/30 train/test split after recording-level holdout (`excluded_query_recording`).
  2. Clean call ranking (Zero-Shot scores from `outputs/birds_to_begin_with/test3/{v2,v3}/`):
       - Matches target species scientific name (honoring `data/species_aliases.csv`).
       - Scores each 3-second clip by target confidence across BirdNET v2.4 & v3.0, with a small
         penalty for loud competing background species so single-species clean calls rank highest.
       - Selects at most ONE clip per distinct Xeno-Canto `recording_id` (`XC...`), while avoiding
         giant recordings that would consume too many positive clips during recording holdout.
  3. Safety & Idempotency:
       - Skips non-bird/noise folders and exact duplicate secondary folders by default.
       - Skips any species folder in `data/reference_calls/<species>/` that already has `.wav` files
         (unless `--overwrite` is passed).
       - Verifies downloaded `.wav` MD5 checksums against `_manifest.csv`.
       - In debug mode (`--debug` / VS Code `F5`), routes downloads & manifest to
         `outputs/debug/reference_calls/` so `data/reference_calls/` stays untouched.

Usage:
    # Preview selection across all bird species without downloading (dry run):
    /home/amir/envs/bn24/bin/python scripts/data/sample_reference_calls.py --dry-run

    # Download 3-5 reference .wav calls per bird species from Google Drive (run in bn3):
    /home/amir/envs/bn3/bin/python scripts/data/sample_reference_calls.py
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger

DEFAULT_KEY_FILE = os.environ.get(
    "GDRIVE_KEY_FILE",
    "/home/amir/Thesis/birdnet-google-service/striking-coil-513015-a3-988b405b11b4.json",
)
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
DOWNLOAD_TIMEOUT_S = 60
DOWNLOAD_RETRIES = 5

NON_BIRD_NOISE_FOLDERS = frozenset({
    "amphibian_amphibian",
    "anthropogenic_noise_anthropogenic_noise",
    "canis_aureus_golden_jackal",
    "human_speech_human_vocal",
    "insect_insect",
    "mammal_mammal",
    "natural_noise_natural_noise",
    "nothing_nothing_nothing_nothing",
})

DUPLICATE_SECONDARY_FOLDERS = frozenset({
    "winter_wren_troglodytes_troglodytes",          # 100% MD5 duplicate of eurasian_wren
    "short_toed_snake_eagle Circaetus_gallicus_2",  # 99.2% MD5 duplicate of short_toed_snake_eagle
    "great_reed_warbler_acrocephalus_arundinaceus", # 39-clip QA subset of Great reed warbler (500)
})

# Species absent from BirdNET v2.4 label vocabulary (rely on v3 confidence alone)
V3_ONLY_SPECIES = frozenset({
    "pygmy_cormorant_phalacrocorax_pygmeus",
    "canis_aureus_golden_jackal",
})

_thread_local = threading.local()


def _norm(s: str) -> str:
    return str(s).lower().replace("_", " ").strip()


def _label_sci(label: str) -> str:
    s = str(label)
    return _norm(s.split("_", 1)[0]) if "_" in s else _norm(s)


def _default_sci_name(folder: str) -> str:
    return " ".join(folder.lower().strip().split("_")[-2:])


def _parse_targets(spec: str) -> tuple[str, ...]:
    return tuple(_norm(part) for part in str(spec).split("|") if _norm(part))


def load_species_aliases(aliases_csv: Path) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    if not aliases_csv.exists():
        return {}
    df = pd.read_csv(aliases_csv)
    out: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for _, r in df.iterrows():
        folder = str(r["folder"]).strip()
        out[folder] = (_parse_targets(r["v2_name"]), _parse_targets(r["v3_name"]))
    return out


def _matches_target(label: str, targets: tuple[str, ...]) -> bool:
    ls = _label_sci(label)
    ln = _norm(label)
    return any(ls == t or t in ln for t in targets)


def _score_zero_shot_csv(csv_path: Path, targets: tuple[str, ...]) -> pd.DataFrame:
    """Aggregate per-file `(target_conf, other_conf, top_any_conf)` from a BirdNET Top-5 CSV."""
    if not csv_path.exists():
        return pd.DataFrame(columns=["file", "target_conf", "other_conf", "top_any_conf"])
    df = pd.read_csv(csv_path, usecols=["file", "label", "confidence"])
    if df.empty:
        return pd.DataFrame(columns=["file", "target_conf", "other_conf", "top_any_conf"])

    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
    is_target = df["label"].map(lambda lbl: _matches_target(lbl, targets))

    t_conf = df[is_target].groupby("file")["confidence"].max().rename("target_conf")
    o_conf = df[~is_target].groupby("file")["confidence"].max().rename("other_conf")
    any_conf = df.groupby("file")["confidence"].max().rename("top_any_conf")

    merged = pd.concat([t_conf, o_conf, any_conf], axis=1).fillna(0.0).reset_index()
    return merged


def select_species_reference_calls(
    species: str,
    *,
    emb_v2_dir: Path,
    drive_csv_dir: Path,
    zeroshot_root: Path,
    aliases: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
    clip_threshold: int = 300,
    n_small: int = 3,
    n_large: int = 5,
    min_remaining_clip_frac: float = 0.55,
) -> list[dict]:
    """Select `3` (`<300` clips) or `5` (`>=300` clips) cleanest calls from distinct `XC` recordings."""
    sp_emb_dir = emb_v2_dir / species
    meta_path = sp_emb_dir / "metadata.csv"
    man_path = sp_emb_dir / "_manifest.csv"
    drive_csv_path = drive_csv_dir / f"{species.replace('/', '_')}.csv"

    meta = pd.read_csv(meta_path, usecols=["file", "recording_id"]).drop_duplicates("file")
    if man_path.exists():
        man = pd.read_csv(man_path, usecols=["file", "file_id", "md5"]).drop_duplicates("file")
        df = meta.merge(man, on="file", how="left")
    else:
        drive_df = pd.read_csv(drive_csv_path).rename(columns={"File Name": "file", "File ID": "file_id"})
        df = meta.merge(drive_df[["file", "file_id"]].drop_duplicates("file"), on="file", how="left")
        df["md5"] = None

    df = df[df["file_id"].notna()].copy()
    n_clips = len(df)
    n_recs = int(df["recording_id"].nunique())
    if n_clips == 0 or n_recs == 0:
        return []

    desired_n = n_small if n_clips < clip_threshold else n_large
    # Always leave at least 2 recordings (when n_recs >= 3) so 70/30 train & test both get >= 1 recording
    target_n = min(desired_n, max(1, n_recs - 2)) if n_recs >= 3 else 1

    default_t = (_default_sci_name(species),)
    t2, t3 = aliases.get(species.strip(), (default_t, default_t))

    s2 = _score_zero_shot_csv(zeroshot_root / "v2" / species / f"{species}.csv", t2)
    s3 = _score_zero_shot_csv(zeroshot_root / "v3" / species / f"{species}.csv", t3)

    df = df.merge(
        s2.rename(columns={"target_conf": "conf_v2", "other_conf": "other_v2", "top_any_conf": "any_v2"}),
        on="file",
        how="left",
    ).merge(
        s3.rename(columns={"target_conf": "conf_v3", "other_conf": "other_v3", "top_any_conf": "any_v3"}),
        on="file",
        how="left",
    )
    for col in ("conf_v2", "other_v2", "any_v2", "conf_v3", "other_v3", "any_v3"):
        df[col] = df[col].fillna(0.0)

    if species in V3_ONLY_SPECIES:
        target_score = df["conf_v3"]
        other_pen = 0.10 * df["other_v3"]
    else:
        hi = np.maximum(df["conf_v2"], df["conf_v3"])
        lo = np.minimum(df["conf_v2"], df["conf_v3"])
        target_score = 0.60 * hi + 0.40 * lo
        other_pen = 0.10 * np.maximum(df["other_v2"], df["other_v3"])

    has_target_hit = (target_score > 0.0).astype(float)
    # Primary rank: clips with true target-species hit, pure & high confidence.
    # Fallback tie-breaker (if a mislabeled/alias folder has <N target hits): strongest vocalization clip.
    fallback_vocal = 0.5 * (df["any_v2"] + df["any_v3"])
    df["clean_score"] = np.where(
        has_target_hit > 0,
        1.0 + target_score - other_pen,
        0.5 * fallback_vocal,
    )

    rec_sizes = df.groupby("recording_id")["file"].count().rename("rec_slices")
    df = df.merge(rec_sizes, on="recording_id", how="left")

    # Best (cleanest) single clip per distinct recording_id
    df_sorted = df.sort_values(
        by=["clean_score", "conf_v3", "conf_v2", "rec_slices", "file"],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    )
    per_rec = df_sorted.drop_duplicates(subset=["recording_id"], keep="first").reset_index(drop=True)

    # Greedily select `target_n` recordings while keeping >= min_remaining_clip_frac of clips for train/test
    max_heldout_clips = int(round((1.0 - min_remaining_clip_frac) * n_clips))
    chosen_rows: list[pd.Series] = []
    chosen_recs: set[str] = set()
    used_slices = 0

    for _, row in per_rec.iterrows():
        if len(chosen_rows) >= target_n:
            break
        if used_slices + int(row["rec_slices"]) <= max_heldout_clips:
            chosen_rows.append(row)
            chosen_recs.add(str(row["recording_id"]))
            used_slices += int(row["rec_slices"])

    # If strict holdout budget found fewer than target_n (e.g. a small folder dominated by a few long recordings),
    # fill remaining slots preferring smaller recordings first among high-scoring candidates
    if len(chosen_rows) < target_n:
        remaining = per_rec[~per_rec["recording_id"].isin(chosen_recs)]
        for _, row in remaining.iterrows():
            if len(chosen_rows) >= target_n:
                break
            # Never consume the very last 2 clips in the folder
            if used_slices + int(row["rec_slices"]) <= n_clips - 2:
                chosen_rows.append(row)
                chosen_recs.add(str(row["recording_id"]))
                used_slices += int(row["rec_slices"])

    results = []
    for rank_idx, row in enumerate(chosen_rows, start=1):
        results.append({
            "species": species,
            "n_species_clips": n_clips,
            "n_species_recordings": n_recs,
            "target_n": target_n,
            "rank": rank_idx,
            "file": str(row["file"]),
            "file_id": str(row["file_id"]),
            "recording_id": str(row["recording_id"]),
            "recording_slices_held_out": int(row["rec_slices"]) - 1,
            "conf_v2": round(float(row["conf_v2"]), 4),
            "conf_v3": round(float(row["conf_v3"]), 4),
            "clean_score": round(float(row["clean_score"] - 1.0 if row["clean_score"] >= 1.0 else row["clean_score"]), 4),
            "expected_md5": None if pd.isna(row["md5"]) else str(row["md5"]),
        })
    return results


def _md5_of(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_drive_service(creds):
    import google_auth_httplib2
    import httplib2
    from googleapiclient.discovery import build

    svc = getattr(_thread_local, "service", None)
    if svc is None:
        authed_http = google_auth_httplib2.AuthorizedHttp(
            creds, http=httplib2.Http(timeout=DOWNLOAD_TIMEOUT_S)
        )
        svc = build("drive", "v3", http=authed_http, cache_discovery=False)
        _thread_local.service = svc
    return svc


def _download_one_wav(creds, item: dict, dest_root: Path) -> dict:
    from googleapiclient.http import MediaIoBaseDownload

    sp_dir = dest_root / item["species"]
    sp_dir.mkdir(parents=True, exist_ok=True)
    dest_path = sp_dir / item["file"]
    tmp_path = sp_dir / f".tmp_{os.getpid()}_{threading.get_ident()}_{item['file']}"

    last_err = None
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        try:
            service = _get_drive_service(creds)
            request = service.files().get_media(fileId=item["file_id"], supportsAllDrives=True)
            with io.FileIO(str(tmp_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=DOWNLOAD_RETRIES)

            actual_md5 = _md5_of(tmp_path)
            if item.get("expected_md5") and actual_md5 != item["expected_md5"]:
                raise ValueError(
                    f"MD5 mismatch for {item['file']}: got {actual_md5}, expected {item['expected_md5']}"
                )
            tmp_path.replace(dest_path)
            out = dict(item)
            out["downloaded_md5"] = actual_md5
            out["bytes"] = dest_path.stat().st_size
            out["status"] = "downloaded"
            return out
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            time.sleep(min(2.0 * attempt, 8.0))
    raise RuntimeError(f"Failed downloading {item['species']}/{item['file']} ({item['file_id']}): {last_err!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=str(REPO_ROOT / "data" / "birdnet-embeddings"))
    ap.add_argument("--drive-csv-dir", default=str(REPO_ROOT / "data" / "Birds Israel filtered training set"))
    ap.add_argument("--zeroshot-root", default=str(REPO_ROOT / "outputs" / "birds_to_begin_with" / "test3"))
    ap.add_argument("--aliases-csv", default=str(REPO_ROOT / "data" / "species_aliases.csv"))
    ap.add_argument("--ref-dir", default=None,
                    help="Target reference_calls root (default: data/reference_calls, "
                         "or outputs/debug/reference_calls in debug mode)")
    ap.add_argument("--key-file", default=DEFAULT_KEY_FILE)
    ap.add_argument("--clip-threshold", type=int, default=300,
                    help="Species with fewer clips get --n-small calls; >= threshold get --n-large calls")
    ap.add_argument("--n-small", type=int, default=3)
    ap.add_argument("--n-large", type=int, default=5)
    ap.add_argument("--species", nargs="+", default=None,
                    help="Optional subset of species folder names to sample")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-sample even if a species folder already contains .wav files")
    ap.add_argument("--include-duplicates", action="store_true",
                    help="Also sample the 3 secondary duplicate/QA folders")
    ap.add_argument("--include-non-bird", action="store_true",
                    help="Also sample non-bird / noise folders")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true",
                    help="Compute & save selection manifest without downloading .wav files from Drive")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    debug_active = is_debug_mode(args.debug)
    logger = setup_logger("sample_reference_calls", debug=debug_active)

    if args.ref_dir is not None:
        ref_root = Path(args.ref_dir)
    elif debug_active:
        ref_root = resolve_output_dir("reference_calls", debug=True)
        logger.info("[DEBUG MODE ACTIVE] Routing sampled reference calls to isolated dir: %s", ref_root)
    else:
        ref_root = REPO_ROOT / "data" / "reference_calls"
    ref_root.mkdir(parents=True, exist_ok=True)

    emb_v2_dir = Path(args.emb_dir) / "v2"
    drive_csv_dir = Path(args.drive_csv_dir)
    zeroshot_root = Path(args.zeroshot_root)
    aliases = load_species_aliases(Path(args.aliases_csv))

    all_folders = sorted(p.name for p in emb_v2_dir.iterdir() if p.is_dir())
    if args.species:
        req = set(args.species)
        missing = sorted(req - set(all_folders))
        if missing:
            raise ValueError(f"Unknown species folder(s): {missing}")
        candidate_folders = [sp for sp in all_folders if sp in req]
    else:
        candidate_folders = []
        for sp in all_folders:
            if not args.include_non_bird and sp in NON_BIRD_NOISE_FOLDERS:
                continue
            if not args.include_duplicates and sp in DUPLICATE_SECONDARY_FOLDERS:
                continue
            candidate_folders.append(sp)

    # Check production data/reference_calls too when in debug mode? No, check target ref_root
    # (and in production mode ref_root IS data/reference_calls, skipping your 3 curated folders!)
    prod_ref_root = REPO_ROOT / "data" / "reference_calls"
    skipped_existing: list[str] = []
    plan: list[dict] = []

    for sp in candidate_folders:
        existing_in_target = list((ref_root / sp).glob("*.wav")) if (ref_root / sp).is_dir() else []
        existing_in_prod = list((prod_ref_root / sp).glob("*.wav")) if (prod_ref_root / sp).is_dir() else []
        if not args.overwrite and (existing_in_target or existing_in_prod):
            skipped_existing.append(sp)
            continue

        picks = select_species_reference_calls(
            sp,
            emb_v2_dir=emb_v2_dir,
            drive_csv_dir=drive_csv_dir,
            zeroshot_root=zeroshot_root,
            aliases=aliases,
            clip_threshold=args.clip_threshold,
            n_small=args.n_small,
            n_large=args.n_large,
        )
        plan.extend(picks)

    plan_df = pd.DataFrame(plan)
    n_target_species = int(plan_df["species"].nunique()) if len(plan_df) else 0
    logger.info(
        "Selection plan ready | target_species_to_sample=%d | skipped_already_populated=%d (%s) | total_wav_clips=%d",
        n_target_species,
        len(skipped_existing),
        skipped_existing,
        len(plan_df),
    )

    manifest_out = ref_root / "_sampled_reference_manifest.csv"
    if len(plan_df):
        plan_df.to_csv(manifest_out, index=False)
        logger.info("Saved selection manifest to %s", manifest_out)

    if args.dry_run or plan_df.empty:
        if args.dry_run:
            logger.info("[DRY RUN] No files downloaded. Re-run without --dry-run (under bn3) to download .wav files.")
        return

    from google.oauth2 import service_account

    if not Path(args.key_file).is_file():
        raise FileNotFoundError(f"Google Drive service account key not found: {args.key_file}")
    creds = service_account.Credentials.from_service_account_file(args.key_file, scopes=SCOPES)

    logger.info("Downloading %d .wav reference clips across %d species (workers=%d)...",
                len(plan), n_target_species, args.workers)
    completed_rows: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = {pool.submit(_download_one_wav, creds, item, ref_root): item for item in plan}
        for idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            completed_rows.append(res)
            if idx % 25 == 0 or idx == len(plan):
                logger.info("Progress: %d/%d .wav files downloaded (%.1fs elapsed)",
                            idx, len(plan), time.time() - t0)

    done_df = pd.DataFrame(completed_rows).sort_values(["species", "rank"]).reset_index(drop=True)
    done_df.to_csv(manifest_out, index=False)
    logger.info(
        "Completed! Downloaded & MD5-verified %d reference .wav files into %s in %.1fs.",
        len(done_df),
        ref_root,
        time.time() - t0,
    )


if __name__ == "__main__":
    main()
