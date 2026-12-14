#!/usr/bin/env python3
"""Compare BirdNET v2 and v3 outputs produced by the Drive pipeline notebook.

Expected layout:  <root>/v2/<species>/<species>.csv   and   <root>/v3/<species>/<species>.csv
(plus the notebook's _manifest.csv / _skipped.csv per species folder).

Metrics are threshold-free and computed on the files BOTH versions processed, so the two
versions are compared on identical audio. Ground truth = the species in the folder name
(last two tokens are taken as the scientific name, e.g. common_myna_acridotheres_tristis).

Run:  python scripts/evaluation/compare_v2_v3.py [--test test2]      (paths come from the constants below; flags override them)
"""
import argparse
import os
import sys
from math import comb, exp, lgamma, log

from pathlib import Path

import numpy as np
import pandas as pd

# ---- paths / names (the only things to edit when the layout changes) ----
REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # this script lives in <repo>/scripts/evaluation/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import is_debug_mode, resolve_output_dir, setup_logger
EXPERIMENT = "birds_to_begin_with"
TEST_NAME = "test1"                                       # override with --test test2
LABELS_DIR = REPO_ROOT / "data" / "birdnet_labels"        # labels_v2.txt / labels_v3.txt
ALIASES_FILE = REPO_ROOT / "data" / "species_aliases.csv"  # optional: folder,v2_name,v3_name (or folder,scientific_name)
# results are read from <REPO_ROOT>/outputs/<EXPERIMENT>/<test>/{v2,v3}/<species>/


def norm(s):
    return str(s).lower().replace("_", " ").strip()


def label_sci(label):
    """Extract normalized scientific-name portion before '_' (falls back to full normalized label)."""
    s = str(label)
    return norm(s.split("_", 1)[0]) if "_" in s else norm(s)


def sci_name(folder):
    return " ".join(folder.lower().strip().split("_")[-2:])


def parse_targets(spec):
    """Split a pipe-separated alias string into a tuple of normalized target names."""
    return tuple(norm(part) for part in str(spec).split("|") if norm(part))


def matches_target(label, targets):
    ls = label_sci(label)
    ln = norm(label)
    return any(ls == t or t in ln for t in targets)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (b = only v2 correct, c = only v3 correct), overflow-safe."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    log_half = -n * log(2.0)
    log_n_fact = lgamma(n + 1)
    p_tail = sum(exp(log_n_fact - lgamma(i + 1) - lgamma(n - i + 1) + log_half) for i in range(k + 1))
    return min(1.0, 2.0 * p_tail)


def read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def file_level(df, targets):
    """Per file: is the target the top-1 / within the top-5 label after taking the max score over segments?"""
    df = df.assign(is_t=df["label"].map(lambda l: matches_target(l, targets)))
    agg = df.groupby(["file", "label"], as_index=False).agg(conf=("confidence", "max"), is_t=("is_t", "first"))
    agg["rank"] = agg.groupby("file")["conf"].rank(method="first", ascending=False)
    agg["top1"] = agg["rank"].eq(1) & agg["is_t"]
    agg["top5"] = agg["rank"].le(5) & agg["is_t"]
    agg["t_conf"] = agg["conf"].where(agg["is_t"])
    return agg.groupby("file").agg(top1=("top1", "any"), top5=("top5", "any"), target_max_conf=("t_conf", "max"))


def segment_top1(df, targets):
    """Share of 3-s segments whose single best label is the target."""
    if df.empty:
        return np.nan
    df = df.assign(is_t=df["label"].map(lambda l: matches_target(l, targets)))
    df["r"] = df.groupby(["file", "start_s"])["confidence"].rank(method="first", ascending=False)
    seg = (df["r"].eq(1) & df["is_t"]).groupby([df["file"], df["start_s"]]).any()
    return float(seg.mean()) if len(seg) else np.nan


def load_aliases(path):
    """Optional CSV with columns (folder, v2_name, v3_name) or legacy (folder, scientific_name).
    Supports pipe-separated synonyms (e.g. 'Ardea ibis|Ardea coromanda')."""
    if path and os.path.exists(path):
        d = pd.read_csv(path)
        out = {}
        if "v2_name" in d.columns and "v3_name" in d.columns:
            for f, v2, v3 in zip(d["folder"], d["v2_name"], d["v3_name"]):
                out[str(f).strip()] = (parse_targets(v2), parse_targets(v3))
        else:
            for f, sn in zip(d["folder"], d["scientific_name"]):
                t = parse_targets(sn)
                out[str(f).strip()] = (t, t)
        return out
    return {}


def suggest(path, targets, n=3):
    """Label lines that share the species epithet (last word), to help spot a renamed genus."""
    epithet = targets[0].split()[-1]
    with open(path, encoding="utf-8") as f:
        hits = [line.strip() for line in f if epithet in norm(line).split()]
    return hits[:n]


def in_labels(path, targets):
    if not path:
        return "unknown"
    with open(path, encoding="utf-8") as f:
        return any(matches_target(line.strip(), targets) for line in f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=TEST_NAME, help="test name under outputs/<experiment>/ (default: %(default)s)")
    ap.add_argument("--root", default=None, help="override the folder that contains v2/ and v3/")
    ap.add_argument("--v2-labels", default=None, help="text file with the v2 label list (default: data/birdnet_labels/labels_v2.txt if present)")
    ap.add_argument("--v3-labels", default=None, help="text file with the v3 label list (default: data/birdnet_labels/labels_v3.txt if present)")
    ap.add_argument("--aliases", default=None, help="CSV folder,scientific_name (default: data/species_aliases.csv if present)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--debug", action="store_true", help="Enable DEBUG logging on console")
    a = ap.parse_args()
    debug_active = is_debug_mode(a.debug)
    logger = setup_logger("compare_v2_v3", debug=debug_active)
    a.aliases = a.aliases or (str(ALIASES_FILE) if ALIASES_FILE.exists() else None)
    a.root = a.root or str(REPO_ROOT / "outputs" / EXPERIMENT / a.test)
    for attr, name in (("v2_labels", "labels_v2.txt"), ("v3_labels", "labels_v3.txt")):
        if getattr(a, attr) is None and (LABELS_DIR / name).exists():
            setattr(a, attr, str(LABELS_DIR / name))
    logger.info("root: %s | labels: %s | %s", a.root, a.v2_labels, a.v3_labels)
    if a.out:
        out = a.out
    elif debug_active:
        out = str(resolve_output_dir(Path(EXPERIMENT) / a.test / "comparison", debug=True))
        logger.info("[DEBUG MODE ACTIVE] Routing comparison outputs to: %s", out)
    else:
        out = os.path.join(a.root, "comparison")
    os.makedirs(out, exist_ok=True)

    species = sorted(set(os.listdir(os.path.join(a.root, "v2"))) & set(os.listdir(os.path.join(a.root, "v3"))))
    species = [s for s in species if os.path.isdir(os.path.join(a.root, "v2", s))]
    aliases = load_aliases(a.aliases)
    rows, per_file = [], []
    for sp in species:
        default_t = (sci_name(sp),)
        t2, t3 = aliases.get(sp.strip(), (default_t, default_t))
        d2, d3 = (os.path.join(a.root, v, sp) for v in ("v2", "v3"))
        r2, r3 = read(os.path.join(d2, sp + ".csv")), read(os.path.join(d3, sp + ".csv"))
        if r2 is None or r3 is None:
            logger.warning("%s: missing results csv in one version, skipped", sp)
            continue
        logger.debug("%s: target_v2=%s target_v3=%s | sample v2=%r | sample v3=%r",
                     sp, t2, t3, r2["label"].iloc[0], r3["label"].iloc[0])
        f2, f3 = file_level(r2, t2), file_level(r3, t3)
        m = f2.add_suffix("_v2").join(f3.add_suffix("_v3"), how="inner")
        common_files = set(m.index)
        r2_common = r2[r2["file"].isin(common_files)]
        r3_common = r3[r3["file"].isin(common_files)]
        sk = {v: read(os.path.join(d, "_skipped.csv")) for v, d in (("v2", d2), ("v3", d3))}
        m2, m3 = read(os.path.join(d2, "_manifest.csv")), read(os.path.join(d3, "_manifest.csv"))
        mismatch = np.nan
        if m2 is not None and m3 is not None:
            j = m2.merge(m3, on="file", suffixes=("_v2", "_v3"))
            mismatch = int((j["md5_v2"] != j["md5_v3"]).sum())
        row = {"species": sp, "files_v2": len(f2), "files_v3": len(f3), "files_common": len(m),
               "skipped_v2": 0 if sk["v2"] is None else len(sk["v2"]),
               "skipped_v3": 0 if sk["v3"] is None else len(sk["v3"]),
               "md5_mismatch": mismatch,
               "in_v2_labels": in_labels(a.v2_labels, t2), "in_v3_labels": in_labels(a.v3_labels, t3),
               "seg_top1_v2": segment_top1(r2_common, t2), "seg_top1_v3": segment_top1(r3_common, t3)}
        for name, lab_path, flag, targets in (("v2", a.v2_labels, row["in_v2_labels"], t2), ("v3", a.v3_labels, row["in_v3_labels"], t3)):
            if lab_path and flag is False:
                logger.warning("%s: %s is not in the %s labels (hit rates will be 0). Candidates: %s",
                               sp, targets, name, suggest(lab_path, targets) or "none")
        for k in ("top1", "top5"):
            x2, x3 = m[f"{k}_v2"].astype(bool), m[f"{k}_v3"].astype(bool)
            b, c = int((x2 & ~x3).sum()), int((~x2 & x3).sum())
            row.update({f"{k}_v2": x2.mean(), f"{k}_v3": x3.mean(), f"{k}_delta_v3_minus_v2": x3.mean() - x2.mean(),
                        f"{k}_only_v2": b, f"{k}_only_v3": c, f"{k}_mcnemar_p": mcnemar_exact(b, c)})
        rows.append(row)
        per_file.append(m.reset_index().assign(species=sp))

    res = pd.DataFrame(rows)
    if res.empty:
        raise SystemExit("nothing to compare")
    macro = res.select_dtypes("number").mean().to_dict()
    macro.update({"species": "MACRO MEAN"})
    for k in list(macro):  # averaging p-values or discordant counts across species is meaningless
        if "mcnemar_p" in k or "_only_" in k or k == "md5_mismatch":
            macro[k] = np.nan
    res = pd.concat([res, pd.DataFrame([macro])], ignore_index=True)
    res.to_csv(os.path.join(out, "comparison_per_species.csv"), index=False)
    pd.concat(per_file).to_csv(os.path.join(out, "comparison_per_file.csv"), index=False)
    show = ["species", "files_common", "top1_v2", "top1_v3", "top5_v2", "top5_v3", "top1_mcnemar_p", "top5_mcnemar_p",
            "seg_top1_v2", "seg_top1_v3", "skipped_v2", "skipped_v3", "md5_mismatch", "in_v2_labels", "in_v3_labels"]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        logger.info("\n%s", res[show].to_string(index=False))
    logger.info("Saved comparison outputs to %s", out)


if __name__ == "__main__":
    main()
