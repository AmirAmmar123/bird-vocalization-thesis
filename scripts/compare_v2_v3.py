#!/usr/bin/env python3
"""Compare BirdNET v2 and v3 outputs produced by the Drive pipeline notebook.

Expected layout:  <root>/v2/<species>/<species>.csv   and   <root>/v3/<species>/<species>.csv
(plus the notebook's _manifest.csv / _skipped.csv per species folder).

Metrics are threshold-free and computed on the files BOTH versions processed, so the two
versions are compared on identical audio. Ground truth = the species in the folder name
(last two tokens are taken as the scientific name, e.g. common_myna_acridotheres_tristis).

Run:  python compare_v2_v3.py --root outputs/test1 [--v2-labels labels_v2.txt --v3-labels labels_v3.txt]
"""
import argparse
import os
from math import comb

import numpy as np
import pandas as pd


def norm(s):
    return str(s).lower().replace("_", " ").strip()


def sci_name(folder):
    return " ".join(folder.lower().split("_")[-2:])


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (b = only v2 correct, c = only v3 correct)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def file_level(df, sci):
    """Per file: is the target the top-1 / within the top-5 label after taking the max score over segments?"""
    df = df.assign(is_t=df["label"].map(lambda l: sci in norm(l)))
    agg = df.groupby(["file", "label"], as_index=False).agg(conf=("confidence", "max"), is_t=("is_t", "first"))
    agg["rank"] = agg.groupby("file")["conf"].rank(method="first", ascending=False)
    agg["top1"] = agg["rank"].eq(1) & agg["is_t"]
    agg["top5"] = agg["rank"].le(5) & agg["is_t"]
    agg["t_conf"] = agg["conf"].where(agg["is_t"])
    return agg.groupby("file").agg(top1=("top1", "any"), top5=("top5", "any"), target_max_conf=("t_conf", "max"))


def segment_top1(df, sci):
    """Share of 3-s segments whose single best label is the target."""
    df = df.assign(is_t=df["label"].map(lambda l: sci in norm(l)))
    df["r"] = df.groupby(["file", "start_s"])["confidence"].rank(method="first", ascending=False)
    seg = (df["r"].eq(1) & df["is_t"]).groupby([df["file"], df["start_s"]]).any()
    return float(seg.mean()) if len(seg) else np.nan


def in_labels(path, sci):
    if not path:
        return "unknown"
    with open(path, encoding="utf-8") as f:
        return any(sci in norm(line) for line in f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/test1")
    ap.add_argument("--v2-labels", default=None, help="text file with the v2 label list (one per line)")
    ap.add_argument("--v3-labels", default=None, help="text file with the v3 label list (one per line)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "comparison")
    os.makedirs(out, exist_ok=True)

    species = sorted(set(os.listdir(os.path.join(a.root, "v2"))) & set(os.listdir(os.path.join(a.root, "v3"))))
    species = [s for s in species if os.path.isdir(os.path.join(a.root, "v2", s))]
    rows, per_file = [], []
    for sp in species:
        sci = sci_name(sp)
        d2, d3 = (os.path.join(a.root, v, sp) for v in ("v2", "v3"))
        r2, r3 = read(os.path.join(d2, sp + ".csv")), read(os.path.join(d3, sp + ".csv"))
        if r2 is None or r3 is None:
            print(f"[!] {sp}: missing results csv in one version, skipped")
            continue
        print(f"{sp}: target='{sci}'  sample v2 label: {r2['label'].iloc[0]!r}  sample v3 label: {r3['label'].iloc[0]!r}")
        f2, f3 = file_level(r2, sci), file_level(r3, sci)
        m = f2.add_suffix("_v2").join(f3.add_suffix("_v3"), how="inner")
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
               "in_v2_labels": in_labels(a.v2_labels, sci), "in_v3_labels": in_labels(a.v3_labels, sci),
               "seg_top1_v2": segment_top1(r2, sci), "seg_top1_v3": segment_top1(r3, sci)}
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
    res = pd.concat([res, pd.DataFrame([macro])], ignore_index=True)
    res.to_csv(os.path.join(out, "comparison_per_species.csv"), index=False)
    pd.concat(per_file).to_csv(os.path.join(out, "comparison_per_file.csv"), index=False)
    show = ["species", "files_common", "top1_v2", "top1_v3", "top5_v2", "top5_v3", "top1_mcnemar_p", "top5_mcnemar_p",
            "seg_top1_v2", "seg_top1_v3", "skipped_v2", "skipped_v3", "md5_mismatch", "in_v2_labels", "in_v3_labels"]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\n" + res[show].to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
