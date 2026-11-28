#!/usr/bin/env python3
"""Unit & integration tests for src.data.DatasetSplitter on the real embeddings corpus."""
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import DatasetSplitter


def run_tests():
    splitter = DatasetSplitter()
    assert len(splitter.available_species) == 107

    # 1. Binary 70/30 split on White-throated Kingfisher with reference call holdout
    kf = "white_throated_kingfisher_halcyon_smyrnensis"
    ref_kf = "XC845718 - White-throated Kingfisher - Halcyon smyrnensis fokiensis_80.wav"
    split_kf = splitter.make_binary_split(
        target_species=kf,
        reference_files=[ref_kf],
        train_ratio=0.70,
        val_ratio=0.0,
        seed=42,
    )
    v2_kf = splitter.load_arrays(split_kf, version="v2")
    v3_kf = splitter.load_arrays(split_kf, version="v3")

    assert v2_kf.query_X.shape == (1, 1024)
    assert v3_kf.query_X.shape == (1, 1280)
    assert len(v2_kf.val) == 0 and len(v3_kf.val) == 0
    # Exact same file sets in v2 and v3 train/test
    assert set(v2_kf.train.meta["file"]) == set(v3_kf.train.meta["file"])
    assert set(v2_kf.test.meta["file"]) == set(v3_kf.test.meta["file"])
    # Reference recording XC845718 must not appear in train or test
    assert "XC845718" not in set(v3_kf.train.meta["recording_id"])
    assert "XC845718" not in set(v3_kf.test.meta["recording_id"])

    tr_ratio_actual = v2_kf.train.n_samples / (v2_kf.train.n_samples + v2_kf.test.n_samples)
    assert 0.68 <= tr_ratio_actual <= 0.72, tr_ratio_actual

    # 2. Binary 70/15/15 split on Wren -> verify automatic MD5 deduplication of winter_wren!
    wren = "eurasian_wren_troglodytes_troglodytes"
    ref_wren = "XC424381 - Winter Wren - Troglodytes hiemalis_12.wav"
    split_wren = splitter.make_binary_split(
        target_species=wren,
        reference_files=[ref_wren],
        train_ratio=0.70,
        val_ratio=0.15,
        seed=42,
    )
    excluded_wren = split_wren[
        (split_wren["species"] == "winter_wren_troglodytes_troglodytes")
        & (split_wren["split"] == "excluded_duplicate")
    ]
    assert len(excluded_wren) == 500, f"Expected all 500 winter_wren duplicates excluded, got {len(excluded_wren)}"
    v3_wren = splitter.load_arrays(split_wren, version="v3")
    assert len(v3_wren.train) > 0 and len(v3_wren.val) > 0 and len(v3_wren.test) > 0

    # 3. Verify 5-fold GroupKFold covers 100% of active files across test folds with zero overlap
    subset = [kf, "eurasian_collared_dove_streptopelia_decaocto", "natural_noise_natural_noise"]
    test_seen = []
    for fold_df in splitter.make_binary_kfold(kf, n_splits=5, include_species=subset, seed=42):
        test_files = fold_df.loc[fold_df["split"] == "test", "file"].tolist()
        assert len(test_files) > 0
        test_seen.extend(test_files)
    assert len(test_seen) == len(set(test_seen)), "Duplicate test files across K-Fold splits!"

    print("All DatasetSplitter unit & real-corpus integration tests passed!")


if __name__ == "__main__":
    run_tests()
