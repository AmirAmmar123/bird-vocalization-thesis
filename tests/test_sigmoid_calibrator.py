#!/usr/bin/env python3
"""Unit tests for SigmoidCalibrator and ranking metrics."""
from pathlib import Path
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import Protocol
from src.models.sigmoid_calibrator import (
    SigmoidCalibrator,
    best_f1_sweep,
    compute_pr_curve_and_ap,
    compute_roc_auc,
)
from scripts.embeddings.run_sigmoid_experiment import (
    discover_targets_from_ref_dir,
    parse_target_specs,
    score_candidates,
)


def test_sigmoid_parameter_recovery_and_thresholds():
    rng = np.random.default_rng(123)
    # True generative model for Euclidean distance: P(y=1 | d) = sigmoid(8.0 - 1.0 * d)
    d = rng.uniform(0.0, 20.0, size=6000)
    probs = 1.0 / (1.0 + np.exp(-(8.0 - 1.0 * d)))
    y = (rng.uniform(size=len(d)) < probs).astype(int)

    cal = SigmoidCalibrator(higher_is_better=False).fit(d, y)
    assert cal.converged_
    assert abs(cal.beta_0 - 8.0) < 0.4, f"Unexpected beta_0={cal.beta_0}"
    assert abs(cal.beta_1 - (-1.0)) < 0.06, f"Unexpected beta_1={cal.beta_1}"

    # Verify threshold_for(0.80) satisfies predict_proba(d*) == 0.80
    c80, ok80, _ = cal.threshold_for(0.80, domain_min=0.0)
    assert ok80
    assert abs(float(cal.predict_proba(c80)) - 0.80) < 1e-6

    c95, ok95, _ = cal.threshold_for(0.95, domain_min=0.0)
    assert ok95
    assert abs(float(cal.predict_proba(c95)) - 0.95) < 1e-6
    assert c95 < c80  # Stricter probability requires smaller distance


def test_unreachable_threshold_detected():
    # Overlapping distributions where P(y=1 | d=0) < 0.95
    d = np.array([1.0, 1.5, 2.0, 2.5, 1.2, 1.8, 3.0, 4.0, 5.0, 6.0])
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    cal = SigmoidCalibrator(higher_is_better=False).fit(d, y)
    if cal.max_theoretical_prob < 0.95:
        cutoff, reachable, reason = cal.threshold_for(0.95, domain_min=0.0)
        assert not reachable
        assert np.isnan(cutoff)
        res = cal.evaluate_threshold(d, y, 0.95, domain_min=0.0)
        assert not res.reachable
        assert res.tp == 0 and res.fp == 0


def test_ranking_metrics():
    # Perfect separation (distance: smaller = positive)
    scores = np.array([0.1, 0.2, 0.3, 1.5, 2.0, 3.0])
    y = np.array([1, 1, 1, 0, 0, 0])
    _, _, ap = compute_pr_curve_and_ap(scores, y, higher_is_better=False)
    roc = compute_roc_auc(scores, y, higher_is_better=False)
    _, _, _, _, best_f1, _ = best_f1_sweep(scores, y, higher_is_better=False)
    assert abs(ap - 1.0) < 1e-9
    assert abs(roc - 1.0) < 1e-9
    assert abs(best_f1 - 1.0) < 1e-9


def test_multi_query_scoring_and_parsing():
    specs = parse_target_specs([
        "white_throated_kingfisher_halcyon_smyrnensis=a.wav; b.wav; c.wav",
        "eurasian_wren_troglodytes_troglodytes=single.wav",
    ])
    assert specs[0] == ("white_throated_kingfisher_halcyon_smyrnensis", ["a.wav", "b.wav", "c.wav"])
    assert specs[1] == ("eurasian_wren_troglodytes_troglodytes", ["single.wav"])

    proto_euc = Protocol("euclidean")
    q1 = np.array([[0.0, 0.0]], dtype=np.float32)
    cand = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)

    # N=1 must produce identical scores across all aggregate modes
    s_best_1 = score_candidates(proto_euc, q1, cand, "best")
    s_cent_1 = score_candidates(proto_euc, q1, cand, "centroid")
    assert np.allclose(s_best_1, [5.0, 1.0])
    assert np.allclose(s_best_1, s_cent_1)

    # N=2 queries covering two distinct clusters: (0, 0) and (3, 4)
    q2 = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    s_best_2 = score_candidates(proto_euc, q2, cand, "best")
    s_mean_2 = score_candidates(proto_euc, q2, cand, "mean")
    s_cent_2 = score_candidates(proto_euc, q2, cand, "centroid")
    assert np.allclose(s_best_2, [0.0, 1.0])   # min distance to either prototype!
    assert np.allclose(s_mean_2, [2.5, 0.5 * (1.0 + np.hypot(2.0, 4.0))])
    assert np.allclose(s_cent_2, [2.5, np.hypot(0.5, 2.0)])


def test_discover_targets_from_ref_dir():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "empty_species").mkdir()
        sp_a = root / "species_a"
        sp_a.mkdir()
        for fn in ["clip_12.wav", "clip_2.wav", "clip_3.wav", "notes.txt"]:
            (sp_a / fn).write_bytes(b"RIFF")

        found = discover_targets_from_ref_dir(root)
        assert found == [("species_a", ["clip_2.wav", "clip_3.wav", "clip_12.wav"])]


if __name__ == "__main__":
    test_sigmoid_parameter_recovery_and_thresholds()
    test_unreachable_threshold_detected()
    test_ranking_metrics()
    test_multi_query_scoring_and_parsing()
    test_discover_targets_from_ref_dir()
    print("All SigmoidCalibrator & multi-query unit tests passed!")
