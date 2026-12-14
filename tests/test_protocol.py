#!/usr/bin/env python3
"""Comprehensive unit & full-methodology tests for src.metrics.Protocol,
with particular focus on multi-query (N > 1 reference clips) retrieval,
aggregation, leak-free splitting, and Sigmoid threshold calibration.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.embeddings.run_sigmoid_experiment import domain_bounds_for, score_candidates
from src.data import DatasetSplitter
from src.metrics import Protocol
from src.models import SigmoidCalibrator
from src.models.sigmoid_calibrator import best_f1_sweep, compute_pr_curve_and_ap, compute_roc_auc


def test_single_query_basics() -> None:
    """Verify exact analytical scores, ranking, and polarity-aware matching for N=1."""
    q = np.array([3.0, 4.0], dtype=np.float32)
    X = np.array(
        [
            [3.0, 4.0],     # identical (dist=0, cos=1)
            [6.0, 8.0],     # collinear 2x (dist=5, cos=1)
            [-3.0, -4.0],   # opposite (dist=10, cos=-1)
            [4.0, -3.0],    # orthogonal (dist=sqrt(50), cos=0)
        ],
        dtype=np.float32,
    )

    euc = Protocol("euclidean")
    d = euc(q, X)
    assert np.allclose(d, [0.0, 5.0, 10.0, np.sqrt(50.0)], atol=1e-5), d
    idx, top_d = euc.rank(q, X, top_k=2)
    assert idx.tolist() == [0, 1] and np.allclose(top_d, [0.0, 5.0]), (idx, top_d)
    assert euc.is_match(d, 5.0).tolist() == [True, True, False, False]

    cos_sim = Protocol("cosine_similarity")
    s = cos_sim(q, X)
    assert np.allclose(s, [1.0, 1.0, -1.0, 0.0], atol=1e-5), s
    idx_c, top_s = cos_sim.rank(q, X, top_k=2)
    assert set(idx_c.tolist()) == {0, 1} and np.allclose(top_s, [1.0, 1.0])
    assert cos_sim.is_match(s, 0.5).tolist() == [True, True, False, False]

    cos_dist = Protocol("cos_dist")
    assert np.allclose(cos_dist(q, X), 1.0 - s, atol=1e-5)

    l1 = Protocol("manhattan")
    assert np.allclose(l1(q, X), [0.0, 7.0, 14.0, 8.0], atol=1e-5)

    cheb = Protocol(
        lambda a, b: np.max(np.abs(b[None, :, :] - a[:, None, :]), axis=-1),
        higher_is_better=False,
        name="chebyshev",
    )
    assert np.allclose(cheb(q, X), [0.0, 4.0, 8.0, 7.0], atol=1e-5)


def test_multi_query_all_metrics_and_aggregations() -> None:
    """Verify N > 1 queries across ALL built-in metrics, both M <= 8 and M > 8 paths,
    and all aggregation modes (None, 'best', 'mean', 'median', 'centroid').
    """
    rng = np.random.default_rng(42)
    X = rng.standard_normal((40, 16), dtype=np.float32)

    for m_queries in (3, 12):  # M=3 tests broadcast path (<=8); M=12 tests BLAS path (>8)
        Q = rng.standard_normal((m_queries, 16), dtype=np.float32)

        for metric_name in Protocol.available_metrics():
            proto = Protocol(metric_name)

            # 1. Raw (M, N) pairwise matrix must match row-by-row single-query calls
            mat = proto.compute(Q, X, aggregate=None)
            assert mat.shape == (m_queries, len(X)), (metric_name, mat.shape)
            row_stack = np.stack([proto.compute(Q[i], X) for i in range(m_queries)], axis=0)
            assert np.allclose(mat, row_stack, atol=1e-4), f"Row parity failed for {metric_name} (M={m_queries})"

            # 2. 'best' must take max() when higher_is_better=True and min() when False
            best_scores = proto.compute(Q, X, aggregate="best")
            expected_best = np.max(mat, axis=0) if proto.higher_is_better else np.min(mat, axis=0)
            assert best_scores.shape == (len(X),)
            assert np.allclose(best_scores, expected_best, atol=1e-5), f"'best' failed for {metric_name}"

            # 3. 'mean' and 'median' aggregations
            mean_scores = proto.compute(Q, X, aggregate="mean")
            med_scores = proto.compute(Q, X, aggregate="median")
            assert np.allclose(mean_scores, np.mean(mat, axis=0), atol=1e-5)
            assert np.allclose(med_scores, np.median(mat, axis=0), atol=1e-5)

            # 4. 'centroid' via score_candidates must equal single-query score on mean(Q, axis=0)
            cent_scores = score_candidates(proto, Q, X, aggregate="centroid")
            expected_cent = proto.compute(np.mean(Q, axis=0), X)
            assert np.allclose(cent_scores, expected_cent, atol=1e-5)

            # 5. rank() with multi-query must sort from best to worst according to polarity
            top_idx, top_vals = proto.rank(Q, X, top_k=10, aggregate="best")
            assert len(top_idx) == 10
            if proto.higher_is_better:
                assert np.all(np.diff(top_vals) <= 1e-6), f"Descending sort broken for {metric_name}"
            else:
                assert np.all(np.diff(top_vals) >= -1e-6), f"Ascending sort broken for {metric_name}"

            # 6. Edge cases: empty candidates & (1, D) vs (D,) equivalence
            empty_X = np.empty((0, 16), dtype=np.float32)
            assert proto.compute(Q, empty_X, aggregate=None).shape == (m_queries, 0)
            assert proto.compute(Q, empty_X, aggregate="best").shape == (0,)
            assert np.allclose(proto.compute(Q[:1], X, aggregate="best"), proto.compute(Q[0], X), atol=1e-5)


def test_multi_query_synthetic_bimodal_methodology() -> None:
    """Simulate a bird species with TWO distinct vocalization types (e.g. song + alarm call)
    and verify the full pipeline (Protocol -> score_candidates -> SigmoidCalibrator -> PR-AUC)
    across both distance and similarity metrics when moving from N=1 to N=2 reference queries.
    """
    rng = np.random.default_rng(7)
    dim = 32

    # Two antipodal positive call clusters on opposite sides of the origin background cloud,
    # sharing identical per-dimension noise (0.8) so Cluster B always lies BEYOND the background
    # when viewed from Cluster A alone, across L1, L2, and Cosine metrics alike.
    center_song = np.zeros(dim, dtype=np.float32)
    center_song[:4] = 5.0
    center_call = -center_song

    # Train: 100 song + 100 call + 2,000 background; Test: 50 song + 50 call + 1,000 background
    X_train = np.vstack([
        center_song + 0.8 * rng.standard_normal((100, dim), dtype=np.float32),
        center_call + 0.8 * rng.standard_normal((100, dim), dtype=np.float32),
        0.8 * rng.standard_normal((2000, dim), dtype=np.float32),
    ])
    y_train = np.array([1] * 200 + [0] * 2000, dtype=np.int64)

    X_test = np.vstack([
        center_song + 0.8 * rng.standard_normal((50, dim), dtype=np.float32),
        center_call + 0.8 * rng.standard_normal((50, dim), dtype=np.float32),
        0.8 * rng.standard_normal((1000, dim), dtype=np.float32),
    ])
    y_test = np.array([1] * 100 + [0] * 1000, dtype=np.int64)

    q_single = center_song[None, :]                        # N = 1 reference (song only)
    q_two = np.stack([center_song, center_call], axis=0)   # N = 2 references (song + call)

    for metric_name in ("euclidean", "cosine_similarity", "l2_norm_euclidean", "cosine_distance", "manhattan"):
        proto = Protocol(metric_name)
        d_min, d_max = domain_bounds_for(proto)

        # --- N = 1 query ---
        s_tr_1 = score_candidates(proto, q_single, X_train, aggregate="best")
        s_te_1 = score_candidates(proto, q_single, X_test, aggregate="best")
        cal_1 = SigmoidCalibrator(higher_is_better=proto.higher_is_better).fit(s_tr_1, y_train)
        _, _, ap_1 = compute_pr_curve_and_ap(s_te_1, y_test, higher_is_better=proto.higher_is_better)
        res80_1 = cal_1.evaluate_threshold(s_te_1, y_test, 0.80, domain_min=d_min, domain_max=d_max)

        # --- N = 2 queries ('best' = nearest prototype) ---
        s_tr_2 = score_candidates(proto, q_two, X_train, aggregate="best")
        s_te_2 = score_candidates(proto, q_two, X_test, aggregate="best")
        cal_2 = SigmoidCalibrator(higher_is_better=proto.higher_is_better).fit(s_tr_2, y_train)
        _, _, ap_2 = compute_pr_curve_and_ap(s_te_2, y_test, higher_is_better=proto.higher_is_better)
        roc_2 = compute_roc_auc(s_te_2, y_test, higher_is_better=proto.higher_is_better)
        res80_2 = cal_2.evaluate_threshold(s_te_2, y_test, 0.80, domain_min=d_min, domain_max=d_max)
        res95_2 = cal_2.evaluate_threshold(s_te_2, y_test, 0.95, domain_min=d_min, domain_max=d_max)

        # --- N = 2 queries ('centroid' on antipodal call types collapses to origin -> poor PR-AUC) ---
        s_te_cent = score_candidates(proto, q_two, X_test, aggregate="centroid")
        _, _, ap_cent = compute_pr_curve_and_ap(s_te_cent, y_test, higher_is_better=proto.higher_is_better)

        # N=1 catches only ~half of positives; N=2 ('best') catches BOTH clusters cleanly and beats 'centroid'!
        assert ap_2 > ap_1 + 0.30, f"[{metric_name}] Expected N=2 PR-AUC ({ap_2:.3f}) >> N=1 ({ap_1:.3f})"
        assert ap_2 > ap_cent + 0.50, f"[{metric_name}] Expected 'best' ({ap_2:.3f}) >> 'centroid' ({ap_cent:.3f})"
        assert ap_2 > 0.98 and roc_2 > 0.99, f"[{metric_name}] Unexpectedly low N=2 AUCs: AP={ap_2}, ROC={roc_2}"
        assert res80_2.reachable and res95_2.reachable
        assert res80_2.recall > res80_1.recall + 0.35
        assert res80_2.f1 > 0.95 and res95_2.precision > 0.95


def test_real_corpus_multi_query_end_to_end() -> None:
    """End-to-end integration test of the ENTIRE methodology with N = 3 real reference clips
    (spanning 2 distinct Xeno-Canto recordings) across BirdNET v2 & v3, multiple Protocols,
    and all 4 multi-query aggregation modes ('best', 'mean', 'median', 'centroid').
    """
    emb_dir = REPO_ROOT / "data" / "birdnet-embeddings"
    if not (emb_dir / "v2").exists() or not (emb_dir / "v3").exists():
        print("Skipping real-corpus multi-query test (data/birdnet-embeddings not present).")
        return

    target_sp = "white_throated_kingfisher_halcyon_smyrnensis"
    ref_files = [
        "XC845718 - White-throated Kingfisher - Halcyon smyrnensis fokiensis_80.wav",
        "XC547540 - White-throated Kingfisher - Halcyon smyrnensis_12.wav",
        "XC547540 - White-throated Kingfisher - Halcyon smyrnensis_29.wav",
    ]

    splitter = DatasetSplitter(emb_dir=emb_dir)
    split_df = splitter.make_binary_split(
        target_species=target_sp,
        reference_files=ref_files,
        train_ratio=0.70,
        val_ratio=0.0,
        seed=42,
    )

    # 1. Verify all 3 reference clips are in 'query' and BOTH XC845718 & XC547540 are held out from train/test
    q_rows = split_df[split_df["split"] == "query"]
    assert len(q_rows) == 3
    heldout_recs = {"XC845718", "XC547540"}
    eval_rows = split_df[split_df["split"].isin(["train", "val", "test"])]
    leaked = eval_rows[(eval_rows["species"] == target_sp) & (eval_rows["recording_id"].isin(heldout_recs))]
    assert len(leaked) == 0, f"Recording leakage detected for multi-query holdout: {len(leaked)} rows"

    # 2. Run full methodology across v2 & v3, protocols, and all 4 multi-query aggregations
    for version, expected_dim in (("v2", 1024), ("v3", 1280)):
        data = splitter.load_arrays(split_df, version=version)
        assert data.query_X.shape == (3, expected_dim), data.query_X.shape

        for proto_name in ("euclidean", "cosine_similarity", "l2_norm_euclidean"):
            proto = Protocol(proto_name)
            d_min, d_max = domain_bounds_for(proto)

            for agg in ("best", "mean", "median", "centroid"):
                s_tr = score_candidates(proto, data.query_X, data.train.X, aggregate=agg)
                s_te = score_candidates(proto, data.query_X, data.test.X, aggregate=agg)
                assert s_tr.shape == (len(data.train),) and s_te.shape == (len(data.test),)
                assert np.all(np.isfinite(s_tr)) and np.all(np.isfinite(s_te))

                cal = SigmoidCalibrator(higher_is_better=proto.higher_is_better).fit(s_tr, data.train.y)
                assert cal.converged_, f"Calibrator failed to converge for ({version}, {proto_name}, {agg})"
                if proto.higher_is_better:
                    assert cal.beta_1 > 0, f"Expected positive slope for {proto_name}, got {cal.beta_1}"
                else:
                    assert cal.beta_1 < 0, f"Expected negative slope for {proto_name}, got {cal.beta_1}"

                _, _, test_ap = compute_pr_curve_and_ap(s_te, data.test.y, higher_is_better=proto.higher_is_better)
                test_roc = compute_roc_auc(s_te, data.test.y, higher_is_better=proto.higher_is_better)
                _, _, _, _, oracle_f1, _ = best_f1_sweep(s_te, data.test.y, higher_is_better=proto.higher_is_better)
                res80 = cal.evaluate_threshold(s_te, data.test.y, 0.80, domain_min=d_min, domain_max=d_max)

                assert 0.50 < test_ap <= 1.0, f"Low PR-AUC={test_ap:.3f} on ({version}, {proto_name}, {agg})"
                assert 0.80 < test_roc <= 1.0, f"Low ROC-AUC={test_roc:.3f} on ({version}, {proto_name}, {agg})"
                assert oracle_f1 > 0.60, f"Low Oracle-F1={oracle_f1:.3f} on ({version}, {proto_name}, {agg})"
                assert res80.tp + res80.fp + res80.fn + res80.tn == len(data.test)
                print(
                    f"  [Real N=3] {version} | {proto_name:<17s} | agg={agg:<8s} -> "
                    f"PR-AUC={test_ap:.3f} | ROC-AUC={test_roc:.3f} | p80_F1={res80.f1:.3f}"
                )


def test_throughput_multi_query() -> tuple[float, float]:
    """Benchmark 5-query scoring across full dataset scale (50,251 x 1,280)."""
    rng = np.random.default_rng(0)
    big_X = rng.standard_normal((50251, 1280), dtype=np.float32)
    big_Q = big_X[:5]

    euc = Protocol("euclidean")
    cos_sim = Protocol("cosine_similarity")

    t0 = time.monotonic()
    _ = euc.compute(big_Q, big_X, aggregate="best")
    t_euc = (time.monotonic() - t0) * 1000

    t0 = time.monotonic()
    _ = cos_sim.compute(big_Q, big_X, aggregate="best")
    t_cos = (time.monotonic() - t0) * 1000
    return t_euc, t_cos


def run_tests() -> None:
    test_single_query_basics()
    print("[PASS] 1/5 test_single_query_basics")

    test_multi_query_all_metrics_and_aggregations()
    print("[PASS] 2/5 test_multi_query_all_metrics_and_aggregations (all 7 metrics x M=3,12 x best/mean/median/centroid)")

    test_multi_query_synthetic_bimodal_methodology()
    print("[PASS] 3/5 test_multi_query_synthetic_bimodal_methodology (N=2 vs N=1 full Sigmoid pipeline)")

    test_real_corpus_multi_query_end_to_end()
    print("[PASS] 4/5 test_real_corpus_multi_query_end_to_end (N=3 real clips x v2,v3 x 3 protocols x 4 aggregations)")

    t_euc, t_cos = test_throughput_multi_query()
    print(f"[PASS] 5/5 test_throughput_multi_query | N=5 x (50251, 1280): euclidean={t_euc:.1f} ms | cosine={t_cos:.1f} ms")
    print("Available metrics:", Protocol.available_metrics())
    print("All single- & multi-query Protocol + methodology tests passed!")


if __name__ == "__main__":
    run_tests()
