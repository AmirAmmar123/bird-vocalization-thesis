#!/usr/bin/env python3
"""Sanity & unit tests for src.metrics.Protocol."""
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import Protocol


def run_tests():
    q = np.array([3.0, 4.0], dtype=np.float32)
    X = np.array([
        [3.0, 4.0],    # identical (dist=0, cos=1)
        [6.0, 8.0],    # collinear 2x (dist=5, cos=1)
        [-3.0, -4.0],  # opposite (dist=10, cos=-1)
        [4.0, -3.0],   # orthogonal (dist=sqrt(50), cos=0)
    ], dtype=np.float32)

    # 1. Euclidean
    euc = Protocol("euclidean")
    d = euc(q, X)
    assert np.allclose(d, [0.0, 5.0, 10.0, np.sqrt(50.0)], atol=1e-5), d
    idx, top_d = euc.rank(q, X, top_k=2)
    assert idx.tolist() == [0, 1] and np.allclose(top_d, [0.0, 5.0]), (idx, top_d)
    assert euc.is_match(d, 5.0).tolist() == [True, True, False, False]

    # 2. Cosine similarity & cosine distance
    cos_sim = Protocol("cosine_similarity")
    s = cos_sim(q, X)
    assert np.allclose(s, [1.0, 1.0, -1.0, 0.0], atol=1e-5), s
    idx_c, top_s = cos_sim.rank(q, X, top_k=2)
    assert set(idx_c.tolist()) == {0, 1} and np.allclose(top_s, [1.0, 1.0])
    assert cos_sim.is_match(s, 0.5).tolist() == [True, True, False, False]

    cos_dist = Protocol("cos_dist")
    assert np.allclose(cos_dist(q, X), 1.0 - s, atol=1e-5)

    # 3. Manhattan / L1
    l1 = Protocol("manhattan")
    assert np.allclose(l1(q, X), [0.0, 7.0, 14.0, 8.0], atol=1e-5)

    # 4. Multi-query (M, D) + aggregation
    Q_multi = np.stack([q, X[3]], axis=0)  # (2, 2)
    mat = euc(Q_multi, X)
    assert mat.shape == (2, 4)
    best_euc = euc(Q_multi, X, aggregate="best")
    assert np.allclose(best_euc, [0.0, 5.0, np.sqrt(50.0), 0.0], atol=1e-5), best_euc

    best_cos = cos_sim(Q_multi, X, aggregate="best")
    assert np.allclose(best_cos, [1.0, 1.0, 0.0, 1.0], atol=1e-5), best_cos

    # 5. Custom callable metric
    cheb = Protocol(
        lambda a, b: np.max(np.abs(b[None, :, :] - a[:, None, :]), axis=-1),
        higher_is_better=False,
        name="chebyshev",
    )
    assert np.allclose(cheb(q, X), [0.0, 4.0, 8.0, 7.0], atol=1e-5)

    # 6. Throughput benchmark on full dataset scale (50,251 x 1,280)
    rng = np.random.default_rng(0)
    big_X = rng.standard_normal((50251, 1280), dtype=np.float32)
    big_q = big_X[0]
    t0 = time.monotonic()
    _ = euc(big_q, big_X)
    t_euc = (time.monotonic() - t0) * 1000
    t0 = time.monotonic()
    _ = cos_sim(big_q, big_X)
    t_cos = (time.monotonic() - t0) * 1000

    print("Available metrics:", Protocol.available_metrics())
    print(f"All Protocol unit tests passed! Speed on (50251, 1280): euclidean={t_euc:.1f} ms | cosine={t_cos:.1f} ms")


if __name__ == "__main__":
    run_tests()
