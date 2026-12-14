"""Generic similarity / distance Protocol for embedding retrieval and thresholding.

Supports built-in vectorized metrics (Euclidean, squared Euclidean, L2-normalized Euclidean,
cosine similarity, cosine distance, Manhattan/L1, dot product) as well as user-supplied
custom callables, single or multi-query inputs, and polarity-aware ranking/thresholding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import get_logger

logger = get_logger("protocol")

MetricFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
AggregateMode = Literal["best", "mean", "median"] | None
EPS = 1e-12


@dataclass(frozen=True)
class MetricSpec:
    """Specification of a similarity or distance function on 2-D arrays (M, D) x (N, D) -> (M, N)."""
    name: str
    fn: MetricFn
    higher_is_better: bool
    description: str = ""


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, EPS)


def _sq_euclidean(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    # Fast BLAS identity: ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q x^T (clamped >= 0 for float32 rounding)
    q_norm2 = np.sum(q * q, axis=1, keepdims=True)
    x_norm2 = np.sum(x * x, axis=1, keepdims=True).T
    d2 = q_norm2 + x_norm2 - 2.0 * (q @ x.T)
    return np.maximum(d2, 0.0)


def _euclidean(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    # Exact per-query diff for small M (avoids catastrophic cancellation AND avoids 3-D broadcast OOM); BLAS for large M
    if q.shape[0] <= 8:
        out = np.empty((q.shape[0], x.shape[0]), dtype=np.result_type(q.dtype, x.dtype, np.float32))
        for i in range(q.shape[0]):
            out[i] = np.linalg.norm(x - q[i], axis=1)
        return out
    return np.sqrt(_sq_euclidean(q, x))


def _l2_norm_euclidean(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    return _euclidean(_l2_normalize(q), _l2_normalize(x))


def _cosine_similarity(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    sim = _l2_normalize(q) @ _l2_normalize(x).T
    return np.clip(sim, -1.0, 1.0)


def _cosine_distance(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1.0 - _cosine_similarity(q, x)


def _manhattan(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    # Chunk over queries so peak memory stays small even for large N
    out = np.empty((q.shape[0], x.shape[0]), dtype=np.result_type(q.dtype, x.dtype, np.float32))
    for i in range(q.shape[0]):
        out[i] = np.sum(np.abs(x - q[i]), axis=1)
    return out


def _dot_product(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    return q @ x.T


class Protocol:
    """Generic distance / similarity protocol over embedding vectors.

    Examples:
        >>> proto = Protocol("euclidean")
        >>> dists = proto.compute(query_vec, candidate_matrix)          # (N,)
        >>> idx, scores = proto.rank(query_vec, candidate_matrix, top_k=10)

        >>> cos_proto = Protocol("cosine_similarity")
        >>> sims = cos_proto.compute(multi_queries, candidate_matrix, aggregate="best")  # (N,)

        >>> custom = Protocol(lambda q, x: np.max(np.abs(x[None] - q[:, None]), axis=-1),
        ...                   higher_is_better=False, name="chebyshev")
    """

    _REGISTRY: dict[str, MetricSpec] = {}
    _ALIASES: dict[str, str] = {
        "l2": "euclidean",
        "euclidean_distance": "euclidean",
        "sq_euclidean": "sqeuclidean",
        "squared_euclidean": "sqeuclidean",
        "norm_euclidean": "l2_norm_euclidean",
        "cosine": "cosine_similarity",
        "cos": "cosine_similarity",
        "cos_sim": "cosine_similarity",
        "cos_dist": "cosine_distance",
        "l1": "manhattan",
        "cityblock": "manhattan",
        "inner_product": "dot",
    }

    def __init__(
        self,
        metric: str | MetricFn = "euclidean",
        *,
        higher_is_better: bool | None = None,
        name: str | None = None,
        dtype: np.dtype | type = np.float32,
    ) -> None:
        self.dtype = dtype
        if isinstance(metric, str):
            key = self._resolve_name(metric)
            spec = self._REGISTRY[key]
            if higher_is_better is not None and higher_is_better != spec.higher_is_better:
                raise ValueError(
                    f"Metric '{key}' has higher_is_better={spec.higher_is_better}, "
                    f"got conflicting higher_is_better={higher_is_better}."
                )
            self.spec = spec
        elif callable(metric):
            if higher_is_better is None:
                raise ValueError("Custom callable metrics must specify higher_is_better=True or False.")
            fn_name = name or getattr(metric, "__name__", "custom_metric")
            self.spec = MetricSpec(name=fn_name, fn=metric, higher_is_better=bool(higher_is_better))
        else:
            raise TypeError(f"`metric` must be a metric name (str) or callable, got {type(metric).__name__}.")

        logger.debug(
            "Initialized Protocol(name=%r, higher_is_better=%s, dtype=%s)",
            self.name, self.higher_is_better, self.dtype,
        )

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def higher_is_better(self) -> bool:
        return self.spec.higher_is_better

    @classmethod
    def register(
        cls,
        name: str,
        fn: MetricFn,
        *,
        higher_is_better: bool,
        description: str = "",
        aliases: tuple[str, ...] = (),
    ) -> None:
        """Register a new named metric globally on Protocol."""
        norm_name = name.strip().lower()
        cls._REGISTRY[norm_name] = MetricSpec(
            name=norm_name, fn=fn, higher_is_better=higher_is_better, description=description
        )
        for alias in aliases:
            cls._ALIASES[alias.strip().lower()] = norm_name

    @classmethod
    def available_metrics(cls) -> list[str]:
        return sorted(cls._REGISTRY.keys())

    @classmethod
    def _resolve_name(cls, name: str) -> str:
        raw = name.strip().lower().replace("-", "_").replace(" ", "_")
        resolved = cls._ALIASES.get(raw, raw)
        if resolved not in cls._REGISTRY:
            valid = ", ".join(cls.available_metrics())
            raise ValueError(f"Unknown metric {name!r}. Available metrics: [{valid}]")
        return resolved

    def _prepare_inputs(self, query: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        q = np.asarray(query, dtype=self.dtype)
        x = np.asarray(candidates, dtype=self.dtype)

        single_query = q.ndim == 1
        if single_query:
            q = q[None, :]
        elif q.ndim != 2:
            raise ValueError(f"`query` must be 1-D (D,) or 2-D (M, D), got shape {q.shape}.")

        if x.ndim == 1:
            x = x[None, :]
        elif x.ndim != 2:
            raise ValueError(f"`candidates` must be 1-D (D,) or 2-D (N, D), got shape {x.shape}.")

        if q.shape[1] != x.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: query has D={q.shape[1]}, candidates has D={x.shape[1]}."
            )
        return q, x, single_query

    def compute(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
        *,
        aggregate: AggregateMode = None,
    ) -> np.ndarray:
        """Compute scores between `query` and `candidates`.

        - If `query` is 1-D `(D,)`, returns 1-D `(N,)`.
        - If `query` is 2-D `(M, D)` and `aggregate is None`, returns 2-D `(M, N)`.
        - If `query` is 2-D `(M, D)` and `aggregate` is `'best' | 'mean' | 'median'`, returns 1-D `(N,)`.
        """
        q, x, single_query = self._prepare_inputs(query, candidates)
        if x.shape[0] == 0:
            return np.empty((0,) if (single_query or aggregate is not None) else (q.shape[0], 0), dtype=self.dtype)

        scores = np.asarray(self.spec.fn(q, x), dtype=self.dtype)
        if scores.shape != (q.shape[0], x.shape[0]):
            raise RuntimeError(
                f"Metric '{self.name}' returned shape {scores.shape}, expected {(q.shape[0], x.shape[0])}."
            )

        if single_query:
            return scores[0]
        if aggregate is None:
            return scores
        if aggregate == "best":
            return np.max(scores, axis=0) if self.higher_is_better else np.min(scores, axis=0)
        if aggregate == "mean":
            return np.mean(scores, axis=0)
        if aggregate == "median":
            return np.median(scores, axis=0)
        raise ValueError(f"Unknown aggregate mode {aggregate!r}; choose from None, 'best', 'mean', 'median'.")

    def __call__(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
        *,
        aggregate: AggregateMode = None,
    ) -> np.ndarray:
        return self.compute(query, candidates, aggregate=aggregate)

    def rank(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
        *,
        top_k: int | None = None,
        aggregate: AggregateMode = "best",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(sorted_indices, sorted_scores)` ordered from MOST similar to LEAST similar."""
        scores = self.compute(query, candidates, aggregate=aggregate)
        order = np.argsort(-scores if self.higher_is_better else scores, kind="mergesort")
        if top_k is not None:
            order = order[: max(0, int(top_k))]
        return order, scores[order]

    def is_match(self, scores: np.ndarray, threshold: float) -> np.ndarray:
        """Polarity-aware threshold check (`scores >= threshold` for similarity, `<= threshold` for distance)."""
        s = np.asarray(scores)
        return (s >= threshold) if self.higher_is_better else (s <= threshold)

    def __repr__(self) -> str:
        direction = "higher=closer" if self.higher_is_better else "lower=closer"
        return f"Protocol(name={self.name!r}, {direction})"


# Register built-in protocols
Protocol.register("euclidean", _euclidean, higher_is_better=False,
                  description="Standard L2 Euclidean distance ||q - x||_2")
Protocol.register("sqeuclidean", _sq_euclidean, higher_is_better=False,
                  description="Squared Euclidean distance ||q - x||_2^2")
Protocol.register("l2_norm_euclidean", _l2_norm_euclidean, higher_is_better=False,
                  description="Euclidean distance on L2-normalized vectors")
Protocol.register("cosine_similarity", _cosine_similarity, higher_is_better=True,
                  description="Cosine similarity (q . x) / (||q|| ||x||)")
Protocol.register("cosine_distance", _cosine_distance, higher_is_better=False,
                  description="Cosine distance 1 - cosine_similarity(q, x)")
Protocol.register("manhattan", _manhattan, higher_is_better=False,
                  description="L1 Manhattan distance ||q - x||_1")
Protocol.register("dot", _dot_product, higher_is_better=True,
                  description="Raw dot / inner product q . x")
