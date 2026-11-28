# `src.metrics` — Generic Distance & Similarity `Protocol`

`Protocol` provides a unified, vectorized NumPy interface for computing distances or similarities between query embedding(s) and a candidate embedding matrix (`float32`), while automatically tracking metric polarity (`higher_is_better`) for ranking and thresholding.

---

## Built-in Metrics

| Metric Name | Aliases | Formula | `higher_is_better` |
|---|---|---|---|
| `euclidean` | `l2`, `euclidean_distance` | $\|q - x\|_2$ | `False` (smaller = closer) |
| `sqeuclidean` | `sq_euclidean`, `squared_euclidean` | $\|q - x\|_2^2$ | `False` |
| `l2_norm_euclidean` | `norm_euclidean` | $\|\hat{q} - \hat{x}\|_2$ | `False` |
| `cosine_similarity` | `cosine`, `cos`, `cos_sim` | $\frac{q \cdot x}{\|q\|\,\|x\|}$ | `True` (larger = closer) |
| `cosine_distance` | `cos_dist` | $1 - \frac{q \cdot x}{\|q\|\,\|x\|}$ | `False` |
| `manhattan` | `l1`, `cityblock` | $\|q - x\|_1$ | `False` |
| `dot` | `inner_product` | $q \cdot x$ | `True` |

List all registered metrics at runtime:
```python
from src.metrics import Protocol
print(Protocol.available_metrics())
```

---

## Usage Recipes

### 1. Single Reference Call — Compute, Rank & Threshold
```python
import numpy as np
from src.metrics import Protocol

proto = Protocol("euclidean")          # or Protocol("cosine_similarity")

# query_vec: (D,), X_candidates: (N, D)
scores = proto(query_vec, X_candidates)                     # shape: (N,)

# Top-K closest matches (always sorted most-similar first, regardless of metric!)
top_idx, top_scores = proto.rank(query_vec, X_candidates, top_k=10)

# Polarity-aware threshold check (<= cutoff for distances, >= cutoff for similarities)
matches_mask = proto.is_match(scores, threshold=d_star)     # boolean array: (N,)
```

### 2. Multiple Reference Calls (`(M, D)` Queries)
When a target species has multiple call types, pass an `(M, D)` matrix of reference embeddings:
```python
proto = Protocol("cosine")

# Raw (M, N) score matrix
score_matrix = proto.compute(multi_queries, X_candidates)

# Collapse across the M queries into (N,):
# 'best' automatically uses min() for distances and max() for similarities
best_scores = proto.compute(multi_queries, X_candidates, aggregate="best")
mean_scores = proto.compute(multi_queries, X_candidates, aggregate="mean")
```

### 3. Custom Distance / Similarity Functions
Custom functions receive two 2-D `float32` arrays `q` `(M, D)` and `x` `(N, D)` and return `(M, N)`:
```python
import numpy as np
from src.metrics import Protocol

def chebyshev(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.max(np.abs(x[None, :, :] - q[:, None, :]), axis=-1)

# One-off instance
proto = Protocol(chebyshev, higher_is_better=False, name="chebyshev")

# Or register globally so Protocol("chebyshev") works anywhere in the codebase
Protocol.register("chebyshev", chebyshev, higher_is_better=False, aliases=("linf",))
```

---

## Running Unit Tests
```bash
/home/amir/envs/bn3/bin/python tests/test_protocol.py
```
