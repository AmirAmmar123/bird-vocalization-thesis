# `tests/` — Unit & Integration Test Suite

Automated sanity and mathematical verification tests for the core embedding, splitting, distance/similarity, and calibration modules.

---

## Test Files

| Test File | Module Tested | What It Verifies |
|---|---|---|
| `test_protocol.py` | `src.metrics.Protocol` | All 7 built-in metrics (`euclidean`, `sqeuclidean`, `l2_norm_euclidean`, `cosine_similarity`, `cosine_distance`, `manhattan`, `dot`), aliases, custom callables, `(M, D)` multi-query `best`/`mean`/`median` aggregation, and polarity-aware ranking & thresholding. |
| `test_splitter.py` | `src.data.DatasetSplitter` | `v2`/`v3` file alignment across all `50,251` clips, zero `(species, recording_id)` leakage across `query`/`train`/`val`/`test`, reference-call slice holdout, automatic duplicate-species exclusion (`winter_wren` vs. `eurasian_wren`), and stratified K-fold splits. |
| `test_sigmoid_calibrator.py` | `src.models.SigmoidCalibrator` & `run_sigmoid_experiment` | Unregularized $(\beta_0, \beta_1)$ recovery on synthetic ground truth, exact closed-form cutoff inversion at $p^* = 0.80$ & $0.95$, unreachable threshold detection, PR-AUC / ROC-AUC / Best-F1 calculations, and $N$-query scoring (`best`, `mean`, `centroid`). |
| `test_linear_svm.py` | `src.models.EmbeddingLinearSVM` | `l2`/`none`/`standard` leak-free preprocessing, recording-grouped out-of-fold Platt scaling + rare-recording `StratifiedKFold` fallback, inner-CV `C` tuning, closed-form margin cutoffs matching `P(y=1\|x) >= p*`, and higher recall/PR-AUC over 1-D distance on multi-subtype calls. |

---

## Running All Tests
```bash
/home/amir/envs/bn24/bin/python -m unittest discover -s tests -p "test_*.py" -v
```
