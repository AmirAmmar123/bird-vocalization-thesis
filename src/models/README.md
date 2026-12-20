# `src.models` — Embedding Calibrators & Classifiers

Models operating on extracted **BirdNET v2.4 (`1,024`-D)** and **BirdNET v3.0 ONNX (`1,280`-D)** embeddings for few-shot retrieval, probability calibration, and supervised classification.

---

## 1. `SigmoidCalibrator` (`sigmoid_calibrator.py`)

Implements the exact unregularized 1-D logistic regression threshold-calibration method of **Allen-Ankins et al. (2025, *Front. Ecol. Evol.*, Fig. 2B)**:

$$P(y = 1 \mid s) = \frac{1}{1 + \exp\!\left(-(\beta_0 + \beta_1 s)\right)}$$

Given a target match probability $p^* \in (0, 1)$ (such as $p^* = 0.80$ or $p^* = 0.95$), the closed-form score cutoff $s^*$ is:

$$s^* = \frac{\ln\!\left(\frac{p^*}{1 - p^*}\right) - \beta_0}{\beta_1}$$

### Design Choices
- **Unregularized Maximum Likelihood (BFGS)**: Positives typically represent `< 1%` of a bioacoustic archive (`~300` target clips vs. `~35,000` background clips), and cosine similarity slopes can reach $\beta_1 \approx 40\text{–}75$. Standard L2-regularized logistic regression (`C=1.0`) shrinks $\beta_1$ toward zero and distorts high-confidence thresholds ($p^* = 0.95$). `SigmoidCalibrator.fit()` standardizes scores internally for numerical conditioning, minimizes exact binary cross-entropy via `scipy.optimize.minimize(method="BFGS")`, and transforms $(\beta_0, \beta_1)$ back to raw score units.
- **Env-agnostic**: Uses only `numpy` and `scipy`, so it runs identically inside both locked virtual environments (`bn24` and `bn3`).
- **Polarity-aware (`higher_is_better`)**:
  - Distances (`euclidean`, `l2_norm_euclidean`, `manhattan` $\rightarrow$ `higher_is_better=False`): expects $\beta_1 < 0$, classifies $s \le s^*$ as positive, and checks physical reachability against `domain_min=0.0`.
  - Similarities (`cosine_similarity`, `dot` $\rightarrow$ `higher_is_better=True`): expects $\beta_1 > 0$, classifies $s \ge s^*$ as positive, and checks physical reachability against `domain_max=1.0`.
- **Unreachable cutoff protection**: If class overlap is high enough that $\max_s P(y=1 \mid s) < p^*$ over the valid metric domain, `threshold_for(p^*)` returns `(nan, False, reason)` instead of producing an unphysical threshold (e.g. $d^* < 0$ or $s^* > 1$).

---

## Usage Examples

### Calibrating Euclidean Distance (`higher_is_better=False`)
```python
from src.metrics import Protocol
from src.models import SigmoidCalibrator

proto = Protocol("euclidean")
d_train = proto.compute(query_vec, X_train)
d_test  = proto.compute(query_vec, X_test)

cal = SigmoidCalibrator(higher_is_better=proto.higher_is_better).fit(d_train, y_train)

# Closed-form distance cutoff for p* = 0.80
cutoff_80, reachable, reason = cal.threshold_for(0.80, domain_min=0.0)

# Full confusion matrix + Precision / Recall / F1 on held-out 30% Test
res_80 = cal.evaluate_threshold(d_test, y_test, p_target=0.80, domain_min=0.0)
print(res_80.cutoff, res_80.precision, res_80.recall, res_80.f1)
```

### Calibrating Cosine Similarity with $N$ Reference Clips (`higher_is_better=True`)
```python
proto = Protocol("cosine_similarity")
s_train = proto.compute(query_matrix, X_train, aggregate="best")
s_test  = proto.compute(query_matrix, X_test,  aggregate="best")

cal = SigmoidCalibrator(higher_is_better=True).fit(s_train, y_train)
res_95 = cal.evaluate_threshold(s_test, y_test, p_target=0.95, domain_min=-1.0, domain_max=1.0)
```

### Threshold-Free Ranking & Sweep Utilities
`sigmoid_calibrator.py` also provides exact tie-aware ranking metrics:
- `compute_pr_curve_and_ap(scores, y_true, higher_is_better=...)` $\rightarrow$ `(recall_curve, precision_curve, pr_auc)`
- `compute_roc_auc(scores, y_true, higher_is_better=...)` $\rightarrow$ Mann–Whitney $U$ ROC-AUC
- `best_f1_sweep(scores, y_true, higher_is_better=...)` $\rightarrow$ `(thresholds, precisions, recalls, f1s, best_f1, best_threshold)`

---

## 2. `EmbeddingLinearSVM` (`linear_svm.py`)

Implements the supervised **Linear Support Vector Machine** embedding classifier of **Allen-Ankins et al. (2025, *Front. Ecol. Evol.* 12:1409407, Case Study 3, Fig. 6B–C)** across `1,024`-D (`v2.4`) and `1,280`-D (`v3.0`) BirdNET embeddings:

$$f(x) = w^\top \phi(x) + b \in (-\infty, +\infty), \qquad P(y = 1 \mid x) = \frac{1}{1 + \exp\!\left(-(\beta_0 + \beta_1 f(x))\right)}$$

### Design Choices
- **Leak-free Feature Normalization (`feature_norm`)**: Supports `"l2"` (unit L2 row normalization aligning hyperplane inner products with Cosine geometry), `"none"` (raw embeddings), and `"standard"` (per-dimension z-score fitted strictly on training folds).
- **Recording-Grouped Out-of-Fold Platt Calibration (`Model confidence` $\in [0, 1]$, Fig. 6B)**: Collects unbiased out-of-fold margins $f_{\text{oof}}(x)$ across Xeno-Canto `recording_id` groups (`GroupKFold` / stratified recording-group folds, with automatic `StratifiedKFold` fallback when a rare species has `< 2` positive training recordings), fits Platt's Bayesian target-smoothed sigmoid ($t_+ = \frac{N_+ + 1}{N_+ + 2}, t_- = \frac{1}{N_- + 2}$), and refits a single `LinearSVC` hyperplane on 100% of the `70%` training split.
- **Optional Inner-CV `C` Selection (`c_grid`)**: Selects regularization strength `C` maximizing recording-grouped out-of-fold `PR-AUC`.
- **Closed-Form Margin Thresholds**: Because $f(x)$ is unbounded on $(-\infty, +\infty)$, every target confidence $p^* \in \{0.50, 0.80, 0.95\}$ maps monotonically to an exact margin cutoff $f^* = (\operatorname{logit}(p^*) - \beta_0) / \beta_1$.

```python
from src.models import EmbeddingLinearSVM

svm = EmbeddingLinearSVM(c_grid=[0.01, 0.1, 1.0, 10.0], feature_norm="l2", seed=42)
svm.fit(X_train, y_train, groups=train_recording_ids)

probs_test = svm.predict_proba(X_test)
res_80 = svm.evaluate_threshold(X_test, y_test, p_target=0.80)
print(svm.C_, res_80.precision, res_80.recall, res_80.f1)

# Save & reload portable .npz checkpoint (no pickle dependency across Python envs)
svm.save("outputs/embeddings_baseline/svm_linear_l2_tuned/bulbul/weights/bulbul_v3.npz")
loaded_svm = EmbeddingLinearSVM.load("outputs/embeddings_baseline/svm_linear_l2_tuned/bulbul/weights/bulbul_v3.npz")
```

### Batch Field Inference on Continuous PAM Recordings (`LinearSVMBank` — e.g. Agamon Hula)
`LinearSVMBank` packs all 96 trained species hyperplanes into a single matrix `W` (`96 × 1024` for `v2` or `96 × 1280` for `v3`) so tens of thousands of 3-second field clips are scored across all 96 species simultaneously in **one BLAS matrix multiplication**, with optional Bayesian log-odds prior-shift adjustment (`prior_override`):

```python
from src.models import LinearSVMBank

bank_v3 = LinearSVMBank.load("outputs/embeddings_baseline/svm_linear_l2_tuned/svm_weights_v3.npz")

# Score (N_clips, 1280) field embeddings across all 96 species -> shape (N_clips, 96)
probs = bank_v3.predict_proba(X_agamon_v3)

# Optional Bayesian prior-shift for rare species in continuous PAM streams (e.g. 1:10,000 base rate)
probs_rare_prior = bank_v3.predict_proba(X_agamon_v3, prior_override=1e-4)
```

---

## Running Unit Tests
```bash
/home/amir/envs/bn24/bin/python tests/test_sigmoid_calibrator.py
/home/amir/envs/bn24/bin/python tests/test_linear_svm.py
```
