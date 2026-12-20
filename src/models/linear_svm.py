"""Linear Support Vector Machine classifier on BirdNET embeddings with Platt calibration.

Implements the supervised embedding classifier of Allen-Ankins et al. (2025, *Front. Ecol. Evol.*
12:1409407, Case Study 3, Fig. 6B-C):
  1. Optional feature normalization (`"l2"`, `"none"`, or `"standard"`) fitted strictly on
     training rows (never leaking test statistics).
  2. Recording-grouped K-fold cross-validation (`GroupKFold` on `recording_id`, with automatic
     graceful fallback to `StratifiedKFold` when a rare species has fewer positive recordings
     than folds) to collect unbiased out-of-fold signed margins f_oof(x) = w^T x + b and
     optionally select regularization strength `C` by out-of-fold PR-AUC.
  3. Platt (1999) / LIBSVM probability calibration (`Model confidence` in [0, 1], Fig. 6B)
     fitted on out-of-fold margins with Platt target smoothing (t_+ = (N_+ + 1)/(N_+ + 2),
     t_- = 1/(N_- + 2)) so separable high-dimensional margins remain finite and monotonic.
  4. Final `LinearSVC` hyperplane fitted on 100% of the 70% training split, providing an
     exact single weight vector `w`, intercept `b`, monotonic calibrated probabilities
     `P(y = 1 | x) = sigmoid(platt_b0 + platt_b1 * f(x))`, and closed-form margin cutoffs `f*`
     for target probabilities `p*` (e.g. 0.50, 0.80, 0.95).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.sigmoid_calibrator import ThresholdResult, compute_pr_curve_and_ap
from src.utils.logger import get_logger

logger = get_logger("linear_svm")

FeatureNormMode = Literal["l2", "none", "standard"]
VALID_FEATURE_NORMS: tuple[str, ...] = ("l2", "none", "standard")


class _FeaturePreprocessor:
    """Leak-free embedding preprocessor supporting `'l2'`, `'none'`, and `'standard'`."""

    def __init__(self, mode: FeatureNormMode = "l2") -> None:
        if mode not in VALID_FEATURE_NORMS:
            raise ValueError(f"Unsupported feature_norm={mode!r}; choose from {VALID_FEATURE_NORMS}.")
        self.mode: FeatureNormMode = mode
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> _FeaturePreprocessor:
        arr = np.asarray(X, dtype=np.float32)
        if self.mode == "standard":
            mu = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = arr.std(axis=0, dtype=np.float64).astype(np.float32)
            sd = np.where(sd < 1e-8, 1.0, sd).astype(np.float32)
            # Scale by sqrt(D) so E[||x||_2^2] = 1 (aligns C regularization scale & solver speed with 'l2')
            self.mean_ = mu
            self.scale_ = (sd * np.float32(np.sqrt(max(arr.shape[1], 1)))).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if self.mode == "none":
            return arr
        if self.mode == "l2":
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.maximum(norms, np.float32(1e-12))
            return arr / norms
        if self.mode == "standard":
            if self.mean_ is None or self.scale_ is None:
                raise RuntimeError("_FeaturePreprocessor('standard') must be fitted before transform().")
            return (arr - self.mean_) / self.scale_
        raise ValueError(f"Unsupported mode: {self.mode!r}")

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _build_calibration_splits(
    y: np.ndarray,
    groups: Sequence[object] | np.ndarray | None,
    n_folds: int,
    seed: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Build recording-grouped CV folds where every training fold has both classes (0 and 1).

    Uses recording-level stratified group assignment when `groups` is provided and there are
    at least 2 distinct positive recording groups; otherwise falls back cleanly to `StratifiedKFold`.
    """
    yb = np.asarray(y, dtype=np.int64)
    n_pos = int((yb == 1).sum())
    n_neg = int((yb == 0).sum())
    if n_pos < 2 or n_neg < 2:
        raise ValueError(
            f"EmbeddingLinearSVM requires at least 2 positive and 2 negative training clips; got pos={n_pos}, neg={n_neg}."
        )

    eff_folds = min(int(n_folds), n_pos, n_neg)
    eff_folds = max(2, eff_folds)

    if groups is not None:
        if len(groups) != len(yb):
            raise ValueError(f"Length mismatch: groups={len(groups)} vs y={len(yb)}")
        # Normalize group IDs to uniform strings so mixed int/str/NaN pandas columns never fail in np.unique
        g_arr = np.asarray([str(g) for g in groups], dtype=str)

        pos_groups = np.unique(g_arr[yb == 1])
        neg_groups = np.unique(g_arr[yb == 0])
        if len(pos_groups) >= 2 and len(neg_groups) >= 2:
            k_grp = min(eff_folds, len(pos_groups), len(neg_groups))
            # Stratified group fold assignment: balance positive and negative groups separately across k_grp folds
            rng = np.random.default_rng(seed)
            fold_of_sample = np.full(len(yb), -1, dtype=np.int64)

            for cls_val in (1, 0):
                cls_mask = yb == cls_val
                cls_g = g_arr[cls_mask]
                uniq_g, counts_g = np.unique(cls_g, return_counts=True)
                perm = rng.permutation(len(uniq_g))
                uniq_g, counts_g = uniq_g[perm], counts_g[perm]
                order = np.argsort(-counts_g, kind="mergesort")
                uniq_g, counts_g = uniq_g[order], counts_g[order]

                fold_loads = np.zeros(k_grp, dtype=np.int64)
                g_to_f: dict[object, int] = {}
                for g_id, cnt in zip(uniq_g, counts_g):
                    f_idx = int(np.argmin(fold_loads))
                    g_to_f[g_id] = f_idx
                    fold_loads[f_idx] += int(cnt)

                cls_indices = np.flatnonzero(cls_mask)
                for idx_pos, g_id in zip(cls_indices, cls_g):
                    fold_of_sample[idx_pos] = g_to_f[g_id]

            splits: list[tuple[np.ndarray, np.ndarray]] = []
            valid = True
            for f_idx in range(k_grp):
                val_idx = np.flatnonzero(fold_of_sample == f_idx)
                tr_idx = np.flatnonzero(fold_of_sample != f_idx)
                if len(val_idx) == 0 or len(np.unique(yb[tr_idx])) < 2:
                    valid = False
                    break
                splits.append((tr_idx, val_idx))
            if valid and len(splits) >= 2:
                return splits, f"stratified_recording_group_{k_grp}fold"

            # Secondary fallback: standard GroupKFold if group overlap occurred between classes
            gkf = GroupKFold(n_splits=k_grp)
            g_splits = [(tr, va) for tr, va in gkf.split(yb, yb, groups=g_arr)]
            if all(len(np.unique(yb[tr])) == 2 for tr, _ in g_splits):
                return g_splits, f"group_{k_grp}fold"

    skf = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=seed)
    s_splits = [(tr, va) for tr, va in skf.split(np.zeros((len(yb), 1)), yb)]
    return s_splits, f"stratified_{eff_folds}fold_fallback"


def _fit_platt_sigmoid(margins: np.ndarray, y: np.ndarray) -> tuple[float, float, bool]:
    """Fit Platt (1999) / LIBSVM probability calibration P(y = 1 | f) = sigmoid(b0 + b1 * f).

    Uses Platt's Bayesian target smoothing:
        t_+ = (N_+ + 1) / (N_+ + 2),   t_- = 1 / (N_- + 2)
    so out-of-fold margins remain well-conditioned even when classes are linearly separable.
    """
    f = np.asarray(margins, dtype=np.float64).reshape(-1)
    yb = np.asarray(y, dtype=np.int64).reshape(-1)
    n_pos = int((yb == 1).sum())
    n_neg = int((yb == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Platt calibration requires both positive and negative examples.")

    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    targets = np.where(yb == 1, t_pos, t_neg).astype(np.float64)

    mu = float(np.mean(f))
    sd = float(np.std(f))
    if sd < 1e-12:
        p_const = np.clip(n_pos / max(n_pos + n_neg, 1), 1e-6, 1.0 - 1e-6)
        return float(np.log(p_const / (1.0 - p_const))), 0.0, False
    z = (f - mu) / sd

    p_init = float(np.clip((n_pos + 1.0) / (n_pos + n_neg + 2.0), 1e-6, 1.0 - 1e-6))
    b0_init = float(np.log(p_init / (1.0 - p_init)))

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b0, b1 = params[0], params[1]
        eta = b0 + b1 * z
        loss = float(np.sum(np.logaddexp(0.0, eta) - targets * eta))
        probs = expit(eta)
        diff = probs - targets
        return loss, np.array([float(np.sum(diff)), float(np.sum(diff * z))], dtype=np.float64)

    res = minimize(
        nll_and_grad,
        x0=np.array([b0_init, 1.0], dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-8, "maxiter": 500},
    )
    b0_std, b1_std = float(res.x[0]), float(res.x[1])
    beta_1 = b1_std / sd
    beta_0 = b0_std - (b1_std * mu / sd)
    converged = bool(res.success or np.linalg.norm(res.jac) < 1e-5)
    return float(beta_0), float(beta_1), converged


class EmbeddingLinearSVM:
    """Linear SVM on BirdNET embeddings with recording-grouped out-of-fold Platt calibration."""

    def __init__(
        self,
        *,
        C: float = 1.0,
        c_grid: Sequence[float] | None = None,
        feature_norm: FeatureNormMode = "l2",
        class_weight: Literal["balanced"] | None = None,
        calibration_folds: int = 5,
        max_iter: int = 5000,
        seed: int = 42,
    ) -> None:
        if C <= 0:
            raise ValueError(f"C must be > 0, got {C}")
        if feature_norm not in VALID_FEATURE_NORMS:
            raise ValueError(f"feature_norm must be one of {VALID_FEATURE_NORMS}, got {feature_norm!r}")
        if class_weight not in (None, "balanced"):
            raise ValueError(f"class_weight must be None or 'balanced', got {class_weight!r}")

        self.C = float(C)
        self.c_grid = tuple(float(c) for c in c_grid) if c_grid else None
        self.feature_norm: FeatureNormMode = feature_norm
        self.class_weight = class_weight
        self.calibration_folds = int(calibration_folds)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

        # Fitted attributes
        self.C_: float = float("nan")
        self.cv_strategy_: str = ""
        self.oof_pr_auc_: float = float("nan")
        self.c_grid_scores_: dict[str, float] = {}
        self.platt_beta_0_: float = float("nan")
        self.platt_beta_1_: float = float("nan")
        self.platt_converged_: bool = False
        self.margin_min_: float = float("nan")
        self.margin_max_: float = float("nan")
        self.coef_norm_: float = float("nan")
        self.intercept_: float = float("nan")
        self.train_prior_: float = float("nan")
        self._coef: np.ndarray | None = None
        self._preprocessor: _FeaturePreprocessor | None = None
        self._svm: LinearSVC | None = None

    def _make_svc(self, c_val: float, n_samples: int, n_features: int) -> LinearSVC:
        # Solve primal when n_samples > n_features (much faster on ~35k x 1280), dual when n_samples <= n_features
        use_dual = bool(n_samples <= n_features)
        return LinearSVC(
            C=float(c_val),
            class_weight=self.class_weight,
            dual=use_dual,
            max_iter=self.max_iter,
            random_state=self.seed,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        groups: Sequence[object] | np.ndarray | None = None,
    ) -> EmbeddingLinearSVM:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2-D embedding matrix (N, D), got shape={X_arr.shape}")
        if X_arr.shape[0] != len(y_arr):
            raise ValueError(f"Row mismatch: X={X_arr.shape[0]} vs y={len(y_arr)}")
        if len(np.unique(y_arr)) < 2:
            raise ValueError("EmbeddingLinearSVM.fit requires both positive (1) and negative (0) examples.")

        splits, cv_name = _build_calibration_splits(y_arr, groups, self.calibration_folds, self.seed)
        self.cv_strategy_ = cv_name

        candidates = list(self.c_grid) if (self.c_grid and len(self.c_grid) > 0) else [self.C]
        best_c = candidates[0]
        best_ap = -1.0
        best_oof: np.ndarray | None = None
        grid_scores: dict[str, float] = {}

        # 1. Recording-grouped out-of-fold margins (and optional C selection)
        for c_val in candidates:
            oof_margins = np.zeros(len(y_arr), dtype=np.float64)
            for tr_idx, va_idx in splits:
                prep_fold = _FeaturePreprocessor(self.feature_norm)
                X_tr = prep_fold.fit_transform(X_arr[tr_idx])
                X_va = prep_fold.transform(X_arr[va_idx])
                clf_fold = self._make_svc(c_val, X_tr.shape[0], X_tr.shape[1])
                clf_fold.fit(X_tr, y_arr[tr_idx])
                oof_margins[va_idx] = clf_fold.decision_function(X_va)

            _, _, oof_ap = compute_pr_curve_and_ap(oof_margins, y_arr, higher_is_better=True)
            grid_scores[f"{c_val:g}"] = float(oof_ap)
            if oof_ap > best_ap:
                best_ap = float(oof_ap)
                best_c = float(c_val)
                best_oof = oof_margins

        assert best_oof is not None
        self.C_ = best_c
        self.oof_pr_auc_ = best_ap
        self.c_grid_scores_ = grid_scores

        # 2. Fit Platt sigmoid on unbiased out-of-fold margins
        b0, b1, conv = _fit_platt_sigmoid(best_oof, y_arr)
        self.platt_beta_0_ = b0
        self.platt_beta_1_ = b1
        self.platt_converged_ = conv

        # 3. Fit final preprocessor + LinearSVC on 100% of the training set
        self._preprocessor = _FeaturePreprocessor(self.feature_norm)
        X_full = self._preprocessor.fit_transform(X_arr)
        self._svm = self._make_svc(self.C_, X_full.shape[0], X_full.shape[1])
        self._svm.fit(X_full, y_arr)

        full_margins = self._svm.decision_function(X_full)
        self._coef = self._svm.coef_.ravel().astype(np.float32).copy()
        self.margin_min_ = float(np.min(full_margins))
        self.margin_max_ = float(np.max(full_margins))
        self.coef_norm_ = float(np.linalg.norm(self._coef))
        self.intercept_ = float(self._svm.intercept_[0])
        self.train_prior_ = float((y_arr == 1).sum() / max(len(y_arr), 1))

        logger.info(
            "Fitted EmbeddingLinearSVM | norm=%s | C=%.4g | cv=%s | OOF PR-AUC=%.4f | ||w||=%.3f | Platt(b0=%.3f, b1=%.3f)",
            self.feature_norm,
            self.C_,
            self.cv_strategy_,
            self.oof_pr_auc_,
            self.coef_norm_,
            self.platt_beta_0_,
            self.platt_beta_1_,
        )
        return self

    def _check_fitted(self) -> tuple[_FeaturePreprocessor, np.ndarray, float]:
        if self._preprocessor is None or (self._coef is None and self._svm is None):
            raise RuntimeError("EmbeddingLinearSVM must be fitted or loaded before calling inference methods.")
        coef = self._coef if self._coef is not None else self._svm.coef_.ravel().astype(np.float32)  # type: ignore[union-attr]
        return self._preprocessor, coef, float(self.intercept_)

    @property
    def coef_(self) -> np.ndarray:
        _, coef, _ = self._check_fitted()
        return coef.astype(np.float64).copy()

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute signed SVM hyperplane margin `f(x) = w^T x + b` (`(-inf, +inf)`, higher = Class 1)."""
        prep, coef, intercept = self._check_fitted()
        X_t = prep.transform(X)
        if self._svm is not None:
            return np.asarray(self._svm.decision_function(X_t), dtype=np.float64).reshape(-1)
        return (np.asarray(X_t, dtype=np.float32) @ coef.astype(np.float32)).astype(np.float64).reshape(-1) + intercept

    def _effective_beta_0(self, prior_override: float | None = None) -> float:
        """Return Platt intercept `beta_0`, optionally shifted for field deployment base rate `prior_override`."""
        if prior_override is None:
            return float(self.platt_beta_0_)
        if not (0.0 < prior_override < 1.0):
            raise ValueError(f"prior_override must be in (0, 1), got {prior_override}")
        if np.isnan(self.train_prior_) or not (0.0 < self.train_prior_ < 1.0):
            raise RuntimeError("train_prior_ is unavailable; cannot apply Bayesian prior-shift adjustment.")
        delta_logit = np.log(prior_override / (1.0 - prior_override)) - np.log(
            self.train_prior_ / (1.0 - self.train_prior_)
        )
        return float(self.platt_beta_0_ + delta_logit)

    def predict_proba_from_margins(
        self,
        margins: np.ndarray | float,
        *,
        prior_override: float | None = None,
    ) -> np.ndarray:
        """Map signed SVM margins `f(x)` to calibrated Platt probabilities `P(y = 1 | f(x))` in `[0, 1]`."""
        f = np.asarray(margins, dtype=np.float64)
        b0 = self._effective_beta_0(prior_override)
        return expit(b0 + self.platt_beta_1_ * f)

    def predict_proba(
        self,
        X: np.ndarray,
        *,
        prior_override: float | None = None,
    ) -> np.ndarray:
        """Compute calibrated `Model confidence` `P(y = 1 | x)` in `[0, 1]` (Allen-Ankins et al., 2025, Fig. 6B)."""
        return self.predict_proba_from_margins(self.decision_function(X), prior_override=prior_override)

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        """Save portable `.npz` checkpoint containing hyperplane `w`, `b`, preprocessor, and Platt parameters."""
        prep, coef, intercept = self._check_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_payload = {
            "feature_norm": self.feature_norm,
            "class_weight": self.class_weight,
            "C": self.C,
            "c_grid": list(self.c_grid) if self.c_grid else None,
            "calibration_folds": self.calibration_folds,
            "max_iter": self.max_iter,
            "seed": self.seed,
            "C_": self.C_,
            "cv_strategy_": self.cv_strategy_,
            "oof_pr_auc_": self.oof_pr_auc_,
            "c_grid_scores_": self.c_grid_scores_,
            "platt_beta_0_": self.platt_beta_0_,
            "platt_beta_1_": self.platt_beta_1_,
            "platt_converged_": self.platt_converged_,
            "margin_min_": self.margin_min_,
            "margin_max_": self.margin_max_,
            "coef_norm_": self.coef_norm_,
            "intercept_": intercept,
            "train_prior_": None if np.isnan(self.train_prior_) else self.train_prior_,
        }
        if metadata:
            meta_payload["extra"] = metadata

        arrays: dict[str, Any] = {
            "coef": np.asarray(coef, dtype=np.float32),
            "intercept": np.float64(intercept),
            "meta_json": np.array(json.dumps(meta_payload), dtype=str),
        }
        if prep.mode == "standard" and prep.mean_ is not None and prep.scale_ is not None:
            arrays["prep_mean"] = np.asarray(prep.mean_, dtype=np.float32)
            arrays["prep_scale"] = np.asarray(prep.scale_, dtype=np.float32)

        np.savez_compressed(out_path, **arrays)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> EmbeddingLinearSVM:
        """Load a saved `.npz` checkpoint for zero-retraining inference on new field recordings."""
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            coef = np.asarray(z["coef"], dtype=np.float32).ravel().copy()
            intercept = float(z["intercept"])
            prep_mean = np.asarray(z["prep_mean"], dtype=np.float32).copy() if "prep_mean" in z else None
            prep_scale = np.asarray(z["prep_scale"], dtype=np.float32).copy() if "prep_scale" in z else None

        obj = cls(
            C=float(meta.get("C", meta.get("C_", 1.0))),
            c_grid=meta.get("c_grid"),
            feature_norm=meta["feature_norm"],
            class_weight=meta.get("class_weight"),
            calibration_folds=int(meta.get("calibration_folds", 5)),
            max_iter=int(meta.get("max_iter", 5000)),
            seed=int(meta.get("seed", 42)),
        )
        prep = _FeaturePreprocessor(meta["feature_norm"])
        prep.mean_ = prep_mean
        prep.scale_ = prep_scale
        obj._preprocessor = prep
        obj._coef = coef
        obj.C_ = float(meta["C_"])
        obj.cv_strategy_ = str(meta.get("cv_strategy_", ""))
        obj.oof_pr_auc_ = float(meta.get("oof_pr_auc_", float("nan")))
        obj.c_grid_scores_ = dict(meta.get("c_grid_scores_", {}))
        obj.platt_beta_0_ = float(meta["platt_beta_0_"])
        obj.platt_beta_1_ = float(meta["platt_beta_1_"])
        obj.platt_converged_ = bool(meta.get("platt_converged_", True))
        obj.margin_min_ = float(meta.get("margin_min_", float("nan")))
        obj.margin_max_ = float(meta.get("margin_max_", float("nan")))
        obj.coef_norm_ = float(meta.get("coef_norm_", np.linalg.norm(coef)))
        obj.intercept_ = intercept
        tp = meta.get("train_prior_")
        obj.train_prior_ = float("nan") if tp is None else float(tp)
        return obj

    def margin_threshold_for(self, p_target: float) -> tuple[float, bool, str]:
        """Solve `platt_beta_0 + platt_beta_1 * f* = logit(p_target)` for the signed SVM margin cutoff `f*`.

        Because SVM margins `f(x) = w^T x + b` live on `(-inf, +inf)` (no finite geometric wall at d=0
        or cosine=1), every `p_target in (0, 1)` is reachable whenever `platt_beta_1 > 0`.
        """
        if not (0.0 < p_target < 1.0):
            raise ValueError(f"p_target must be in (0, 1), got {p_target}")
        if np.isnan(self.platt_beta_1_) or self.platt_beta_1_ <= 0:
            return float("nan"), False, f"non-positive Platt slope (beta_1={self.platt_beta_1_:.4f})"
        logit_p = float(np.log(p_target / (1.0 - p_target)))
        f_star = (logit_p - self.platt_beta_0_) / self.platt_beta_1_
        return float(f_star), True, "ok"

    def evaluate_threshold(
        self,
        X_or_margins: np.ndarray,
        y_true: np.ndarray,
        p_target: float,
        *,
        precomputed_margins: bool = False,
    ) -> ThresholdResult:
        """Evaluate confusion matrix and Precision/Recall/F1 at calibrated confidence `P(y=1|x) >= p_target`."""
        margins = (
            np.asarray(X_or_margins, dtype=np.float64).reshape(-1)
            if precomputed_margins
            else self.decision_function(X_or_margins)
        )
        y = np.asarray(y_true, dtype=np.int64).reshape(-1)
        f_star, reachable, reason = self.margin_threshold_for(p_target)

        if not reachable:
            return ThresholdResult(
                p_target=p_target,
                cutoff=float("nan"),
                reachable=False,
                reason=reason,
                tp=0,
                fp=0,
                fn=int((y == 1).sum()),
                tn=int((y == 0).sum()),
                precision=float("nan"),
                recall=0.0,
                f1=0.0,
            )

        pred = margins >= f_star
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (not np.isnan(prec) and (prec + rec) > 0) else 0.0

        return ThresholdResult(
            p_target=p_target,
            cutoff=f_star,
            reachable=True,
            reason=reason,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            precision=float(prec),
            recall=float(rec),
            f1=float(f1),
        )


class LinearSVMBank:
    """Vectorized multi-species Linear SVM weight bank for fast batch PAM field inference (e.g. Agamon Hula).

    Packs `K` trained species hyperplanes (`W` of shape `(K, D)` and `b` of shape `(K,)`) together with
    their Platt calibration parameters (`beta_0`, `beta_1`) and training priors so an entire field recording
    batch `X` (`(N, D)`) is scored across all `K` species in a single BLAS matrix multiplication.
    """

    def __init__(
        self,
        *,
        species: Sequence[str],
        version: str,
        feature_norm: FeatureNormMode,
        W: np.ndarray,
        b: np.ndarray,
        platt_beta_0: np.ndarray,
        platt_beta_1: np.ndarray,
        selected_C: np.ndarray,
        train_prior: np.ndarray | None = None,
    ) -> None:
        W_f32 = np.asarray(W, dtype=np.float32)
        if W_f32.ndim != 2:
            raise ValueError(f"Expected 2-D weight matrix W (K, D), got {W_f32.shape}")
        k = W_f32.shape[0]
        if len(species) != k:
            raise ValueError(f"species count ({len(species)}) != W rows ({k})")
        if feature_norm not in ("l2", "none"):
            raise ValueError(f"LinearSVMBank supports feature_norm in ('l2', 'none'), got {feature_norm!r}")

        self.species: tuple[str, ...] = tuple(str(s) for s in species)
        self.version: str = str(version)
        self.feature_norm: FeatureNormMode = feature_norm
        self.W: np.ndarray = W_f32
        self.b: np.ndarray = np.asarray(b, dtype=np.float64).reshape(k)
        self.platt_beta_0: np.ndarray = np.asarray(platt_beta_0, dtype=np.float64).reshape(k)
        self.platt_beta_1: np.ndarray = np.asarray(platt_beta_1, dtype=np.float64).reshape(k)
        self.selected_C: np.ndarray = np.asarray(selected_C, dtype=np.float64).reshape(k)
        self.train_prior: np.ndarray = (
            np.full(k, np.nan, dtype=np.float64)
            if train_prior is None
            else np.asarray(train_prior, dtype=np.float64).reshape(k)
        )
        self._prep = _FeaturePreprocessor(feature_norm)

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def embedding_dim(self) -> int:
        return int(self.W.shape[1])

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return `(N, K)` signed hyperplane margins across all `K` species in one BLAS matmul."""
        X_t = self._prep.transform(X)
        return (X_t @ self.W.T).astype(np.float64) + self.b[None, :]

    def predict_proba(
        self,
        X: np.ndarray,
        *,
        prior_override: float | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return `(N, K)` calibrated Platt probabilities across all `K` species."""
        margins = self.decision_function(X)
        b0 = self.platt_beta_0.copy()
        if prior_override is not None:
            p_ov = np.asarray(prior_override, dtype=np.float64)
            if np.any((p_ov <= 0.0) | (p_ov >= 1.0)):
                raise ValueError("prior_override values must lie strictly in (0, 1).")
            if np.any(np.isnan(self.train_prior)):
                raise RuntimeError("train_prior contains NaN; cannot apply Bayesian prior shift.")
            delta = np.log(p_ov / (1.0 - p_ov)) - np.log(self.train_prior / (1.0 - self.train_prior))
            b0 = b0 + delta
        return expit(b0[None, :] + self.platt_beta_1[None, :] * margins)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            species=np.asarray(self.species, dtype=str),
            version=np.array(self.version, dtype=str),
            feature_norm=np.array(self.feature_norm, dtype=str),
            W=self.W,
            b=self.b,
            platt_beta_0=self.platt_beta_0,
            platt_beta_1=self.platt_beta_1,
            selected_C=self.selected_C,
            train_prior=self.train_prior,
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> LinearSVMBank:
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                species=[str(s) for s in z["species"].tolist()],
                version=str(z["version"].item()),
                feature_norm=str(z["feature_norm"].item()),  # type: ignore[arg-type]
                W=z["W"],
                b=z["b"],
                platt_beta_0=z["platt_beta_0"],
                platt_beta_1=z["platt_beta_1"],
                selected_C=z["selected_C"],
                train_prior=z["train_prior"] if "train_prior" in z else None,
            )
