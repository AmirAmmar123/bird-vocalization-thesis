"""1-D unregularized logistic regression (sigmoid) calibrator for embedding distances/similarities.

Implements the exact threshold calibration method of Allen-Ankins et al. (2025, Fig. 2B):
    P(y = 1 | s) = 1 / (1 + exp(-(beta_0 + beta_1 * s)))
    s* = (ln(p* / (1 - p*)) - beta_0) / beta_1
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import get_logger

logger = get_logger("sigmoid_calibrator")


@dataclass(frozen=True)
class ThresholdResult:
    p_target: float
    cutoff: float
    reachable: bool
    reason: str
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float


def compute_pr_curve_and_ap(scores: np.ndarray, y_true: np.ndarray, *, higher_is_better: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact step-wise Precision-Recall curve and Average Precision (PR-AUC)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n_pos = int((y == 1).sum())
    if n_pos == 0 or len(y) == 0:
        return np.array([1.0]), np.array([0.0]), float("nan")

    order = np.argsort(-s if higher_is_better else s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Group tied scores together so ties don't depend on arbitrary order
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs - tps).astype(np.float64)

    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / n_pos

    # Prepend (recall=0, precision=1)
    prec_curve = np.r_[1.0, precision]
    rec_curve = np.r_[0.0, recall]
    ap = float(np.sum((rec_curve[1:] - rec_curve[:-1]) * prec_curve[1:]))
    return rec_curve, prec_curve, ap


def compute_roc_auc(scores: np.ndarray, y_true: np.ndarray, *, higher_is_better: bool) -> float:
    """Rank-based Mann-Whitney U ROC-AUC (handles ties via average ranks)."""
    from scipy.stats import rankdata
    y = np.asarray(y_true, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    oriented = np.asarray(scores, dtype=np.float64)
    if not higher_is_better:
        oriented = -oriented
    ranks = rankdata(oriented, method="average")
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def best_f1_sweep(
    scores: np.ndarray,
    y_true: np.ndarray,
    *,
    higher_is_better: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (thresholds, precisions, recalls, f1s, best_f1, best_threshold) sorted from strictest to loosest."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n_pos = int((y == 1).sum())
    order = np.argsort(-s if higher_is_better else s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    idxs = np.r_[distinct_idx, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[idxs].astype(np.float64)
    fps = (1 + idxs - tps).astype(np.float64)
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / max(n_pos, 1)
    denom = prec + rec
    f1 = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-12), 0.0)
    thresholds = s_sorted[idxs]

    best_idx = int(np.argmax(f1)) if len(f1) else 0
    return thresholds, prec, rec, f1, float(f1[best_idx]), float(thresholds[best_idx])


class SigmoidCalibrator:
    """Unregularized 1-feature logistic regression P(y = 1 | score) = sigmoid(beta_0 + beta_1 * score)."""

    def __init__(self, *, higher_is_better: bool = False) -> None:
        self.higher_is_better = bool(higher_is_better)
        self.beta_0: float = float("nan")
        self.beta_1: float = float("nan")
        self.score_min_: float = float("nan")
        self.score_max_: float = float("nan")
        self.converged_: bool = False

    def fit(self, scores: np.ndarray, y: np.ndarray) -> SigmoidCalibrator:
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        yb = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(s) != len(yb):
            raise ValueError(f"Length mismatch: scores={len(s)} vs y={len(yb)}")
        if len(np.unique(yb)) < 2:
            raise ValueError("SigmoidCalibrator.fit requires both positive (1) and negative (0) examples.")

        self.score_min_ = float(np.min(s))
        self.score_max_ = float(np.max(s))

        # Standardize scores internally for well-conditioned BFGS optimization
        mu = float(np.mean(s))
        sd = float(np.std(s))
        if sd < 1e-12:
            raise ValueError("Scores have zero variance; cannot fit logistic regression.")
        z = (s - mu) / sd

        p_init = np.clip(np.mean(yb), 1e-6, 1.0 - 1e-6)
        b0_init = float(np.log(p_init / (1.0 - p_init)))

        def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            b0, b1 = params[0], params[1]
            eta = b0 + b1 * z
            # Stable binary cross-entropy: sum(log(1 + exp(eta)) - y * eta)
            loss = float(np.sum(np.logaddexp(0.0, eta) - yb * eta))
            probs = expit(eta)
            diff = probs - yb
            g0 = float(np.sum(diff))
            g1 = float(np.sum(diff * z))
            return loss, np.array([g0, g1], dtype=np.float64)

        res = minimize(
            nll_and_grad,
            x0=np.array([b0_init, 0.0], dtype=np.float64),
            method="BFGS",
            jac=True,
            options={"gtol": 1e-8, "maxiter": 500},
        )
        b0_std, b1_std = float(res.x[0]), float(res.x[1])
        self.beta_1 = b1_std / sd
        self.beta_0 = b0_std - (b1_std * mu / sd)
        self.converged_ = bool(res.success or np.linalg.norm(res.jac) < 1e-5)

        logger.info(
            "Fitted SigmoidCalibrator | beta_0=%.4f, beta_1=%.4f | converged=%s",
            self.beta_0, self.beta_1, self.converged_,
        )
        return self

    def predict_proba(self, scores: np.ndarray | float) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        return expit(self.beta_0 + self.beta_1 * s)

    @property
    def max_theoretical_prob(self) -> float:
        """Maximum theoretical probability within physically valid domain (d >= 0 for distance, s <= 1 for cosine)."""
        if not self.higher_is_better:
            # For non-negative distances, closest possible point to query is d = 0 (or score_min_ if negative allowed)
            best_possible = min(0.0, self.score_min_)
        else:
            best_possible = max(1.0, self.score_max_)
        return float(self.predict_proba(best_possible))

    def threshold_for(self, p_target: float, *, domain_min: float | None = 0.0, domain_max: float | None = None) -> tuple[float, bool, str]:
        """Solve beta_0 + beta_1 * s* = logit(p_target) and check physical reachability."""
        if not (0.0 < p_target < 1.0):
            raise ValueError(f"p_target must be in (0, 1), got {p_target}")

        # Check slope sign matches metric direction
        if (not self.higher_is_better and self.beta_1 >= 0) or (self.higher_is_better and self.beta_1 <= 0):
            return float("nan"), False, f"wrong slope sign (beta_1={self.beta_1:.4f})"

        logit_p = float(np.log(p_target / (1.0 - p_target)))
        s_star = (logit_p - self.beta_0) / self.beta_1

        if domain_min is not None and s_star < domain_min:
            return float("nan"), False, f"cutoff {s_star:.3f} < domain_min {domain_min} (max P(y=1|d=0)={float(self.predict_proba(domain_min)):.3f})"
        if domain_max is not None and s_star > domain_max:
            return float("nan"), False, f"cutoff {s_star:.3f} > domain_max {domain_max}"

        return float(s_star), True, "ok"

    def evaluate_threshold(
        self,
        scores: np.ndarray,
        y_true: np.ndarray,
        p_target: float,
        *,
        domain_min: float | None = 0.0,
        domain_max: float | None = None,
    ) -> ThresholdResult:
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        cutoff, reachable, reason = self.threshold_for(p_target, domain_min=domain_min, domain_max=domain_max)

        if not reachable:
            tp = 0
            fp = 0
            fn = int((y == 1).sum())
            tn = int((y == 0).sum())
            return ThresholdResult(
                p_target=p_target, cutoff=float("nan"), reachable=False, reason=reason,
                tp=tp, fp=fp, fn=fn, tn=tn,
                precision=float("nan"), recall=0.0, f1=0.0,
            )

        pred = (s >= cutoff) if self.higher_is_better else (s <= cutoff)
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (not np.isnan(prec) and (prec + rec) > 0) else 0.0

        return ThresholdResult(
            p_target=p_target, cutoff=cutoff, reachable=True, reason=reason,
            tp=tp, fp=fp, fn=fn, tn=tn,
            precision=float(prec), recall=float(rec), f1=float(f1),
        )
