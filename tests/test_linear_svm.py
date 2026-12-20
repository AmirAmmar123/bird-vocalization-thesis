"""Unit tests for EmbeddingLinearSVM (Allen-Ankins et al., 2025, Case Study 3, Fig. 6B-C)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import Protocol
from src.models import EmbeddingLinearSVM, LinearSVMBank, SigmoidCalibrator
from src.models.sigmoid_calibrator import compute_pr_curve_and_ap


class TestEmbeddingLinearSVM(unittest.TestCase):
    def _make_high_dim_bimodal_dataset(self, seed: int = 123):
        """Simulate 1024-D embeddings with two vocalization call types + noisy confounder dimensions."""
        rng = np.random.default_rng(seed)
        dim = 1024
        n_neg = 1200
        n_pos_a = 45
        n_pos_b = 45

        # Background Class 0 centered near origin with high variance along confounder axes 10..40
        X_neg = rng.normal(0.0, 0.35, size=(n_neg, dim)).astype(np.float32)
        X_neg[:, 10:40] *= 2.8

        # Class 1 has two distinct vocalization subtypes along axes 0..4 and 5..9
        mu_a = np.zeros(dim, dtype=np.float32)
        mu_a[0:5] = 1.15
        mu_b = np.zeros(dim, dtype=np.float32)
        mu_b[5:10] = 1.15

        X_pos_a = mu_a + rng.normal(0.0, 0.30, size=(n_pos_a, dim)).astype(np.float32)
        X_pos_b = mu_b + rng.normal(0.0, 0.30, size=(n_pos_b, dim)).astype(np.float32)
        X_pos_a[:, 10:40] = rng.normal(0.0, 0.95, size=(n_pos_a, 30)).astype(np.float32)
        X_pos_b[:, 10:40] = rng.normal(0.0, 0.95, size=(n_pos_b, 30)).astype(np.float32)

        X = np.vstack([X_neg, X_pos_a, X_pos_b])
        y = np.concatenate([np.zeros(n_neg, dtype=np.int64), np.ones(n_pos_a + n_pos_b, dtype=np.int64)])

        # Assign 15 recording groups for positives and 120 for negatives (include int + str IDs like real metadata)
        neg_groups = np.array([i // 10 if i < 200 else f"XC_NEG_{i // 10}" for i in range(n_neg)], dtype=object)
        pos_groups = np.array([f"XC_POS_{i // 6}" for i in range(n_pos_a + n_pos_b)], dtype=object)
        groups = np.concatenate([neg_groups, pos_groups])
        return X, y, groups, mu_a

    def test_fit_predict_and_closed_form_margin_thresholds(self):
        X_tr, y_tr, g_tr, _ = self._make_high_dim_bimodal_dataset(seed=11)
        X_te, y_te, _, _ = self._make_high_dim_bimodal_dataset(seed=22)

        for norm_mode in ("l2", "none", "standard"):
            clf = EmbeddingLinearSVM(C=1.0, feature_norm=norm_mode, calibration_folds=5, seed=42)
            clf.fit(X_tr, y_tr, groups=g_tr)

            self.assertIn("recording_group", clf.cv_strategy_)
            self.assertGreater(clf.platt_beta_1_, 0.0)
            self.assertEqual(clf.coef_.shape, (1024,))

            margins = clf.decision_function(X_te)
            probs = clf.predict_proba(X_te)
            self.assertEqual(margins.shape, (len(y_te),))
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

            # Monotonicity: sorting margins strictly sorts calibrated probabilities
            order = np.argsort(margins)
            self.assertTrue(np.all(np.diff(probs[order]) >= -1e-12))

            # Closed-form margin cutoff f* must match probability cutoff P(y=1|x) >= p*
            for p_star in (0.50, 0.80, 0.95):
                res = clf.evaluate_threshold(X_te, y_te, p_star)
                self.assertTrue(res.reachable)
                pred_by_margin = margins >= res.cutoff
                pred_by_prob = probs >= p_star
                np.testing.assert_array_equal(pred_by_margin, pred_by_prob)
                self.assertEqual(res.tp + res.fp + res.fn + res.tn, len(y_te))

    def test_c_grid_tuning_and_rare_recording_fallback(self):
        X_tr, y_tr, _, _ = self._make_high_dim_bimodal_dataset(seed=33)
        # Put ALL positives in a single recording group -> must fall back cleanly to StratifiedKFold
        single_pos_groups = np.where(y_tr == 1, "XC_ONLY_ONE_POS_REC", [f"XC_N_{i}" for i in range(len(y_tr))])

        clf = EmbeddingLinearSVM(
            c_grid=[0.01, 0.1, 1.0, 5.0],
            feature_norm="l2",
            calibration_folds=4,
            seed=42,
        )
        clf.fit(X_tr, y_tr, groups=single_pos_groups)
        self.assertIn("stratified_4fold_fallback", clf.cv_strategy_)
        self.assertEqual(len(clf.c_grid_scores_), 4)
        self.assertIn(clf.C_, (0.01, 0.1, 1.0, 5.0))
        self.assertGreater(clf.oof_pr_auc_, 0.85)

    def test_linear_svm_beats_single_query_distance_on_bimodal_calls(self):
        X_tr, y_tr, g_tr, query_subtype_a = self._make_high_dim_bimodal_dataset(seed=101)
        X_te, y_te, _, _ = self._make_high_dim_bimodal_dataset(seed=202)

        # Single-query Cosine Sigmoid only knows Subtype A and suffers from confounder axes 10..40
        proto = Protocol("cosine_similarity")
        s_tr = proto.compute(query_subtype_a, X_tr)
        s_te = proto.compute(query_subtype_a, X_te)
        sig = SigmoidCalibrator(higher_is_better=True).fit(s_tr, y_tr)
        _, _, ap_sigmoid = compute_pr_curve_and_ap(s_te, y_te, higher_is_better=True)

        # Linear SVM learns both Subtype A & Subtype B while zeroing out noisy confounder axes 10..40
        svm = EmbeddingLinearSVM(C=1.0, feature_norm="l2", seed=42).fit(X_tr, y_tr, groups=g_tr)
        _, _, ap_svm = compute_pr_curve_and_ap(svm.decision_function(X_te), y_te, higher_is_better=True)

        self.assertGreater(ap_svm, ap_sigmoid + 0.15)
        self.assertGreater(svm.evaluate_threshold(X_te, y_te, 0.80).recall,
                           sig.evaluate_threshold(s_te, y_te, 0.80, domain_min=-1.0, domain_max=1.0).recall)

    def test_save_load_prior_shift_and_vectorized_bank(self):
        X_tr, y_tr, g_tr, _ = self._make_high_dim_bimodal_dataset(seed=77)
        X_te, y_te, _, _ = self._make_high_dim_bimodal_dataset(seed=88)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for norm_mode in ("l2", "standard"):
                clf = EmbeddingLinearSVM(C=0.5, feature_norm=norm_mode, seed=42).fit(X_tr, y_tr, groups=g_tr)
                ckpt = clf.save(tmp_dir / f"model_{norm_mode}.npz", metadata={"species": "bulbul"})
                reloaded = EmbeddingLinearSVM.load(ckpt)

                np.testing.assert_allclose(reloaded.decision_function(X_te), clf.decision_function(X_te), rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(reloaded.predict_proba(X_te), clf.predict_proba(X_te), rtol=1e-5, atol=1e-5)

                # Lower field prior (1:10,000 in PAM recordings) must strictly lower predicted probabilities
                p_default = reloaded.predict_proba(X_te)
                p_rare_field = reloaded.predict_proba(X_te, prior_override=1e-4)
                self.assertTrue(np.all(p_rare_field < p_default))

            # Vectorized multi-species LinearSVMBank batch inference must match per-species models
            m1 = EmbeddingLinearSVM(C=0.1, feature_norm="l2", seed=1).fit(X_tr, y_tr, groups=g_tr)
            m2 = EmbeddingLinearSVM(C=1.0, feature_norm="l2", seed=2).fit(X_tr, y_tr, groups=g_tr)
            bank = LinearSVMBank(
                species=["species_a", "species_b"],
                version="v3",
                feature_norm="l2",
                W=np.vstack([m1.coef_.astype(np.float32), m2.coef_.astype(np.float32)]),
                b=np.array([m1.intercept_, m2.intercept_]),
                platt_beta_0=np.array([m1.platt_beta_0_, m2.platt_beta_0_]),
                platt_beta_1=np.array([m1.platt_beta_1_, m2.platt_beta_1_]),
                selected_C=np.array([m1.C_, m2.C_]),
                train_prior=np.array([m1.train_prior_, m2.train_prior_]),
            )
            bank_path = bank.save(tmp_dir / "bank_v3.npz")
            bank_loaded = LinearSVMBank.load(bank_path)

            P_bank = bank_loaded.predict_proba(X_te)
            self.assertEqual(P_bank.shape, (len(y_te), 2))
            np.testing.assert_allclose(P_bank[:, 0], m1.predict_proba(X_te), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(P_bank[:, 1], m2.predict_proba(X_te), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
