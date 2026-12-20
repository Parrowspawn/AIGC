"""低秩双线性打分器的验收测试 (HANDOFF §3 的必须性质 + 核范数实现正确性)。"""

import math
import unittest

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from src.lowrank_scorer import (
    LogitCalibrationHead,
    LowRankBilinearScorer,
    LowRankLinearHybridScorer,
    MergedLightweightAdapter,
)
from src.training import apply_score_fusion, fit_score_fusion


def make_features(num, dim, seed):
    generator = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(num, dim, generator=generator), dim=-1)


class LowRankScorerTests(unittest.TestCase):
    def test_r0_and_zero_init_equal_cosine(self):
        features_image = make_features(16, 32, 1)
        features_text = make_features(16, 32, 2)
        cosine = (features_image * features_text).sum(-1)
        for rank in (0, 1, 8):
            scorer = LowRankBilinearScorer(dim=32, rank=rank)
            self.assertTrue(torch.equal(scorer(features_image, features_text), cosine))

    def test_forward_matches_explicit_matrix(self):
        scorer = LowRankBilinearScorer(dim=32, rank=4)
        with torch.no_grad():
            scorer.U.normal_(0.0, 0.2)
        features_image = make_features(16, 32, 3)
        features_text = make_features(16, 32, 4)
        matrix = torch.eye(32) + scorer.delta_matrix()
        expected = (features_image @ matrix * features_text).sum(-1)
        self.assertTrue(torch.allclose(scorer(features_image, features_text), expected, atol=1e-5, rtol=1e-5))

    def test_rank_bound(self):
        for rank in (0, 1, 2, 4, 8):
            scorer = LowRankBilinearScorer(dim=48, rank=rank)
            with torch.no_grad():
                scorer.U.normal_()
                scorer.V.normal_()
            observed = int(torch.linalg.matrix_rank(scorer.delta_matrix()))
            self.assertLessEqual(observed, rank)

    def test_nuclear_norm_matches_full_svd(self):
        for rank in (0, 1, 4, 8):
            scorer = LowRankBilinearScorer(dim=48, rank=rank)
            with torch.no_grad():
                scorer.U.normal_()
                scorer.V.normal_()
            fast = float(scorer.nuclear_norm())
            full = float(torch.linalg.svdvals(scorer.delta_matrix()).sum())
            self.assertLess(abs(fast - full), 1e-4 * max(1.0, full))
        zero_start = LowRankBilinearScorer(dim=48, rank=8)
        self.assertEqual(float(zero_start.nuclear_norm()), 0.0)

    def test_nuclear_norm_gradients_match_reference(self):
        scorer = LowRankBilinearScorer(dim=32, rank=4)
        with torch.no_grad():
            scorer.U.normal_()
            scorer.V.normal_()
        reference_u = scorer.U.detach().clone().requires_grad_(True)
        reference_v = scorer.V.detach().clone().requires_grad_(True)
        reference = torch.linalg.svdvals(reference_u @ reference_v.transpose(0, 1)).sum()
        reference.backward()
        scorer.nuclear_norm().backward()
        self.assertTrue(torch.allclose(scorer.U.grad, reference_u.grad, atol=1e-4, rtol=1e-3))
        self.assertTrue(torch.allclose(scorer.V.grad, reference_v.grad, atol=1e-4, rtol=1e-3))

    def test_zero_init_nuclear_norm_gradient_is_zero_and_finite(self):
        scorer = LowRankBilinearScorer(dim=32, rank=4)
        scorer.nuclear_norm().backward()
        self.assertTrue(torch.isfinite(scorer.U.grad).all())
        self.assertTrue(torch.isfinite(scorer.V.grad).all())
        self.assertEqual(float(scorer.U.grad.abs().sum()), 0.0)
        self.assertEqual(float(scorer.V.grad.abs().sum()), 0.0)

    def test_only_uv_trainable_frozen_backbone_untouched(self):
        scorer = LowRankBilinearScorer(dim=32, rank=4)
        names = sorted(name for name, _ in scorer.named_parameters())
        self.assertEqual(names, ["U", "V"])
        self.assertEqual(sum(param.numel() for param in scorer.parameters()), 2 * 32 * 4)
        self.assertTrue(all(param.requires_grad for param in scorer.parameters()))
        frozen_backbone = torch.randn(32, 32, requires_grad=False)
        snapshot = frozen_backbone.clone()
        optimizer = torch.optim.SGD(scorer.parameters(), lr=0.5)
        features_image = make_features(16, 32, 5)
        features_text = make_features(16, 32, 6)
        loss = scorer(features_image, features_text).sum()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.equal(frozen_backbone, snapshot))
        self.assertGreater(float(scorer.U.abs().sum()), 0.0)

    def test_frobenius_norm_sq_matches_explicit(self):
        for rank in (0, 1, 4, 8):
            scorer = LowRankBilinearScorer(dim=32, rank=rank)
            with torch.no_grad():
                scorer.U.normal_()
                scorer.V.normal_()
            fast = scorer.frobenius_norm_sq()
            explicit = (scorer.U @ scorer.V.transpose(0, 1)).pow(2).sum()
            self.assertTrue(torch.allclose(fast, explicit, atol=1e-4, rtol=1e-4))
            self.assertGreaterEqual(float(fast), 0.0)

        # 梯度与显式 ||U V^T||_F^2 的 autograd 一致。
        scorer = LowRankBilinearScorer(dim=32, rank=4)
        with torch.no_grad():
            scorer.U.normal_()
            scorer.V.normal_()
        reference_u = scorer.U.detach().clone().requires_grad_(True)
        reference_v = scorer.V.detach().clone().requires_grad_(True)
        reference = (reference_u @ reference_v.transpose(0, 1)).pow(2).sum()
        reference.backward()
        scorer.frobenius_norm_sq().backward()
        self.assertTrue(torch.allclose(scorer.U.grad, reference_u.grad, atol=1e-4, rtol=1e-3))
        self.assertTrue(torch.allclose(scorer.V.grad, reference_v.grad, atol=1e-4, rtol=1e-3))

        # U=0 起点: 值恰为 0, 梯度有限且为 0 (不会在零初始化处爆炸)。
        zero_start = LowRankBilinearScorer(dim=32, rank=8)
        value = zero_start.frobenius_norm_sq()
        self.assertEqual(float(value), 0.0)
        value.backward()
        self.assertTrue(torch.isfinite(zero_start.U.grad).all())
        self.assertTrue(torch.isfinite(zero_start.V.grad).all())
        self.assertEqual(float(zero_start.U.grad.abs().sum()), 0.0)
        self.assertEqual(float(zero_start.V.grad.abs().sum()), 0.0)

    def test_logit_calibration_head_preserves_order(self):
        head = LogitCalibrationHead(init_scale=10.0, init_bias=0.30)
        self.assertEqual(sorted(name for name, _ in head.named_parameters()), ["bias", "log_scale"])
        self.assertEqual(sum(param.numel() for param in head.parameters()), 2)
        self.assertTrue(all(param.requires_grad for param in head.parameters()))

        scores = torch.linspace(-1.0, 1.0, 51)
        logits = head(scores)
        self.assertTrue(torch.all(torch.diff(logits) > 0))
        expected = float(math.exp(math.log(10.0))) * (scores - 0.30)
        self.assertTrue(torch.allclose(logits, expected, atol=1e-6))

        # 任意正 scale / 偏置下仍是严格单调递增 (排序、ROC、阈值校准不变)。
        with torch.no_grad():
            head.log_scale.fill_(math.log(3.0))
            head.bias.fill_(-0.2)
        logits = head(scores)
        self.assertTrue(torch.all(torch.diff(logits) > 0))


class MergedLightweightAdapterTests(unittest.TestCase):
    def test_from_decoupled_fusion_matches_two_branch_scores_exactly(self):
        rng = np.random.default_rng(2026)
        dim = 32
        n_train, n_val, n_test = 160, 80, 120

        def _synth(n):
            fi = rng.normal(size=(n, dim)).astype(np.float32)
            ft = rng.normal(size=(n, dim)).astype(np.float32)
            fi /= np.linalg.norm(fi, axis=1, keepdims=True)
            ft /= np.linalg.norm(ft, axis=1, keepdims=True)
            y = ((fi * ft).sum(axis=1) + 0.1 * rng.normal(size=n)) > 0.0
            g = np.arange(n, dtype=np.int64) % 2
            return fi, ft, y, g

        fi_tr, ft_tr, y_tr, _ = _synth(n_train)
        fi_va, ft_va, y_va, g_va = _synth(n_val)
        fi_te, ft_te, _, _ = _synth(n_test)

        def _lp_x(fi, ft):
            return np.concatenate([fi, ft, fi * ft], axis=1)

        scaler = StandardScaler().fit(_lp_x(fi_tr, ft_tr))
        clf = LogisticRegression(C=0.5, max_iter=500).fit(scaler.transform(_lp_x(fi_tr, ft_tr)), y_tr)
        lp_va = clf.decision_function(scaler.transform(_lp_x(fi_va, ft_va)))
        lp_te = clf.decision_function(scaler.transform(_lp_x(fi_te, ft_te)))

        fi_te_64 = fi_te.astype(np.float64)
        ft_te_64 = ft_te.astype(np.float64)
        lp_te_f64 = clf.decision_function((_lp_x(fi_te_64, ft_te_64) - scaler.mean_) / scaler.scale_)

        fi_te_t = torch.from_numpy(fi_te)
        ft_te_t = torch.from_numpy(ft_te)
        fi_te_t64 = torch.from_numpy(fi_te_64)
        ft_te_t64 = torch.from_numpy(ft_te_64)

        for rank in (0, 4, 8):
            scorer = LowRankBilinearScorer(dim=dim, rank=rank)
            with torch.no_grad():
                scorer.U.normal_(0.0, 0.15)
                scorer.V.normal_(0.0, 0.15)
                lr_va = scorer(torch.from_numpy(fi_va), torch.from_numpy(ft_va)).numpy()
                lr_te = scorer(fi_te_t, ft_te_t).numpy()
                u64 = scorer.U.detach().to(torch.float64)
                v64 = scorer.V.detach().to(torch.float64)
                lr_te_f64 = (
                    (fi_te_t64 * ft_te_t64).sum(-1) + ((fi_te_t64 @ u64) * (ft_te_t64 @ v64)).sum(-1)
                ).numpy()

            fparams = fit_score_fusion(lr_va, lp_va, y_va, g_va, n_groups=2, select_alpha=0.1)

            for w in (0.0, 0.3, 0.5, 0.7, 1.0):
                expected_f32 = apply_score_fusion(lr_te, lp_te, fparams, weight=w)
                expected_f64 = apply_score_fusion(lr_te_f64, lp_te_f64, fparams, weight=w)
                adapter_f64 = MergedLightweightAdapter.from_decoupled_fusion(
                    scorer, scaler.mean_, scaler.scale_, clf.coef_, float(clf.intercept_[0]),
                    fparams, weight=w, dtype=torch.float64,
                )
                adapter_f32 = MergedLightweightAdapter.from_decoupled_fusion(
                    scorer, scaler.mean_, scaler.scale_, clf.coef_, float(clf.intercept_[0]),
                    fparams, weight=w, dtype=torch.float32,
                )
                self.assertEqual(adapter_f32.trainable_param_count, 2 * dim * rank + 3 * dim + 1)
                self.assertEqual(adapter_f32.M_merged.shape, (dim, dim))

                with torch.no_grad():
                    got_f64 = adapter_f64(fi_te_t64, ft_te_t64).numpy()
                    got_f32 = adapter_f32(fi_te_t, ft_te_t).numpy()

                self.assertLess(float(np.max(np.abs(got_f64 - expected_f64))), 1e-12)
                self.assertLess(float(np.max(np.abs(got_f32 - expected_f32))), 1e-5)

    def test_from_hybrid_scorer_matches_forward(self):
        dim = 24
        hybrid = LowRankLinearHybridScorer(dim=dim, rank=4)
        with torch.no_grad():
            hybrid.U.normal_(0.0, 0.2)
            hybrid.V.normal_(0.0, 0.2)
            hybrid.w_img.normal_(0.0, 0.2)
            hybrid.w_txt.normal_(0.0, 0.2)
            hybrid.w_prod.normal_(0.0, 0.2)

        fi = make_features(32, dim, 11)
        ft = make_features(32, dim, 12)
        adapter_f32 = MergedLightweightAdapter.from_hybrid_scorer(hybrid, dtype=torch.float32)
        adapter_f64 = MergedLightweightAdapter.from_hybrid_scorer(hybrid, dtype=torch.float64)

        with torch.no_grad():
            ref = hybrid(fi, ft)
            got32 = adapter_f32(fi, ft)
            got64 = adapter_f64(fi.to(torch.float64), ft.to(torch.float64))
        self.assertLess(float((got32 - ref).abs().max()), 1e-5)
        self.assertLess(float((got64 - ref.to(torch.float64)).abs().max()), 1e-6)

    def test_merged_adapter_rejects_invalid_inputs(self):
        scorer = LowRankBilinearScorer(dim=16, rank=4)
        fparams = {"mu_lowrank": 0.0, "sd_lowrank": 1.0, "mu_linear": 0.0, "sd_linear": 1.0, "weight": 0.5}
        with self.assertRaises(ValueError):
            MergedLightweightAdapter.from_decoupled_fusion(
                scorer, np.zeros(10), np.ones(10), np.zeros(10), 0.0, fparams
            )
        with self.assertRaises(ValueError):
            MergedLightweightAdapter.from_decoupled_fusion(
                scorer, np.zeros(48), np.ones(48), np.zeros(48), 0.0, fparams, weight=1.5
            )
        with self.assertRaises(ValueError):
            MergedLightweightAdapter.from_decoupled_fusion(
                scorer, np.zeros(48), np.zeros(48), np.zeros(48), 0.0, fparams
            )


if __name__ == "__main__":
    unittest.main()
