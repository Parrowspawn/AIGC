"""低秩双线性打分器的验收测试 (HANDOFF §3 的必须性质 + 核范数实现正确性)。"""

import math
import unittest

import torch
from torch.nn import functional as F

from src.lowrank_scorer import LogitCalibrationHead, LowRankBilinearScorer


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


if __name__ == "__main__":
    unittest.main()
