"""训练器与统计模块的验收测试 (S3: logit head / 正则臂 / Group DRO / 聚类配对检验)。

数据是小型合成多组数据: 每条配文 (caption) 恰好两行 (一真一假), 4 个组;
第 0 组是难组 (假配对的文本也与图像高度相似), 其余组较易。
"""

import math
import unittest

import numpy as np
import torch

from src.constrained import merged_cost, train_constrained
from src.evaluation import partial_auc_low_fpr
from src.lowrank_scorer import LowRankBilinearScorer, LowRankLinearHybridScorer
from src.stats import (
    bootstrap_accuracy,
    bootstrap_paired_worst_fnr_diff,
    bootstrap_worst_fnr,
    clustered_paired_accuracy_test,
    mcnemar_clustered,
    worst_group_fpr,
)
from src.training import (
    apply_score_fusion,
    finetune_tail_ranking,
    fit_score_fusion,
    mine_batch_hard_negatives,
    partial_tail_ranking_loss,
    train_lowrank_bilinear,
    train_lowrank_group_dro,
    train_lowrank_linear_hybrid,
)

DIM = 16
N_GROUPS = 4
HARD_GROUP = 0
DEVICE = torch.device("cpu")

# 每组 (正样本噪声, 负样本噪声): 第 0 组负样本噪声很小 -> 假配对余弦也高达 ~0.92, 是难组。
GROUP_NOISES = {0: (0.40, 0.42), 1: (0.25, 1.50), 2: (0.35, 1.20), 3: (0.20, 1.80)}


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def make_clip(n_clusters_per_group, seed=0, prefix="clip"):
    """合成配文聚类数据: 每个 cluster 一行真配对 + 一行假配对。"""
    rng = np.random.default_rng(seed)
    images, texts, labels, groups, ids = [], [], [], [], []
    counter = 0
    for gid in range(N_GROUPS):
        pos_noise, neg_noise = GROUP_NOISES[gid]
        for _ in range(n_clusters_per_group):
            cluster_id = f"{prefix}-{gid}-{counter}"
            counter += 1
            image = _unit(rng.normal(size=DIM))
            for label, noise in ((True, pos_noise), (False, neg_noise)):
                text = _unit(image + rng.normal(size=DIM) * noise)
                images.append(image.copy())
                texts.append(text)
                labels.append(label)
                groups.append(gid)
                ids.append(cluster_id)
    return {
        "image_features": np.asarray(images, dtype=np.float32),
        "text_features": np.asarray(texts, dtype=np.float32),
        "labels": np.asarray(labels, dtype=bool),
        "groups": np.asarray(groups, dtype=np.int64),
        "ids": np.asarray(ids),
    }


def make_paired_scores(n_clusters_per_group, seed, prefix):
    """统计检验用的聚类 labels/groups/ids 与两个模型的分数 (A 好 B 随机)。"""
    rng = np.random.default_rng(seed)
    labels, groups, ids = [], [], []
    counter = 0
    for gid in range(N_GROUPS):
        for _ in range(n_clusters_per_group):
            cluster_id = f"{prefix}-{gid}-{counter}"
            counter += 1
            labels.extend([True, False])
            groups.extend([gid, gid])
            ids.extend([cluster_id, cluster_id])
    labels = np.asarray(labels, dtype=bool)
    groups = np.asarray(groups, dtype=np.int64)
    ids = np.asarray(ids)
    n = len(labels)
    scores_a = np.where(labels, 2.0, -2.0) + rng.normal(0.0, 0.5, n)
    scores_b = rng.normal(0.0, 1.0, n)
    return scores_a, scores_b, labels, groups, ids


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_clip = make_clip(30, seed=1, prefix="train")
        cls.select_clip = make_clip(20, seed=2, prefix="select")

    def _assert_finite_scorer(self, scorer):
        self.assertTrue(torch.isfinite(scorer.U).all())
        self.assertTrue(torch.isfinite(scorer.V).all())

    def test_logit_head_and_regularization_arms_converge(self):
        arms = (("none", 0.0), ("frobenius", 1e-3), ("factor_l2", 1e-3), ("nuclear", 1e-3))
        for reg_type, reg_weight in arms:
            with self.subTest(reg_type=reg_type):
                scorer, best_val, history = train_lowrank_bilinear(
                    self.train_clip, self.select_clip, rank=2, lr=0.05, seed=0, device=DEVICE,
                    batch_size=64, max_epochs=8, patience=8, reg_type=reg_type,
                    reg_weight=reg_weight, use_logit_head=True, return_history=True,
                )
                self._assert_finite_scorer(scorer)
                self.assertTrue(math.isfinite(best_val))
                self.assertGreaterEqual(len(history), 1)
                for entry in history:
                    self.assertEqual(
                        sorted(entry), ["delta_fro", "delta_nuc", "epoch", "train_loss", "val_metric"]
                    )
                    for key in ("train_loss", "val_metric", "delta_fro", "delta_nuc"):
                        self.assertTrue(math.isfinite(entry[key]), msg=f"{reg_type}/{key}")
                self.assertEqual([entry["epoch"] for entry in history],
                                 list(range(1, len(history) + 1)))
                self.assertLessEqual(history[-1]["train_loss"], history[0]["train_loss"])

    def test_use_logit_head_false_keeps_old_behaviour(self):
        scorer, best_val = train_lowrank_bilinear(
            self.train_clip, self.select_clip, rank=2, lr=0.05, seed=0, device=DEVICE,
            batch_size=64, max_epochs=4, use_logit_head=False,
        )
        self._assert_finite_scorer(scorer)
        self.assertTrue(math.isfinite(best_val))
        # 返回值仍是 (scorer, best_val) 两元组, 旧调用方式不报错。
        self.assertIsInstance(scorer, LowRankBilinearScorer)

    def test_worst_group_selection_metrics_run(self):
        for metric in ("worst_group_fnr", "worst_group_auc"):
            with self.subTest(select_metric=metric):
                scorer, best_val, history = train_lowrank_bilinear(
                    self.train_clip, self.select_clip, rank=2, lr=0.05, seed=0, device=DEVICE,
                    batch_size=64, max_epochs=6, patience=6, reg_type="none", reg_weight=0.0,
                    select_metric=metric, use_logit_head=True, return_history=True,
                )
                self._assert_finite_scorer(scorer)
                self.assertTrue(math.isfinite(best_val))
                self.assertGreaterEqual(len(history), 1)

    def test_epoch_zero_fallback_under_exploding_lr(self):
        scorer, best_val, history = train_lowrank_bilinear(
            self.train_clip, self.select_clip, rank=2, lr=1e9, seed=0, device=DEVICE,
            batch_size=64, max_epochs=3, patience=3, select_metric="worst_group_fnr",
            use_logit_head=True, return_history=True,
        )
        self.assertIsNotNone(scorer)
        self.assertTrue(math.isfinite(best_val))
        self.assertTrue(0.0 <= best_val <= 1.0)
        self._assert_finite_scorer(scorer)
        # 训练发散时回退到 epoch 0 的 U=0 (余弦基线), 而不是返回 None 或 NaN 参数。
        self.assertEqual(float(scorer.U.abs().sum()), 0.0)

    def test_group_dro_weights_tilt_towards_hard_group(self):
        scorer, best_val, history = train_lowrank_group_dro(
            self.train_clip, self.select_clip, rank=2, lr=0.02, seed=0, device=DEVICE,
            batch_size=len(self.train_clip["labels"]), max_epochs=6, patience=6,
            reg_type="none", reg_weight=0.0, select_metric="bce", use_logit_head=True,
            dro_step_size=0.5, group_adjust_c=0.0, n_groups=N_GROUPS, return_history=True,
        )
        self._assert_finite_scorer(scorer)
        self.assertTrue(math.isfinite(best_val))
        self.assertGreaterEqual(len(history), 1)
        for entry in history:
            self.assertIn("group_weights", entry)
            self.assertEqual(len(entry["group_weights"]), N_GROUPS)
        final_q = np.asarray(history[-1]["group_weights"], dtype=np.float64)
        self.assertAlmostEqual(float(final_q.sum()), 1.0, places=6)
        self.assertGreater(float(final_q[HARD_GROUP]), 1.0 / N_GROUPS)
        self.assertEqual(int(np.argmax(final_q)), HARD_GROUP)


class ConstrainedAndBudgetTests(unittest.TestCase):
    def test_merged_cost_reference_point_and_calib_counts(self):
        ref = merged_cost(8, 0.05)
        self.assertAlmostEqual(ref["total_cost"], 1.0, places=12)
        self.assertEqual(ref["n_calib_per_group"], 85)
        self.assertEqual(ref["n_calib_total_true"], 85 * 4)
        self.assertEqual(merged_cost(8, 0.005)["n_calib_per_group"], 874)
        self.assertEqual(merged_cost(16, 0.05)["trainable_params"], 2 * 512 * 16)
        # 成本随秩 / alpha 收紧单调增。
        self.assertGreater(merged_cost(16, 0.05)["total_cost"], ref["total_cost"])
        self.assertGreater(merged_cost(8, 0.005)["total_cost"], ref["total_cost"])
        self.assertAlmostEqual(ref["train_term"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(ref["calib_term"], 1.0 / 3.0, places=12)

    def test_train_constrained_frobenius_and_nuclear(self):
        train_clip = make_clip(20, seed=3, prefix="s4train")
        val_clip = make_clip(10, seed=4, prefix="s4val")
        for reg_type in ("frobenius", "nuclear"):
            with self.subTest(reg_type=reg_type):
                run = train_constrained(
                    train_clip, val_clip, rank=2, lam=1.0, lr=0.05, seed=0, device=DEVICE,
                    tau=0.1, rho=1e-3, reg_type=reg_type, surrogate="hinge",
                    batch_size=64, max_epochs=3, patience=3, train_eval_size=64,
                    n_groups=N_GROUPS,
                )
                self.assertTrue(math.isfinite(run.train_t))
                self.assertTrue(math.isfinite(run.best_val_loss))
                self.assertGreaterEqual(run.epochs_run, 1)
                self.assertGreaterEqual(len(run.curves), 1)
                self.assertTrue(torch.isfinite(run.scorer.U).all())
                self.assertTrue(torch.isfinite(run.scorer.V).all())


class StatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores_a, cls.scores_b, cls.labels, cls.groups, cls.ids = make_paired_scores(
            60, seed=7, prefix="acc"
        )

    def test_bootstrap_accuracy_uses_bootstrap_se(self):
        result = bootstrap_accuracy(self.scores_b, 0.0, self.labels, self.ids, n_boot=300, seed=0)
        self.assertGreater(result["se_boot"], 0.0)
        self.assertEqual(result["se_approx"], result["se_boot"])
        self.assertLessEqual(result["ci95"][0], result["ci95"][1])
        self.assertLessEqual(result["ci95"][0], result["point"])
        self.assertGreaterEqual(result["ci95"][1], result["point"])
        self.assertEqual(result["n_clusters"], 240)

    def test_clustered_paired_accuracy_test(self):
        result = clustered_paired_accuracy_test(
            self.scores_a, 0.0, self.scores_b, 0.0, self.labels, self.ids, n_boot=400, seed=0
        )
        self.assertGreater(result["diff_point"], 0.2)
        self.assertGreater(result["ci95"][0], 0.0)
        self.assertLess(result["p_value"], 0.05)
        self.assertGreater(result["se_boot"], 0.0)
        self.assertEqual(result["n_clusters"], 240)

    def test_bootstrap_paired_worst_fnr_diff(self):
        calib_a, calib_b, calib_labels, calib_groups, calib_ids = make_paired_scores(
            120, seed=8, prefix="calib"
        )
        test_a, test_b, test_labels, test_groups, test_ids = make_paired_scores(
            120, seed=9, prefix="test"
        )
        result = bootstrap_paired_worst_fnr_diff(
            calib_a, calib_b, calib_labels, calib_groups, calib_ids,
            test_a, test_b, test_labels, test_groups, test_ids,
            alpha=0.05, n_groups=N_GROUPS, level="alpha", n_boot=200, seed=0,
        )
        # A 明显更好 -> 漏放率更低 -> diff = fnr_a - fnr_b < 0 且 CI 整体在 0 以下。
        self.assertLess(result["diff_point"], -0.2)
        self.assertLess(result["ci95"][1], 0.0)
        self.assertLess(result["p_value"], 0.05)
        self.assertGreater(result["se_boot"], 0.0)
        self.assertAlmostEqual(result["diff_point"], result["point_a"] - result["point_b"], places=12)

    def test_worst_group_fpr_is_true_pair_false_positive_rate(self):
        labels = np.array([True, True, False, True, False, True])
        groups = np.array([0, 0, 1, 1, 0, 1])
        scores = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.7])
        # threshold=0.5: group0 真配对 [0.9, 0.1] -> 1 个判假; group1 [0.2, 0.7] -> 1 个判假。
        self.assertAlmostEqual(worst_group_fpr(scores, 0.5, labels, groups, 2), 0.5)
        self.assertEqual(
            worst_group_fpr(np.zeros(4), float("-inf"), np.array([True, True, False, False]),
                            np.array([0, 1, 0, 1]), 2),
            0.0,
        )

    def test_mcnemar_clustered_matches_clustered_paired_accuracy_test(self):
        correct_a = (self.scores_a > 0.0) == self.labels
        correct_b = (self.scores_b > 0.0) == self.labels
        clustered = clustered_paired_accuracy_test(
            self.scores_a, 0.0, self.scores_b, 0.0, self.labels, self.ids, n_boot=300, seed=3
        )
        result = mcnemar_clustered(correct_a, correct_b, self.ids, n_boot=300, seed=3)
        self.assertAlmostEqual(result["diff"], clustered["diff_point"], places=12)
        self.assertAlmostEqual(result["diff_ci95"][0], clustered["ci95"][0], places=12)
        self.assertAlmostEqual(result["diff_ci95"][1], clustered["ci95"][1], places=12)
        self.assertAlmostEqual(result["p_value"], clustered["p_value"], places=12)
        self.assertGreater(result["diff"], 0.2)
        self.assertLess(result["p_value"], 0.05)
        self.assertEqual(result["n_clusters"], clustered["n_clusters"])
        self.assertEqual(result["b"], int((correct_a & ~correct_b).sum()))
        self.assertEqual(result["c"], int((~correct_a & correct_b).sum()))

    def test_bootstrap_functions_support_crc_and_rcps_delta(self):
        calib_a, calib_b, calib_labels, calib_groups, calib_ids = make_paired_scores(
            120, seed=10, prefix="crc-calib"
        )
        test_a, test_b, test_labels, test_groups, test_ids = make_paired_scores(
            120, seed=11, prefix="crc-test"
        )

        crc = bootstrap_worst_fnr(
            calib_a, calib_labels, calib_groups, calib_ids,
            test_a, test_labels, test_groups, test_ids,
            alpha=0.1, n_groups=N_GROUPS, level="crc", n_boot=80, seed=0, delta=0.05,
        )
        rcps = bootstrap_worst_fnr(
            calib_a, calib_labels, calib_groups, calib_ids,
            test_a, test_labels, test_groups, test_ids,
            alpha=0.1, n_groups=N_GROUPS, level="rcps", n_boot=80, seed=0, delta=0.05,
        )
        self.assertEqual(crc, rcps)
        self.assertTrue(math.isfinite(crc["point"]))
        self.assertTrue(math.isfinite(crc["threshold"]))
        self.assertLessEqual(crc["ci95"][0], crc["ci95"][1])

        diff_crc = bootstrap_paired_worst_fnr_diff(
            calib_a, calib_b, calib_labels, calib_groups, calib_ids,
            test_a, test_b, test_labels, test_groups, test_ids,
            alpha=0.1, n_groups=N_GROUPS, level="crc", n_boot=80, seed=0, delta=0.05,
        )
        diff_rcps = bootstrap_paired_worst_fnr_diff(
            calib_a, calib_b, calib_labels, calib_groups, calib_ids,
            test_a, test_b, test_labels, test_groups, test_ids,
            alpha=0.1, n_groups=N_GROUPS, level="rcps", n_boot=80, seed=0, delta=0.05,
        )
        self.assertEqual(diff_crc, diff_rcps)
        self.assertLess(diff_crc["diff_point"], -0.2)
        self.assertTrue(math.isfinite(diff_crc["p_value"]))
        self.assertGreater(diff_crc["se_boot"], 0.0)


class HardNegativeMiningTests(unittest.TestCase):
    def test_mine_excludes_self_same_id_and_near_duplicate(self):
        # 4 个真配对:
        # 0: e0; 1: 与 0 几乎重复 (cos=0.9999); 2: 同 image_id=10; 3: 唯一合法高相似负样本 (cos=0.6)
        fi = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.9999, 0.0141, 0.0],
                [0.9, 0.4359, 0.0],
                [0.6, 0.8, 0.0],
            ],
            dtype=torch.float32,
        )
        fi = fi / fi.norm(dim=-1, keepdim=True)
        ft = fi.clone()
        cap_ids = torch.tensor([100, 101, 102, 103], dtype=torch.int64)
        img_ids = torch.tensor([10, 11, 10, 13], dtype=torch.int64)

        hn_fi, hn_ft = mine_batch_hard_negatives(
            fi,
            ft,
            mode="cosine",
            topk=1,
            caption_ids_pos=cap_ids,
            image_ids_pos=img_ids,
            exclude_dup_sim=0.995,
        )
        self.assertEqual(hn_fi.shape, (4, 3))
        self.assertEqual(hn_ft.shape, (4, 3))
        # 对第 0 行: 0(自身)、1(近重复图)、2(同 image_id=10) 全部被屏蔽, 只能选第 3 行图像。
        self.assertTrue(torch.allclose(hn_fi[0], fi[3], atol=1e-6))
        self.assertTrue(torch.allclose(hn_ft[0], ft[0], atol=1e-6))

    def test_mine_model_mode_uses_scorer_scores(self):
        fi = torch.eye(3, dtype=torch.float32)
        ft = torch.tensor(
            [
                [0.9, 0.4, 0.1],
                [0.1, 0.9, 0.4],
                [0.4, 0.1, 0.9],
            ],
            dtype=torch.float32,
        )
        ft = ft / ft.norm(dim=-1, keepdim=True)
        # 纯余弦下第 0 行最难负样本是图像 1 (cos 0.4 > 0.1)
        hn_cos, _ = mine_batch_hard_negatives(fi, ft, mode="cosine", topk=1)
        self.assertTrue(torch.allclose(hn_cos[0], fi[1], atol=1e-6))

        # 人为设置低秩项使 (图像 2, 文本 0) 分数远高于 (图像 1, 文本 0)
        scorer = LowRankBilinearScorer(dim=3, rank=1)
        with torch.no_grad():
            scorer.U.copy_(torch.tensor([[0.0], [0.0], [5.0]]))
            scorer.V.copy_(torch.tensor([[5.0], [0.0], [0.0]]))
        hn_mod, _ = mine_batch_hard_negatives(fi, ft, scorer=scorer, mode="model", topk=1)
        self.assertTrue(torch.allclose(hn_mod[0], fi[2], atol=1e-6))

    def test_mine_topk_handles_sparse_valid_candidates(self):
        fi = torch.tensor(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        ft = fi.clone()
        # 第 0、1 行图像完全相同, 各自只剩第 2 行 1 个合法候选, topk=5 不得崩溃也不得选到近重复图。
        hn_fi, hn_ft = mine_batch_hard_negatives(fi, ft, mode="cosine", topk=5, exclude_dup_sim=0.995)
        self.assertEqual(hn_fi.shape, (3, 2))
        self.assertTrue(torch.allclose(hn_fi[0], fi[2], atol=1e-6))
        self.assertTrue(torch.allclose(hn_fi[1], fi[2], atol=1e-6))
        self.assertTrue(torch.isfinite(hn_fi).all())
        self.assertTrue(torch.isfinite(hn_ft).all())

    def test_train_with_hard_negatives_and_zero_weight_equivalence(self):
        train_clip = make_clip(30, seed=101, prefix="hn-tr")
        val_clip = make_clip(20, seed=102, prefix="hn-val")
        # 补上 image_ids 测试编码路径
        train_clip["image_ids"] = np.array([f"img-{i}" for i in range(len(train_clip["labels"]))])
        val_clip["image_ids"] = np.array([f"vimg-{i}" for i in range(len(val_clip["labels"]))])

        base_a, val_a = train_lowrank_bilinear(
            train_clip, val_clip, rank=4, lr=0.01, seed=7, device=DEVICE,
            batch_size=64, max_epochs=8, patience=4, select_metric="worst_group_fnr",
        )
        base_b, val_b = train_lowrank_bilinear(
            train_clip, val_clip, rank=4, lr=0.01, seed=7, device=DEVICE,
            batch_size=64, max_epochs=8, patience=4, select_metric="worst_group_fnr",
            hard_neg_weight=0.0,
        )
        self.assertEqual(val_a, val_b)
        self.assertTrue(torch.equal(base_a.U, base_b.U))
        self.assertTrue(torch.equal(base_a.V, base_b.V))

        for mode, topk in (("cosine", 1), ("cosine", 3), ("model", 3)):
            scorer, best_val, history = train_lowrank_bilinear(
                train_clip, val_clip, rank=4, lr=0.01, seed=7, device=DEVICE,
                batch_size=64, max_epochs=8, patience=4, select_metric="worst_group_fnr",
                hard_neg_weight=0.5, hard_neg_mode=mode, hard_neg_topk=topk,
                return_history=True,
            )
            self.assertTrue(math.isfinite(best_val))
            self.assertGreaterEqual(len(history), 1)
            self.assertTrue(torch.isfinite(scorer.U).all())
            self.assertTrue(torch.isfinite(scorer.V).all())


class LowRankLinearFusionTests(unittest.TestCase):
    def test_hybrid_scorer_zero_init_and_merged_equivalence(self):
        torch.manual_seed(0)
        scorer = LowRankLinearHybridScorer(dim=16, rank=4)
        fi = torch.randn(32, 16)
        ft = torch.randn(32, 16)
        fi = fi / fi.norm(dim=-1, keepdim=True)
        ft = ft / ft.norm(dim=-1, keepdim=True)
        # 初始起点必须严格等于零样本余弦
        cos = (fi * ft).sum(dim=-1)
        self.assertTrue(torch.allclose(scorer(fi, ft), cos, atol=1e-6))
        self.assertEqual(sum(p.numel() for p in scorer.parameters()), 2 * 16 * 4 + 3 * 16)

        # 随机赋值后验证离线合并矩阵等价性
        with torch.no_grad():
            scorer.U.normal_(0, 0.1)
            scorer.V.normal_(0, 0.1)
            scorer.w_img.normal_(0, 0.1)
            scorer.w_txt.normal_(0, 0.1)
            scorer.w_prod.normal_(0, 0.1)
        direct = scorer(fi, ft)
        m_merged, w_img, w_txt = scorer.merged_parameters()
        merged_scores = ((fi @ m_merged) * ft).sum(dim=-1) + (fi * w_img).sum(dim=-1) + (ft * w_txt).sum(dim=-1)
        self.assertTrue(torch.allclose(direct, merged_scores, atol=1e-5))
        self.assertGreater(float(scorer.linear_l2_sq()), 0.0)

    def test_train_lowrank_linear_hybrid_converges(self):
        train_clip = make_clip(40, seed=201, prefix="hyb-tr")
        val_clip = make_clip(25, seed=202, prefix="hyb-val")
        scorer, best_val, history = train_lowrank_linear_hybrid(
            train_clip, val_clip, rank=4, lr=0.01, seed=0, device=DEVICE,
            batch_size=64, max_epochs=10, patience=5,
            reg_type="nuclear", reg_weight=1e-4, linear_l2_weight=1e-3,
            select_metric="worst_group_fnr", return_history=True,
        )
        self.assertIsInstance(scorer, LowRankLinearHybridScorer)
        self.assertTrue(math.isfinite(best_val))
        self.assertGreaterEqual(len(history), 1)
        for p in scorer.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_fit_and_apply_score_fusion_selects_complementary_weight(self):
        rng = np.random.default_rng(42)
        n_per = 100
        labels = np.tile([True, False], n_per * 2)
        groups = np.repeat([0, 1], n_per * 2)
        # 模型 A 在组 0 很强、组 1 很弱; 模型 B 在组 1 很强、组 0 很弱 -> 融合权重必选中间值
        s_a = rng.normal(0.0, 0.3, size=len(labels))
        s_b = rng.normal(0.0, 0.3, size=len(labels))
        s_a[(groups == 0) & labels] += 3.0
        s_b[(groups == 1) & labels] += 3.0
        # 故意放缩两模型不同量纲, 检验标准化有效
        s_a_scaled = s_a * 100.0 + 50.0
        s_b_scaled = s_b * 0.01 - 2.0

        params = fit_score_fusion(s_a_scaled, s_b_scaled, labels, groups, n_groups=2, select_alpha=0.05)
        self.assertGreater(params["weight"], 0.1)
        self.assertLess(params["weight"], 0.9)
        self.assertLess(params["best_val_worst_group_fnr"], 0.15)
        fused = apply_score_fusion(s_a_scaled, s_b_scaled, params)
        self.assertEqual(fused.shape, s_a.shape)
        self.assertTrue(np.isfinite(fused).all())


class TailRankingTests(unittest.TestCase):
    def test_partial_auc_low_fpr_orientation_and_bounds(self):
        labels = np.array([True] * 50 + [False] * 50)
        # 完美分离: 真配对得分高, 假配对得分低 -> 任意低误伤率下检出率=1.0
        perfect = np.array([1.0] * 50 + [-1.0] * 50)
        self.assertAlmostEqual(partial_auc_low_fpr(perfect, labels, max_fpr=0.10), 1.0, places=6)
        # 完全反序: 假配对得分全高于真配对 -> 低误伤率区检出率=0.0
        inverted = np.array([-1.0] * 50 + [1.0] * 50)
        self.assertAlmostEqual(partial_auc_low_fpr(inverted, labels, max_fpr=0.10), 0.0, places=6)
        # 仅高分端出错、低误伤率左端(得分最低 10% 真配对之下)已检出 50% 假配对
        left_good = np.concatenate([np.linspace(0.5, 1.0, 50), np.array([-1.0] * 25 + [0.8] * 25)])
        self.assertAlmostEqual(partial_auc_low_fpr(left_good, labels, max_fpr=0.10), 0.5, places=6)

    def test_partial_tail_ranking_loss_focuses_on_tails_and_worst_group(self):
        # 组 0: 真低假高 (难组); 组 1: 真高假低 (易组)
        scores = torch.tensor(
            [0.2, 0.3, 0.9, 0.8, 0.9, 0.8, 0.1, 0.2],
            dtype=torch.float32,
            requires_grad=True,
        )
        labels = torch.tensor([1, 1, 0, 0, 1, 1, 0, 0], dtype=torch.float32)
        groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64)

        loss_mean = partial_tail_ranking_loss(
            scores, labels, groups, n_groups=2, pos_tail_frac=0.5, neg_tail_frac=0.5,
            margin_scale=10.0, group_agg="mean",
        )
        loss_max = partial_tail_ranking_loss(
            scores, labels, groups, n_groups=2, pos_tail_frac=0.5, neg_tail_frac=0.5,
            margin_scale=10.0, group_agg="max",
        )
        # max 模式只聚焦难组 0, 损失必大于 mean
        self.assertGreater(float(loss_max), float(loss_mean))
        loss_max.backward()
        # 梯度方向: 组 0 最低真配对(idx 0) 应被拉高(负梯度), 组 0 最高假配对(idx 2) 应被压低(正梯度)
        self.assertLess(float(scores.grad[0]), 0.0)
        self.assertGreater(float(scores.grad[2]), 0.0)
        # 易组 1 在 max 模式下不产生梯度
        self.assertAlmostEqual(float(scores.grad[4:].abs().sum()), 0.0, places=7)

    def test_finetune_tail_ranking_preserves_stage1_and_never_worsens_val(self):
        train_clip = make_clip(35, seed=301, prefix="tr-ft")
        val_clip = make_clip(25, seed=302, prefix="val-ft")
        s1_scorer, s1_val = train_lowrank_bilinear(
            train_clip, val_clip, rank=4, lr=0.01, seed=0, device=DEVICE,
            batch_size=64, max_epochs=8, patience=4, select_metric="worst_group_fnr",
        )
        u_before = s1_scorer.U.detach().clone()

        for agg, anchor in (("mean", 0.2), ("max", 0.2), ("mean", 0.0)):
            s2_scorer, s2_val, hist, meta = finetune_tail_ranking(
                s1_scorer, train_clip, val_clip, lr=0.001, seed=0, device=DEVICE,
                batch_size=64, max_epochs=8, patience=4,
                pos_tail_frac=0.2, neg_tail_frac=0.2, group_agg=agg,
                bce_anchor_weight=anchor, select_metric="worst_group_fnr",
                return_history=True,
            )
            # 原第一阶段对象不可变
            self.assertTrue(torch.equal(s1_scorer.U, u_before))
            # Epoch 0 保底: 第二阶段验证集指标不得差于第一阶段
            self.assertLessEqual(s2_val, s1_val + 1e-12)
            self.assertTrue(math.isfinite(s2_val))
            self.assertGreaterEqual(len(hist), 1)
            self.assertTrue(torch.isfinite(s2_scorer.U).all())
            self.assertTrue(torch.isfinite(s2_scorer.V).all())
            self.assertIn("improved_over_stage1", meta)


if __name__ == "__main__":
    unittest.main()
