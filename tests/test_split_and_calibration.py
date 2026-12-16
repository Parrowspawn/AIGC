"""数据切分独立性、校准口径/平局边界、精确阈值扫描的单元测试。

覆盖:
1. 合成数据 (配文复用 + 图像复用) 上的 stratifed_calib_mask + verify_disjoint_split;
2. 真实 train 数据上的零重叠与每组 10% 采样量;
3. 常数分数退化 (pure_text 全 0) 下各 level 与 pooled 均返回 -inf, FPR=0;
4. CRC/RCPS 阶数满足 Beta 高概率界、crc 与 rcps 逐位等价、阈值严格比 alpha 口径保守;
5. best_accuracy_threshold 在 ties 情形下达到理论最大准确率。
"""

import unittest

import numpy as np
from scipy.stats import beta

from src.calibration import (
    _crc_index,
    _lower_quantile,
    _rcps_lower_quantile,
    alpha_feasibility,
    calibrate_pooled,
    calibrate_stratified,
)
from src.datasets import (
    ANN_DIR,
    IMG_DIR,
    STRATEGY_NAMES,
    TXT_DIR,
    VIT_L14_DIR,
    build_backbone_split,
    build_clip_split,
    stratified_calib_mask,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold, evaluate_at


def make_synthetic_clip(n_groups=2, n_captions=10):
    """每组 n_captions 条配文、每条一真一假; 前两条配文复用同一张假图。

    于是组内连通分量: 一个 4 样本组件 (0/1 号配文) + 8 个 2 样本组件,
    组样本数 = 2*n_captions, 正好可以精确凑到分数比例的倍数。
    """
    rows = []
    for gid in range(n_groups):
        base = gid * 10000
        for caption_index in range(n_captions):
            caption_id = base + caption_index
            true_image = base + 5000 + caption_index
            if caption_index < 2:
                false_image = base + 7000  # 前两条配文共享假图 -> 图像复用
            else:
                false_image = base + 8000 + caption_index
            rows.append((caption_id, true_image, True, gid))
            rows.append((caption_id, false_image, False, gid))
    return {
        "labels": np.array([row[2] for row in rows]),
        "groups": np.array([row[3] for row in rows]),
        "ids": np.array([row[0] for row in rows]),
        "image_ids": np.array([row[1] for row in rows]),
    }


class SplitLeakageTests(unittest.TestCase):
    def test_synthetic_split_is_caption_and_image_disjoint(self):
        clip = make_synthetic_clip(n_groups=2, n_captions=10)
        mask = stratified_calib_mask(clip, 0.30, 2026, 2)
        train_clip = subset_clip(clip, ~mask)
        calib_clip = subset_clip(clip, mask)
        report = verify_disjoint_split(train_clip, calib_clip)
        self.assertEqual(report["caption_overlap"], 0)
        self.assertEqual(report["image_overlap"], 0)
        self.assertTrue(report["is_disjoint"])

        for gid in range(2):
            group_size = int((clip["groups"] == gid).sum())
            calib_count = int((mask & (clip["groups"] == gid)).sum())
            # 目标 round(20*0.30)=6, 组件粒度下允许 ±2 的偏差。
            self.assertLessEqual(abs(calib_count / group_size - 0.30), 0.10)
            self.assertLessEqual(abs(calib_count - 6), 2)
            calib_true = int((mask & (clip["groups"] == gid) & clip["labels"]).sum())
            calib_false = int((mask & (clip["groups"] == gid) & ~clip["labels"]).sum())
            self.assertEqual(calib_true + calib_false, calib_count)
            # 每条配文一真一假, 组件整块选入后真假应均衡。
            self.assertLessEqual(abs(calib_true - calib_false), 1)

    def test_backward_compatible_without_image_ids(self):
        clip = make_synthetic_clip(n_groups=1, n_captions=10)
        clip.pop("image_ids")
        mask = stratified_calib_mask(clip, 0.30, 2026, 1)
        train_clip = subset_clip(clip, ~mask)
        calib_clip = subset_clip(clip, mask)
        report = verify_disjoint_split(train_clip, calib_clip)
        self.assertEqual(report["caption_overlap"], 0)
        self.assertEqual(report["image_overlap"], 0)
        self.assertTrue(report["is_disjoint"])
        self.assertLessEqual(abs(int(mask.sum()) - 6), 2)

    def test_verify_disjoint_split_detects_overlap(self):
        train_clip = {"ids": np.array([1, 2, 3]), "image_ids": np.array([10, 20, 30])}
        calib_clip = {"ids": np.array([3, 4]), "image_ids": np.array([20, 40])}
        report = verify_disjoint_split(train_clip, calib_clip)
        self.assertEqual(report["caption_overlap"], 1)
        self.assertEqual(report["image_overlap"], 1)
        self.assertFalse(report["is_disjoint"])

    @unittest.skipUnless(
        (ANN_DIR / "train.json").exists()
        and (IMG_DIR / "clip_image_embeddings_train.pkl").exists()
        and (TXT_DIR / "clip_text_train.pkl").exists(),
        "缺少真实 train 数据 (merged_balanced/train.json 或 train 特征)",
    )
    def test_real_train_split_is_disjoint_and_balanced(self):
        clip = build_clip_split("train")
        mask = stratified_calib_mask(clip, 0.10, 20261125, 4)
        train_clip = subset_clip(clip, ~mask)
        calib_clip = subset_clip(clip, mask)
        report = verify_disjoint_split(train_clip, calib_clip)
        self.assertEqual(report["caption_overlap"], 0)
        self.assertEqual(report["image_overlap"], 0)
        self.assertTrue(report["is_disjoint"])

        per_group_true = [
            int((calib_clip["labels"] & (calib_clip["groups"] == gid)).sum()) for gid in range(4)
        ]
        for gid, count in enumerate(per_group_true):
            group_size = int((clip["groups"] == gid).sum())
            self.assertTrue(
                850 <= count <= 930,
                f"group {gid} calib true pairs={count} 不在 850~930 (group_size={group_size})",
            )


class TieAndConstantScoreTests(unittest.TestCase):
    def test_lower_quantile_tie_guard(self):
        distinct = np.arange(10, dtype=np.float64)
        threshold, k = _lower_quantile(distinct, 0.5)
        self.assertEqual(threshold, 4.0)
        self.assertEqual(k, 5)

        tied = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0])
        threshold, k = _lower_quantile(tied, 0.5)  # k=5 落在 1.0 的平局里
        self.assertEqual(threshold, 0.0)
        self.assertEqual(k, 4)
        self.assertEqual(int((tied <= threshold).sum()), k)

        threshold, k = _lower_quantile(tied, 0.1)  # k=1 落在 0.0 的平局里
        self.assertEqual(threshold, float("-inf"))
        self.assertEqual(k, 0)

        threshold, k = _lower_quantile(distinct, 0.05)  # k=0
        self.assertEqual(threshold, float("-inf"))
        self.assertEqual(k, 0)

    def test_constant_scores_return_minus_inf_and_zero_fpr(self):
        n_groups, per_group = 4, 300
        scores = np.zeros(n_groups * per_group)
        labels = np.tile(np.array([True, False]), n_groups * per_group // 2)
        groups = np.repeat(np.arange(n_groups), per_group)
        alpha = 0.10

        for level in ("alpha", "alpha/G", "bonferroni", "crc", "rcps"):
            threshold, ks = calibrate_stratified(
                scores, labels, groups, alpha, n_groups, level=level, delta=0.05
            )
            self.assertEqual(threshold, float("-inf"), f"level={level} 常数分数应返回 -inf")
            self.assertTrue(all(k == 0 for k in ks))
            metrics = evaluate_at(scores, threshold, labels, groups, STRATEGY_NAMES)
            self.assertEqual(metrics["worst_group_fpr"], 0.0)
            self.assertLessEqual(metrics["worst_group_fpr"], alpha)
            self.assertNotEqual(metrics["worst_group_fpr"], 1.0)

        pooled_threshold, pooled_k = calibrate_pooled(scores, labels, alpha)
        self.assertEqual(pooled_threshold, float("-inf"))
        self.assertEqual(pooled_k, 0)
        # 回归对照: 若硬用 0.0 当阈值, pure_text 全 0 会 FPR=100%。
        broken = evaluate_at(scores, 0.0, labels, groups, STRATEGY_NAMES)
        self.assertEqual(broken["worst_group_fpr"], 1.0)

    def test_partial_tie_threshold_keeps_empirical_fpr_within_alpha(self):
        rng = np.random.default_rng(11)
        n_groups, n_per_group = 2, 400
        labels = np.tile(np.array([True, False]), n_groups * n_per_group // 2)
        groups = np.repeat(np.arange(n_groups), n_per_group)
        # 大量打平: 每 20 个样本共用同一个分数值。
        scores = np.repeat(rng.random(n_groups * n_per_group // 20), 20)[: n_groups * n_per_group]
        alpha = 0.10
        threshold, _ = calibrate_stratified(scores, labels, groups, alpha, n_groups, level="alpha")
        names = {gid: f"group_{gid}" for gid in range(n_groups)}
        metrics = evaluate_at(scores, threshold, labels, groups, names)
        self.assertLessEqual(metrics["worst_group_fpr"], alpha)


class RcpsTests(unittest.TestCase):
    @staticmethod
    def make_random_clip(n_groups=2, n_true=400, n_false=60, seed=7):
        rng = np.random.default_rng(seed)
        scores, labels, groups = [], [], []
        for gid in range(n_groups):
            scores.append(rng.normal(loc=float(gid), scale=1.0, size=n_true + n_false))
            labels.append(np.concatenate([np.ones(n_true, dtype=bool), np.zeros(n_false, dtype=bool)]))
            groups.append(np.full(n_true + n_false, gid))
        return np.concatenate(scores), np.concatenate(labels), np.concatenate(groups)

    def test_rcps_rank_satisfies_beta_bound_and_is_conservative(self):
        n_groups, n_true = 2, 400
        alpha, delta = 0.10, 0.05
        scores, labels, groups = self.make_random_clip(n_groups=n_groups, n_true=n_true)
        delta_g = delta / n_groups

        rcps_threshold, rcps_ks = calibrate_stratified(
            scores, labels, groups, alpha, n_groups, level="rcps", delta=delta
        )
        for k in rcps_ks:
            self.assertGreaterEqual(k, 1)
            self.assertLessEqual(float(beta.ppf(1.0 - delta_g, k, n_true + 1 - k)), alpha)
            if k < n_true:
                self.assertGreater(float(beta.ppf(1.0 - delta_g, k + 1, n_true - k)), alpha)

        alpha_threshold, _ = calibrate_stratified(
            scores, labels, groups, alpha, n_groups, level="alpha"
        )
        self.assertLessEqual(rcps_threshold, alpha_threshold)

    def test_rcps_no_feasible_rank_returns_minus_inf(self):
        # alpha 足够小, 任何 k 都无法满足高概率界。
        sorted_scores = np.arange(100, dtype=np.float64)
        threshold, k = _rcps_lower_quantile(sorted_scores, 1e-6, 0.05)
        self.assertEqual(threshold, float("-inf"))
        self.assertEqual(k, 0)

    def test_alpha_feasibility_per_level(self):
        n_groups = 2
        labels = np.zeros(40, dtype=bool)
        groups = np.repeat(np.arange(n_groups), 20)
        labels[:9] = True  # group 0 真配对 9
        labels[20:35] = True  # group 1 真配对 15
        alpha_info = alpha_feasibility(labels, groups, n_groups, level="alpha")
        self.assertEqual(alpha_info["per_group_true_sizes"], [9, 15])
        self.assertEqual(alpha_info["min_group_size"], 9)
        self.assertAlmostEqual(alpha_info["alpha_lower_bound"], 1.0 / 10.0)

        bonferroni_info = alpha_feasibility(labels, groups, n_groups, level="alpha/G")
        self.assertAlmostEqual(bonferroni_info["alpha_lower_bound"], 2.0 / 10.0)

        for level in ("crc", "rcps"):
            crc_info = alpha_feasibility(labels, groups, n_groups, level=level, delta=0.05)
            # 精确下限: 1-(delta/G)^(1/(min_size+1)), min_size=9。
            self.assertAlmostEqual(
                crc_info["alpha_lower_bound"], 1.0 - (0.05 / n_groups) ** (1.0 / 10.0)
            )
            self.assertEqual(crc_info["level"], level)
            self.assertEqual(crc_info["delta"], 0.05)


class CrcRcpsAliasTests(unittest.TestCase):
    """crc 是主口径, rcps 是完全等价的旧别名。"""

    def test_crc_and_rcps_return_identical_threshold_and_ranks(self):
        scores, labels, groups = RcpsTests.make_random_clip(
            n_groups=4, n_true=300, n_false=80, seed=13
        )
        alpha, delta = 0.05, 0.05
        crc_threshold, crc_ks = calibrate_stratified(
            scores, labels, groups, alpha, 4, level="crc", delta=delta
        )
        rcps_threshold, rcps_ks = calibrate_stratified(
            scores, labels, groups, alpha, 4, level="rcps", delta=delta
        )
        self.assertEqual(crc_threshold, rcps_threshold)
        self.assertEqual(crc_ks, rcps_ks)

        delta_g = delta / 4
        for k in crc_ks:
            self.assertGreaterEqual(k, 1)
            self.assertLessEqual(float(beta.ppf(1.0 - delta_g, k, 300 + 1 - k)), alpha)
            if k < 300:
                self.assertGreater(float(beta.ppf(1.0 - delta_g, k + 1, 300 - k)), alpha)

        crc_info = alpha_feasibility(labels, groups, 4, level="crc", delta=delta)
        rcps_info = alpha_feasibility(labels, groups, 4, level="rcps", delta=delta)
        self.assertEqual(crc_info["alpha_lower_bound"], rcps_info["alpha_lower_bound"])
        self.assertAlmostEqual(
            crc_info["alpha_lower_bound"],
            1.0 - (delta / 4) ** (1.0 / (crc_info["min_group_size"] + 1)),
        )

    def test_crc_index_matches_beta_boundary(self):
        n, alpha, delta_g = 888, 0.05, 0.05 / 4
        k = _crc_index(n, alpha, delta_g)
        self.assertGreaterEqual(k, 1)
        self.assertLessEqual(float(beta.ppf(1.0 - delta_g, k, n + 1 - k)), alpha)
        if k < n:
            self.assertGreater(float(beta.ppf(1.0 - delta_g, k + 1, n - k)), alpha)
        # 不可行时返回 0。
        self.assertEqual(_crc_index(100, 1e-6, 0.05), 0)
        self.assertEqual(_crc_index(0, 0.05, 0.05), 0)


class BestAccuracyThresholdTests(unittest.TestCase):
    @staticmethod
    def brute_force_best(scores, labels):
        unique = np.unique(scores)
        candidates = [unique[0] - 1.0]
        candidates.extend(((unique[:-1] + unique[1:]) / 2.0).tolist())
        candidates.append(unique[-1] + 1.0)
        return max(float(((scores > threshold) == labels).mean()) for threshold in candidates)

    def test_exact_accuracy_with_ties(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            scores = rng.integers(0, 5, size=120).astype(np.float64)
            labels = rng.random(120) < 0.6
            threshold, accuracy = best_accuracy_threshold(scores, labels)
            expected = self.brute_force_best(scores, labels)
            self.assertAlmostEqual(accuracy, expected, places=12)
            self.assertAlmostEqual(
                float(((scores > threshold) == labels).mean()), expected, places=12
            )

    def test_n_grid_parameter_does_not_change_result(self):
        rng = np.random.default_rng(5)
        scores = rng.normal(size=200)
        labels = rng.random(200) < 0.5
        default_result = best_accuracy_threshold(scores, labels)
        coarse_result = best_accuracy_threshold(scores, labels, n_grid=7)
        self.assertEqual(default_result, coarse_result)

    def test_all_scores_equal(self):
        scores = np.full(50, 0.7)
        labels = np.concatenate([np.ones(30, dtype=bool), np.zeros(20, dtype=bool)])
        threshold, accuracy = best_accuracy_threshold(scores, labels)
        self.assertAlmostEqual(accuracy, 0.6)
        self.assertAlmostEqual(float(((scores > threshold) == labels).mean()), 0.6)
        # 全相等时仍能返回一个有限/合理的阈值。
        self.assertFalse(np.isnan(threshold))

    def test_matches_brute_force_on_continuous_scores(self):
        rng = np.random.default_rng(9)
        scores = rng.normal(size=300)
        labels = rng.random(300) < 0.55
        threshold, accuracy = best_accuracy_threshold(scores, labels)
        self.assertAlmostEqual(accuracy, self.brute_force_best(scores, labels), places=12)
        self.assertAlmostEqual(
            float(((scores > threshold) == labels).mean()), accuracy, places=12
        )


class BackboneDatasetTests(unittest.TestCase):
    def test_invalid_backbone_raises(self):
        with self.assertRaises(ValueError):
            build_backbone_split("test", backbone="unknown_backbone")

    @unittest.skipUnless(
        (ANN_DIR / "test.json").exists()
        and (IMG_DIR / "clip_image_embeddings_test.pkl").exists()
        and (TXT_DIR / "clip_text_test.pkl").exists()
        and (VIT_L14_DIR / "clip_l14_image_test.pkl").exists()
        and (VIT_L14_DIR / "clip_l14_text_test.pkl").exists(),
        "缺少真实 test 双骨干特征文件",
    )
    def test_vit_l14_aligns_with_vit_b32_on_test(self):
        b32 = build_backbone_split("test", backbone="vit_b32")
        l14 = build_backbone_split("test", backbone="vit_l14")
        self.assertEqual(b32["image_features"].shape[1], 512)
        self.assertEqual(l14["image_features"].shape[1], 768)
        self.assertEqual(l14["text_features"].shape[1], 768)
        self.assertTrue(np.array_equal(b32["labels"], l14["labels"]))
        self.assertTrue(np.array_equal(b32["groups"], l14["groups"]))
        self.assertTrue(np.array_equal(b32["ids"], l14["ids"]))
        self.assertTrue(np.array_equal(b32["image_ids"], l14["image_ids"]))
        self.assertTrue(np.isfinite(l14["image_features"]).all())
        self.assertTrue(np.isfinite(l14["text_features"]).all())
        img_norms = np.linalg.norm(l14["image_features"], axis=1)
        txt_norms = np.linalg.norm(l14["text_features"], axis=1)
        self.assertLess(float(np.max(np.abs(img_norms - 1.0))), 1e-4)
        self.assertLess(float(np.max(np.abs(txt_norms - 1.0))), 1e-4)


if __name__ == "__main__":
    unittest.main()
