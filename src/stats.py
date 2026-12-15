"""统计严谨性 (S3+): 配文聚类 bootstrap 置信带 + 配对检验。

数据中每条配文恰好出现两次 (一真一假), 独立单元是配文 (caption) 而非配对。
test 7264 对 = 3632 条唯一配文, 每组 908 条; 准确率标准误约 0.8pp。
因此: 点估计差 < 1 标准误视为噪声; 置信带按配文聚类 bootstrap; 模型对比用聚类配对检验。

标准误一律用真实 bootstrap 标准差 (se_boot), 不再用忽略簇内相关的二项公式。
模型间的准确率差与最坏组漏放率差都用同一批配文簇同步重采样 (paired cluster bootstrap),
两模型共享同一次抽样, 从而保留配对相关性。
"""

import numpy as np
from scipy import stats as sstats

from src.calibration import calibrate_stratified


def cluster_index(ids):
    unique, inverse = np.unique(np.asarray(ids), return_inverse=True)
    clusters = [np.where(inverse == k)[0] for k in range(len(unique))]
    return unique, clusters


def worst_group_fnr(scores, threshold, labels, groups, n_groups):
    pred = scores > threshold
    labels = np.asarray(labels).astype(bool)
    fnrs = []
    for gid in range(n_groups):
        mask = (groups == gid) & (~labels)
        if mask.any():
            fnrs.append(float(pred[mask].mean()))
    return max(fnrs) if fnrs else float("nan")


def worst_group_fpr(scores, threshold, labels, groups, n_groups):
    """最坏组实测误伤率: 约束侧的核验量, 与 worst_group_fnr 成对报出。

    误伤率 = 真配对 (labels=True) 被判假 (``scores <= threshold``) 的比例。
    """
    pred = np.asarray(scores) > threshold
    labels = np.asarray(labels).astype(bool)
    groups = np.asarray(groups)
    fprs = []
    for gid in range(n_groups):
        mask = (groups == gid) & labels
        if mask.any():
            fprs.append(float((~pred[mask]).mean()))
    return max(fprs) if fprs else float("nan")


def _bootstrap_summary(diffs):
    """双侧 bootstrap 汇总: 丢弃非有限抽样, 返回 (p_value, ci95, se_boot)。"""
    finite = diffs[np.isfinite(diffs)]
    if finite.size == 0:
        return float("nan"), [float("nan"), float("nan")], float("nan")
    p_value = 2.0 * min(float(np.mean(finite <= 0.0)), float(np.mean(finite >= 0.0)))
    p_value = float(min(max(p_value, 0.0), 1.0))
    lo, hi = np.percentile(finite, [2.5, 97.5])
    se_boot = float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
    return p_value, [float(lo), float(hi)], se_boot


def bootstrap_accuracy(scores, threshold, labels, ids, n_boot=2000, seed=0):
    labels = np.asarray(labels).astype(bool)
    correct = (scores > threshold) == labels
    _, clusters = cluster_index(ids)
    cluster_correct = np.array([correct[c].sum() for c in clusters])
    cluster_size = np.array([len(c) for c in clusters])
    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        boots[b] = cluster_correct[pick].sum() / cluster_size[pick].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se_boot = float(boots.std(ddof=1 if n_boot > 1 else 0))
    return {
        "point": float(correct.mean()),
        "ci95": [float(lo), float(hi)],
        "n_clusters": int(n_clusters),
        # 两种字段同值: 保留 se_approx 兼容旧调用, 其含义已改为真实 bootstrap 标准差。
        "se_approx": se_boot,
        "se_boot": se_boot,
    }


def bootstrap_worst_fnr(calib_scores, calib_labels, calib_groups, calib_ids,
                        test_scores, test_labels, test_groups, test_ids,
                        alpha, n_groups, level="alpha", n_boot=1000, seed=0, delta=0.05):
    """配文聚类 bootstrap 的最坏组漏放率置信带。

    ``level="crc"`` 时 ``delta`` 透传到每次重校准 (初始点与每次 bootstrap 都一致)。
    """
    calib_labels = np.asarray(calib_labels).astype(bool)
    test_labels = np.asarray(test_labels).astype(bool)
    thr, _ = calibrate_stratified(
        calib_scores, calib_labels, calib_groups, alpha, n_groups, level=level, delta=delta
    )
    point = worst_group_fnr(test_scores, thr, test_labels, test_groups, n_groups)
    _, calib_clusters = cluster_index(calib_ids)
    _, test_clusters = cluster_index(test_ids)
    rng = np.random.default_rng(seed)
    n_calib, n_test = len(calib_clusters), len(test_clusters)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        cidx = np.concatenate([calib_clusters[i] for i in rng.integers(0, n_calib, n_calib)])
        tidx = np.concatenate([test_clusters[i] for i in rng.integers(0, n_test, n_test)])
        thr_b, _ = calibrate_stratified(
            calib_scores[cidx], calib_labels[cidx], calib_groups[cidx], alpha, n_groups,
            level=level, delta=delta,
        )
        boots[b] = worst_group_fnr(test_scores[tidx], thr_b, test_labels[tidx], test_groups[tidx], n_groups)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": float(point), "ci95": [float(lo), float(hi)], "threshold": float(thr)}


def clustered_paired_accuracy_test(scores_a, thr_a, scores_b, thr_b, labels, ids,
                                   n_boot=2000, seed=0):
    """按配文聚类重采样的模型 A/B 准确率差检验 (同一次抽样同时算两模型)。

    diff = acc_a - acc_b; 双侧 p = 2 * min(P(diff* <= 0), P(diff* >= 0)) 截断到 [0, 1]。
    """
    labels = np.asarray(labels).astype(bool)
    correct_a = (np.asarray(scores_a) > thr_a) == labels
    correct_b = (np.asarray(scores_b) > thr_b) == labels
    _, clusters = cluster_index(ids)
    cluster_correct_a = np.array([correct_a[c].sum() for c in clusters], dtype=np.float64)
    cluster_correct_b = np.array([correct_b[c].sum() for c in clusters], dtype=np.float64)
    cluster_size = np.array([len(c) for c in clusters], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        diffs[b] = (cluster_correct_a[pick].sum() - cluster_correct_b[pick].sum()) / cluster_size[pick].sum()
    p_value, ci95, se_boot = _bootstrap_summary(diffs)
    return {
        "diff_point": float(correct_a.mean() - correct_b.mean()),
        "ci95": ci95,
        "se_boot": se_boot,
        "p_value": p_value,
        "n_clusters": int(n_clusters),
    }


def bootstrap_paired_worst_fnr_diff(calib_scores_a, calib_scores_b, calib_labels, calib_groups, calib_ids,
                                    test_scores_a, test_scores_b, test_labels, test_groups, test_ids,
                                    alpha, n_groups, level="alpha", n_boot=1000, seed=0, delta=0.05):
    """模型 A/B 的最坏组漏放率差的配对聚类 bootstrap。

    同一次抽样同时重采样 calib 与 test 的配文簇, 两模型共享同一批行, 各自独立校准;
    diff = fnr_a - fnr_b (负值 = A 漏放率更低/更好)。
    ``level="crc"`` 时 ``delta`` 透传到每个模型、每次重校准。
    """
    calib_labels = np.asarray(calib_labels).astype(bool)
    test_labels = np.asarray(test_labels).astype(bool)
    thr_a, _ = calibrate_stratified(
        calib_scores_a, calib_labels, calib_groups, alpha, n_groups, level=level, delta=delta
    )
    thr_b, _ = calibrate_stratified(
        calib_scores_b, calib_labels, calib_groups, alpha, n_groups, level=level, delta=delta
    )
    point_a = worst_group_fnr(test_scores_a, thr_a, test_labels, test_groups, n_groups)
    point_b = worst_group_fnr(test_scores_b, thr_b, test_labels, test_groups, n_groups)
    _, calib_clusters = cluster_index(calib_ids)
    _, test_clusters = cluster_index(test_ids)
    rng = np.random.default_rng(seed)
    n_calib, n_test = len(calib_clusters), len(test_clusters)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        cidx = np.concatenate([calib_clusters[i] for i in rng.integers(0, n_calib, n_calib)])
        tidx = np.concatenate([test_clusters[i] for i in rng.integers(0, n_test, n_test)])
        thr_a_b, _ = calibrate_stratified(
            calib_scores_a[cidx], calib_labels[cidx], calib_groups[cidx], alpha, n_groups,
            level=level, delta=delta,
        )
        thr_b_b, _ = calibrate_stratified(
            calib_scores_b[cidx], calib_labels[cidx], calib_groups[cidx], alpha, n_groups,
            level=level, delta=delta,
        )
        fnr_a_b = worst_group_fnr(test_scores_a[tidx], thr_a_b, test_labels[tidx], test_groups[tidx], n_groups)
        fnr_b_b = worst_group_fnr(test_scores_b[tidx], thr_b_b, test_labels[tidx], test_groups[tidx], n_groups)
        diffs[b] = fnr_a_b - fnr_b_b
    p_value, ci95, se_boot = _bootstrap_summary(diffs)
    return {
        "point_a": float(point_a),
        "point_b": float(point_b),
        "diff_point": float(point_a - point_b),
        "ci95": ci95,
        "se_boot": se_boot,
        "p_value": p_value,
    }


def mcnemar(correct_a, correct_b):
    """配对 McNemar: b=a对b错, c=a错b对。精确二项双侧 p (含连续性校正卡方)。

    警示: 标准逐配对 McNemar 假设 7264 个配对相互独立; 但每条配文恰好复用两次
    (一真一假), 同一配文的两行并不独立, 因此 p 值在配文复用数据上偏乐观。
    正式模型对比请使用 clustered_paired_accuracy_test (按配文聚类重采样的配对 bootstrap),
    本函数只保留给旧脚本/探索性参考。
    """
    correct_a = np.asarray(correct_a).astype(bool)
    correct_b = np.asarray(correct_b).astype(bool)
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    p_value = float(sstats.binomtest(min(b, c), n, 0.5).pvalue)
    statistic = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "statistic": float(statistic), "p_value": p_value}


def mcnemar_clustered(correct_a, correct_b, ids, n_boot=2000, seed=0):
    """按配文聚类的配对比较: 准确率差 acc_a-acc_b 的 95% CI 与双侧 bootstrap p。

    与 ``clustered_paired_accuracy_test`` 同一套簇重采样: 每簇汇总两模型的正确数
    与簇大小, 同一次抽样同时计算两个模型, 从而保留配对相关性。
    p = 2*min(P(diff* <= 0), P(diff* >= 0)) 截断到 [0, 1]。
    同时给出 b/c 不一致计数, 便于与逐配对 ``mcnemar`` 对照。
    """
    correct_a = np.asarray(correct_a).astype(bool)
    correct_b = np.asarray(correct_b).astype(bool)
    if correct_a.shape != correct_b.shape:
        raise ValueError(f"correct_a/correct_b 形状不一致: {correct_a.shape} vs {correct_b.shape}")
    _, clusters = cluster_index(ids)
    cluster_correct_a = np.array([correct_a[c].sum() for c in clusters], dtype=np.float64)
    cluster_correct_b = np.array([correct_b[c].sum() for c in clusters], dtype=np.float64)
    cluster_size = np.array([len(c) for c in clusters], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        diffs[b] = (
            cluster_correct_a[pick].sum() - cluster_correct_b[pick].sum()
        ) / cluster_size[pick].sum()
    p_value, ci95, se_boot = _bootstrap_summary(diffs)
    b_count = int((correct_a & ~correct_b).sum())
    c_count = int((~correct_a & correct_b).sum())
    diff_point = float(correct_a.mean() - correct_b.mean())
    return {
        "b": b_count,
        "c": c_count,
        "diff": diff_point,
        "diff_point": diff_point,
        "diff_ci95": ci95,
        "ci95": ci95,
        "se_boot": se_boot,
        "p_value": p_value,
        "n_clusters": int(n_clusters),
        "discordant_sum_diff": int(b_count - c_count),
    }
