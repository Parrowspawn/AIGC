"""评估与校准 (共用)。

主指标 = 最坏组漏放率 @ 误伤率 = alpha。
误伤率 FPR = 真配对判假比例; 漏放率 FNR = 假配对判真比例。
pred = score > threshold (判为真/一致)。

约束校准统一入口为 ``src.calibration.calibrate_stratified``, 三种口径:
  * ``level="alpha"``:            每组按 alpha 取 conformal 下分位 (边缘期望控制 E[FPR_g] <= alpha);
  * ``level="alpha/G"``/``"bonferroni"``: 每组按 alpha/G 取分位 (保守边缘分位控制);
  * ``level="rcps"``:             每组按 delta/G 做 Beta 高概率矫正 (有限样本联合保证
                                  P(存在某组 FPR_g > alpha) <= delta)。
不再只写单一 alpha/G 口径; 具体选择由调用方/config 指定。
"""

import numpy as np

from src.calibration import calibrate_stratified


def rates(pred, labels):
    true_mask = labels
    false_mask = ~labels
    fpr = float((~pred[true_mask]).mean()) if true_mask.any() else float("nan")
    fnr = float(pred[false_mask].mean()) if false_mask.any() else float("nan")
    acc = float((pred == labels).mean())
    return {"accuracy": acc, "fpr": fpr, "fnr": fnr}


def evaluate_at(scores, threshold, labels, groups, strategy_names):
    pred = scores > threshold
    per_group = {}
    for gid, name in strategy_names.items():
        mask = groups == gid
        per_group[name] = rates(pred[mask], labels[mask])
    return {
        "threshold": float(threshold),
        "overall": rates(pred, labels),
        "per_group": per_group,
        "worst_group_fnr": max(v["fnr"] for v in per_group.values()),
        "worst_group_fpr": max(v["fpr"] for v in per_group.values()),
    }


def best_accuracy_threshold(scores, labels, n_grid=2001):
    """基于排序的精确最优阈值扫描 O(N log N)。

    ``pred = scores > threshold``, 因此只需在 "相邻不相等唯一分数的中点" 与两端点
    处评估阈值 (相同分数绝不劈开)。``n_grid`` 仅为兼容旧调用方保留, 不再使用。
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    if scores.size != labels.size:
        raise ValueError(f"scores/labels 长度不一致: {scores.size} vs {labels.size}")
    n = scores.size
    if n == 0:
        raise ValueError("best_accuracy_threshold 需要非空输入")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    unique_values, counts = np.unique(sorted_scores, return_counts=True)

    cumulative = np.cumsum(counts)
    positive_prefix = np.concatenate(([0], np.cumsum(sorted_labels.astype(np.int64))))
    positives_le = positive_prefix[cumulative]  # 每个唯一值处 <= 它的正类数
    total_positive = int(sorted_labels.sum())

    candidates = []
    correct = []

    # 下端点: 阈值取严格小于最小值 → 全部判真。
    if np.isfinite(unique_values[0]):
        candidates.append(float(np.nextafter(unique_values[0], -np.inf)))
        correct.append(total_positive)

    # 相邻唯一值的中点: 判真等价于 score > unique_values[i]。
    if unique_values.size > 1:
        midpoints = unique_values[:-1] + (unique_values[1:] - unique_values[:-1]) / 2.0
        # 浮点舍入可能把中点压到端点; 落到低端点仍是同一划分, 落到高端点会漏掉
        # 一档, 统一钳回低端点。
        midpoints = np.where(
            (midpoints <= unique_values[:-1]) | (midpoints >= unique_values[1:]),
            unique_values[:-1],
            midpoints,
        )
        correct_mid = (total_positive - positives_le[:-1]) + (cumulative[:-1] - positives_le[:-1])
        candidates.extend(midpoints.tolist())
        correct.extend(correct_mid.tolist())

    # 上端点: 阈值取最大唯一值 → 严格大于它的样本为空, 全部判假。
    candidates.append(float(unique_values[-1]))
    correct.append(n - total_positive)

    correct = np.asarray(correct, dtype=np.float64)
    best_index = int(np.argmax(correct))
    return float(candidates[best_index]), float(correct[best_index] / n)


def calibrate_constrained(scores, labels, groups, alpha, n_groups):
    """S1 兼容入口: 委托统一校准, 口径 alpha/G (保持 S1 旧行为)。新代码直接用 calibrate_stratified。"""
    threshold, _ = calibrate_stratified(scores, labels, groups, alpha, n_groups, level="alpha/G")
    return threshold


def partial_auc_low_fpr(scores, labels, max_fpr=0.10):
    """计算低误伤率左端区间 [0, max_fpr] 上的归一化局部曲线下面积 (值域 [0, 1])。

    口径与本课题一致:
    - 横轴为误伤率 FPR = P(score <= t | labels=True) (真配对被判假比例);
    - 纵轴为假样本检出率 1 - FNR = P(score <= t | labels=False) (假配对被判假比例);
    - 对横轴 [0, max_fpr] 做精确梯形积分再除以 max_fpr, 物理意义为该误伤率区间上的平均假样本检出率
      (完美模型为 1.0, 随机猜测约 0.5 * max_fpr, 越大越好)。
    """
    if not (0.0 < max_fpr <= 1.0):
        raise ValueError(f"max_fpr 必须在 (0, 1] 内, 收到 {max_fpr}")
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    if scores.size != labels.size or scores.size == 0:
        return float("nan")
    if not labels.any() or labels.all():
        return float("nan")

    from sklearn.metrics import roc_curve

    # 令 y_true = (~labels) (假配对为正检出目标), y_score = -scores (得分越低越判假)
    fpr, tpr, _ = roc_curve(~labels, -scores, drop_intermediate=False)
    # 截断到 max_fpr 并在截断点做线性插值
    if fpr[-1] <= max_fpr:
        area = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
        return float(area / max_fpr)

    stop = int(np.searchsorted(fpr, max_fpr, side="right"))
    fpr_cut = list(fpr[:stop])
    tpr_cut = list(tpr[:stop])
    if fpr_cut[-1] < max_fpr and stop < len(fpr):
        x0, x1 = fpr[stop - 1], fpr[stop]
        y0, y1 = tpr[stop - 1], tpr[stop]
        y_interp = y0 + (y1 - y0) * ((max_fpr - x0) / max(x1 - x0, 1e-15))
        fpr_cut.append(float(max_fpr))
        tpr_cut.append(float(y_interp))
    fpr_arr = np.asarray(fpr_cut, dtype=np.float64)
    tpr_arr = np.asarray(tpr_cut, dtype=np.float64)
    area = float(np.trapezoid(tpr_arr, fpr_arr) if hasattr(np, "trapezoid") else np.trapz(tpr_arr, fpr_arr))
    return float(area / max_fpr)
