"""约束校准 (S2+): 单阈值控最坏组误伤率, 三种统计口径统一到一处。

目标: max_g FPR_g(t) <= alpha (误伤率 = 真配对判假比例, pred = scores > threshold)。
分层校准: 每组真配对取 lower quantile, 单阈值取最严组 min_g。三种口径:

* ``level="alpha"``       每组按 alpha 取 conformal 下分位 (边缘期望控制:
                          E[FPR_g] <= alpha, 单组近似置信 1-alpha)。
* ``level="alpha/G"``     或 ``"bonferroni"``: 每组按 alpha/G 取 conformal
                          下分位 (保守边缘分位控制, 联合界 P(存在组违约) <= G*alpha/G = alpha)。
* ``level="crc"``         训练条件有效 (conformal risk control 口径): 把水平 alpha 与置信
                          1-delta 分成两个旋钮。取最大的 k 使 Beta(k, n_g+1-k) 的 1-delta/G
                          分位 <= alpha, 得到有限样本联合保证
                          P(存在某组 FPR_g > alpha) <= delta。阈值取第 k 小。
                          ``"rcps"`` 为完全等价的别名 (旧名, 逐位相同)。

样本量: 每组真配对 n_g 需满足 floor((n_g+1)*alpha) >= 1, 即 alpha >= 约 1/(n_g+1)。
平局 (ties) 保护: 预测规则为 ``pred = scores > threshold``, 若阈值处存在打平分数,
实测误伤数会超过目标阶数, 此时向左退到严格更小的分数 (或 -inf), 绝不让
FPR 超出 alpha (例如 pure_text 全部 score=0 时返回 -inf, FPR=0)。
不分层对照: 全体真配对 pooled 分位 (控整体误伤率, 最坏组会偏离名义)。
"""

import numpy as np
from scipy.stats import beta


def _floor_threshold_with_tie_guard(sorted_scores, k):
    """取第 k 小值作为阈值, 并对该处的打平分数做左退保护。

    返回 ``(threshold, effective_k)``, 其中 ``effective_k`` 是阈值的 ``<=``
    计数, 即实际可能被误伤的真配对上限。``pred = scores > threshold``。
    """
    n = len(sorted_scores)
    if k < 1:
        return float("-inf"), 0
    if k >= n:
        return float(sorted_scores[-1]), n
    value = float(sorted_scores[k - 1])
    right = int(np.searchsorted(sorted_scores, value, side="right"))
    if right > k:
        # 该值处有打平: 用它会误伤 right > k 个真配对, 向左找严格更小的值。
        left = int(np.searchsorted(sorted_scores, value, side="left"))
        if left == 0:
            return float("-inf"), 0
        return float(sorted_scores[left - 1]), left
    return value, k


def _lower_quantile(sorted_scores, level):
    """conformal 下分位 (边缘期望口径), 含平局保护。"""
    n = len(sorted_scores)
    k = int(np.floor((n + 1) * level))
    return _floor_threshold_with_tie_guard(sorted_scores, k)


def _crc_index(n, alpha, delta_g):
    """CRC 口径的最大阶数: 最大的 k in [1, n] 使 Beta(k, n+1-k) 的 1-delta_g 分位 <= alpha。

    对 n 个 i.i.d. 校准样本, 第 k 小阶统计量左侧的真实概率质量
    ``U_(k) ~ Beta(k, n+1-k)``; 因此 ``P(FPR_g > alpha) <= delta_g`` 当且仅当
    ``beta.ppf(1-delta_g, k, n+1-k) <= alpha``。不存在可行 k 时返回 ``0``。
    """
    n = int(n)
    if n < 1 or not (0.0 < float(alpha) < 1.0) or not (0.0 < float(delta_g) < 1.0):
        return 0
    ks = np.arange(1, n + 1)
    lower_mass = beta.ppf(1.0 - float(delta_g), ks, n + 1 - ks)
    feasible = np.flatnonzero(lower_mass <= float(alpha))
    if feasible.size == 0:
        return 0
    return int(feasible[-1]) + 1


def _crc_lower_quantile(sorted_scores, alpha, delta_g):
    """CRC 高概率口径: 取 _crc_index 给出的第 k 小值, 含平局保护。"""
    n = len(sorted_scores)
    k = _crc_index(n, alpha, delta_g)
    return _floor_threshold_with_tie_guard(sorted_scores, k)


def _rcps_lower_quantile(sorted_scores, alpha, delta_g):
    """``level="rcps"`` 的向后兼容别名, 与 CRC 完全等价。"""
    return _crc_lower_quantile(sorted_scores, alpha, delta_g)


def calibrate_stratified(scores, labels, groups, alpha, n_groups, level="alpha", delta=0.05):
    """统一分层校准。level 三档见模块 docstring, 返回 (阈值, 每组阶数 k 列表)。

    ``"crc"`` 与 ``"rcps"`` 完全等价; ``level="alpha"`` 为默认值, 保持向后兼容。
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    groups = np.asarray(groups)

    if level == "alpha":
        mode = "alpha"
        beta_level = alpha
    elif level in ("alpha/G", "bonferroni"):
        mode = "bonferroni"
        beta_level = alpha / n_groups
    elif level in ("crc", "rcps"):
        if not 0.0 < float(delta) < 1.0:
            raise ValueError(f"delta 必须在 (0,1): {delta}")
        mode = "crc"
        beta_level = delta / n_groups
    else:
        raise ValueError(f"未知 level: {level}")

    thresholds = []
    ks = []
    for gid in range(n_groups):
        true_scores = np.sort(scores[labels & (groups == gid)])
        if mode == "crc":
            threshold, k = _crc_lower_quantile(true_scores, alpha, beta_level)
        else:
            threshold, k = _lower_quantile(true_scores, beta_level)
        thresholds.append(threshold)
        ks.append(k)
    return float(min(thresholds)), ks


def calibrate_pooled(scores, labels, alpha):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    true_scores = np.sort(scores[labels])
    threshold, k = _lower_quantile(true_scores, alpha)
    return float(threshold), k


def alpha_feasibility(labels, groups, n_groups, level="alpha", delta=0.05):
    """按口径给出可行 alpha 下限 (每组真配对样本量约束)。

    * ``alpha``:               1/(min_size+1)
    * ``alpha/G``/``bonferroni``: n_groups/(min_size+1)
    * ``crc``/``rcps``:        1-(delta/n_groups)^(1/(min_size+1))
    """
    labels = np.asarray(labels, dtype=bool)
    groups = np.asarray(groups)
    sizes = [int((labels & (groups == gid)).sum()) for gid in range(n_groups)]
    min_size = min(sizes) if sizes else 0

    if level == "alpha":
        alpha_lower_bound = 1.0 / (min_size + 1)
    elif level in ("alpha/G", "bonferroni"):
        alpha_lower_bound = n_groups / (min_size + 1)
    elif level in ("crc", "rcps"):
        alpha_lower_bound = 1.0 - (float(delta) / n_groups) ** (1.0 / (min_size + 1))
    else:
        raise ValueError(f"未知 level: {level}")

    return {
        "per_group_true_sizes": sizes,
        "min_group_size": min_size,
        "alpha_lower_bound": float(alpha_lower_bound),
        "level": level,
        "delta": delta,
    }
