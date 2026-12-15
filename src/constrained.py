"""S4: alpha 进训练的约束目标与训练/报数工具。

本模块只新增功能, 不修改 S1/S2/S3 既有实现。数学规格见 docs/S4_数学模型.md:
- 目标 J_lambda = q + lambda * p + rho * ||Delta M||_*; q, p 为最坏组漏放/误伤率的
  替代损失 (hinge 或 logistic), 组间默认硬 max + 并列平均。
- 训练 t 与 theta 联合优化; 早停/选模只用 val 上的同一代理目标 J_lambda。
- 报数时丢弃训练 t, 在 calib 上按 alpha 重新做 conformal 校准, 在 test 上测。
- 所有率的分母是该组该标签的样本数, 不是全 batch。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch
from scipy.stats import rankdata

from src.calibration import calibrate_stratified
from src.lowrank_scorer import LowRankBilinearScorer
from src.stats import cluster_index


# ---------------------------------------------------------------------------
# 一、替代损失与组间聚合
# ---------------------------------------------------------------------------


def _as_label_tensor(labels: torch.Tensor) -> torch.Tensor:
    return labels.to(dtype=torch.bool)


def surrogate_group_terms(
    scores: torch.Tensor,
    labels: torch.Tensor,
    groups: torch.Tensor,
    t: torch.Tensor,
    tau: float,
    kind: str = "hinge",
    n_groups: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回每组 FPR/FNR 的替代损失, 形状 [n_groups]。

    hinge:  relu(1 + z), z 为 (t - s)/tau (真) 或 (s - t)/tau (假)。
    logistic: sigmoid(z)。
    分母是组内该标签的样本数; 某组某标签为空时该项记 0 且不回传梯度。
    """
    if kind not in ("hinge", "logistic"):
        raise ValueError(f"未知替代损失: {kind}")
    labels = _as_label_tensor(labels)
    zero = scores.sum() * 0.0
    fprs: list[torch.Tensor] = []
    fnrs: list[torch.Tensor] = []
    for gid in range(n_groups):
        true_mask = (groups == gid) & labels
        false_mask = (groups == gid) & (~labels)
        if true_mask.any():
            z_true = (t - scores[true_mask]) / tau
            fpr = torch.relu(1.0 + z_true).mean() if kind == "hinge" else torch.sigmoid(z_true).mean()
        else:
            fpr = zero
        if false_mask.any():
            z_false = (scores[false_mask] - t) / tau
            fnr = torch.relu(1.0 + z_false).mean() if kind == "hinge" else torch.sigmoid(z_false).mean()
        else:
            fnr = zero
        fprs.append(fpr)
        fnrs.append(fnr)
    return torch.stack(fprs), torch.stack(fnrs)


def hardmax_tie(values: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """硬 max; 并列时对 argmax 集合取平均 (torch.max 只取第一个, 这里显式平均)。"""
    top = values.max()
    tied = (values >= top - eps).to(values.dtype)
    return (values * tied).sum() / tied.sum()


def logsumexp_softmax(values: torch.Tensor, beta: float = 50.0) -> torch.Tensor:
    """LSE_beta: 上偏 <= log(G)/beta; 作为硬 max 的平滑消融。"""
    return torch.logsumexp(beta * values, dim=0) / beta


def aggregate_groups(values: torch.Tensor, mode: str = "hardmax_tieavg", beta: float = 50.0) -> torch.Tensor:
    if mode in ("hardmax", "hardmax_tieavg"):
        return hardmax_tie(values)
    if mode in ("lse", "logsumexp"):
        return logsumexp_softmax(values, beta=beta)
    raise ValueError(f"未知组间聚合: {mode}")


def objective_terms(
    scores: torch.Tensor,
    labels: torch.Tensor,
    groups: torch.Tensor,
    t: torch.Tensor,
    tau: float,
    lam: float,
    kind: str = "hinge",
    aggregation: str = "hardmax_tieavg",
    beta: float = 50.0,
    n_groups: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (J 的无正则部分, p_surrogate, q_surrogate)。"""
    fpr_g, fnr_g = surrogate_group_terms(scores, labels, groups, t, tau, kind, n_groups)
    p = aggregate_groups(fpr_g, aggregation, beta)
    q = aggregate_groups(fnr_g, aggregation, beta)
    return q + lam * p, p, q


# ---------------------------------------------------------------------------
# 二、真实经验率 (报数/诊断用, 不参与训练)
# ---------------------------------------------------------------------------


def real_group_rates(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    n_groups: int = 4,
) -> dict[str, Any]:
    """在给定单阈值下算逐组 FPR/FNR; 返回 dict (含最坏组名/值)。"""
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(bool)
    groups = np.asarray(groups)
    pred = scores > threshold
    per_group: dict[int, dict[str, float]] = {}
    for gid in range(n_groups):
        m = groups == gid
        true_m = m & labels
        false_m = m & (~labels)
        fpr = float((~pred[true_m]).mean()) if true_m.any() else float("nan")
        fnr = float(pred[false_m].mean()) if false_m.any() else float("nan")
        per_group[gid] = {
            "n_true": int(true_m.sum()),
            "n_false": int(false_m.sum()),
            "fpr": fpr,
            "fnr": fnr,
        }
    fprs = np.array([per_group[g]["fpr"] for g in range(n_groups)], dtype=float)
    fnrs = np.array([per_group[g]["fnr"] for g in range(n_groups)], dtype=float)
    worst_fpr_g = int(np.nanargmax(fprs)) if np.isfinite(fprs).any() else -1
    worst_fnr_g = int(np.nanargmax(fnrs)) if np.isfinite(fnrs).any() else -1
    return {
        "threshold": float(threshold),
        "per_group": per_group,
        "worst_group_fpr": float(fprs[worst_fpr_g]) if worst_fpr_g >= 0 else float("nan"),
        "worst_group_fnr": float(fnrs[worst_fnr_g]) if worst_fnr_g >= 0 else float("nan"),
        "worst_group_fpr_id": worst_fpr_g,
        "worst_group_fnr_id": worst_fnr_g,
        "p": float(fprs[worst_fpr_g]) if worst_fpr_g >= 0 else float("nan"),
        "q": float(fnrs[worst_fnr_g]) if worst_fnr_g >= 0 else float("nan"),
    }


def amplitude_factors(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    t: float,
    tau: float,
    kind: str = "hinge",
    n_groups: int = 4,
) -> dict[str, float]:
    """在给定 split 上实测 A_FPR = 替代FPR / 真实FPR, A_FNR 同理。

    用于 §3.4 的 lambda_eff 换算诊断; 真实率为 0 时返回 nan。
    """
    scores_t = torch.from_numpy(np.asarray(scores, dtype=np.float32))
    labels_t = torch.from_numpy(np.asarray(labels).astype(np.float32))
    groups_t = torch.from_numpy(np.asarray(groups).astype(np.int64))
    t_t = torch.tensor(float(t))
    with torch.no_grad():
        fpr_sur, fnr_sur = surrogate_group_terms(scores_t, labels_t, groups_t, t_t, tau, kind, n_groups)
    real = real_group_rates(scores, labels, groups, t, n_groups)
    fpr_g = real["worst_group_fpr_id"]
    fnr_g = real["worst_group_fnr_id"]
    a_fpr = (
        float(fpr_sur[fpr_g]) / real["worst_group_fpr"]
        if fpr_g >= 0 and real["worst_group_fpr"] > 0
        else float("nan")
    )
    a_fnr = (
        float(fnr_sur[fnr_g]) / real["worst_group_fnr"]
        if fnr_g >= 0 and real["worst_group_fnr"] > 0
        else float("nan")
    )
    return {
        "A_FPR": a_fpr,
        "A_FNR": a_fnr,
        "A_ratio_FPR_over_FNR": a_fpr / a_fnr if a_fnr and np.isfinite(a_fnr) else float("nan"),
        "lambda_eff": (a_fpr / a_fnr) if a_fnr and np.isfinite(a_fnr) else float("nan"),
        "surrogate_fpr_worst": float(fpr_sur[fpr_g]) if fpr_g >= 0 else float("nan"),
        "surrogate_fnr_worst": float(fnr_sur[fnr_g]) if fnr_g >= 0 else float("nan"),
        "real_fpr_worst": real["worst_group_fpr"],
        "real_fnr_worst": real["worst_group_fnr"],
    }


# ---------------------------------------------------------------------------
# 三、训练循环
# ---------------------------------------------------------------------------


@dataclass
class ConstrainedRun:
    scorer: LowRankBilinearScorer
    train_t: float
    best_val_loss: float
    best_epoch: int
    epochs_run: int
    early_stopped: bool
    curves: list[dict[str, Any]]
    tau: float
    rank: int
    lam: float
    rho: float
    lr: float
    seed: int
    surrogate: str
    aggregation: str


def _matrix_regularization(scorer: LowRankBilinearScorer, reg_type: str):
    """矩阵正则项, 全部作用在 ΔM = U V^T 上。

    - "nuclear":    ||ΔM||_* (默认);
    - "frobenius":  ||ΔM||_F^2;
    - "factor_l2" (兼容别名 "l2"): ||U||_F^2 + ||V||_F^2。
    """
    if reg_type == "nuclear":
        return scorer.nuclear_norm()
    if reg_type == "frobenius":
        return scorer.frobenius_norm_sq()
    if reg_type in ("factor_l2", "l2"):
        return (scorer.U ** 2).sum() + (scorer.V ** 2).sum()
    if reg_type == "none":
        return scorer.U.sum() * 0.0
    raise ValueError(f"未知 reg_type: {reg_type}")


def merged_cost(rank, alpha, n_groups=4, delta=0.05, ref_rank=8, ref_alpha=0.05,
                train_weight=2.0 / 3.0):
    """训练加校准的合并成本预算 (已裁决口径)。

    每组所需校准真配对数按精确 CRC 公式:
        n_calib = ceil(log(n_groups / delta) / (-log(1 - alpha))) - 1
    参考点 ``(ref_rank=8, ref_alpha=0.05)`` 的校准数为 ``n_ref`` (约 85);
    训练项按 ``2*d*rank`` 折算, 校准项按每组真配对数折算, 参考点 total_cost == 1.0。
    """
    n_calib = int(math.ceil(math.log(n_groups / delta) / (-math.log(1.0 - alpha))) - 1)
    n_ref = int(math.ceil(math.log(n_groups / delta) / (-math.log(1.0 - ref_alpha))) - 1)
    train_term = float(train_weight) * (float(rank) / float(ref_rank))
    calib_term = (1.0 - float(train_weight)) * (float(n_calib) / float(n_ref))
    return {
        "rank": rank,
        "alpha": alpha,
        "trainable_params": 2 * 512 * rank,
        "n_calib_per_group": n_calib,
        "n_calib_total_true": n_calib * n_groups,
        "train_term": train_term,
        "calib_term": calib_term,
        "total_cost": train_term + calib_term,
    }


def _fixed_eval_subset(n: int, seed: int, size: int) -> torch.Tensor:
    rng = np.random.default_rng(seed + 991)
    size = min(size, n)
    idx = rng.choice(n, size=size, replace=False)
    return torch.from_numpy(np.sort(idx))


def train_constrained(
    train_clip: dict[str, np.ndarray],
    select_clip: dict[str, np.ndarray],
    rank: int,
    lam: float,
    lr: float,
    seed: int,
    device: torch.device,
    tau: float,
    rho: float = 0.0,
    reg_type: str = "nuclear",
    surrogate: str = "hinge",
    aggregation: str = "hardmax_tieavg",
    beta: float = 50.0,
    batch_size: int = 8192,
    max_epochs: int = 80,
    patience: int = 8,
    init_t: float = 0.30,
    train_eval_size: int = 16384,
    n_groups: int = 4,
) -> ConstrainedRun:
    """按 docs/S4_数学模型.md §3.7 训练; 早停指标是 val 上的 J_lambda 代理目标。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    fi = torch.from_numpy(train_clip["image_features"]).to(device)
    ft = torch.from_numpy(train_clip["text_features"]).to(device)
    y = torch.from_numpy(train_clip["labels"]).to(device)
    g = torch.from_numpy(train_clip["groups"]).to(device)
    vfi = torch.from_numpy(select_clip["image_features"]).to(device)
    vft = torch.from_numpy(select_clip["text_features"]).to(device)
    vy = torch.from_numpy(select_clip["labels"]).to(device)
    vg = torch.from_numpy(select_clip["groups"]).to(device)
    eval_idx = _fixed_eval_subset(len(y), seed, train_eval_size).to(device)

    scorer = LowRankBilinearScorer(dim=fi.shape[1], rank=rank).to(device)
    t = torch.nn.Parameter(torch.tensor(init_t, device=device))
    optimizer = torch.optim.Adam([*scorer.parameters(), t], lr=lr)
    n = fi.shape[0]
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_t = float(init_t)
    best_epoch = -1
    bad = 0
    curves: list[dict[str, Any]] = []
    early_stopped = False

    for epoch in range(max_epochs):
        scorer.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            scores = scorer(fi[idx], ft[idx])
            loss_core, p_sur, q_sur = objective_terms(
                scores, y[idx], g[idx], t, tau, lam, surrogate, aggregation, beta, n_groups
            )
            if rho > 0.0:
                reg = _matrix_regularization(scorer, reg_type)
                loss = loss_core + rho * reg
            else:
                loss = loss_core
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            n_batches += 1

        scorer.eval()
        with torch.no_grad():
            view_scores = scorer(fi[eval_idx], ft[eval_idx])
            vp_sur, vq_sur = surrogate_group_terms(view_scores, y[eval_idx], g[eval_idx], t, tau, surrogate, n_groups)
            train_p_sur = float(aggregate_groups(vp_sur, aggregation, beta))
            train_q_sur = float(aggregate_groups(vq_sur, aggregation, beta))
            train_real = real_group_rates(
                view_scores.cpu().numpy(), y[eval_idx].cpu().numpy(), g[eval_idx].cpu().numpy(), float(t), n_groups
            )
            val_scores_t = scorer(vfi, vft)
            val_core, val_p_sur, val_q_sur = objective_terms(
                val_scores_t, vy, vg, t, tau, lam, surrogate, aggregation, beta, n_groups
            )
            val_loss = float(val_core)
            if rho > 0.0:
                val_loss += rho * float(_matrix_regularization(scorer, reg_type))
            val_real = real_group_rates(
                val_scores_t.cpu().numpy(), vy.cpu().numpy(), vg.cpu().numpy(), float(t), n_groups
            )
            dm_norm = float(torch.linalg.norm(scorer.delta_matrix()))

        curve = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(n_batches, 1),
            "val_loss": val_loss,
            "train_p_surrogate": train_p_sur,
            "train_q_surrogate": train_q_sur,
            "train_p_real": train_real["worst_group_fpr"],
            "train_q_real": train_real["worst_group_fnr"],
            "val_p_surrogate": float(val_p_sur),
            "val_q_surrogate": float(val_q_sur),
            "val_p_real": val_real["worst_group_fpr"],
            "val_q_real": val_real["worst_group_fnr"],
            "t": float(t),
            "delta_m_norm": dm_norm,
        }
        curves.append(curve)

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = {key: value.detach().clone() for key, value in scorer.state_dict().items()}
            best_t = float(t)
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                early_stopped = True
                break

    if best_state is None:
        raise RuntimeError("训练没有产生任何最优状态")
    scorer.load_state_dict(best_state)
    scorer.eval()
    return ConstrainedRun(
        scorer=scorer,
        train_t=best_t,
        best_val_loss=best_val,
        best_epoch=best_epoch,
        epochs_run=len(curves),
        early_stopped=early_stopped,
        curves=curves,
        tau=float(tau),
        rank=rank,
        lam=lam,
        rho=rho,
        lr=lr,
        seed=seed,
        surrogate=surrogate,
        aggregation=aggregation,
    )


# ---------------------------------------------------------------------------
# 四、报数校准与 bootstrap
# ---------------------------------------------------------------------------


def lambda_window(p: float, q: float) -> list[float] | None:
    """非平凡解占优的 lambda 窗口; p+q>=1 或端点退化时返回 None。"""
    if not (0.0 < p < 1.0 and 0.0 <= q < 1.0):
        return None
    if p + q >= 1.0:
        return None
    lo = q / (1.0 - p)
    hi = (1.0 - q) / p
    if lo >= hi:
        return None
    return [float(lo), float(hi)]


def oracle_group_thresholds(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    target_p: float,
    n_groups: int = 4,
) -> dict[str, Any]:
    """Oracle 分组阈值 (口径 C): 在 test 上按组挑阈值, 强制每组 FPR <= target_p。

    对每组, 在所有满足 FPR_g <= target_p 的阈值里取最高者 (最高阈值 => 最低 FNR)。
    输入必须是**被评估的 test**; 这是自评估乐观上界, 不可部署。
    返回逐组阈值、realized p/q 与最坏组。
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    groups = np.asarray(groups)
    thresholds: list[float] = []
    per_group: dict[int, dict[str, float]] = {}
    for gid in range(n_groups):
        m = groups == gid
        true_scores = np.sort(scores[m & labels])
        false_scores = scores[m & (~labels)]
        n_true = len(true_scores)
        if n_true == 0:
            thresholds.append(float("inf"))
            per_group[gid] = {"n_true": 0, "n_false": int(len(false_scores)),
                              "fpr": float("nan"), "fnr": float("nan"), "threshold": float("inf")}
            continue
        k = int(np.floor(n_true * target_p))
        if k >= n_true:
            threshold = float("inf")
        else:
            # t = s[k] 若其 ties 未使 FPR 超 target; 否则取 s[k] 下方紧邻值。
            candidate = float(true_scores[k])
            fpr_candidate = float((true_scores <= candidate).mean())
            if fpr_candidate <= target_p + 1e-15:
                threshold = candidate
            else:
                threshold = float(np.nextafter(candidate, -np.inf))
        thresholds.append(threshold)
        fpr = float((true_scores <= threshold).mean())
        fnr = float((false_scores > threshold).mean()) if len(false_scores) else float("nan")
        per_group[gid] = {
            "n_true": int(n_true),
            "n_false": int(len(false_scores)),
            "fpr": fpr,
            "fnr": fnr,
            "threshold": threshold,
        }
    p = float(np.nanmax([per_group[g]["fpr"] for g in range(n_groups)]))
    q = float(np.nanmax([per_group[g]["fnr"] for g in range(n_groups)]))
    return {
        "target_p": float(target_p),
        "thresholds": thresholds,
        "per_group": per_group,
        "p": p,
        "q": q,
        "p_plus_q": p + q,
    }


def calibrated_report(
    calib_scores: np.ndarray,
    calib_labels: np.ndarray,
    calib_groups: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    test_groups: np.ndarray,
    alpha: float,
    n_groups: int = 4,
    level: str = "alpha",
    delta: float = 0.05,
) -> dict[str, Any]:
    """在 calib 上按 alpha 校准, 在 test 上报 p/q/p+q 与逐组结果。

    level="crc" 时 delta 为置信参数 (真实最坏组 FPR<=alpha 的概率 >= 1-delta)。
    """
    threshold, ks = calibrate_stratified(
        calib_scores, calib_labels, calib_groups, alpha, n_groups, level=level, delta=delta
    )
    test = real_group_rates(test_scores, test_labels, test_groups, threshold, n_groups)
    p, q = test["worst_group_fpr"], test["worst_group_fnr"]
    return {
        "alpha": float(alpha),
        "threshold": float(threshold),
        "per_group_k": [int(k) for k in ks],
        "p": p,
        "q": q,
        "p_plus_q": p + q,
        "lambda_window": lambda_window(p, q),
        "per_group": {str(k): v for k, v in test["per_group"].items()},
        "worst_group_fpr_id": test["worst_group_fpr_id"],
        "worst_group_fnr_id": test["worst_group_fnr_id"],
        "worst_group_fpr": p,
        "worst_group_fnr": q,
    }


def _resample_cluster_indices(clusters: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    n = len(clusters)
    return np.concatenate([clusters[i] for i in rng.integers(0, n, n)])


def bootstrap_pq(
    calib_scores: np.ndarray,
    calib_labels: np.ndarray,
    calib_groups: np.ndarray,
    calib_ids: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    test_groups: np.ndarray,
    test_ids: np.ndarray,
    alpha: float,
    n_groups: int = 4,
    level: str = "alpha",
    delta: float = 0.05,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """配文聚类 bootstrap: calib 与 test 同时重采样, 重做校准, 重算 p/q/max。

    返回 p、q、p+q 的 95% 区间; p+q 的区间是判据 1 的直接依据。
    level="crc" 时 delta 透传到每次重校准。
    """
    calib_labels = np.asarray(calib_labels).astype(bool)
    test_labels = np.asarray(test_labels).astype(bool)
    point = calibrated_report(
        calib_scores, calib_labels, calib_groups, test_scores, test_labels, test_groups,
        alpha, n_groups, level, delta,
    )
    _, calib_clusters = cluster_index(calib_ids)
    _, test_clusters = cluster_index(test_ids)
    rng = np.random.default_rng(seed)
    ps = np.empty(n_boot)
    qs = np.empty(n_boot)
    for b in range(n_boot):
        cidx = _resample_cluster_indices(calib_clusters, rng)
        tidx = _resample_cluster_indices(test_clusters, rng)
        thr, _ = calibrate_stratified(
            calib_scores[cidx], calib_labels[cidx], calib_groups[cidx], alpha, n_groups, level=level, delta=delta
        )
        rr = real_group_rates(test_scores[tidx], test_labels[tidx], test_groups[tidx], thr, n_groups)
        ps[b] = rr["worst_group_fpr"]
        qs[b] = rr["worst_group_fnr"]
    sums = ps + qs
    result = dict(point)
    result.update(
        {
            "bootstrap": {
                "n_boot": int(n_boot),
                "seed": int(seed),
                "p_ci95": [float(np.percentile(ps, 2.5)), float(np.percentile(ps, 97.5))],
                "q_ci95": [float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))],
                "p_plus_q_ci95": [float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))],
                "p_plus_q_boot_mean": float(sums.mean()),
                "prob_p_plus_q_lt_1": float((sums < 1.0).mean()),
            }
        }
    )
    return result


def paired_cluster_bootstrap_difference(
    calib_scores_a: np.ndarray,
    calib_scores_b: np.ndarray,
    calib_labels: np.ndarray,
    calib_groups: np.ndarray,
    calib_ids: np.ndarray,
    test_scores_a: np.ndarray,
    test_scores_b: np.ndarray,
    test_labels: np.ndarray,
    test_groups: np.ndarray,
    test_ids: np.ndarray,
    alpha: float,
    n_groups: int = 4,
    level: str = "alpha",
    delta: float = 0.05,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """同一 alpha 下两个模型的最坏组 q 差值 (A - B) 的配对聚类 bootstrap。

    重采样 calib/test 配文, 两个模型各自重新校准、重算最坏组 max, 再作差。
    level="crc" 时 delta 透传到每次重校准。
    """
    calib_labels = np.asarray(calib_labels).astype(bool)
    test_labels = np.asarray(test_labels).astype(bool)
    point = {}
    for name, cs, ts in (("a", calib_scores_a, test_scores_a), ("b", calib_scores_b, test_scores_b)):
        thr, _ = calibrate_stratified(
            cs, calib_labels, calib_groups, alpha, n_groups, level=level, delta=delta
        )
        rr = real_group_rates(ts, test_labels, test_groups, thr, n_groups)
        point[name] = {"q": rr["worst_group_fnr"], "p": rr["worst_group_fpr"], "threshold": float(thr)}
    _, calib_clusters = cluster_index(calib_ids)
    _, test_clusters = cluster_index(test_ids)
    rng = np.random.default_rng(seed)
    diffs_q = np.empty(n_boot)
    diffs_p = np.empty(n_boot)
    for b in range(n_boot):
        cidx = _resample_cluster_indices(calib_clusters, rng)
        tidx = _resample_cluster_indices(test_clusters, rng)
        qs = []
        ps = []
        for cs, ts in ((calib_scores_a, test_scores_a), (calib_scores_b, test_scores_b)):
            thr, _ = calibrate_stratified(
                cs[cidx], calib_labels[cidx], calib_groups[cidx], alpha, n_groups, level=level, delta=delta
            )
            rr = real_group_rates(ts[tidx], test_labels[tidx], test_groups[tidx], thr, n_groups)
            qs.append(rr["worst_group_fnr"])
            ps.append(rr["worst_group_fpr"])
        diffs_q[b] = qs[0] - qs[1]
        diffs_p[b] = ps[0] - ps[1]
    return {
        "point": point,
        "q_difference_a_minus_b": {
            "point": point["a"]["q"] - point["b"]["q"],
            "ci95": [float(np.percentile(diffs_q, 2.5)), float(np.percentile(diffs_q, 97.5))],
        },
        "p_difference_a_minus_b": {
            "point": point["a"]["p"] - point["b"]["p"],
            "ci95": [float(np.percentile(diffs_p, 2.5)), float(np.percentile(diffs_p, 97.5))],
        },
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# 五、AUC 与 Delta M 诊断
# ---------------------------------------------------------------------------


def auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC: score 越大越像真配对。按秩计算, 并列用平均秩。"""
    labels = np.asarray(labels).astype(bool)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores))
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def per_group_auc(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_groups: int = 4) -> dict[str, Any]:
    labels = np.asarray(labels).astype(bool)
    return {
        str(gid): {
            "auc": auc_binary(np.asarray(scores)[groups == gid], labels[groups == gid]),
            "n_true": int(((groups == gid) & labels).sum()),
            "n_false": int(((groups == gid) & (~labels)).sum()),
        }
        for gid in range(n_groups)
    }


def bootstrap_auc(
    scores: np.ndarray,
    labels: np.ndarray,
    ids: np.ndarray,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """配文聚类 bootstrap 的 AUC 区间。"""
    labels = np.asarray(labels).astype(bool)
    point = auc_binary(scores, labels)
    _, clusters = cluster_index(ids)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = _resample_cluster_indices(clusters, rng)
        boots[b] = auc_binary(np.asarray(scores)[idx], labels[idx])
    return {
        "point": float(point),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n_boot": int(n_boot),
        "n_clusters": int(len(clusters)),
    }


def delta_distance(delta_a: np.ndarray, delta_b: np.ndarray) -> float:
    """相对 Frobenius 距离 d_rel; 0 相同, 2 完全反向。"""
    a = np.asarray(delta_a, dtype=np.float64)
    b = np.asarray(delta_b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / (0.5 * (np.linalg.norm(a) + np.linalg.norm(b)) + 1e-12))
