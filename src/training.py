"""低秩双线性训练 (S1/S2/S3 共用)。select 集只用于早停/选模, 不参与校准。

S3 增量 (默认参数保持旧调用方式可运行):
- 正则四臂: none / frobenius (真正矩阵 L2 ||ΔM||_F^2) / factor_l2 (保留 "l2" 兼容别名) / nuclear。
- select_metric: bce / accuracy / worst_group_auc / worst_group_fnr, 按验证集选模。
- LogitCalibrationHead (标量缩放 + 偏置): 只进训练损失, 绝不进矩阵正则项。
- Epoch 0 保底: 训练前先评估初始 U=0 模型, best_state 永不为 None。
- 非有限 loss (NaN/Inf) 提前中止并回退 best_state。
- train_lowrank_group_dro: 标准 Group DRO (Sagawa et al., ICLR 2020), q <- q * exp(eta * loss_g)。
"""

import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.calibration import calibrate_stratified
from src.evaluation import best_accuracy_threshold
from src.lowrank_scorer import (
    LogitCalibrationHead,
    LowRankBilinearScorer,
    LowRankLinearHybridScorer,
)

_IMPROVE_EPS = 1e-5
_MAXIMIZE_METRICS = frozenset({"accuracy", "worst_group_auc"})
_SELECT_METRICS = frozenset({"bce", "accuracy", "worst_group_auc", "worst_group_fnr"})
_HARD_NEG_MODES = frozenset({"cosine", "model"})


def _encode_id_tensor(values, device):
    """将任意类型的配文或图像标识符映射为连续整数张量，供批内去重屏蔽使用。"""
    _, inverse = np.unique(np.asarray(values), return_inverse=True)
    return torch.from_numpy(inverse.astype(np.int64)).to(device)


def mine_batch_hard_negatives(
    fi_pos,
    ft_pos,
    scorer=None,
    mode="cosine",
    topk=1,
    caption_ids_pos=None,
    image_ids_pos=None,
    exclude_dup_sim=0.995,
    max_pool_size=4096,
):
    """在当前训练批次的真配对内部在线挖掘高相似度错误图文对（零外部泄漏）。

    仅在传入的真配对集合 ``(fi_pos, ft_pos)`` 内部匹配每条配文与非自身的最高分图片:
    - ``mode="cosine"``: 按冻结特征余弦相似度排序，模拟高语义相似检索伪造；
    - ``mode="model"``: 按当前低秩打分器分数排序，进行动态难负样本挖掘；
    - 自动屏蔽自身配对、相同配文编号、相同图像编号以及图像余弦相似度 >= ``exclude_dup_sim`` 的近重复图；
    - ``topk=1`` 取最难负样本，``topk>1`` 在前 ``topk`` 个合法候选中均匀随机抽样以缓解同事件噪声。

    返回 ``(fi_hard, ft_hard)``，形状均为 ``(K, d)``；若无合法候选则返回空张量。
    """
    if mode not in _HARD_NEG_MODES:
        raise ValueError(f"未知 hard_neg_mode: {mode}")
    if topk < 1:
        raise ValueError(f"hard_neg_topk 必须 >= 1, 收到 {topk}")

    m = int(fi_pos.shape[0])
    if m < 2:
        return fi_pos[:0], ft_pos[:0]

    if max_pool_size is not None and m > max_pool_size:
        keep = torch.randperm(m, device=fi_pos.device)[:max_pool_size]
        fi_pos = fi_pos[keep]
        ft_pos = ft_pos[keep]
        if caption_ids_pos is not None:
            caption_ids_pos = caption_ids_pos[keep]
        if image_ids_pos is not None:
            image_ids_pos = image_ids_pos[keep]
        m = int(fi_pos.shape[0])

    with torch.no_grad():
        sim = ft_pos @ fi_pos.T
        if mode == "model":
            if scorer is None:
                raise ValueError("hard_neg_mode='model' 需要传入 scorer")
            if scorer.rank > 0:
                sim = sim + (ft_pos @ scorer.V) @ (fi_pos @ scorer.U).T

        invalid = torch.eye(m, dtype=torch.bool, device=fi_pos.device)
        if caption_ids_pos is not None:
            invalid = invalid | (caption_ids_pos[:, None] == caption_ids_pos[None, :])
        if image_ids_pos is not None:
            invalid = invalid | (image_ids_pos[:, None] == image_ids_pos[None, :])
        if exclude_dup_sim is not None and exclude_dup_sim < 1.0:
            img_sim = fi_pos @ fi_pos.T
            invalid = invalid | (img_sim >= float(exclude_dup_sim))

        sim = sim.masked_fill(invalid, float("-inf"))
        valid_rows = torch.isfinite(sim).any(dim=1)
        if not bool(valid_rows.any()):
            return fi_pos[:0], ft_pos[:0]

        sim_valid = sim[valid_rows]
        k = min(int(topk), m - 1)
        top_vals, top_idx = torch.topk(sim_valid, k=k, dim=1)
        if k == 1:
            chosen = top_idx[:, 0]
        else:
            n_valid = torch.isfinite(top_vals).sum(dim=1)
            slot = (torch.rand(n_valid.shape, device=fi_pos.device) * n_valid.float()).long()
            slot = torch.minimum(slot, n_valid - 1)
            chosen = top_idx.gather(1, slot.unsqueeze(1)).squeeze(1)

    return fi_pos[chosen], ft_pos[valid_rows]


def _selection_maximize(select_metric):
    """该选模指标是否越大越好 (accuracy / worst_group_auc); bce / worst_group_fnr 越小越好。"""
    if select_metric not in _SELECT_METRICS:
        raise ValueError(f"未知 select_metric: {select_metric}")
    return select_metric in _MAXIMIZE_METRICS


def _regularization(scorer, reg_type):
    """矩阵正则项, 全部作用在 ΔM = U V^T 上 (不含 logit head 标量)。

    - "frobenius": 真正的矩阵 L2 ||ΔM||_F^2 = Tr((U^T U)(V^T V));
    - "factor_l2" (兼容别名 "l2"): ||U||_F^2 + ||V||_F^2。按 Srebro (2005) 变分恒等式
      inf_{UV^T=M} 1/2 (||U||_F^2 + ||V||_F^2) = ||M||_*, 该因子 L2 在最优值上等价于
      2 * ||ΔM||_* (即 2 倍核范数), 因此它不是矩阵 Frobenius 范数;
    - "nuclear": ||ΔM||_*。
    """
    if reg_type == "none" or scorer.rank == 0:
        return scorer.U.sum() * 0.0
    if reg_type == "frobenius":
        return scorer.frobenius_norm_sq()
    if reg_type in ("factor_l2", "l2"):
        return (scorer.U ** 2).sum() + (scorer.V ** 2).sum()
    if reg_type == "nuclear":
        return scorer.nuclear_norm()
    raise ValueError(f"未知 reg_type: {reg_type}")


def _worst_group_fnr_np(scores, threshold, labels, groups, n_groups):
    """最坏组漏放率: 假配对 (labels=False) 被判真比例的最大值。"""
    pred = scores > threshold
    fnrs = []
    for gid in range(n_groups):
        mask = (groups == gid) & (~labels)
        if mask.any():
            fnrs.append(float(pred[mask].mean()))
    return max(fnrs) if fnrs else float("nan")


def _eval_selection_metric(val_scores_t, val_logits_t, vy, vy_np, val_groups,
                           select_metric, select_alpha=0.05, n_groups=4):
    """计算选模指标 (标量); 方向见 _selection_maximize。

    worst_group_fnr 的阈值只用 select 集自身按 level="alpha" 校准, 仅用于早停选模;
    最终阈值仍由独立 calib 集确定 (见 scripts/run_s3_reg_arms.py), 因此不构成校准泄漏。
    """
    maximize = _selection_maximize(select_metric)
    if select_metric == "bce":
        value = float(torch.nn.functional.binary_cross_entropy_with_logits(val_logits_t, vy))
        return value if math.isfinite(value) else float("inf")
    scores_np = val_scores_t.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(scores_np).all():
        # 发散模型直接判为最差, 保证不会把 NaN/Inf 选成 best_state。
        return float("-inf") if maximize else float("inf")
    if select_metric == "accuracy":
        return float(best_accuracy_threshold(scores_np, vy_np)[1])
    if val_groups is None:
        raise ValueError(f"select_metric={select_metric} 需要 select_clip['groups']")
    groups_np = np.asarray(val_groups).astype(np.int64)
    if select_metric == "worst_group_auc":
        aucs = []
        for gid in range(n_groups):
            mask = groups_np == gid
            if not mask.any() or len(np.unique(vy_np[mask])) < 2:
                continue
            aucs.append(float(roc_auc_score(vy_np[mask], scores_np[mask])))
        return min(aucs) if aucs else 0.0
    threshold, _ = calibrate_stratified(scores_np, vy_np, groups_np, select_alpha, n_groups, level="alpha")
    fnr = _worst_group_fnr_np(scores_np, threshold, vy_np, groups_np, n_groups)
    return fnr if math.isfinite(fnr) else float("inf")


def _snapshot(module):
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def _train_lowrank_core(train_clip, select_clip, rank, lr, seed, device,
                        batch_size=8192, max_epochs=80, patience=8,
                        reg_type="none", reg_weight=0.0, select_metric="bce",
                        use_logit_head=True, init_scale=10.0, init_bias=0.30,
                        select_alpha=0.05, n_groups=4, return_history=False,
                        dro_step_size=None, group_adjust_c=0.0,
                        hard_neg_weight=0.0, hard_neg_mode="cosine",
                        hard_neg_topk=1, hard_neg_exclude_dup_sim=0.995,
                        hard_neg_pool_size=4096,
                        use_linear_branch=False, linear_l2_weight=0.0):
    """ERM (dro_step_size=None) 与 Group DRO 共用的训练核心。"""
    if hard_neg_weight < 0.0:
        raise ValueError(f"hard_neg_weight 必须 >= 0, 收到 {hard_neg_weight}")
    if hard_neg_weight > 0.0 and hard_neg_mode not in _HARD_NEG_MODES:
        raise ValueError(f"未知 hard_neg_mode: {hard_neg_mode}")
    if linear_l2_weight < 0.0:
        raise ValueError(f"linear_l2_weight 必须 >= 0, 收到 {linear_l2_weight}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    fi = torch.from_numpy(np.asarray(train_clip["image_features"], dtype=np.float32)).to(device)
    ft = torch.from_numpy(np.asarray(train_clip["text_features"], dtype=np.float32)).to(device)
    y = torch.from_numpy(np.asarray(train_clip["labels"]).astype(np.float32)).to(device)
    vfi = torch.from_numpy(np.asarray(select_clip["image_features"], dtype=np.float32)).to(device)
    vft = torch.from_numpy(np.asarray(select_clip["text_features"], dtype=np.float32)).to(device)
    vy = torch.from_numpy(np.asarray(select_clip["labels"]).astype(np.float32)).to(device)
    vy_np = np.asarray(select_clip["labels"]).astype(bool)
    val_groups = select_clip["groups"] if "groups" in select_clip else None

    use_hard_neg = float(hard_neg_weight) > 0.0
    train_cap_ids = None
    train_img_ids = None
    if use_hard_neg:
        if "ids" in train_clip:
            train_cap_ids = _encode_id_tensor(train_clip["ids"], device)
        if "image_ids" in train_clip:
            train_img_ids = _encode_id_tensor(train_clip["image_ids"], device)

    n = fi.shape[0]
    use_dro = dro_step_size is not None
    if use_dro:
        if "groups" not in train_clip:
            raise ValueError("Group DRO 需要 train_clip['groups']")
        train_groups_np = np.asarray(train_clip["groups"]).astype(np.int64)
        train_groups = torch.from_numpy(train_groups_np).to(device)
        group_sizes = np.bincount(train_groups_np, minlength=n_groups).astype(np.float64)
        q_weights = np.full(n_groups, 1.0 / n_groups, dtype=np.float64)
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    else:
        q_weights = None
        loss_fn = torch.nn.BCEWithLogitsLoss()

    if use_linear_branch:
        scorer = LowRankLinearHybridScorer(dim=fi.shape[1], rank=rank).to(device)
    else:
        scorer = LowRankBilinearScorer(dim=fi.shape[1], rank=rank).to(device)
    head = None
    if use_logit_head:
        head = LogitCalibrationHead(init_scale=init_scale, init_bias=init_bias).to(device)
    parameters = list(scorer.parameters())
    if head is not None:
        parameters += list(head.parameters())
    optimizer = torch.optim.Adam(parameters, lr=lr)
    history = []

    def evaluate():
        scorer.eval()
        if head is not None:
            head.eval()
        with torch.no_grad():
            scores = scorer(vfi, vft)
            logits = head(scores) if head is not None else scores
        return scores, logits

    # Epoch 0 保底: 初始 U=0 (零样本余弦) 也参与选模, 防止第 1 轮过拟合/NaN 后 best_state 为空。
    maximize = _selection_maximize(select_metric)
    val_scores_t, val_logits_t = evaluate()
    best_val = _eval_selection_metric(
        val_scores_t, val_logits_t, vy, vy_np, val_groups, select_metric, select_alpha, n_groups
    )
    best_state = _snapshot(scorer)
    best_head_state = _snapshot(head) if head is not None else None
    bad = 0

    for epoch in range(1, max_epochs + 1):
        scorer.train()
        if head is not None:
            head.train()
        perm = torch.randperm(n, device=device)
        train_loss_sum = 0.0
        n_batches = 0
        aborted = False
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            scores = scorer(fi[idx], ft[idx])
            logits = head(scores) if head is not None else scores
            group_losses = None
            if use_dro:
                per_sample = loss_fn(logits, y[idx])
                batch_groups = train_groups[idx]
                group_losses = np.full(n_groups, np.nan, dtype=np.float64)
                objective = torch.zeros((), device=device)
                for gid in range(n_groups):
                    mask = batch_groups == gid
                    if not bool(mask.any()):
                        continue
                    group_loss = per_sample[mask].mean()
                    if group_adjust_c > 0.0:
                        group_loss = group_loss + group_adjust_c / math.sqrt(float(group_sizes[gid]))
                    objective = objective + float(q_weights[gid]) * group_loss
                    group_losses[gid] = float(group_loss.detach())
                loss = objective
            else:
                loss = loss_fn(logits, y[idx])
            if use_hard_neg:
                pos_mask = y[idx] > 0.5
                pos_idx = idx[pos_mask]
                if pos_idx.numel() >= 2:
                    hn_fi, hn_ft = mine_batch_hard_negatives(
                        fi[pos_idx],
                        ft[pos_idx],
                        scorer=scorer,
                        mode=hard_neg_mode,
                        topk=hard_neg_topk,
                        caption_ids_pos=train_cap_ids[pos_idx] if train_cap_ids is not None else None,
                        image_ids_pos=train_img_ids[pos_idx] if train_img_ids is not None else None,
                        exclude_dup_sim=hard_neg_exclude_dup_sim,
                        max_pool_size=hard_neg_pool_size,
                    )
                    if hn_fi.shape[0] > 0:
                        hn_scores = scorer(hn_fi, hn_ft)
                        hn_logits = head(hn_scores) if head is not None else hn_scores
                        hn_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            hn_logits, torch.zeros_like(hn_logits)
                        )
                        loss = loss + float(hard_neg_weight) * hn_loss
            if reg_weight > 0.0:
                loss = loss + reg_weight * _regularization(scorer, reg_type)
            if use_linear_branch and linear_l2_weight > 0.0:
                loss = loss + float(linear_l2_weight) * scorer.linear_l2_sq()
            if not torch.isfinite(loss):
                aborted = True
                break
            loss.backward()
            optimizer.step()
            if use_dro:
                # q_g <- q_g * exp(eta * group_loss_g), 再归一化; batch 中缺席的组保持原权重。
                updated = np.where(
                    np.isnan(group_losses),
                    q_weights,
                    q_weights * np.exp(np.clip(dro_step_size * np.nan_to_num(group_losses), -50.0, 50.0)),
                )
                q_weights = updated / updated.sum()
            train_loss_sum += float(loss.detach())
            n_batches += 1
        if aborted:
            break

        val_scores_t, val_logits_t = evaluate()
        metric = _eval_selection_metric(
            val_scores_t, val_logits_t, vy, vy_np, val_groups, select_metric, select_alpha, n_groups
        )
        with torch.no_grad():
            delta_fro = float(scorer.frobenius_norm_sq())
            delta_nuc = float(scorer.nuclear_norm())
        entry = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(n_batches, 1),
            "val_metric": float(metric),
            "delta_fro": delta_fro,
            "delta_nuc": delta_nuc,
        }
        if use_dro:
            entry["group_weights"] = [float(w) for w in q_weights]
        if return_history:
            history.append(entry)

        improved = metric > best_val + _IMPROVE_EPS if maximize else metric < best_val - _IMPROVE_EPS
        if improved:
            best_val = metric
            best_state = _snapshot(scorer)
            best_head_state = _snapshot(head) if head is not None else None
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    scorer.load_state_dict(best_state)
    if head is not None and best_head_state is not None:
        head.load_state_dict(best_head_state)
    scorer.eval()
    if return_history:
        return scorer, best_val, history
    return scorer, best_val


def train_lowrank_bilinear(train_clip, select_clip, rank, lr, seed, device,
                           batch_size=8192, max_epochs=80, patience=8,
                           reg_type="none", reg_weight=0.0, select_metric="bce",
                           use_logit_head=True, init_scale=10.0, init_bias=0.30,
                           select_alpha=0.05, n_groups=4, return_history=False,
                           hard_neg_weight=0.0, hard_neg_mode="cosine",
                           hard_neg_topk=1, hard_neg_exclude_dup_sim=0.995,
                           hard_neg_pool_size=4096):
    """ERM 训练低秩双线性打分器。返回 (scorer, best_val) 或 (scorer, best_val, history)。"""
    return _train_lowrank_core(
        train_clip, select_clip, rank, lr, seed, device,
        batch_size=batch_size, max_epochs=max_epochs, patience=patience,
        reg_type=reg_type, reg_weight=reg_weight, select_metric=select_metric,
        use_logit_head=use_logit_head, init_scale=init_scale, init_bias=init_bias,
        select_alpha=select_alpha, n_groups=n_groups, return_history=return_history,
        hard_neg_weight=hard_neg_weight, hard_neg_mode=hard_neg_mode,
        hard_neg_topk=hard_neg_topk, hard_neg_exclude_dup_sim=hard_neg_exclude_dup_sim,
        hard_neg_pool_size=hard_neg_pool_size,
    )


def train_lowrank_group_dro(train_clip, select_clip, rank, lr, seed, device,
                            batch_size=8192, max_epochs=80, patience=8,
                            reg_type="none", reg_weight=0.0, select_metric="bce",
                            use_logit_head=True, init_scale=10.0, init_bias=0.30,
                            select_alpha=0.05, n_groups=4,
                            dro_step_size=0.01, group_adjust_c=0.0,
                            return_history=False,
                            hard_neg_weight=0.0, hard_neg_mode="cosine",
                            hard_neg_topk=1, hard_neg_exclude_dup_sim=0.995,
                            hard_neg_pool_size=4096):
    """Group DRO (Sagawa et al., ICLR 2020): 每组平均损失加权 q, 按 exp(eta * loss_g) 更新 q。

    group_adjust_c > 0 时加组调整项 group_adjust_c / sqrt(n_g) (n_g 为该组在 train_clip 的总样本数)。
    返回 (scorer, best_val) 或 (scorer, best_val, history), history 额外记录 group_weights。
    """
    return _train_lowrank_core(
        train_clip, select_clip, rank, lr, seed, device,
        batch_size=batch_size, max_epochs=max_epochs, patience=patience,
        reg_type=reg_type, reg_weight=reg_weight, select_metric=select_metric,
        use_logit_head=use_logit_head, init_scale=init_scale, init_bias=init_bias,
        select_alpha=select_alpha, n_groups=n_groups, return_history=return_history,
        dro_step_size=dro_step_size, group_adjust_c=group_adjust_c,
        hard_neg_weight=hard_neg_weight, hard_neg_mode=hard_neg_mode,
        hard_neg_topk=hard_neg_topk, hard_neg_exclude_dup_sim=hard_neg_exclude_dup_sim,
        hard_neg_pool_size=hard_neg_pool_size,
    )


def train_lowrank_linear_hybrid(train_clip, select_clip, rank, lr, seed, device,
                                batch_size=8192, max_epochs=80, patience=8,
                                reg_type="none", reg_weight=0.0,
                                linear_l2_weight=1e-3, select_metric="bce",
                                use_logit_head=True, init_scale=10.0, init_bias=0.30,
                                select_alpha=0.05, n_groups=4, return_history=False):
    """联合训练低秩双线性 + 极小残差线性分支打分器 (新增 3*d = 1536 个参数)。"""
    return _train_lowrank_core(
        train_clip, select_clip, rank, lr, seed, device,
        batch_size=batch_size, max_epochs=max_epochs, patience=patience,
        reg_type=reg_type, reg_weight=reg_weight, select_metric=select_metric,
        use_logit_head=use_logit_head, init_scale=init_scale, init_bias=init_bias,
        select_alpha=select_alpha, n_groups=n_groups, return_history=return_history,
        use_linear_branch=True, linear_l2_weight=linear_l2_weight,
    )


def apply_score_fusion(scores_lowrank, scores_linear, params, weight=None):
    """按验证集拟合的标准化参数对低秩分数与线性探针分数做加权融合。

    fused = w * z_lowrank + (1 - w) * z_linear; 仅使用传入的 params (严格来自 val), 零泄漏。
    """
    w = float(params["weight"] if weight is None else weight)
    z_lr = (np.asarray(scores_lowrank, dtype=np.float64) - float(params["mu_lowrank"])) / float(params["sd_lowrank"])
    z_lp = (np.asarray(scores_linear, dtype=np.float64) - float(params["mu_linear"])) / float(params["sd_linear"])
    return w * z_lr + (1.0 - w) * z_lp


def fit_score_fusion(val_scores_lowrank, val_scores_linear, val_labels, val_groups,
                     n_groups, select_alpha=0.05, weight_grid=None):
    """在验证集上标准化并扫描融合权重 w in [0, 1]，按最坏组漏放率最小（并列看最坏组 AUC 最大）选出最优 w。"""
    if weight_grid is None:
        weight_grid = [round(i * 0.1, 2) for i in range(11)]
    s_lr = np.asarray(val_scores_lowrank, dtype=np.float64)
    s_lp = np.asarray(val_scores_linear, dtype=np.float64)
    labels = np.asarray(val_labels).astype(bool)
    groups = np.asarray(val_groups, dtype=np.int64)

    mu_lr = float(s_lr.mean())
    sd_lr = float(max(s_lr.std(), 1e-12))
    mu_lp = float(s_lp.mean())
    sd_lp = float(max(s_lp.std(), 1e-12))
    base_params = {
        "mu_lowrank": mu_lr,
        "sd_lowrank": sd_lr,
        "mu_linear": mu_lp,
        "sd_linear": sd_lp,
    }

    records = []
    best = None
    for w in weight_grid:
        w = float(w)
        fused = apply_score_fusion(s_lr, s_lp, base_params, weight=w)
        thr, _ = calibrate_stratified(fused, labels, groups, select_alpha, n_groups, level="alpha")
        wfnr = float(_worst_group_fnr_np(fused, thr, labels, groups, n_groups))
        aucs = []
        for gid in range(n_groups):
            m = groups == gid
            if m.any() and len(np.unique(labels[m])) == 2:
                aucs.append(float(roc_auc_score(labels[m], fused[m])))
        wauc = min(aucs) if aucs else 0.0
        rec = {"weight": w, "val_worst_group_fnr": wfnr, "val_worst_group_auc": wauc}
        records.append(rec)
        if best is None or (wfnr < best["val_worst_group_fnr"] - 1e-12) or (
            abs(wfnr - best["val_worst_group_fnr"]) <= 1e-12 and wauc > best["val_worst_group_auc"] + 1e-12
        ):
            best = rec

    return {
        **base_params,
        "weight": float(best["weight"]),
        "best_val_worst_group_fnr": float(best["val_worst_group_fnr"]),
        "best_val_worst_group_auc": float(best["val_worst_group_auc"]),
        "grid_records": records,
    }


def partial_tail_ranking_loss(
    scores,
    labels,
    groups,
    n_groups,
    pos_tail_frac=0.15,
    neg_tail_frac=0.15,
    margin_scale=10.0,
    group_agg="mean",
    max_tail_k=512,
):
    """分组低误伤率尾部成对排序损失（直接瞄准受试者工作特征曲线低误伤率左端）。

    对每个分组 g 分别选取:
    - 真配对 (labels > 0.5) 中得分最低的 pos_tail_frac 比例（决定低误伤率门槛的临界真配对）；
    - 假配对 (labels <= 0.5) 中得分最高的 neg_tail_frac 比例（最容易越过门槛漏网的高分假配对）；
    计算成对平滑对数排序损失 mean(softplus(margin_scale * (s_neg - s_pos)))。
    组间汇总支持 ``group_agg="mean"``（均匀平均）与 ``group_agg="max"``（最坏组硬最大，并列平均）。
    """
    if group_agg not in ("mean", "max"):
        raise ValueError(f"未知 group_agg: {group_agg}")
    if not (0.0 < pos_tail_frac <= 1.0) or not (0.0 < neg_tail_frac <= 1.0):
        raise ValueError("pos_tail_frac 与 neg_tail_frac 必须在 (0, 1] 内")
    if margin_scale <= 0.0:
        raise ValueError("margin_scale 必须 > 0")

    group_losses = []
    pos_all = labels > 0.5
    neg_all = ~pos_all
    for gid in range(n_groups):
        g_mask = groups == gid
        pos_s = scores[g_mask & pos_all]
        neg_s = scores[g_mask & neg_all]
        if pos_s.numel() == 0 or neg_s.numel() == 0:
            continue
        k_pos = max(1, min(int(math.ceil(pos_tail_frac * pos_s.numel())), int(pos_s.numel()), int(max_tail_k)))
        k_neg = max(1, min(int(math.ceil(neg_tail_frac * neg_s.numel())), int(neg_s.numel()), int(max_tail_k)))
        hard_pos = torch.topk(pos_s, k=k_pos, largest=False).values
        hard_neg = torch.topk(neg_s, k=k_neg, largest=True).values
        diff = hard_neg[:, None] - hard_pos[None, :]
        g_loss = torch.nn.functional.softplus(float(margin_scale) * diff).mean()
        group_losses.append(g_loss)

    if not group_losses:
        return scores.sum() * 0.0
    stacked = torch.stack(group_losses)
    if group_agg == "mean":
        return stacked.mean()
    # 硬 max + 并列平均次梯度
    max_val = stacked.max()
    is_max = stacked >= (max_val - 1e-12)
    return stacked[is_max].mean()


def finetune_tail_ranking(
    init_scorer,
    train_clip,
    select_clip,
    lr,
    seed,
    device,
    batch_size=8192,
    max_epochs=40,
    patience=8,
    pos_tail_frac=0.15,
    neg_tail_frac=0.15,
    margin_scale=10.0,
    group_agg="mean",
    bce_anchor_weight=0.2,
    reg_type="none",
    reg_weight=0.0,
    select_metric="worst_group_fnr",
    select_alpha=0.05,
    n_groups=4,
    return_history=False,
):
    """两阶段尾部排序优化的第二阶段微调器。

    从第一阶段已训好的 ``init_scorer`` 深拷贝权重出发（绝不修改原对象），
    以 Epoch 0 保底确保验证集选模指标不逊于第一阶段起点。
    """
    if bce_anchor_weight < 0.0:
        raise ValueError(f"bce_anchor_weight 必须 >= 0, 收到 {bce_anchor_weight}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    fi = torch.from_numpy(np.asarray(train_clip["image_features"], dtype=np.float32)).to(device)
    ft = torch.from_numpy(np.asarray(train_clip["text_features"], dtype=np.float32)).to(device)
    y = torch.from_numpy(np.asarray(train_clip["labels"]).astype(np.float32)).to(device)
    train_groups = torch.from_numpy(np.asarray(train_clip["groups"], dtype=np.int64)).to(device)
    vfi = torch.from_numpy(np.asarray(select_clip["image_features"], dtype=np.float32)).to(device)
    vft = torch.from_numpy(np.asarray(select_clip["text_features"], dtype=np.float32)).to(device)
    vy = torch.from_numpy(np.asarray(select_clip["labels"]).astype(np.float32)).to(device)
    vy_np = np.asarray(select_clip["labels"]).astype(bool)
    val_groups = select_clip["groups"] if "groups" in select_clip else None

    # 深拷贝第一阶段打分器, 保持原模型不可变
    scorer = LowRankBilinearScorer(dim=init_scorer.dim, rank=init_scorer.rank).to(device)
    scorer.load_state_dict({k: v.detach().clone().to(device) for k, v in init_scorer.state_dict().items()})

    # 若启用交叉熵锚点, 按第一阶段训练集真/假分数中点初始化偏置, 避免首轮冲击
    head = None
    if bce_anchor_weight > 0.0:
        with torch.no_grad():
            init_s = scorer(fi, ft)
            pos_mean = float(init_s[y > 0.5].mean()) if bool((y > 0.5).any()) else 0.3
            neg_mean = float(init_s[y <= 0.5].mean()) if bool((y <= 0.5).any()) else 0.3
            mid_bias = 0.5 * (pos_mean + neg_mean)
        head = LogitCalibrationHead(init_scale=float(margin_scale), init_bias=mid_bias).to(device)

    params = list(scorer.parameters())
    if head is not None:
        params += list(head.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    bce_fn = torch.nn.BCEWithLogitsLoss()

    def evaluate():
        scorer.eval()
        if head is not None:
            head.eval()
        with torch.no_grad():
            scores = scorer(vfi, vft)
            logits = head(scores) if head is not None else scores
        return scores, logits

    maximize = _selection_maximize(select_metric)
    val_scores_t, val_logits_t = evaluate()
    init_val = _eval_selection_metric(
        val_scores_t, val_logits_t, vy, vy_np, val_groups, select_metric, select_alpha, n_groups
    )
    best_val = init_val
    best_state = _snapshot(scorer)
    best_epoch = 0
    bad = 0
    history = []
    n = fi.shape[0]

    for epoch in range(1, max_epochs + 1):
        scorer.train()
        if head is not None:
            head.train()
        perm = torch.randperm(n, device=device)
        loss_sum = 0.0
        n_batches = 0
        aborted = False
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            scores = scorer(fi[idx], ft[idx])
            tail_loss = partial_tail_ranking_loss(
                scores,
                y[idx],
                train_groups[idx],
                n_groups,
                pos_tail_frac=pos_tail_frac,
                neg_tail_frac=neg_tail_frac,
                margin_scale=margin_scale,
                group_agg=group_agg,
            )
            loss = tail_loss
            if head is not None and bce_anchor_weight > 0.0:
                loss = loss + float(bce_anchor_weight) * bce_fn(head(scores), y[idx])
            if reg_weight > 0.0:
                loss = loss + float(reg_weight) * _regularization(scorer, reg_type)
            if not torch.isfinite(loss):
                aborted = True
                break
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            n_batches += 1
        if aborted:
            break

        val_scores_t, val_logits_t = evaluate()
        metric = _eval_selection_metric(
            val_scores_t, val_logits_t, vy, vy_np, val_groups, select_metric, select_alpha, n_groups
        )
        if return_history:
            history.append({
                "epoch": epoch,
                "train_loss": loss_sum / max(n_batches, 1),
                "val_metric": float(metric),
            })

        improved = metric > best_val + _IMPROVE_EPS if maximize else metric < best_val - _IMPROVE_EPS
        if improved:
            best_val = metric
            best_state = _snapshot(scorer)
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    scorer.load_state_dict(best_state)
    scorer.eval()
    if return_history:
        return scorer, best_val, history, {
            "init_val_metric": float(init_val),
            "best_val_metric": float(best_val),
            "best_epoch": int(best_epoch),
            "improved_over_stage1": bool(best_epoch > 0),
        }
    return scorer, best_val


def score_clip(scorer, clip, device):
    fi = torch.from_numpy(np.asarray(clip["image_features"], dtype=np.float32)).to(device)
    ft = torch.from_numpy(np.asarray(clip["text_features"], dtype=np.float32)).to(device)
    with torch.no_grad():
        return scorer(fi, ft).cpu().numpy()
