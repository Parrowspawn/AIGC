"""两阶段尾部排序优化对照实验。

第一阶段: 普通交叉熵低秩双线性模型打底 (秩8无正则 / 秩32核范数1e-4, 3 seeds)。
第二阶段: 从第一阶段最优权重出发，针对各组低误伤率尾巴 (真配对最低15%/25% vs 假配对最高15%/25%)
          做平滑局部成对排序微调 (对比组间均匀 vs 最坏组硬max、锚点0.2 vs 无锚点)。

评估双口径 (1000 次配文聚类配对 bootstrap, 差值 = 第二阶段 - 第一阶段基线):
1. 可部署 95% 置信度分层保形风险控制 (level="crc", delta=0.05) @ alpha in {0.02, 0.05, 0.10}
2. 同等实测误伤率拉齐口径 (target_p=5%) + 低误伤率左端 [0, 10%] 归一化局部曲线下面积 (pAUC)

运行: C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts\\run_two_stage_tail_ranking.py
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import calibration as _calibration
from src.calibration import alpha_feasibility, calibrate_stratified
from src.datasets import build_backbone_split, subset_clip, verify_disjoint_split
from src.evaluation import best_accuracy_threshold, partial_auc_low_fpr
from src.lowrank_scorer import LowRankBilinearScorer
from src.stats import (
    bootstrap_paired_worst_fnr_diff,
    worst_group_fnr,
    worst_group_fpr,
)
from src.training import finetune_tail_ranking, score_clip, train_lowrank_bilinear

def _parse_config_path(default_rel: str) -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=str(ROOT / default_rel))
    args, _ = parser.parse_known_args()
    return Path(args.config)


CONFIG_PATH = _parse_config_path("configs/exp_two_stage_tail_ranking.json")
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
BACKBONE = str(CONFIG.get("backbone", "vit_b32"))
OUT_JSON = ROOT / CONFIG["output_json"]
OUT_PNG = ROOT / CONFIG["output_png"]
N_GROUPS = int(CONFIG["n_groups"])
LEVEL = str(CONFIG["calibration_level"])
DELTA = float(CONFIG["calibration_delta"])
ALPHA_GRID = [float(a) for a in CONFIG["alpha_grid"]]
PRIMARY_ALPHA = float(CONFIG["primary_alpha"])
ORACLE_TARGET_P = float(CONFIG["oracle_target_p"])
PAUC_MAX_FPR = float(CONFIG["pauc_max_fpr"])
SEEDS = [int(s) for s in CONFIG["seeds"]]
S1_LRS = [float(x) for x in CONFIG["stage1_learning_rates"]]
S2_LRS = [float(x) for x in CONFIG["stage2_learning_rates"]]
FS_LRS = [float(x) for x in CONFIG["from_scratch_learning_rates"]]
N_BOOT_PAIRED = int(CONFIG["n_boot_paired"])

_uncached_crc_index = _calibration._crc_index


@functools.lru_cache(maxsize=16384)
def _cached_crc_index(n, alpha, delta_g):
    return _uncached_crc_index(n, alpha, delta_g)


_calibration._crc_index = _cached_crc_index


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "-inf" if v < 0 else "+inf"
        return v
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def mean_std(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else 0.0)


def _cluster_rows(ids):
    ids = np.asarray(ids)
    unique, inverse = np.unique(ids, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(unique))
    if counts.size and int(counts.min()) == int(counts.max()):
        return order.reshape(len(unique), int(counts[0])), len(unique), True
    offsets = np.concatenate(([0], np.cumsum(counts)))
    clusters = [order[offsets[k]:offsets[k + 1]] for k in range(len(unique))]
    return clusters, len(unique), False


def _resample_rows(store, n_clusters, uniform, rng):
    pick = rng.integers(0, n_clusters, n_clusters)
    if uniform:
        return store[pick].ravel()
    return np.concatenate([store[i] for i in pick])


def _diff_summary(values, point) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"diff_point": float(point), "ci95": [float("nan"), float("nan")], "p_value": float("nan"), "se_boot": float("nan")}
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_val = float(min(max(2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))), 0.0), 1.0))
    return {
        "diff_point": float(point),
        "ci95": [float(lo), float(hi)],
        "p_value": p_val,
        "se_boot": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "n_boot": int(arr.size),
    }


def oracle_equal_p_fnr(scores, labels, groups, target_p, n_groups):
    """理想等误伤率口径: 在 test 上取最严组误伤率 <= target_p 的单阈值，报最坏组漏放率。"""
    thr, _ = calibrate_stratified(scores, labels, groups, target_p, n_groups, level="alpha")
    p_real = float(worst_group_fpr(scores, thr, labels, groups, n_groups))
    q_real = float(worst_group_fnr(scores, thr, labels, groups, n_groups))
    return p_real, q_real, float(thr)


def paired_oracle_and_pauc_bootstrap(
    test_a, test_b, test_labels, test_groups, test_ids,
    target_p, max_fpr, n_groups, n_boot=1000, seed=0,
) -> dict[str, Any]:
    """配文聚类配对 bootstrap: 同等实测误伤率 oracle 漏放率差 + 组0左端局部 AUC 差 + 组0全 AUC 差。"""
    labels = np.asarray(test_labels).astype(bool)
    groups = np.asarray(test_groups, dtype=np.int64)
    a = np.asarray(test_a, dtype=np.float64)
    b = np.asarray(test_b, dtype=np.float64)

    _, q_a, _ = oracle_equal_p_fnr(a, labels, groups, target_p, n_groups)
    _, q_b, _ = oracle_equal_p_fnr(b, labels, groups, target_p, n_groups)
    g0 = groups == 0
    pauc_a = float(partial_auc_low_fpr(a[g0], labels[g0], max_fpr=max_fpr))
    pauc_b = float(partial_auc_low_fpr(b[g0], labels[g0], max_fpr=max_fpr))
    auc_a = float(roc_auc_score(labels[g0], a[g0]))
    auc_b = float(roc_auc_score(labels[g0], b[g0]))

    store, n_c, uni = _cluster_rows(test_ids)
    rng = np.random.default_rng(seed)
    d_q = np.full(n_boot, np.nan, dtype=np.float64)
    d_pauc = np.full(n_boot, np.nan, dtype=np.float64)
    d_auc = np.full(n_boot, np.nan, dtype=np.float64)

    for k in range(n_boot):
        idx = _resample_rows(store, n_c, uni, rng)
        lb, gp = labels[idx], groups[idx]
        aa, bb = a[idx], b[idx]
        _, qa, _ = oracle_equal_p_fnr(aa, lb, gp, target_p, n_groups)
        _, qb, _ = oracle_equal_p_fnr(bb, lb, gp, target_p, n_groups)
        d_q[k] = qa - qb
        m0 = gp == 0
        if m0.any() and len(np.unique(lb[m0])) == 2:
            d_pauc[k] = float(partial_auc_low_fpr(aa[m0], lb[m0], max_fpr=max_fpr) - partial_auc_low_fpr(bb[m0], lb[m0], max_fpr=max_fpr))
            d_auc[k] = float(roc_auc_score(lb[m0], aa[m0]) - roc_auc_score(lb[m0], bb[m0]))

    return {
        "oracle_equal_p_fnr": _diff_summary(d_q, q_a - q_b),
        "g0_pauc_low_fpr": _diff_summary(d_pauc, pauc_a - pauc_b),
        "g0_full_auc": _diff_summary(d_auc, auc_a - auc_b),
    }


def load_data() -> dict[str, Any]:
    t0 = time.time()
    train = build_backbone_split("train", backbone=BACKBONE)
    val = build_backbone_split("val", backbone=BACKBONE)
    test = build_backbone_split("test", backbone=BACKBONE)
    calib_mask = np.asarray(np.load(ROOT / CONFIG["calib_mask_path"])).astype(bool)
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    overlap = verify_disjoint_split(train_proper, calib)
    assert overlap["is_disjoint"] is True, f"切分泄漏: {overlap}"
    return {
        "train_proper": train_proper,
        "calib": calib,
        "val": val,
        "test": test,
        "split_overlap": overlap,
        "load_seconds": float(time.time() - t0),
    }


def train_stage1_baseline(bcfg: dict[str, Any], data: dict[str, Any], device):
    name = bcfg["name"]
    runs_by_lr: dict[float, list[dict[str, Any]]] = {}
    for lr in S1_LRS:
        seed_runs = []
        for seed in SEEDS:
            t0 = time.time()
            scorer, best_val, history = train_lowrank_bilinear(
                data["train_proper"], data["val"],
                rank=int(bcfg["rank"]), lr=float(lr), seed=int(seed), device=device,
                batch_size=int(CONFIG["batch_size"]),
                max_epochs=int(CONFIG["stage1_max_epochs"]),
                patience=int(CONFIG["stage1_patience"]),
                reg_type=str(bcfg["reg_type"]),
                reg_weight=float(bcfg["reg_weight"]),
                select_metric=str(CONFIG["select_metric"]),
                use_logit_head=bool(CONFIG["use_logit_head"]),
                select_alpha=float(CONFIG["select_alpha"]),
                n_groups=N_GROUPS,
                return_history=True,
            )
            seed_runs.append({
                "seed": int(seed),
                "scorer": scorer,
                "val_metric": float(best_val),
                "epochs_ran": int(len(history)),
                "val_scores": score_clip(scorer, data["val"], device),
                "calib_scores": score_clip(scorer, data["calib"], device),
                "test_scores": score_clip(scorer, data["test"], device),
                "seconds": float(time.time() - t0),
            })
        runs_by_lr[float(lr)] = seed_runs
        mean_v = float(np.mean([r["val_metric"] for r in seed_runs]))
        print(f"  [Stage1 {name}] lr={lr:<6} val_wFNR={mean_v:.5f} ({sum(r['seconds'] for r in seed_runs):.1f}s)", flush=True)

    lr_means = {lr: float(np.mean([r["val_metric"] for r in rs])) for lr, rs in runs_by_lr.items()}
    best_lr = min(lr_means, key=lr_means.get)
    sel = {
        "selected_lr": float(best_lr),
        "best_lr_mean_val_metric": float(lr_means[best_lr]),
        "lr_mean_val_metric": [{"lr": float(lr), "mean_val_metric": float(lr_means[lr])} for lr in S1_LRS],
        "epochs_per_seed": [int(r["epochs_ran"]) for r in runs_by_lr[best_lr]],
    }
    return runs_by_lr[best_lr], sel


def train_stage2_arm(acfg: dict[str, Any], s1_cfg: dict[str, Any], s1_runs: list[dict[str, Any]], data: dict[str, Any], device):
    name = acfg["name"]
    runs_by_lr: dict[float, list[dict[str, Any]]] = {}
    for lr in S2_LRS:
        seed_runs = []
        for s1_run in s1_runs:
            seed = int(s1_run["seed"])
            t0 = time.time()
            scorer, best_val, history, meta = finetune_tail_ranking(
                s1_run["scorer"],
                data["train_proper"], data["val"],
                lr=float(lr), seed=seed, device=device,
                batch_size=int(CONFIG["batch_size"]),
                max_epochs=int(CONFIG["stage2_max_epochs"]),
                patience=int(CONFIG["stage2_patience"]),
                pos_tail_frac=float(acfg["pos_tail_frac"]),
                neg_tail_frac=float(acfg["neg_tail_frac"]),
                margin_scale=float(CONFIG["margin_scale"]),
                group_agg=str(acfg["group_agg"]),
                bce_anchor_weight=float(acfg["bce_anchor_weight"]),
                reg_type=str(s1_cfg["reg_type"]),
                reg_weight=float(s1_cfg["reg_weight"]),
                select_metric=str(CONFIG["select_metric"]),
                select_alpha=float(CONFIG["select_alpha"]),
                n_groups=N_GROUPS,
                return_history=True,
            )
            with torch.no_grad():
                dm1 = s1_run["scorer"].delta_matrix()
                dm2 = scorer.delta_matrix()
                delta_move = float(torch.linalg.norm(dm2 - dm1).item())
            seed_runs.append({
                "seed": seed,
                "val_metric": float(best_val),
                "epochs_ran": int(len(history)),
                "best_epoch": int(meta["best_epoch"]),
                "improved_over_stage1": bool(meta["improved_over_stage1"]),
                "delta_matrix_move_fro": delta_move,
                "history": history,
                "val_scores": score_clip(scorer, data["val"], device),
                "calib_scores": score_clip(scorer, data["calib"], device),
                "test_scores": score_clip(scorer, data["test"], device),
                "seconds": float(time.time() - t0),
            })
        runs_by_lr[float(lr)] = seed_runs
        mean_v = float(np.mean([r["val_metric"] for r in seed_runs]))
        imp_cnt = sum(1 for r in seed_runs if r["improved_over_stage1"])
        print(f"  [Stage2 {name}] lr={lr:<6} val_wFNR={mean_v:.5f} improved={imp_cnt}/3 ({sum(r['seconds'] for r in seed_runs):.1f}s)", flush=True)

    lr_means = {lr: float(np.mean([r["val_metric"] for r in rs])) for lr, rs in runs_by_lr.items()}
    best_lr = min(lr_means, key=lr_means.get)
    best_runs = runs_by_lr[best_lr]
    sel = {
        "selected_lr": float(best_lr),
        "best_lr_mean_val_metric": float(lr_means[best_lr]),
        "lr_mean_val_metric": [{"lr": float(lr), "mean_val_metric": float(lr_means[lr])} for lr in S2_LRS],
        "improved_seeds_count": int(sum(1 for r in best_runs if r["improved_over_stage1"])),
        "best_epoch_per_seed": [int(r["best_epoch"]) for r in best_runs],
        "epochs_per_seed": [int(r["epochs_ran"]) for r in best_runs],
        "delta_matrix_move_fro_per_seed": [float(r["delta_matrix_move_fro"]) for r in best_runs],
        "sample_curve_seed0": best_runs[0].get("history", []),
    }
    return best_runs, sel


def train_from_scratch_tail_arm(acfg: dict[str, Any], s1_cfg: dict[str, Any], data: dict[str, Any], device):
    """从零初始化 (U=0) 直接用尾部排序 + 交叉熵锚点训练，排除困在第一阶段局部最优的可能。"""
    name = f"scratch_{acfg['name']}"
    dim = int(data["train_proper"]["image_features"].shape[1])
    rank = int(s1_cfg["rank"])
    runs_by_lr: dict[float, list[dict[str, Any]]] = {}
    for lr in FS_LRS:
        seed_runs = []
        for seed in SEEDS:
            t0 = time.time()
            torch.manual_seed(seed)
            init_scorer = LowRankBilinearScorer(dim=dim, rank=rank).to(device)
            scorer, best_val, history, meta = finetune_tail_ranking(
                init_scorer,
                data["train_proper"], data["val"],
                lr=float(lr), seed=seed, device=device,
                batch_size=int(CONFIG["batch_size"]),
                max_epochs=int(CONFIG["from_scratch_max_epochs"]),
                patience=int(CONFIG["from_scratch_patience"]),
                pos_tail_frac=float(acfg["pos_tail_frac"]),
                neg_tail_frac=float(acfg["neg_tail_frac"]),
                margin_scale=float(CONFIG["margin_scale"]),
                group_agg=str(acfg["group_agg"]),
                bce_anchor_weight=float(acfg["bce_anchor_weight"]),
                reg_type=str(s1_cfg["reg_type"]),
                reg_weight=float(s1_cfg["reg_weight"]),
                select_metric=str(CONFIG["select_metric"]),
                select_alpha=float(CONFIG["select_alpha"]),
                n_groups=N_GROUPS,
                return_history=True,
            )
            seed_runs.append({
                "seed": int(seed),
                "val_metric": float(best_val),
                "epochs_ran": int(len(history)),
                "best_epoch": int(meta["best_epoch"]),
                "improved_over_stage1": bool(meta["improved_over_stage1"]),
                "val_scores": score_clip(scorer, data["val"], device),
                "calib_scores": score_clip(scorer, data["calib"], device),
                "test_scores": score_clip(scorer, data["test"], device),
                "seconds": float(time.time() - t0),
            })
        runs_by_lr[float(lr)] = seed_runs
        mean_v = float(np.mean([r["val_metric"] for r in seed_runs]))
        print(f"  [Scratch {name}] lr={lr:<6} val_wFNR={mean_v:.5f} ({sum(r['seconds'] for r in seed_runs):.1f}s)", flush=True)

    lr_means = {lr: float(np.mean([r["val_metric"] for r in rs])) for lr, rs in runs_by_lr.items()}
    best_lr = min(lr_means, key=lr_means.get)
    best_runs = runs_by_lr[best_lr]
    sel = {
        "selected_lr": float(best_lr),
        "best_lr_mean_val_metric": float(lr_means[best_lr]),
        "lr_mean_val_metric": [{"lr": float(lr), "mean_val_metric": float(lr_means[lr])} for lr in FS_LRS],
        "best_epoch_per_seed": [int(r["best_epoch"]) for r in best_runs],
        "epochs_per_seed": [int(r["epochs_ran"]) for r in best_runs],
    }
    return best_runs, sel


def evaluate_model(
    name: str,
    runs: list[dict[str, Any]],
    selection: dict[str, Any],
    data: dict[str, Any],
    ref_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    val_labels = np.asarray(data["val"]["labels"]).astype(bool)
    calib_labels = np.asarray(data["calib"]["labels"]).astype(bool)
    calib_groups = np.asarray(data["calib"]["groups"], dtype=np.int64)
    calib_ids = data["calib"]["ids"]
    test_labels = np.asarray(data["test"]["labels"]).astype(bool)
    test_groups = np.asarray(data["test"]["groups"], dtype=np.int64)
    test_ids = data["test"]["ids"]

    seed_records = []
    for r in runs:
        acc_thr, _ = best_accuracy_threshold(r["val_scores"], val_labels)
        t_acc = float(((np.asarray(r["test_scores"]) > float(acc_thr)) == test_labels).mean())
        g_aucs = [
            float(roc_auc_score(test_labels[test_groups == g], r["test_scores"][test_groups == g]))
            for g in range(N_GROUPS)
        ]
        g_paucs = [
            float(partial_auc_low_fpr(r["test_scores"][test_groups == g], test_labels[test_groups == g], max_fpr=PAUC_MAX_FPR))
            for g in range(N_GROUPS)
        ]
        op_real, oq_real, o_thr = oracle_equal_p_fnr(r["test_scores"], test_labels, test_groups, ORACLE_TARGET_P, N_GROUPS)

        by_alpha = {}
        for alpha in ALPHA_GRID:
            thr, _ = calibrate_stratified(
                r["calib_scores"], calib_labels, calib_groups, alpha, N_GROUPS, level=LEVEL, delta=DELTA
            )
            wfpr = float(worst_group_fpr(r["test_scores"], thr, test_labels, test_groups, N_GROUPS))
            wfnr = float(worst_group_fnr(r["test_scores"], thr, test_labels, test_groups, N_GROUPS))
            per_g_fnr = []
            for g in range(N_GROUPS):
                m = test_groups == g
                pred = np.asarray(r["test_scores"][m], dtype=np.float64) > float(thr)
                per_g_fnr.append(float(pred[~test_labels[m]].mean()))
            by_alpha[f"alpha={alpha}"] = {
                "threshold": float(thr),
                "worst_fpr": wfpr,
                "worst_fnr": wfnr,
                "worst_p_plus_q": float(wfpr + wfnr),
                "per_group_fnr": per_g_fnr,
            }

        seed_records.append({
            "seed": int(r["seed"]),
            "accuracy": t_acc,
            "g0_auc": g_aucs[0],
            "worst_auc": min(g_aucs),
            "g0_pauc_low_fpr": g_paucs[0],
            "worst_pauc_low_fpr": min(g_paucs),
            "per_group_pauc": g_paucs,
            "oracle_p": op_real,
            "oracle_fnr": oq_real,
            "oracle_threshold": o_thr,
            "by_alpha": by_alpha,
        })

    p5_fnrs = [sr["by_alpha"][f"alpha={PRIMARY_ALPHA}"]["worst_fnr"] for sr in seed_records]
    rep_idx = int(np.argmin([abs(v - float(np.mean(p5_fnrs))) for v in p5_fnrs]))

    alphas_out: dict[str, Any] = {}
    for alpha in ALPHA_GRID:
        akey = f"alpha={alpha}"
        entry: dict[str, Any] = {}
        for mkey in ["worst_fpr", "worst_fnr", "worst_p_plus_q"]:
            vals = [sr["by_alpha"][akey][mkey] for sr in seed_records]
            m_val, s_val = mean_std(vals)
            entry[f"{mkey}_mean"] = m_val
            entry[f"{mkey}_std"] = s_val
            entry[f"{mkey}_per_seed"] = vals
        entry["per_group_fnr_mean"] = [
            float(np.mean([sr["by_alpha"][akey]["per_group_fnr"][g] for sr in seed_records]))
            for g in range(N_GROUPS)
        ]

        if ref_runs is not None:
            ref_wfnrs = []
            for rr in ref_runs:
                rthr, _ = calibrate_stratified(rr["calib_scores"], calib_labels, calib_groups, alpha, N_GROUPS, level=LEVEL, delta=DELTA)
                ref_wfnrs.append(float(worst_group_fnr(rr["test_scores"], rthr, test_labels, test_groups, N_GROUPS)))
            entry["mean_diff_vs_stage1_worst_fnr"] = float(entry["worst_fnr_mean"] - float(np.mean(ref_wfnrs)))
            entry["per_seed_diff_vs_stage1_worst_fnr"] = [
                float(entry["worst_fnr_per_seed"][i] - ref_wfnrs[i]) for i in range(len(SEEDS))
            ]
            rep_run = runs[rep_idx]
            ref_run = ref_runs[rep_idx]
            entry["paired_vs_stage1_deployable"] = bootstrap_paired_worst_fnr_diff(
                rep_run["calib_scores"], ref_run["calib_scores"],
                calib_labels, calib_groups, calib_ids,
                rep_run["test_scores"], ref_run["test_scores"],
                test_labels, test_groups, test_ids,
                alpha=alpha, n_groups=N_GROUPS, level=LEVEL,
                n_boot=N_BOOT_PAIRED, seed=700, delta=DELTA,
            )
            entry["paired_seed"] = int(rep_run["seed"])
        alphas_out[akey] = entry

    summary_scalar: dict[str, Any] = {}
    for mkey in ["accuracy", "g0_auc", "worst_auc", "g0_pauc_low_fpr", "worst_pauc_low_fpr", "oracle_p", "oracle_fnr"]:
        vals = [sr[mkey] for sr in seed_records]
        m_val, s_val = mean_std(vals)
        summary_scalar[f"{mkey}_mean"] = m_val
        summary_scalar[f"{mkey}_std"] = s_val
        summary_scalar[f"{mkey}_per_seed"] = vals

    oracle_paired = None
    if ref_runs is not None:
        ref_oracle_qs = [oracle_equal_p_fnr(rr["test_scores"], test_labels, test_groups, ORACLE_TARGET_P, N_GROUPS)[1] for rr in ref_runs]
        ref_paucs = [float(partial_auc_low_fpr(rr["test_scores"][test_groups == 0], test_labels[test_groups == 0], max_fpr=PAUC_MAX_FPR)) for rr in ref_runs]
        summary_scalar["mean_diff_vs_stage1_oracle_fnr"] = float(summary_scalar["oracle_fnr_mean"] - float(np.mean(ref_oracle_qs)))
        summary_scalar["mean_diff_vs_stage1_g0_pauc"] = float(summary_scalar["g0_pauc_low_fpr_mean"] - float(np.mean(ref_paucs)))
        oracle_paired = paired_oracle_and_pauc_bootstrap(
            runs[rep_idx]["test_scores"], ref_runs[rep_idx]["test_scores"],
            test_labels, test_groups, test_ids,
            target_p=ORACLE_TARGET_P, max_fpr=PAUC_MAX_FPR, n_groups=N_GROUPS,
            n_boot=N_BOOT_PAIRED, seed=800,
        )

    out = {
        "name": name,
        "selection": selection,
        "representative_seed": int(runs[rep_idx]["seed"]),
        "alphas": alphas_out,
        "ranking_and_oracle": summary_scalar,
    }
    if oracle_paired is not None:
        out["paired_vs_stage1_oracle_and_pauc"] = oracle_paired
    return out


def plot_results(results: dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    models = results["models"]
    scratch_models = results["from_scratch_models"]
    diag_curves = results["stage2_overfit_diagnostic"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=200)

    # 左图: 两阶段热启动微调逐轮曲线 (训练尾部损失下降 vs 验证集最坏组漏放率单调恶化)
    ax = axes[0]
    ax2 = ax.twinx()
    colors = ["#C84B31", "#E76F51", "#2A9D8F"]
    for ci, item in enumerate(diag_curves):
        eps = [0] + [h["epoch"] for h in item["history"]]
        vals = [item["init_val_metric"] * 100] + [h["val_metric"] * 100 for h in item["history"]]
        l_eps = [h["epoch"] for h in item["history"]]
        losses = [h["train_loss"] for h in item["history"]]
        lr_lbl = f"学习率 {item['lr']}"
        ax.plot(eps, vals, "-o", color=colors[ci], linewidth=1.8, markersize=4, label=f"验证最坏组漏放率（{lr_lbl}，左轴）")
        ax2.plot(l_eps, losses, "--", color=colors[ci], linewidth=1.3, alpha=0.75, label=f"训练尾部排序损失（{lr_lbl}，右轴）")
    ax.axhline(diag_curves[0]["init_val_metric"] * 100, color="#333333", linestyle=":", linewidth=1.0, label="第一阶段起点基线")
    ax.set_title("两阶段热启动微调逐轮诊断：训练尾部损失与验证集最坏组漏放率轨迹", fontsize=10.5)
    ax.set_xlabel("第二阶段微调轮次", fontsize=9.5)
    ax.set_ylabel("验证集最坏组漏放率（%，越低越好）", fontsize=9.5, color="#8A2B17")
    ax2.set_ylabel("训练集尾部排序总损失（越低越好）", fontsize=9.5, color="#444444")
    ax.grid(True, linestyle=":", alpha=0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5)

    # 右图: 从零训练尾部排序+交叉熵锚点 vs 纯交叉熵基线 (可部署保形5% + 同等5%理想对照)
    ax = axes[1]
    order = [
        ("stage1_r8_none", models, "纯交叉熵\n秩8基线"),
        ("scratch_tail_r8_f15_mean_anc0.2", scratch_models, "从零 秩8\n尾15% 均匀"),
        ("scratch_tail_r8_f25_mean_anc0.2", scratch_models, "从零 秩8\n尾25% 均匀"),
        ("scratch_tail_r8_f15_max_anc0.2", scratch_models, "从零 秩8\n最坏组加重"),
        ("scratch_tail_r8_f15_mean_anc0.0", scratch_models, "从零 秩8\n无锚点"),
        ("stage1_r32_nuc1e-4", models, "纯交叉熵\n秩32基线"),
        ("scratch_tail_r32_f15_mean_anc0.2", scratch_models, "从零 秩32\n尾15% 均匀"),
        ("scratch_tail_r32_f15_max_anc0.2", scratch_models, "从零 秩32\n最坏组加重"),
    ]
    x = np.arange(len(order))
    w = 0.38
    dep_fnr = [src[m]["alphas"]["alpha=0.05"]["worst_fnr_mean"] * 100 for m, src, _ in order]
    dep_std = [src[m]["alphas"]["alpha=0.05"]["worst_fnr_std"] * 100 for m, src, _ in order]
    ora_fnr = [src[m]["ranking_and_oracle"]["oracle_fnr_mean"] * 100 for m, src, _ in order]
    ora_std = [src[m]["ranking_and_oracle"]["oracle_fnr_std"] * 100 for m, src, _ in order]

    b1 = ax.bar(x - w / 2, dep_fnr, width=w, yerr=dep_std, capsize=3, color="#2A6F97", alpha=0.9, label="可部署保形校准（名义误伤率上限 5%）")
    b2 = ax.bar(x + w / 2, ora_fnr, width=w, yerr=ora_std, capsize=3, color="#E76F51", alpha=0.88, label="拉齐同等实测误伤率 5%（理想对照）")
    ax.axhline(dep_fnr[0], color="#2A6F97", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.axhline(ora_fnr[0], color="#E76F51", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("从零尾部排序训练 vs 纯交叉熵基线：双口径最坏组漏放率（越低越好）", fontsize=10.5)
    ax.set_ylabel("测试集最坏组漏放率（%，越低越好）", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in order], fontsize=8.0)
    y1_min = max(0.0, min(dep_fnr + ora_fnr) - 10.0)
    y1_max = min(105.0, max(dep_fnr + ora_fnr) + 6.0)
    ax.set_ylim(y1_min, y1_max)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.3)
    for bar, val, err in zip(b1, dep_fnr, dep_std):
        ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.3, color="#184E77")
    for bar, val, err in zip(b2, ora_fnr, ora_std):
        ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.3, color="#9B3B22")

    bb_tag = "（大尺寸 768 维骨干）" if BACKBONE == "vit_l14" else ""
    fig.suptitle(f"局部尾部排序优化双路径验证：热启动微调诊断与从零训练对照{bb_tag}", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)

def main() -> None:
    t_all = time.time()
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Level: {LEVEL} | Delta: {DELTA}", flush=True)
    data = load_data()
    print(f"Data loaded in {data['load_seconds']:.1f}s | overlap={data['split_overlap']}", flush=True)

    s1_runs_map: dict[str, list[dict[str, Any]]] = {}
    s1_cfg_map: dict[str, dict[str, Any]] = {}
    models_out: dict[str, Any] = {}

    print("\n=== STAGE 1: 普通交叉熵基线打底 ===", flush=True)
    for bcfg in CONFIG["stage1_baselines"]:
        runs, sel = train_stage1_baseline(bcfg, data, device)
        s1_runs_map[bcfg["name"]] = runs
        s1_cfg_map[bcfg["name"]] = bcfg
        models_out[bcfg["name"]] = evaluate_model(bcfg["name"], runs, sel, data, ref_runs=None)

    print("\n=== STAGE 2: 低误伤率尾部成对排序微调 (热启动) ===", flush=True)
    for acfg in CONFIG["stage2_arms"]:
        ref_name = acfg["stage1_ref"]
        runs, sel = train_stage2_arm(acfg, s1_cfg_map[ref_name], s1_runs_map[ref_name], data, device)
        models_out[acfg["name"]] = evaluate_model(acfg["name"], runs, sel, data, ref_runs=s1_runs_map[ref_name])

    # 热启动逐轮过拟合诊断 (r8 seed0, 15 轮不早停, 记录 3 档学习率)
    diag_curves = []
    s1_r8_seed0 = s1_runs_map["stage1_r8_none"][0]["scorer"]
    for dlr in S2_LRS:
        _, _, dhist, dmeta = finetune_tail_ranking(
            s1_r8_seed0, data["train_proper"], data["val"],
            lr=dlr, seed=0, device=device,
            batch_size=int(CONFIG["batch_size"]), max_epochs=15, patience=15,
            pos_tail_frac=0.15, neg_tail_frac=0.15, margin_scale=float(CONFIG["margin_scale"]),
            group_agg="mean", bce_anchor_weight=0.2, reg_type="none", reg_weight=0.0,
            select_metric=str(CONFIG["select_metric"]), select_alpha=float(CONFIG["select_alpha"]),
            n_groups=N_GROUPS, return_history=True,
        )
        diag_curves.append({"lr": float(dlr), "init_val_metric": float(dmeta["init_val_metric"]), "history": dhist})

    print("\n=== FROM SCRATCH: 从零初始化尾部排序 + 交叉熵锚点对照 ===", flush=True)
    scratch_out: dict[str, Any] = {}
    for acfg in CONFIG["stage2_arms"]:
        ref_name = acfg["stage1_ref"]
        sname = f"scratch_{acfg['name']}"
        runs, sel = train_from_scratch_tail_arm(acfg, s1_cfg_map[ref_name], data, device)
        scratch_out[sname] = evaluate_model(sname, runs, sel, data, ref_runs=s1_runs_map[ref_name])

    results = {
        "experiment": CONFIG["experiment"],
        "description": CONFIG["description"],
        "protocol": {
            "device": str(device),
            "calibration_level": LEVEL,
            "calibration_delta": DELTA,
            "alpha_grid": ALPHA_GRID,
            "oracle_target_p": ORACLE_TARGET_P,
            "pauc_max_fpr": PAUC_MAX_FPR,
            "seeds": SEEDS,
            "stage1_learning_rates": S1_LRS,
            "stage2_learning_rates": S2_LRS,
            "from_scratch_learning_rates": FS_LRS,
            "margin_scale": float(CONFIG["margin_scale"]),
            "n_boot_paired": N_BOOT_PAIRED,
            "split_overlap": data["split_overlap"],
            "feasibility_crc": alpha_feasibility(data["calib"]["labels"], data["calib"]["groups"], N_GROUPS, level=LEVEL, delta=DELTA),
        },
        "models": models_out,
        "from_scratch_models": scratch_out,
        "stage2_overfit_diagnostic": diag_curves,
        "total_seconds": float(time.time() - t_all),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(json_safe(results), ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(results, OUT_PNG)

    print(f"\nDone in {results['total_seconds']:.1f}s -> {OUT_JSON} & {OUT_PNG}", flush=True)
    print("\n=== 从零尾部排序训练 vs 纯交叉熵基线汇总 (alpha=0.05 & Oracle p=5% & 组0左端pAUC[0,10%]) ===", flush=True)
    rows = [(b["name"], models_out[b["name"]]) for b in CONFIG["stage1_baselines"]] + [
        (f"scratch_{a['name']}", scratch_out[f"scratch_{a['name']}"]) for a in CONFIG["stage2_arms"]
    ]
    for mname, m in rows:
        p5 = m["alphas"]["alpha=0.05"]
        ro = m["ranking_and_oracle"]
        diff_s = ""
        if "paired_vs_stage1_deployable" in p5:
            dd = p5["paired_vs_stage1_deployable"]
            do = m["paired_vs_stage1_oracle_and_pauc"]["oracle_equal_p_fnr"]
            dp = m["paired_vs_stage1_oracle_and_pauc"]["g0_pauc_low_fpr"]
            diff_s = (
                f" | dDep={p5['mean_diff_vs_stage1_worst_fnr']:+.4f}(rep={dd['diff_point']:+.4f},CI[{dd['ci95'][0]:+.4f},{dd['ci95'][1]:+.4f}],p={dd['p_value']:.3f})"
                f" | dOra={ro['mean_diff_vs_stage1_oracle_fnr']:+.4f}(rep={do['diff_point']:+.4f},CI[{do['ci95'][0]:+.4f},{do['ci95'][1]:+.4f}],p={do['p_value']:.3f})"
                f" | dpAUC={ro['mean_diff_vs_stage1_g0_pauc']:+.4f}(p={dp['p_value']:.3f})"
            )
        print(
            f"{mname:<34} | depFPR={p5['worst_fpr_mean']:.4f} depFNR={p5['worst_fnr_mean']:.4f}±{p5['worst_fnr_std']:.4f} "
            f"| oraFNR={ro['oracle_fnr_mean']:.4f}±{ro['oracle_fnr_std']:.4f} | g0pAUC={ro['g0_pauc_low_fpr_mean']:.4f} g0AUC={ro['g0_auc_mean']:.4f}{diff_s}",
            flush=True,
        )


if __name__ == "__main__":
    main()
