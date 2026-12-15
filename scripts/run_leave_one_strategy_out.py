"""留一造假策略四折泛化实验 (L1 泛化: 跨未见策略).

协议:
* 全局按 S2 掩码切 train_proper / calib (零泄漏断言 verify_disjoint_split.is_disjoint)。
* 每折 held_out_gid in {0,1,2,3}: 留出该造假策略完全不参与训练 / 选模 / 校准;
  其余 3 组 seen 重映射为 0,1,2 (G_train=3)。
  fold_train = train_proper[seen], fold_calib = calib[seen],
  fold_val = val[seen] (仅选模/早停), fold_test_unseen = test[held_out],
  fold_test_seen = test[seen] (组内最坏组对照)。
* 每折断言 fold_train 与 fold_calib 零重叠、fold_train 与 fold_test_unseen
  配文和图像交集均为 0。
* 模型 (每折, 3 seeds): r0_cosine / linear_probe / lowrank_erm_r8_none /
  lowrank_erm_r32_nuclear_1e-4 / lowrank_group_dro_r8_none。
  低秩模型在 learning_rates=[0.01, 0.003, 0.001] 上按 fold_val 跨 3 seed 均值
  选 best_lr, 再在 fold_calib 上用 level="crc", delta=0.05, n_groups=3 校准
  单阈值; linear_probe 在 fold_val 上扫 C in [0.01, 0.1, 1.0, 10.0]。
* 评估 alpha_grid=[0.02, 0.05, 0.10]: 未见策略上实测 FPR/FNR/p+q (跨 seed 均值
  与标准差)、常规 val 最优准确率阈值准确率、unseen AUC; 可见三组最坏组
  FPR/FNR; 代表 seed 的配文聚类 bootstrap 95% CI 与对 r0_cosine 的配对差值检验。
* 跨未见策略与校准集不具备可交换性, 无 conformal 保形保证; 仅如实报实测操作点
  迁移表现, 并与 s3_reg_arms.json 四组全训练 (组内最坏组) 对照。

运行: .venv\\Scripts\\python.exe scripts/run_leave_one_strategy_out.py
"""

from __future__ import annotations

import functools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import calibration as _calibration
from src.calibration import alpha_feasibility, calibrate_stratified
from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold
from src.stats import (
    bootstrap_accuracy,
    clustered_paired_accuracy_test,
    worst_group_fnr,
    worst_group_fpr,
)
from src.training import score_clip, train_lowrank_bilinear, train_lowrank_group_dro

CONFIG = json.loads((ROOT / "configs" / "exp_leave_one_strategy_out.json").read_text(encoding="utf-8"))
OUT_JSON = ROOT / CONFIG["output_json"]
OUT_PNG = ROOT / CONFIG["output_png"]
N_GROUPS_SOURCE = int(CONFIG["n_groups_source"])
N_GROUPS_TRAIN = int(CONFIG["n_groups_train"])
LEVEL = str(CONFIG["calibration_level"])
DELTA = float(CONFIG["calibration_delta"])
ALPHA_GRID = [float(a) for a in CONFIG["alpha_grid"]]
BOOT_ALPHA = float(CONFIG["bootstrap_alpha"])
SEEDS = [int(s) for s in CONFIG["seeds"]]
LRS = [float(x) for x in CONFIG["learning_rates"]]
N_BOOT_CI_PAIRED = int(CONFIG["n_boot_ci_paired"])
N_BOOT_ACC = int(CONFIG["n_boot_acc"])

# CRC 的阶数 k 只取决于 (组内真配对数 n, alpha, delta/G), 与分数取值无关;
# bootstrap 重采样会反复调用, 缓存纯函数可降低开销 (仅运行时替换, 不改 src 文件)。
_uncached_crc_index = _calibration._crc_index


@functools.lru_cache(maxsize=16384)
def _cached_crc_index(n, alpha, delta_g):
    return _uncached_crc_index(n, alpha, delta_g)


_calibration._crc_index = _cached_crc_index


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def json_safe(value: Any) -> Any:
    """递归转换 numpy 标量, 非有限浮点转字符串, 保证严格 JSON。"""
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


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def clip_overlap(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    caption_overlap = len(set(np.asarray(a["ids"]).tolist()) & set(np.asarray(b["ids"]).tolist()))
    image_overlap = len(set(np.asarray(a["image_ids"]).tolist()) & set(np.asarray(b["image_ids"]).tolist()))
    return {
        "caption_overlap": int(caption_overlap),
        "image_overlap": int(image_overlap),
        "is_disjoint": bool(caption_overlap == 0 and image_overlap == 0),
    }


def unseen_rates(scores, threshold, labels):
    """未见策略为单组: 直接返回 (FPR, FNR)。"""
    pred = np.asarray(scores, dtype=np.float64) > float(threshold)
    labels = np.asarray(labels).astype(bool)
    fpr = float((~pred[labels]).mean()) if labels.any() else float("nan")
    fnr = float(pred[~labels].mean()) if (~labels).any() else float("nan")
    return fpr, fnr


def _clone_clip(clip: dict[str, Any]) -> dict[str, Any]:
    return {key: (np.array(value, copy=True) if isinstance(value, np.ndarray) else value) for key, value in clip.items()}


# ---------------------------------------------------------------------------
# 数据加载与留一折划分
# ---------------------------------------------------------------------------
def load_data() -> dict[str, Any]:
    start = time.time()
    train = build_clip_split("train")
    val = build_clip_split("val")
    test = build_clip_split("test")
    mask_path = ROOT / CONFIG["calib_mask_path"]
    calib_mask = np.asarray(np.load(mask_path)).astype(bool)
    if len(calib_mask) != len(train["labels"]):
        raise ValueError(f"calib 掩码长度与 train 不一致: {len(calib_mask)} vs {len(train['labels'])}")
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    split_overlap = verify_disjoint_split(train_proper, calib)
    assert split_overlap["is_disjoint"] is True, f"train_proper 与 calib 存在泄漏: {split_overlap}"
    return {
        "train_proper": train_proper,
        "calib": calib,
        "val": val,
        "test": test,
        "calib_mask": calib_mask,
        "split_overlap": split_overlap,
        "load_seconds": time.time() - start,
        "sizes": {
            "train": int(len(train["labels"])),
            "train_proper": int(len(train_proper["labels"])),
            "calib": int(len(calib["labels"])),
            "select_val": int(len(val["labels"])),
            "test": int(len(test["labels"])),
            "test_unique_captions": int(len(np.unique(test["ids"]))),
            "calib_mask_sum": int(calib_mask.sum()),
        },
    }


def _remap_groups(clip: dict[str, Any], mapping: dict[int, int]) -> dict[str, Any]:
    out = _clone_clip(clip)
    groups = np.asarray(clip["groups"], dtype=np.int64)
    out["groups"] = np.array([mapping[int(g)] for g in groups], dtype=np.int64)
    return out


def build_fold(global_data: dict[str, Any], held_out_gid: int) -> dict[str, Any]:
    seen_gids = [g for g in range(N_GROUPS_SOURCE) if g != held_out_gid]
    mapping = {int(g): i for i, g in enumerate(seen_gids)}

    def seen_clip(clip: dict[str, Any]) -> dict[str, Any]:
        mask = np.isin(np.asarray(clip["groups"]), seen_gids)
        return _remap_groups(subset_clip(clip, mask), mapping)

    fold_train = seen_clip(global_data["train_proper"])
    fold_calib = seen_clip(global_data["calib"])
    fold_val = seen_clip(global_data["val"])
    fold_test_seen = seen_clip(global_data["test"])

    test = global_data["test"]
    unseen_mask = np.asarray(test["groups"]) == held_out_gid
    fold_test_unseen = _clone_clip(subset_clip(test, unseen_mask))
    fold_test_unseen["groups"] = np.zeros(len(fold_test_unseen["labels"]), dtype=np.int64)

    # --- 零泄漏断言 ---
    train_calib = verify_disjoint_split(fold_train, fold_calib)
    assert train_calib["is_disjoint"] is True, (
        f"fold {held_out_gid} 内 fold_train 与 fold_calib 泄漏: {train_calib}"
    )
    train_unseen = clip_overlap(fold_train, fold_test_unseen)
    assert train_unseen["caption_overlap"] == 0 and train_unseen["image_overlap"] == 0, (
        f"fold {held_out_gid} 内 fold_train 与 fold_test_unseen 泄漏: {train_unseen}"
    )
    train_val = clip_overlap(fold_train, fold_val)
    assert train_val["is_disjoint"] is True, f"fold {held_out_gid} 内 fold_train 与 fold_val 泄漏: {train_val}"
    train_seen_test = clip_overlap(fold_train, fold_test_seen)
    assert train_seen_test["is_disjoint"] is True, (
        f"fold {held_out_gid} 内 fold_train 与 fold_test_seen 泄漏: {train_seen_test}"
    )
    calib_unseen = clip_overlap(fold_calib, fold_test_unseen)
    assert calib_unseen["is_disjoint"] is True, (
        f"fold {held_out_gid} 内 fold_calib 与 fold_test_unseen 泄漏: {calib_unseen}"
    )

    # --- 规模断言 (与任务协议一致) ---
    assert len(fold_test_unseen["labels"]) == 1816, len(fold_test_unseen["labels"])
    assert len(np.unique(fold_test_unseen["ids"])) == 908, len(np.unique(fold_test_unseen["ids"]))
    assert len(fold_calib["labels"]) == 5328, len(fold_calib["labels"])
    calib_rows_per_group = [int((fold_calib["groups"] == g).sum()) for g in range(N_GROUPS_TRAIN)]
    calib_true_per_group = [
        int(((fold_calib["labels"]) & (fold_calib["groups"] == g)).sum()) for g in range(N_GROUPS_TRAIN)
    ]
    assert calib_rows_per_group == [1776, 1776, 1776], calib_rows_per_group
    assert calib_true_per_group == [888, 888, 888], calib_true_per_group
    assert len(fold_train["labels"]) == 47976, len(fold_train["labels"])
    assert len(fold_val["labels"]) == 5268, len(fold_val["labels"])
    assert len(fold_test_seen["labels"]) == 5448, len(fold_test_seen["labels"])

    # 留出组已彻底不在 seen 子集中: 核对 seen 三组总行数与源数据一致。
    assert len(fold_train["labels"]) == int(
        np.isin(global_data["train_proper"]["groups"], seen_gids).sum()
    )
    assert len(fold_val["labels"]) == int(np.isin(global_data["val"]["groups"], seen_gids).sum())
    assert len(fold_test_seen["labels"]) == int(np.isin(test["groups"], seen_gids).sum())

    feasibility = alpha_feasibility(
        fold_calib["labels"], fold_calib["groups"], N_GROUPS_TRAIN, level=LEVEL, delta=DELTA
    )
    return {
        "held_out_gid": int(held_out_gid),
        "held_out_strategy": STRATEGY_NAMES[int(held_out_gid)],
        "seen_gids": [int(g) for g in seen_gids],
        "group_remap": {str(k): int(v) for k, v in mapping.items()},
        "train": fold_train,
        "calib": fold_calib,
        "val": fold_val,
        "test_unseen": fold_test_unseen,
        "test_seen": fold_test_seen,
        "sizes": {
            "fold_train": int(len(fold_train["labels"])),
            "fold_calib": int(len(fold_calib["labels"])),
            "fold_val": int(len(fold_val["labels"])),
            "fold_test_unseen": int(len(fold_test_unseen["labels"])),
            "fold_test_seen": int(len(fold_test_seen["labels"])),
            "unseen_unique_captions": int(len(np.unique(fold_test_unseen["ids"]))),
            "seen_unique_captions": int(len(np.unique(fold_test_seen["ids"]))),
            "fold_train_per_group": [int((fold_train["groups"] == g).sum()) for g in range(N_GROUPS_TRAIN)],
            "fold_train_true_per_group": [
                int(((fold_train["labels"]) & (fold_train["groups"] == g)).sum()) for g in range(N_GROUPS_TRAIN)
            ],
            "fold_val_per_group": [int((fold_val["groups"] == g).sum()) for g in range(N_GROUPS_TRAIN)],
            "fold_test_seen_per_group": [int((fold_test_seen["groups"] == g).sum()) for g in range(N_GROUPS_TRAIN)],
            "calib_rows_per_group": calib_rows_per_group,
            "calib_true_per_group": calib_true_per_group,
            "unseen_true_pairs": int(np.asarray(fold_test_unseen["labels"]).sum()),
            "unseen_false_pairs": int((~np.asarray(fold_test_unseen["labels"]).astype(bool)).sum()),
        },
        "leakage_checks": {
            "fold_train_vs_fold_calib": train_calib,
            "fold_train_vs_fold_test_unseen": train_unseen,
            "fold_train_vs_fold_val": train_val,
            "fold_train_vs_fold_test_seen": train_seen_test,
            "fold_calib_vs_fold_test_unseen": calib_unseen,
            "note": "held_out_gid 整组被排除在 fold_train/fold_calib/fold_val 之外, 未参与任何训练、选模、校准步骤。",
        },
        "calib_true_per_group": calib_true_per_group,
        "feasibility_crc": feasibility,
    }


# ---------------------------------------------------------------------------
# 模型训练与打分
# ---------------------------------------------------------------------------
def run_cosine(fold: dict[str, Any]) -> list[dict[str, Any]]:
    def scores(clip):
        fi = np.asarray(clip["image_features"], dtype=np.float64)
        ft = np.asarray(clip["text_features"], dtype=np.float64)
        return (fi * ft).sum(axis=1)

    base = {
        "val_scores": scores(fold["val"]),
        "calib_scores": scores(fold["calib"]),
        "unseen_scores": scores(fold["test_unseen"]),
        "seen_scores": scores(fold["test_seen"]),
    }
    return [dict(base, seed=int(seed)) for seed in SEEDS]


def build_linear_features(clip: dict[str, Any]) -> np.ndarray:
    fi = np.asarray(clip["image_features"], dtype=np.float32)
    ft = np.asarray(clip["text_features"], dtype=np.float32)
    return np.concatenate([fi, ft, fi * ft], axis=1)


def run_linear_probe(model_cfg: dict[str, Any], fold: dict[str, Any]):
    lp_cfg = CONFIG["linear_probe"]
    C_grid = [float(c) for c in lp_cfg["C_grid"]]
    max_iter = int(lp_cfg["max_iter"])
    sel_alpha = float(lp_cfg["selection_alpha"])
    sel_level = str(lp_cfg.get("selection_level", "alpha"))
    train_labels = np.asarray(fold["train"]["labels"]).astype(bool)
    val_labels = np.asarray(fold["val"]["labels"]).astype(bool)
    val_groups = np.asarray(fold["val"]["groups"], dtype=np.int64)

    train_x = build_linear_features(fold["train"])
    scaler = StandardScaler().fit(train_x)
    train_xs = scaler.transform(train_x)
    del train_x
    val_xs = scaler.transform(build_linear_features(fold["val"]))
    calib_xs = scaler.transform(build_linear_features(fold["calib"]))
    unseen_xs = scaler.transform(build_linear_features(fold["test_unseen"]))
    seen_xs = scaler.transform(build_linear_features(fold["test_seen"]))

    c_records = []
    best = None
    for strength in C_grid:
        fit_start = time.time()
        clf = LogisticRegression(C=strength, max_iter=max_iter)
        clf.fit(train_xs, train_labels)
        val_scores = np.asarray(clf.decision_function(val_xs), dtype=np.float64)
        thr_val, _ = calibrate_stratified(
            val_scores, val_labels, val_groups, sel_alpha, N_GROUPS_TRAIN, level=sel_level
        )
        val_metric = float(worst_group_fnr(val_scores, thr_val, val_labels, val_groups, N_GROUPS_TRAIN))
        acc_thr_val, val_acc = best_accuracy_threshold(val_scores, val_labels)
        record = {
            "C": float(strength),
            "val_worst_group_fnr_at_select_alpha": val_metric,
            "val_worst_group_fnr_threshold": float(thr_val),
            "val_accuracy": float(val_acc),
            "val_accuracy_threshold": float(acc_thr_val),
            "fit_seconds": float(time.time() - fit_start),
        }
        c_records.append(record)
        print(
            f"    [linear_probe] C={strength} val_worst_group_fnr={val_metric:.5f} "
            f"val_acc={val_acc:.4f} ({record['fit_seconds']:.1f}s)",
            flush=True,
        )
        if best is None or val_metric < best["val_metric"] - 1e-12:
            best = {
                "C": float(strength),
                "clf": clf,
                "val_scores": val_scores,
                "val_metric": val_metric,
                "val_accuracy": float(val_acc),
            }

    clf = best["clf"]
    base_run = {
        "val_scores": np.asarray(best["val_scores"], dtype=np.float64),
        "calib_scores": np.asarray(clf.decision_function(calib_xs), dtype=np.float64),
        "unseen_scores": np.asarray(clf.decision_function(unseen_xs), dtype=np.float64),
        "seen_scores": np.asarray(clf.decision_function(seen_xs), dtype=np.float64),
    }
    runs = [dict(base_run, seed=int(seed)) for seed in SEEDS]
    selection = {
        "how": "在 fold_val 上扫 C, 选 worst_group_fnr 最小者 (与低秩 select_metric 对齐); 逻辑回归为确定性基线, 3 个种子重复同一拟合",
        "selected_C": best["C"],
        "selected_val_worst_group_fnr": float(best["val_metric"]),
        "selected_val_accuracy": float(best["val_accuracy"]),
        "selection_metric": str(lp_cfg.get("selection_metric", "worst_group_fnr")),
        "selection_alpha": sel_alpha,
        "selection_level": sel_level,
        "feature_dim": int(train_xs.shape[1]),
        "C_grid": C_grid,
        "C_records": c_records,
        "deterministic": True,
    }
    return runs, selection


def _train_one_lowrank(model_cfg: dict[str, Any], fold: dict[str, Any], lr: float, seed: int, device):
    common = dict(
        batch_size=int(CONFIG["batch_size"]),
        max_epochs=int(CONFIG["max_epochs"]),
        patience=int(CONFIG["patience"]),
        reg_type=str(model_cfg.get("reg_type", "none")),
        reg_weight=float(model_cfg.get("reg_weight", 0.0)),
        select_metric=str(CONFIG["select_metric"]),
        use_logit_head=bool(CONFIG["use_logit_head"]),
        select_alpha=float(CONFIG["select_alpha"]),
        n_groups=N_GROUPS_TRAIN,
        return_history=True,
    )
    rank = int(model_cfg["rank"])
    if model_cfg["type"] == "lowrank_group_dro":
        return train_lowrank_group_dro(
            fold["train"], fold["val"], rank, float(lr), int(seed), device,
            dro_step_size=float(model_cfg.get("dro_step_size", CONFIG.get("dro_step_size", 0.01))),
            **common,
        )
    return train_lowrank_bilinear(fold["train"], fold["val"], rank, float(lr), int(seed), device, **common)


def run_lowrank_model(model_cfg: dict[str, Any], fold: dict[str, Any], device):
    rank = int(model_cfg["rank"])
    name = model_cfg["name"]
    runs_by_lr: dict[float, list[dict[str, Any]]] = {}
    for lr in LRS:
        seed_runs = []
        for seed in SEEDS:
            run_start = time.time()
            scorer, best_val, history = _train_one_lowrank(model_cfg, fold, lr, seed, device)
            run = {
                "seed": int(seed),
                "val_metric": float(best_val),
                "history": history,
                "val_scores": score_clip(scorer, fold["val"], device),
                "calib_scores": score_clip(scorer, fold["calib"], device),
                "unseen_scores": score_clip(scorer, fold["test_unseen"], device),
                "seen_scores": score_clip(scorer, fold["test_seen"], device),
                "seconds": float(time.time() - run_start),
            }
            seed_runs.append(run)
            print(
                f"    [{name}] lr={lr} seed={seed} val_{CONFIG['select_metric']}={best_val:.5f} "
                f"epochs={len(history)} ({run['seconds']:.1f}s)",
                flush=True,
            )
        runs_by_lr[float(lr)] = seed_runs
        mean_metric = float(np.mean([r["val_metric"] for r in seed_runs]))
        print(f"  [{name}] lr={lr} mean_val_{CONFIG['select_metric']}={mean_metric:.5f}", flush=True)

    lr_mean = {
        lr: float(np.mean([r["val_metric"] for r in runs]))
        for lr, runs in runs_by_lr.items()
    }
    # select_metric = worst_group_fnr, 越小越好。
    best_lr = min(lr_mean, key=lr_mean.get)
    best_runs = runs_by_lr[best_lr]
    print(
        f"[{name}] 选中 best_lr={best_lr} (跨 seed 均值 {lr_mean[best_lr]:.5f}); "
        f"全部 seed 一起按 {LEVEL}/delta={DELTA}/G={N_GROUPS_TRAIN} 校准报数",
        flush=True,
    )

    curves = []
    for run in best_runs:
        history = run["history"]
        last = history[-1] if history else {}
        curve = {
            "seed": int(run["seed"]),
            "epochs_ran": int(len(history)),
            "final_train_loss": float(last.get("train_loss", float("nan"))),
            "best_val_metric": float(run["val_metric"]),
            "final_delta_fro": float(last.get("delta_fro", float("nan"))),
            "final_delta_nuc": float(last.get("delta_nuc", float("nan"))),
        }
        if "group_weights" in last:
            curve["final_group_weights"] = [float(w) for w in last["group_weights"]]
        curves.append(curve)

    selection = {
        "how": "在 learning_rates 上按 fold_val 跨 3 个种子均值选 best_lr (worst_group_fnr 越小越好), 再在 best_lr 下对全部 3 个种子分别在 fold_calib 上校准",
        "method": model_cfg["type"],
        "rank": rank,
        "reg_type": str(model_cfg.get("reg_type", "none")),
        "reg_weight": float(model_cfg.get("reg_weight", 0.0)),
        "use_logit_head": bool(CONFIG["use_logit_head"]),
        "select_metric": str(CONFIG["select_metric"]),
        "select_alpha": float(CONFIG["select_alpha"]),
        "n_groups": N_GROUPS_TRAIN,
        "learning_rates": LRS,
        "lr_mean_val_metric": [
            {"lr": float(lr), "mean_val_metric": float(lr_mean[lr])} for lr in LRS
        ],
        "selected_lr": float(best_lr),
        "best_lr_mean_val_metric": float(lr_mean[best_lr]),
        "val_metric_per_seed_at_best_lr": [float(r["val_metric"]) for r in best_runs],
        "training_curves": curves,
        "deterministic": False,
    }
    if model_cfg["type"] == "lowrank_group_dro":
        selection["dro_step_size"] = float(model_cfg.get("dro_step_size", 0.01))
    return best_runs, selection


# ---------------------------------------------------------------------------
# 配文聚类 bootstrap: 未见策略上的 95% CI 与对 r0_cosine 的配对差值检验
# ---------------------------------------------------------------------------
def _cluster_rows(ids):
    """配文簇 -> 行索引; 若各簇大小一致返回 (matrix, n_clusters, True), 否则列表回退。"""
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


def _bootstrap_summary(diffs):
    values = np.asarray(diffs, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"diff_point": float("nan"), "ci95": [float("nan"), float("nan")], "p_value": float("nan")}
    p_value = 2.0 * min(float(np.mean(values <= 0.0)), float(np.mean(values >= 0.0)))
    p_value = float(min(max(p_value, 0.0), 1.0))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {
        "ci95": [float(lo), float(hi)],
        "p_value": p_value,
        "se_boot": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
        "n_boot_finite": int(values.size),
    }


def bootstrap_unseen_summary(
    calib_scores, calib_labels, calib_groups, calib_ids,
    test_scores, test_labels, test_ids,
    alpha, n_groups_calib, level, delta,
    ref_calib_scores=None, ref_test_scores=None,
    n_boot=1000, seed=0,
):
    """未见策略单组: 同时重采样 calib/test 配文簇 (配对共享), 每次重校准, 返回
    FPR/FNR/p+q 的 95% 置信区间; 传入 ref_* 时同时返回 (本模型 - r0_cosine) 差值检验。
    """
    calib_scores = np.asarray(calib_scores, dtype=np.float64)
    calib_labels = np.asarray(calib_labels).astype(bool)
    calib_groups = np.asarray(calib_groups)
    test_scores = np.asarray(test_scores, dtype=np.float64)
    test_labels = np.asarray(test_labels).astype(bool)

    thr, ks = calibrate_stratified(
        calib_scores, calib_labels, calib_groups, alpha, n_groups_calib, level=level, delta=delta
    )
    fpr, fnr = unseen_rates(test_scores, thr, test_labels)
    out: dict[str, Any] = {
        "threshold": float(thr),
        "per_group_k": [int(k) for k in ks],
        "unseen_fpr": float(fpr),
        "unseen_fnr": float(fnr),
        "unseen_p_plus_q": float(fpr + fnr),
    }

    ref = None
    if ref_calib_scores is not None:
        ref_calib_scores = np.asarray(ref_calib_scores, dtype=np.float64)
        ref_test_scores = np.asarray(ref_test_scores, dtype=np.float64)
        ref_thr, ref_ks = calibrate_stratified(
            ref_calib_scores, calib_labels, calib_groups, alpha, n_groups_calib, level=level, delta=delta
        )
        ref_fpr, ref_fnr = unseen_rates(ref_test_scores, ref_thr, test_labels)
        ref = {
            "threshold": float(ref_thr),
            "per_group_k": [int(k) for k in ref_ks],
            "unseen_fpr": float(ref_fpr),
            "unseen_fnr": float(ref_fnr),
            "unseen_p_plus_q": float(ref_fpr + ref_fnr),
        }

    calib_store, n_calib, calib_uniform = _cluster_rows(calib_ids)
    test_store, n_test, test_uniform = _cluster_rows(test_ids)
    rng = np.random.default_rng(seed)
    n_cols = 6 if ref is not None else 3
    boots = np.full((n_boot, n_cols), np.nan, dtype=np.float64)
    for b in range(n_boot):
        cidx = _resample_rows(calib_store, n_calib, calib_uniform, rng)
        tidx = _resample_rows(test_store, n_test, test_uniform, rng)
        thr_b, _ = calibrate_stratified(
            calib_scores[cidx], calib_labels[cidx], calib_groups[cidx],
            alpha, n_groups_calib, level=level, delta=delta,
        )
        fpr_b, fnr_b = unseen_rates(test_scores[tidx], thr_b, test_labels[tidx])
        boots[b, 0] = fpr_b
        boots[b, 1] = fnr_b
        boots[b, 2] = fpr_b + fnr_b
        if ref is not None:
            ref_thr_b, _ = calibrate_stratified(
                ref_calib_scores[cidx], calib_labels[cidx], calib_groups[cidx],
                alpha, n_groups_calib, level=level, delta=delta,
            )
            ref_fpr_b, ref_fnr_b = unseen_rates(ref_test_scores[tidx], ref_thr_b, test_labels[tidx])
            boots[b, 3] = fpr_b - ref_fpr_b
            boots[b, 4] = fnr_b - ref_fnr_b
            boots[b, 5] = (fpr_b + fnr_b) - (ref_fpr_b + ref_fnr_b)

    def ci(col):
        values = boots[:, col]
        values = values[np.isfinite(values)]
        if values.size == 0:
            return [float("nan"), float("nan")]
        lo, hi = np.percentile(values, [2.5, 97.5])
        return [float(lo), float(hi)]

    out["unseen_fpr_ci95"] = ci(0)
    out["unseen_fnr_ci95"] = ci(1)
    out["unseen_p_plus_q_ci95"] = ci(2)
    out["n_boot"] = int(n_boot)
    if ref is not None:
        def diff_block(col, point):
            summary = _bootstrap_summary(boots[:, col])
            return {
                "diff_point": float(point),
                "ci95": summary["ci95"],
                "p_value": summary["p_value"],
                "se_boot": summary.get("se_boot", float("nan")),
            }

        out["reference_cosine_r0"] = ref
        out["paired_vs_cosine_r0"] = {
            "diff_note": "diff = 本模型 - r0_cosine; 配文聚类配对 bootstrap, 同一次抽样同时重采样 calib/test 配文簇并各自重校准",
            "unseen_fpr": diff_block(3, fpr - ref["unseen_fpr"]),
            "unseen_fnr": diff_block(4, fnr - ref["unseen_fnr"]),
            "unseen_p_plus_q": diff_block(5, (fpr + fnr) - ref["unseen_p_plus_q"]),
        }
    return out


def build_cosine_reference(fold: dict[str, Any], cosine_runs: list[dict[str, Any]]) -> dict[str, Any]:
    val_labels = np.asarray(fold["val"]["labels"]).astype(bool)
    run0 = cosine_runs[0]
    acc_thr, _ = best_accuracy_threshold(run0["val_scores"], val_labels)
    return {
        "calib_scores": run0["calib_scores"],
        "unseen_scores": run0["unseen_scores"],
        "seen_scores": run0["seen_scores"],
        "acc_threshold": float(acc_thr),
    }


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------
METRIC_NAMES = [
    "unseen_fpr",
    "unseen_fnr",
    "unseen_p_plus_q",
    "unseen_accuracy",
    "unseen_auc",
    "seen_worst_fpr",
    "seen_worst_fnr",
    "seen_worst_p_plus_q",
    "seen_accuracy",
]


def evaluate_model_runs(
    model_cfg: dict[str, Any],
    runs: list[dict[str, Any]],
    selection: Any,
    fold: dict[str, Any],
    pair_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    model_name = model_cfg["name"]
    model_type = model_cfg["type"]
    val_labels = np.asarray(fold["val"]["labels"]).astype(bool)
    calib_labels = np.asarray(fold["calib"]["labels"]).astype(bool)
    calib_groups = np.asarray(fold["calib"]["groups"], dtype=np.int64)
    calib_ids = fold["calib"]["ids"]
    unseen_labels = np.asarray(fold["test_unseen"]["labels"]).astype(bool)
    unseen_ids = fold["test_unseen"]["ids"]
    seen_labels = np.asarray(fold["test_seen"]["labels"]).astype(bool)
    seen_groups = np.asarray(fold["test_seen"]["groups"], dtype=np.int64)

    seed_records = []
    for run in runs:
        acc_thr, val_acc = best_accuracy_threshold(run["val_scores"], val_labels)
        unseen_pred = np.asarray(run["unseen_scores"]) > float(acc_thr)
        seen_pred = np.asarray(run["seen_scores"]) > float(acc_thr)
        unseen_acc = float((unseen_pred == unseen_labels).mean())
        seen_acc = float((seen_pred == seen_labels).mean())
        unseen_auc = float(roc_auc_score(unseen_labels, run["unseen_scores"]))
        by_alpha = {}
        for alpha in ALPHA_GRID:
            key = f"alpha={alpha}"
            thr, ks = calibrate_stratified(
                run["calib_scores"], calib_labels, calib_groups,
                alpha, N_GROUPS_TRAIN, level=LEVEL, delta=DELTA,
            )
            fpr, fnr = unseen_rates(run["unseen_scores"], thr, unseen_labels)
            seen_fpr = float(worst_group_fpr(run["seen_scores"], thr, seen_labels, seen_groups, N_GROUPS_TRAIN))
            seen_fnr = float(worst_group_fnr(run["seen_scores"], thr, seen_labels, seen_groups, N_GROUPS_TRAIN))
            by_alpha[key] = {
                "threshold": float(thr),
                "per_group_k": [int(k) for k in ks],
                "unseen_fpr": float(fpr),
                "unseen_fnr": float(fnr),
                "unseen_p_plus_q": float(fpr + fnr),
                "unseen_accuracy": unseen_acc,
                "unseen_auc": unseen_auc,
                "seen_worst_fpr": seen_fpr,
                "seen_worst_fnr": seen_fnr,
                "seen_worst_p_plus_q": float(seen_fpr + seen_fnr),
                "seen_accuracy": seen_acc,
            }
        seed_records.append(
            {
                "seed": int(run["seed"]),
                "val_accuracy_threshold": float(acc_thr),
                "val_accuracy": float(val_acc),
                "unseen_accuracy": unseen_acc,
                "seen_accuracy": seen_acc,
                "unseen_auc": unseen_auc,
                "by_alpha": by_alpha,
            }
        )

    boot_key = f"alpha={BOOT_ALPHA}"
    rep_fnrs = [rec["by_alpha"][boot_key]["unseen_fnr"] for rec in seed_records]
    rep_mean = float(np.mean(rep_fnrs))
    rep_idx = int(np.argmin([abs(v - rep_mean) for v in rep_fnrs]))
    rep_run = runs[rep_idx]
    rep_record = seed_records[rep_idx]
    rep_acc_thr = float(rep_record["val_accuracy_threshold"])

    acc_ci = bootstrap_accuracy(
        rep_run["unseen_scores"], rep_acc_thr, unseen_labels, unseen_ids,
        n_boot=N_BOOT_ACC, seed=0,
    )
    paired_acc = None
    if pair_ref is not None:
        paired_acc = clustered_paired_accuracy_test(
            rep_run["unseen_scores"], rep_acc_thr,
            pair_ref["unseen_scores"], pair_ref["acc_threshold"],
            unseen_labels, unseen_ids, n_boot=N_BOOT_ACC, seed=0,
        )

    result: dict[str, Any] = {
        "model": model_name,
        "type": model_type,
        "description": model_cfg.get("description", ""),
        "deterministic": model_type in ("cosine", "linear_probe"),
        "seed_count": len(runs),
        "seeds": [int(run["seed"]) for run in runs],
        "selection": selection,
        "representative_seed": int(rep_run["seed"]),
        "representative_seed_note": (
            f"alpha={BOOT_ALPHA} 下 unseen_fnr 最接近跨 seed 均值 {rep_mean:.6f} 的 seed; "
            "确定性基线的 3 个种子结果相同, 取 seed=0"
        ),
        "alphas": {},
        "accuracy_protocol": {
            "protocol": "fold_val 最优准确率阈值 (best_accuracy_threshold) -> fold_test_unseen 常规准确率",
            "representative_seed_val_accuracy_threshold": rep_acc_thr,
        },
    }

    for alpha in ALPHA_GRID:
        key = f"alpha={alpha}"
        entry: dict[str, Any] = {
            "calibration_level": LEVEL,
            "calibration_delta": DELTA,
            "n_groups": N_GROUPS_TRAIN,
            "per_group_k": seed_records[0]["by_alpha"][key]["per_group_k"],
        }
        for metric in METRIC_NAMES:
            values = [rec["by_alpha"][key][metric] for rec in seed_records]
            mean, std = mean_std(values)
            entry[f"{metric}_mean"] = mean
            entry[f"{metric}_std"] = std
            entry[f"{metric}_per_seed"] = [float(v) for v in values]

        rep = rep_record["by_alpha"][key]
        boot = bootstrap_unseen_summary(
            rep_run["calib_scores"], calib_labels, calib_groups, calib_ids,
            rep_run["unseen_scores"], unseen_labels, unseen_ids,
            alpha, N_GROUPS_TRAIN, LEVEL, DELTA,
            ref_calib_scores=pair_ref["calib_scores"] if pair_ref is not None else None,
            ref_test_scores=pair_ref["unseen_scores"] if pair_ref is not None else None,
            n_boot=N_BOOT_CI_PAIRED, seed=0,
        )
        rep_block: dict[str, Any] = {
            "seed": int(rep_run["seed"]),
            "threshold": boot["threshold"],
            "per_group_k": boot["per_group_k"],
            "unseen_fpr": boot["unseen_fpr"],
            "unseen_fnr": boot["unseen_fnr"],
            "unseen_p_plus_q": boot["unseen_p_plus_q"],
            "unseen_fpr_ci95": boot["unseen_fpr_ci95"],
            "unseen_fnr_ci95": boot["unseen_fnr_ci95"],
            "unseen_p_plus_q_ci95": boot["unseen_p_plus_q_ci95"],
            "bootstrap_n": boot["n_boot"],
            "bootstrap_note": "配文聚类 bootstrap: 同时重采样 calib/test 配文簇, 每次重校准单阈值; 与 src.stats.bootstrap_worst_fnr 同口径",
            "unseen_accuracy": rep["unseen_accuracy"],
            "unseen_accuracy_ci95": acc_ci["ci95"],
            "unseen_auc": rep["unseen_auc"],
            "val_accuracy_threshold": rep_acc_thr,
            "seen_worst_fpr": rep["seen_worst_fpr"],
            "seen_worst_fnr": rep["seen_worst_fnr"],
            "seen_worst_p_plus_q": rep["seen_worst_p_plus_q"],
            "paired_vs_cosine_r0": None,
        }
        if pair_ref is not None:
            paired = boot["paired_vs_cosine_r0"]
            paired["accuracy"] = paired_acc
            paired["reference_cosine_r0"] = boot["reference_cosine_r0"]
            rep_block["paired_vs_cosine_r0"] = paired
        entry["representative"] = rep_block
        result["alphas"][key] = entry

    unseen_accs = [rec["unseen_accuracy"] for rec in seed_records]
    seen_accs = [rec["seen_accuracy"] for rec in seed_records]
    val_accs = [rec["val_accuracy"] for rec in seed_records]
    aucs = [rec["unseen_auc"] for rec in seed_records]
    acc_mean, acc_std = mean_std(unseen_accs)
    auc_mean, auc_std = mean_std(aucs)
    result["accuracy_protocol"].update(
        {
            "unseen_accuracy_mean": acc_mean,
            "unseen_accuracy_std": acc_std,
            "unseen_accuracy_per_seed": [float(v) for v in unseen_accs],
            "unseen_accuracy_ci95_representative_seed": acc_ci["ci95"],
            "seen_accuracy_mean": mean_std(seen_accs)[0],
            "val_accuracy_mean": mean_std(val_accs)[0],
            "unseen_auc_mean": auc_mean,
            "unseen_auc_std": auc_std,
            "unseen_auc_per_seed": [float(v) for v in aucs],
            "paired_accuracy_vs_cosine_r0": paired_acc,
        }
    )
    return result


# ---------------------------------------------------------------------------
# 单折主流程
# ---------------------------------------------------------------------------
def find_model_result(fold_result: dict[str, Any], model_name: str) -> dict[str, Any]:
    for model_result in fold_result["models"]:
        if model_result["model"] == model_name:
            return model_result
    raise KeyError(model_name)


def run_fold(global_data: dict[str, Any], held_out_gid: int, device) -> dict[str, Any]:
    fold_start = time.time()
    fold = build_fold(global_data, held_out_gid)
    sizes = fold["sizes"]
    print(
        f"\n=== 折 held_out_gid={held_out_gid} ({fold['held_out_strategy']}) seen={fold['seen_gids']} ===",
        flush=True,
    )
    print(
        f"fold_train={sizes['fold_train']} fold_calib={sizes['fold_calib']} "
        f"fold_val={sizes['fold_val']} fold_test_unseen={sizes['fold_test_unseen']} "
        f"(唯一配文={sizes['unseen_unique_captions']}) fold_test_seen={sizes['fold_test_seen']}",
        flush=True,
    )
    print(
        f"零泄漏核验: train_vs_calib={fold['leakage_checks']['fold_train_vs_fold_calib']} "
        f"train_vs_unseen={fold['leakage_checks']['fold_train_vs_fold_test_unseen']} "
        f"calib_true_per_group={fold['calib_true_per_group']} "
        f"CRC可行alpha下限={fold['feasibility_crc']['alpha_lower_bound']:.5f}",
        flush=True,
    )

    cosine_runs = run_cosine(fold)
    cos_ref = build_cosine_reference(fold, cosine_runs)
    model_results = []
    for model_cfg in CONFIG["models"]:
        model_start = time.time()
        model_type = model_cfg["type"]
        name = model_cfg["name"]
        print(f"--- 折 {held_out_gid} / 模型 {name} ---", flush=True)
        if model_type == "cosine":
            runs = cosine_runs
            selection = {
                "how": "零样本余弦, 无训练/无超参; 确定性基线, 3 个种子重复同一打分",
                "deterministic": True,
            }
            pair_ref = None
        elif model_type == "linear_probe":
            runs, selection = run_linear_probe(model_cfg, fold)
            pair_ref = cos_ref
        elif model_type in ("lowrank_erm", "lowrank_group_dro"):
            runs, selection = run_lowrank_model(model_cfg, fold, device)
            pair_ref = cos_ref
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            raise ValueError(f"未知模型类型: {model_type}")

        evaluated = evaluate_model_runs(model_cfg, runs, selection, fold, pair_ref)
        evaluated["fold_seconds"] = float(time.time() - model_start)
        model_results.append(evaluated)
        entry = evaluated["alphas"][f"alpha={BOOT_ALPHA}"]
        extra = ""
        if model_type == "linear_probe":
            extra = f" best_C={selection['selected_C']}"
        elif model_type in ("lowrank_erm", "lowrank_group_dro"):
            extra = f" best_lr={selection['selected_lr']}"
        print(
            f"  => [{name}]{extra} unseen FPR={entry['unseen_fpr_mean']:.2%}±{entry['unseen_fpr_std']:.2%} "
            f"FNR={entry['unseen_fnr_mean']:.2%}±{entry['unseen_fnr_std']:.2%} "
            f"p+q={entry['unseen_p_plus_q_mean']:.3f} AUC={entry['unseen_auc_mean']:.4f} "
            f"acc={entry['unseen_accuracy_mean']:.2%} "
            f"seen_worst FPR={entry['seen_worst_fpr_mean']:.2%} FNR={entry['seen_worst_fnr_mean']:.2%} "
            f"({evaluated['fold_seconds']:.1f}s)",
            flush=True,
        )

    fold_result = {
        "held_out_gid": fold["held_out_gid"],
        "held_out_strategy": fold["held_out_strategy"],
        "seen_gids": fold["seen_gids"],
        "group_remap": fold["group_remap"],
        "sizes": fold["sizes"],
        "leakage_checks": fold["leakage_checks"],
        "calib_true_per_group": fold["calib_true_per_group"],
        "feasibility_crc": fold["feasibility_crc"],
        "models": model_results,
        "fold_seconds": float(time.time() - fold_start),
    }
    print(f"折 {held_out_gid} 完成, 用时 {fold_result['fold_seconds']:.1f}s", flush=True)
    return fold_result


# ---------------------------------------------------------------------------
# 四组全训练参考 (s3_reg_arms.json) 与跨折汇总
# ---------------------------------------------------------------------------
def load_full_training_references() -> dict[str, Any]:
    out: dict[str, Any] = {}
    s3_path = ROOT / CONFIG["reference_s3_path"]
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        alpha_key = f"alpha={BOOT_ALPHA}"
        ref = s3.get("reference", {})
        ref_entry = ref.get("constrained", {}).get(alpha_key)
        if ref_entry is not None:
            out["r0_cosine"] = {
                "source": CONFIG["reference_s3_path"],
                "s3_model": ref.get("model"),
                "protocol": "S3 reference: 零样本余弦; 四组 calib (n_groups=4), CRC delta=0.05; 报组内最坏组",
                "worst_group_fpr": float(ref_entry.get("worst_group_fpr")),
                "worst_group_fpr_std": None,
                "worst_group_fnr": float(ref_entry.get("worst_group_fnr")),
                "worst_group_fnr_std": None,
                "p_plus_q": float(ref_entry.get("p_plus_q")),
                "p_plus_q_std": None,
                "accuracy": float(ref.get("accuracy", {}).get("point", float("nan"))),
                "accuracy_std": None,
                "selected_lr": None,
                "selected_C": None,
            }
        specs = {
            "lowrank_erm_r8_none": {"method": "erm", "rank": 8, "reg_type": "none", "reg_weight": 0.0},
            "lowrank_erm_r32_nuclear_1e-4": {
                "method": "erm", "rank": 32, "reg_type": "nuclear", "reg_weight": 0.0001,
            },
            "lowrank_group_dro_r8_none": {
                "method": "group_dro", "rank": 8, "reg_type": "none", "reg_weight": 0.0,
            },
        }
        for arm in s3.get("arms", []):
            constrained = arm.get("constrained", {}).get(alpha_key)
            if constrained is None:
                continue
            for name, spec in specs.items():
                if (
                    arm.get("method") == spec["method"]
                    and int(arm.get("rank", -1)) == spec["rank"]
                    and arm.get("reg_type") == spec["reg_type"]
                    and abs(float(arm.get("reg_weight", -1.0)) - spec["reg_weight"]) < 1e-12
                ):
                    out[name] = {
                        "source": CONFIG["reference_s3_path"],
                        "s3_model": arm.get("model"),
                        "protocol": "S3 四组全训练 (n_groups=4), CRC delta=0.05; 报组内最坏组",
                        "worst_group_fpr": float(constrained.get("worst_group_fpr_mean")),
                        "worst_group_fpr_std": constrained.get("worst_group_fpr_std"),
                        "worst_group_fnr": float(constrained.get("worst_group_fnr_mean")),
                        "worst_group_fnr_std": constrained.get("worst_group_fnr_std"),
                        "p_plus_q": float(constrained.get("p_plus_q_mean")),
                        "p_plus_q_std": constrained.get("p_plus_q_std"),
                        "accuracy": float(arm.get("accuracy_mean")),
                        "accuracy_std": arm.get("accuracy_std"),
                        "selected_lr": arm.get("selected_lr"),
                        "selected_C": None,
                    }
    s1_path = ROOT / CONFIG.get("reference_s1_path", "")
    if s1_path and s1_path.exists():
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        alpha_key = f"alpha={BOOT_ALPHA}"
        for entry in s1.get("baselines", []):
            if entry.get("model") != "linear_probe":
                continue
            constrained = entry.get("constrained_protocol", {}).get(alpha_key)
            if constrained is None:
                continue
            out["linear_probe"] = {
                "source": CONFIG.get("reference_s1_path"),
                "s3_model": None,
                "protocol": "s3_reg_arms.json 未包含线性探针; 此处附 s1_baselines.json 四组全训练 linear_probe (1536 维, n_groups=4, CRC delta=0.05, 组内最坏组); s1 的 C 按 val 准确率选, 与 L1 用 val worst_group_fnr 选 C 略不同, 仅作背景参考",
                "worst_group_fpr": float(constrained.get("worst_group_fpr", constrained.get("worst_group_fpr_mean"))),
                "worst_group_fpr_std": constrained.get("worst_group_fpr_std"),
                "worst_group_fnr": float(constrained.get("worst_group_fnr", constrained.get("worst_group_fnr_mean"))),
                "worst_group_fnr_std": constrained.get("worst_group_fnr_std"),
                "p_plus_q": float(constrained.get("p_plus_q", constrained.get("p_plus_q_mean"))),
                "p_plus_q_std": constrained.get("p_plus_q_std"),
                "accuracy": float(
                    entry.get("accuracy_protocol", {}).get("test", {}).get("overall", {}).get("accuracy")
                ),
                "accuracy_std": None,
                "selected_lr": None,
                "selected_C": entry.get("best_C"),
            }
    return out


def build_summary(folds: list[dict[str, Any]], full_refs: dict[str, Any]) -> dict[str, Any]:
    model_names = [m["model"] for m in folds[0]["models"]]
    out: dict[str, Any] = {"alpha_grid": ALPHA_GRID, "by_alpha": {}}
    for alpha in ALPHA_GRID:
        key = f"alpha={alpha}"
        per_model = []
        for model_name in model_names:
            per_fold = []
            for fold in folds:
                fold_model_result = find_model_result(fold, model_name)
                e = fold_model_result["alphas"][key]
                per_fold.append(
                    {
                        "held_out_gid": int(fold["held_out_gid"]),
                        "held_out_strategy": fold["held_out_strategy"],
                        "unseen_fpr_mean": float(e["unseen_fpr_mean"]),
                        "unseen_fpr_std": float(e["unseen_fpr_std"]),
                        "unseen_fnr_mean": float(e["unseen_fnr_mean"]),
                        "unseen_fnr_std": float(e["unseen_fnr_std"]),
                        "unseen_p_plus_q_mean": float(e["unseen_p_plus_q_mean"]),
                        "unseen_p_plus_q_std": float(e["unseen_p_plus_q_std"]),
                        "unseen_accuracy_mean": float(e["unseen_accuracy_mean"]),
                        "unseen_accuracy_std": float(e["unseen_accuracy_std"]),
                        "unseen_auc_mean": float(e["unseen_auc_mean"]),
                        "unseen_auc_std": float(e["unseen_auc_std"]),
                        "seen_worst_fpr_mean": float(e["seen_worst_fpr_mean"]),
                        "seen_worst_fnr_mean": float(e["seen_worst_fnr_mean"]),
                        "representative_seed": int(fold_model_result["representative_seed"]),
                    }
                )
            fields = [
                "unseen_fpr_mean",
                "unseen_fnr_mean",
                "unseen_p_plus_q_mean",
                "unseen_accuracy_mean",
                "unseen_auc_mean",
                "seen_worst_fpr_mean",
                "seen_worst_fnr_mean",
            ]
            fold_mean = {}
            fold_std = {}
            for field in fields:
                mean, std = mean_std([row[field] for row in per_fold])
                fold_mean[field] = mean
                fold_std[field] = std
            worst_fnr = max(per_fold, key=lambda row: row["unseen_fnr_mean"])
            worst_fpr = max(per_fold, key=lambda row: row["unseen_fpr_mean"])
            worst_pq = max(per_fold, key=lambda row: row["unseen_p_plus_q_mean"])
            worst_auc = min(per_fold, key=lambda row: row["unseen_auc_mean"])
            per_model.append(
                {
                    "model": model_name,
                    "per_fold": per_fold,
                    "fold_mean": fold_mean,
                    "fold_std": fold_std,
                    "worst_fold_by_unseen_fnr": {
                        "held_out_gid": worst_fnr["held_out_gid"],
                        "held_out_strategy": worst_fnr["held_out_strategy"],
                        "unseen_fpr_mean": worst_fnr["unseen_fpr_mean"],
                        "unseen_fnr_mean": worst_fnr["unseen_fnr_mean"],
                        "unseen_p_plus_q_mean": worst_fnr["unseen_p_plus_q_mean"],
                        "unseen_auc_mean": worst_fnr["unseen_auc_mean"],
                        "unseen_accuracy_mean": worst_fnr["unseen_accuracy_mean"],
                    },
                    "worst_fold_by_unseen_fpr": {
                        "held_out_gid": worst_fpr["held_out_gid"],
                        "held_out_strategy": worst_fpr["held_out_strategy"],
                        "unseen_fpr_mean": worst_fpr["unseen_fpr_mean"],
                    },
                    "worst_fold_by_unseen_p_plus_q": {
                        "held_out_gid": worst_pq["held_out_gid"],
                        "held_out_strategy": worst_pq["held_out_strategy"],
                        "unseen_p_plus_q_mean": worst_pq["unseen_p_plus_q_mean"],
                    },
                    "worst_fold_by_unseen_auc": {
                        "held_out_gid": worst_auc["held_out_gid"],
                        "held_out_strategy": worst_auc["held_out_strategy"],
                        "unseen_auc_mean": worst_auc["unseen_auc_mean"],
                    },
                    "fold_mean_unseen_fpr": fold_mean["unseen_fpr_mean"],
                    "fold_mean_unseen_fnr": fold_mean["unseen_fnr_mean"],
                    "fold_mean_unseen_p_plus_q": fold_mean["unseen_p_plus_q_mean"],
                    "fold_mean_unseen_accuracy": fold_mean["unseen_accuracy_mean"],
                    "fold_mean_unseen_auc": fold_mean["unseen_auc_mean"],
                    "fold_mean_seen_worst_fpr": fold_mean["seen_worst_fpr_mean"],
                    "fold_mean_seen_worst_fnr": fold_mean["seen_worst_fnr_mean"],
                    "worst_fold_unseen_fpr": worst_fpr["unseen_fpr_mean"],
                    "worst_fold_unseen_fpr_gid": worst_fpr["held_out_gid"],
                    "worst_fold_unseen_fnr": worst_fnr["unseen_fnr_mean"],
                    "worst_fold_unseen_fnr_gid": worst_fnr["held_out_gid"],
                    "worst_fold_unseen_p_plus_q": worst_pq["unseen_p_plus_q_mean"],
                    "worst_fold_unseen_p_plus_q_gid": worst_pq["held_out_gid"],
                    "worst_fold_unseen_auc": worst_auc["unseen_auc_mean"],
                    "worst_fold_unseen_auc_gid": worst_auc["held_out_gid"],
                }
            )
        out["by_alpha"][key] = {"models": per_model}

    key = f"alpha={BOOT_ALPHA}"
    models_at_alpha = {m["model"]: m for m in out["by_alpha"][key]["models"]}
    comparison: dict[str, Any] = {
        "reference_file": CONFIG["reference_s3_path"],
        "alpha": BOOT_ALPHA,
        "note": (
            "L0/S3 = 四组全训练、组内最坏组 (n_groups=4, CRC delta=0.05); "
            "L1 = 留一策略、未见策略单组实测 (n_groups=3, 无 conformal 保形保证); "
            "两者分布不同, 差值仅作操作点迁移对照。"
        ),
        "models": {},
    }
    for model_name in model_names:
        summary_model = models_at_alpha[model_name]
        full = full_refs.get(model_name)
        entry: dict[str, Any] = {
            "leave_one_out_fold_mean": {
                "unseen_fpr": summary_model["fold_mean_unseen_fpr"],
                "unseen_fnr": summary_model["fold_mean_unseen_fnr"],
                "unseen_p_plus_q": summary_model["fold_mean_unseen_p_plus_q"],
                "unseen_accuracy": summary_model["fold_mean_unseen_accuracy"],
                "unseen_auc": summary_model["fold_mean_unseen_auc"],
                "seen_worst_fpr": summary_model["fold_mean_seen_worst_fpr"],
                "seen_worst_fnr": summary_model["fold_mean_seen_worst_fnr"],
            },
            "leave_one_out_worst_fold": {
                "by_unseen_fnr": {
                    "held_out_gid": summary_model["worst_fold_unseen_fnr_gid"],
                    "unseen_fnr": summary_model["worst_fold_unseen_fnr"],
                },
                "by_unseen_fpr": {
                    "held_out_gid": summary_model["worst_fold_unseen_fpr_gid"],
                    "unseen_fpr": summary_model["worst_fold_unseen_fpr"],
                },
                "by_unseen_p_plus_q": {
                    "held_out_gid": summary_model["worst_fold_unseen_p_plus_q_gid"],
                    "unseen_p_plus_q": summary_model["worst_fold_unseen_p_plus_q"],
                },
                "supremum_unseen_fpr": summary_model["worst_fold_unseen_fpr"],
                "supremum_unseen_fnr": summary_model["worst_fold_unseen_fnr"],
                "supremum_unseen_p_plus_q": summary_model["worst_fold_unseen_p_plus_q"],
            },
            "full_training_reference": full,
        }
        if full is not None and full.get("worst_group_fpr") is not None:
            fpr = float(full["worst_group_fpr"])
            fnr = float(full["worst_group_fnr"])
            pq = float(full["p_plus_q"])
            entry["delta_fold_mean_l1_minus_l0"] = {
                "unseen_fpr": summary_model["fold_mean_unseen_fpr"] - fpr,
                "unseen_fnr": summary_model["fold_mean_unseen_fnr"] - fnr,
                "unseen_p_plus_q": summary_model["fold_mean_unseen_p_plus_q"] - pq,
            }
            entry["delta_worst_fold_l1_minus_l0"] = {
                "unseen_fpr": summary_model["worst_fold_unseen_fpr"] - fpr,
                "unseen_fnr": summary_model["worst_fold_unseen_fnr"] - fnr,
                "unseen_p_plus_q": summary_model["worst_fold_unseen_p_plus_q"] - pq,
            }
        comparison["models"][model_name] = entry
    out["comparison_with_s3_full_training"] = comparison
    return out


# ---------------------------------------------------------------------------
# 纯文本摘要与绘图
# ---------------------------------------------------------------------------
def build_text_table(
    folds: list[dict[str, Any]], summary: dict[str, Any], full_refs: dict[str, Any], alpha: float = BOOT_ALPHA
) -> str:
    key = f"alpha={alpha}"
    lines: list[str] = []
    lines.append(f"=== 留一造假策略四折泛化完整摘要 (alpha={alpha}, CRC delta={DELTA}, G_train={N_GROUPS_TRAIN}, seeds={SEEDS}) ===")
    lines.append("说明: unseen_* 为未见策略测试集跨 seed 均值 (标准差见 JSON); seen_worst_* 为可见三组测试集最坏组; acc 为 fold_val 最优准确率阈值在未见策略上的准确率。")
    lines.append("声明: 未见策略不参与训练/选模/校准, 与校准集不具可交换性, 无 conformal 保形保证; 以下为实测操作点迁移。")
    lines.append("")
    for fold in folds:
        sizes = fold["sizes"]
        lines.append(
            f"[折 {fold['held_out_gid']}: 留出 {fold['held_out_strategy']}] "
            f"train={sizes['fold_train']} calib={sizes['fold_calib']} val={sizes['fold_val']} "
            f"unseen={sizes['fold_test_unseen']} (唯一配文={sizes['unseen_unique_captions']}) seen_test={sizes['fold_test_seen']}"
        )
        lines.append(
            f"{'model':<32} {'unseen_FPR':>11} {'unseen_FNR':>11} {'FPR+FNR':>9} "
            f"{'unseen_AUC':>11} {'acc':>8} {'seenFPR':>9} {'seenFNR':>9}"
        )
        for model_result in fold["models"]:
            e = model_result["alphas"][key]
            lines.append(
                f"{model_result['model']:<32} {e['unseen_fpr_mean']:>11.4f} {e['unseen_fnr_mean']:>11.4f} "
                f"{e['unseen_p_plus_q_mean']:>9.4f} {e['unseen_auc_mean']:>11.4f} "
                f"{e['unseen_accuracy_mean']:>8.4f} {e['seen_worst_fpr_mean']:>9.4f} {e['seen_worst_fnr_mean']:>9.4f}"
            )
        lines.append("")
    lines.append(f"[四折汇总 @ alpha={alpha}] (fold_mean = 四折均值; worst = 最坏折)")
    lines.append(
        f"{'model':<32} {'FPR_mean':>9} {'FNR_mean':>9} {'FPR+FNR':>9} {'AUC_mean':>9} "
        f"{'worstFPR':>9} {'worstFNR':>9} {'worstFoldFNR':>13}"
    )
    for model_summary in summary["by_alpha"][key]["models"]:
        lines.append(
            f"{model_summary['model']:<32} {model_summary['fold_mean_unseen_fpr']:>9.4f} "
            f"{model_summary['fold_mean_unseen_fnr']:>9.4f} {model_summary['fold_mean_unseen_p_plus_q']:>9.4f} "
            f"{model_summary['fold_mean_unseen_auc']:>9.4f} {model_summary['worst_fold_unseen_fpr']:>9.4f} "
            f"{model_summary['worst_fold_unseen_fnr']:>9.4f} {model_summary['worst_fold_unseen_fnr_gid']:>13d}"
        )
    lines.append("")
    lines.append(f"[L1 留一 (最坏未见折 / 四折均值) vs L0 全训练 (s3 组内最坏组) @ alpha={alpha}]")
    lines.append(
        f"{'model':<32} {'L1_worstFPR':>11} {'L1_worstFNR':>11} {'L0_FPR':>8} {'L0_FNR':>8} "
        f"{'L0_p+q':>8} {'source':<20}"
    )
    comparison = summary["comparison_with_s3_full_training"]["models"]
    for model_name, entry in comparison.items():
        worst = entry["leave_one_out_worst_fold"]
        full = entry.get("full_training_reference") or {}
        src = "s3" if full.get("source") == CONFIG["reference_s3_path"] else ("s1(背景)" if full else "N/A")
        l0_fpr = full.get("worst_group_fpr", float("nan"))
        l0_fnr = full.get("worst_group_fnr", float("nan"))
        l0_pq = full.get("p_plus_q", float("nan"))
        lines.append(
            f"{model_name:<32} {worst['supremum_unseen_fpr']:>11.4f} {worst['supremum_unseen_fnr']:>11.4f} "
            f"{l0_fpr:>8.4f} {l0_fnr:>8.4f} {l0_pq:>8.4f} {src:<20}"
        )
    return "\n".join(lines)


def plot_results(folds: list[dict[str, Any]], alpha: float, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    short_labels = {
        "r0_cosine": "r0 余弦\n(Cosine)",
        "linear_probe": "线性探针\n(Linear Probe)",
        "lowrank_erm_r8_none": "ERM r8\n(无正则)",
        "lowrank_erm_r32_nuclear_1e-4": "ERM r32\n(核范数 1e-4)",
        "lowrank_group_dro_r8_none": "DRO r8\n(无正则)",
    }
    model_names = [m["model"] for m in folds[0]["models"]]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), sharey=True)
    bar_width = 0.36
    color_fpr = "#2E86C1"
    color_fnr = "#E67E22"
    line_color = "#C0392B"

    for ax, fold in zip(axes.ravel(), folds):
        entry_list = [find_model_result(fold, name)["alphas"][f"alpha={alpha}"] for name in model_names]
        fprs = [float(e["unseen_fpr_mean"]) for e in entry_list]
        fpr_stds = [float(e["unseen_fpr_std"]) for e in entry_list]
        fnrs = [float(e["unseen_fnr_mean"]) for e in entry_list]
        fnr_stds = [float(e["unseen_fnr_std"]) for e in entry_list]
        x = np.arange(len(model_names))
        bars_fpr = ax.bar(
            x - bar_width / 2, fprs, bar_width, yerr=fpr_stds, capsize=3,
            color=color_fpr, edgecolor="#1B4F72", linewidth=0.6, alpha=0.92,
            label="未见策略实测误伤率 FPR",
        )
        bars_fnr = ax.bar(
            x + bar_width / 2, fnrs, bar_width, yerr=fnr_stds, capsize=3,
            color=color_fnr, edgecolor="#7E5109", linewidth=0.6, alpha=0.92,
            label="未见策略漏放率 FNR",
        )
        ax.axhline(
            alpha, color=line_color, linestyle="--", linewidth=1.8,
            label=f"名义 {alpha:.0%} 红线 (CRC 目标)",
        )
        for bar, value in zip(bars_fpr, fprs):
            ax.text(
                bar.get_x() + bar.get_width() / 2, max(value + 0.018, alpha + 0.028),
                f"{value:.1%}", ha="center", va="bottom", fontsize=7.8, color="#1B4F72",
            )
        for bar, value in zip(bars_fnr, fnrs):
            ax.text(
                bar.get_x() + bar.get_width() / 2, min(value + 0.018, 1.075),
                f"{value:.1%}", ha="center", va="bottom", fontsize=7.8, color="#7E5109",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([short_labels.get(name, name) for name in model_names], fontsize=8.5)
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("实测错误率", fontsize=10)
        ax.set_title(
            f"留出策略 {fold['held_out_gid']}: {fold['held_out_strategy']}",
            fontsize=11.5, fontweight="bold", pad=8,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.35)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"留一造假策略四折泛化：未见策略测试集实测误伤率与漏放率 (alpha={alpha:.2f}, CRC 95%, delta={DELTA}, G_train={N_GROUPS_TRAIN})",
        fontsize=14.5, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.018,
        "声明：每折留出策略完全不参与训练/选模/校准，与校准集不具可交换性，CRC 5% 保形保证不适用于未见策略；红虚线仅为名义参考，实测越界如实报出。\n"
        "柱高 = 跨 3 seed 均值，误差棒 = 跨 seed 标准差；alpha=0.05 下未见策略常规准确率（fold_val 最优阈值）与 95% CI 见 JSON。",
        ha="center", va="bottom", fontsize=9.0, color="#444444",
    )
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    start = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    global_data = load_data()
    print(
        f"全局切分: train_proper={global_data['sizes']['train_proper']} calib={global_data['sizes']['calib']} "
        f"select_val={global_data['sizes']['select_val']} test={global_data['sizes']['test']} "
        f"test唯一配文={global_data['sizes']['test_unique_captions']} "
        f"load={global_data['load_seconds']:.1f}s",
        flush=True,
    )
    print(
        f"全局零重叠核验: caption_overlap={global_data['split_overlap']['caption_overlap']} "
        f"image_overlap={global_data['split_overlap']['image_overlap']} "
        f"is_disjoint={global_data['split_overlap']['is_disjoint']}",
        flush=True,
    )
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__} alphas={ALPHA_GRID} seeds={SEEDS} lrs={LRS}", flush=True)

    folds = []
    for held_out_gid in CONFIG["held_out_gids"]:
        folds.append(run_fold(global_data, int(held_out_gid), device))

    full_refs = load_full_training_references()
    summary = build_summary(folds, full_refs)
    text_table = build_text_table(folds, summary, full_refs, alpha=BOOT_ALPHA)

    payload: dict[str, Any] = {
        "config": CONFIG,
        "protocol": {
            "design": "leave-one-strategy-out 4-fold (L1 跨未见策略泛化)",
            "held_out_rule": "held_out_gid 整组不参与训练/选模/校准; seen 3 组连续重映射为 0,1,2 (G_train=3)",
            "train": "fold_train = train_proper[seen], 用 train 去掉 s2_calib_mask 并核验零泄漏",
            "select": "fold_val = val[seen], 仅用于早停/选模/选 best_lr/选 C/选常规准确率阈值",
            "calibration": "fold_calib = calib[seen] (每组 888 真 + 888 假配对, 3 组), 单阈值 level='crc', delta=0.05, n_groups=3",
            "test_unseen": "fold_test_unseen = test[held_out_gid] (1816 条 = 908 条唯一配文, 单组)",
            "test_seen": "fold_test_seen = test[seen] (可见三组, 报组内最坏组)",
            "no_exchangeability_warning": (
                "留出策略与 fold_calib 不具可交换性, CRC 的 P(exists_g FPR_g > alpha) <= delta "
                "仅对参与校准的 seen 三组成立; 未见策略上无 conformal 保形保证, 只能如实报实测操作点迁移。"
            ),
            "primary_metric": "alpha=0.05 下未见策略实测 FNR (跨 seed 均值±标准差), 同时报实测 FPR/p+q/AUC/常规准确率",
            "accuracy_protocol": "fold_val 最优准确率阈值 (best_accuracy_threshold) -> fold_test_unseen",
            "representative_seed": "alpha=0.05 下 unseen_fnr 最接近跨 seed 均值的 seed (确定性基线取 seed=0)",
            "bootstrap": "配文聚类 bootstrap (n_boot=%d): 同时重采样 calib/test 配文簇并每次重校准; 配对差值与 r0_cosine 共享抽样" % N_BOOT_CI_PAIRED,
        },
        "strategy_names": {str(k): v for k, v in STRATEGY_NAMES.items()},
        "global_split_overlap": global_data["split_overlap"],
        "global_sizes": global_data["sizes"],
        "folds": folds,
        "summary": summary,
        "full_training_references_at_alpha_0.05": full_refs,
        "plot_path": CONFIG["output_png"],
        "summary_table_text_alpha_0.05": text_table,
        "total_seconds": time.time() - start,
    }
    payload = json_safe(payload)
    OUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n写入 {CONFIG['output_json']}", flush=True)

    plot_results(folds, alpha=BOOT_ALPHA, out_path=OUT_PNG)
    print(f"写入 {CONFIG['output_png']}", flush=True)

    print("\n" + text_table, flush=True)
    print(f"\n总耗时 {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
