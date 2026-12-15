"""实验任务 2：条件边界实验（训练集子采样 × 新闻来源不等大分组轴）。

系统检验“最坏组分布鲁棒优化（Group DRO）与矩阵正则在什么条件下才起作用”：
  * 子实验 A（过参数化条件）：在造假策略轴上按 5% / 10% / 25% / 100% 子采样
    train_proper（组内连通分量分层，保持四组均衡且与 calib 双零重叠），固定
    rank=32（2*d*r = 32,768 个矩阵可训练参数，另加 logit head 的 2 个标量），
    对比 ERM 与 Group DRO × 5 个正则臂，记录参数/样本比、训练集准确率、测试集
    准确率、泛化间隙，以及 CRC(level="crc", delta=0.05) 在 alpha=0.05/0.10 下的
    最坏组误伤率/漏放率/p+q 与 group_dro - erm 的配文聚类配对 95% CI。
  * 子实验 B（少数群体条件）：用 visualnews_metadata.source 构造固定 4 组
    （0=guardian,1=usa_today,2=washington_post,3=bbc），在新闻来源轴上用
    stratified_calib_mask(train_src, 0.10, 20261215, 4) 新建零泄漏连通分量切分，
    断言配文/图像交集均为 0，记录 alpha_feasibility(level="crc", delta=0.05)
    最小组可行误伤率下限；固定 rank=8/32 × 4 正则臂，对比 r0_cosine / erm /
    group_dro_c0 / group_dro_c1 / group_dro_c2，在 alpha=0.02/0.05/0.10 上报
    最坏组 FPR/FNR/p+q、逐来源组漏放率，以及相对 erm 与 r0_cosine 的配文聚类
    配对差值 95% CI。

协议：train_proper 训 theta；val 只选模/选 lr；calib 只定阈值；test 只报数。
选模指标 select_metric="worst_group_fnr", select_alpha=0.05, use_logit_head=True。
每个 (配置) 先用同一 lr 下全部 seed 的 val 指标均值选 best_lr，再报全部 seed 的
校准/评估均值±标准差；配对聚类 bootstrap 采用“最接近跨 seed 均值的代表性 seed”
（与 S3 一致），同一批 calib/test 配文簇同步重采样并各自重校准。

输出：data/results/condition_boundary.json、data/results/condition_boundary.png
运行：.venv\\Scripts\\python.exe scripts/run_condition_boundary.py
"""

import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Windows 管道/重定向下默认可能是 GBK，统一成 UTF-8 以便摘要表中文正常落盘与回读。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src import calibration as _calibration
from src.calibration import alpha_feasibility, calibrate_stratified
from src.datasets import (
    META_DIR,
    STRATEGY_NAMES,
    build_clip_split,
    load_metadata,
    stratified_calib_mask,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold, rates
from src.lowrank_scorer import LowRankBilinearScorer
from src.stats import (
    bootstrap_paired_worst_fnr_diff,
    cluster_index,
    worst_group_fnr,
)
from src.training import score_clip, train_lowrank_bilinear, train_lowrank_group_dro

CONFIG_PATH = ROOT / "configs" / "exp_condition_boundary.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUT_JSON = ROOT / CONFIG["output_json"]
OUT_PNG = ROOT / CONFIG["output_png"]
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

N_GROUPS = int(CONFIG["n_groups"])
LEVEL = str(CONFIG["calibration_level"])
DELTA = float(CONFIG["calibration_delta"])
STRATEGY_NAMES_ORDER = {int(k): v for k, v in CONFIG["strategy_names"].items()}
SOURCE_NAMES_ORDER = {int(k): v for k, v in CONFIG["source_names"].items()}
SOURCE_MAP = {str(k): int(v) for k, v in CONFIG["source_map"].items()}
N_BOOT = int(CONFIG["n_boot_compare"])
BOOT_SEED = int(CONFIG["bootstrap_seed"])
MINIMIZE_METRICS = frozenset({"bce", "worst_group_fnr"})

# CRC 的阶数 k 只取决于 (组内真配对数 n, alpha, delta/G), 与分数取值无关。
# 聚类 bootstrap 每次重校准, 重采样后的 n 高度重复, 缓存纯函数可显著降低开销
# （与 scripts/run_s3_reg_arms.py 相同做法）。
_uncached_crc_index = _calibration._crc_index


@functools.lru_cache(maxsize=16384)
def _cached_crc_index(n, alpha, delta_g):
    return _uncached_crc_index(n, alpha, delta_g)


_calibration._crc_index = _cached_crc_index


def alpha_key(alpha):
    return f"alpha={float(alpha)}"


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mean, std


# ---------------------------------------------------------------------------
# 评估与汇总
# ---------------------------------------------------------------------------
def per_group_rates(scores, threshold, labels, groups, names):
    """测试集逐组 accuracy/FPR/FNR 与样本数（pred = score > threshold）。"""
    pred = np.asarray(scores) > threshold
    labels = np.asarray(labels).astype(bool)
    groups = np.asarray(groups)
    out = {}
    for gid, name in names.items():
        mask = groups == gid
        out[name] = {
            "total": int(mask.sum()),
            "true_pairs": int((mask & labels).sum()),
            "false_pairs": int((mask & ~labels).sum()),
            **rates(pred[mask], labels[mask]),
        }
    return out


def evaluate_at_alpha(calib_scores, calib, test_scores, test, alpha, names):
    """在 calib 上按 CRC 校准，在 test 上报最坏组 FPR/FNR/p+q 与逐组指标。"""
    threshold, ks = calibrate_stratified(
        calib_scores, calib["labels"], calib["groups"], float(alpha), N_GROUPS,
        level=LEVEL, delta=DELTA,
    )
    per_group = per_group_rates(test_scores, threshold, test["labels"], test["groups"], names)
    fprs = {name: float(v["fpr"]) for name, v in per_group.items()}
    fnrs = {name: float(v["fnr"]) for name, v in per_group.items()}
    worst_fpr_name = max(fprs, key=fprs.get)
    worst_fnr_name = max(fnrs, key=fnrs.get)
    return {
        "threshold": float(threshold),
        "per_group_k": [int(k) for k in ks],
        "worst_group_fpr": fprs[worst_fpr_name],
        "worst_group_fpr_group": worst_fpr_name,
        "worst_group_fnr": fnrs[worst_fnr_name],
        "worst_group_fnr_group": worst_fnr_name,
        "p_plus_q": float(fprs[worst_fpr_name] + fnrs[worst_fnr_name]),
        "per_group": per_group,
    }


def evaluate_points(calib_scores, test_scores, calib, test, alpha_grid, names):
    return {
        alpha_key(alpha): evaluate_at_alpha(
            calib_scores, calib, test_scores, test, float(alpha), names
        )
        for alpha in alpha_grid
    }


def summarize_points(points_per_seed, alpha_grid, names):
    """跨 seed 汇总每个 alpha 的最坏组指标、逐组指标、逐 seed 列表。"""
    summary = {}
    for alpha in alpha_grid:
        key = alpha_key(alpha)
        entries = [p[key] for p in points_per_seed]
        fnr_mean, fnr_std = _mean_std([e["worst_group_fnr"] for e in entries])
        fpr_mean, fpr_std = _mean_std([e["worst_group_fpr"] for e in entries])
        pq_mean, pq_std = _mean_std([e["p_plus_q"] for e in entries])
        entry = {
            "calibration_level": LEVEL,
            "calibration_delta": DELTA,
            "worst_group_fnr_mean": fnr_mean,
            "worst_group_fnr_std": fnr_std,
            "worst_group_fnr_per_seed": [float(e["worst_group_fnr"]) for e in entries],
            "worst_group_fpr_mean": fpr_mean,
            "worst_group_fpr_std": fpr_std,
            "worst_group_fpr_per_seed": [float(e["worst_group_fpr"]) for e in entries],
            "p_plus_q_mean": pq_mean,
            "p_plus_q_std": pq_std,
            "p_plus_q_per_seed": [float(e["p_plus_q"]) for e in entries],
            "threshold_per_seed": [float(e["threshold"]) for e in entries],
            "worst_group_fnr_group_per_seed": [e["worst_group_fnr_group"] for e in entries],
            "worst_group_fpr_group_per_seed": [e["worst_group_fpr_group"] for e in entries],
            "per_group_k_per_seed": [list(e["per_group_k"]) for e in entries],
            "per_group_fnr_mean": {},
            "per_group_fnr_std": {},
            "per_group_fnr_per_seed": {},
            "per_group_fpr_mean": {},
            "per_group_fpr_std": {},
            "per_group_fpr_per_seed": {},
            "per_group_accuracy_mean": {},
            "per_group_true_pairs": {
                name: int(entries[0]["per_group"][name]["true_pairs"])
                for name in names.values()
            },
        }
        for name in names.values():
            fnr_vals = [float(e["per_group"][name]["fnr"]) for e in entries]
            fpr_vals = [float(e["per_group"][name]["fpr"]) for e in entries]
            acc_vals = [float(e["per_group"][name]["accuracy"]) for e in entries]
            entry["per_group_fnr_mean"][name], entry["per_group_fnr_std"][name] = _mean_std(fnr_vals)
            entry["per_group_fnr_per_seed"][name] = fnr_vals
            entry["per_group_fpr_mean"][name], entry["per_group_fpr_std"][name] = _mean_std(fpr_vals)
            entry["per_group_fpr_per_seed"][name] = fpr_vals
            entry["per_group_accuracy_mean"][name] = float(np.mean(acc_vals))
        summary[key] = entry
    return summary


def compute_accuracy_entry(val_scores, train_scores, test_scores, train_clip, val_clip, test_clip):
    """准确率口径：在 val 上取最优准确率阈值，同一阈值分别作用于 train 与 test。"""
    val_labels = np.asarray(val_clip["labels"]).astype(bool)
    train_labels = np.asarray(train_clip["labels"]).astype(bool)
    test_labels = np.asarray(test_clip["labels"]).astype(bool)
    threshold, val_accuracy = best_accuracy_threshold(val_scores, val_labels)
    train_pred = np.asarray(train_scores) > threshold
    test_pred = np.asarray(test_scores) > threshold
    train_overall = rates(train_pred, train_labels)
    test_overall = rates(test_pred, test_labels)
    train_groups = np.asarray(train_clip["groups"])
    test_groups = np.asarray(test_clip["groups"])
    train_group_acc = [
        float(rates(train_pred[train_groups == gid], train_labels[train_groups == gid])["accuracy"])
        for gid in range(N_GROUPS)
    ]
    test_group_acc = [
        float(rates(test_pred[test_groups == gid], test_labels[test_groups == gid])["accuracy"])
        for gid in range(N_GROUPS)
    ]
    return {
        "threshold": float(threshold),
        "val_accuracy": float(val_accuracy),
        "train_acc": float(train_overall["accuracy"]),
        "test_acc": float(test_overall["accuracy"]),
        "generalization_gap": float(train_overall["accuracy"] - test_overall["accuracy"]),
        "train_worst_group_acc": float(min(train_group_acc)),
        "test_worst_group_acc": float(min(test_group_acc)),
        "train_fpr": float(train_overall["fpr"]),
        "train_fnr": float(train_overall["fnr"]),
        "test_fpr": float(test_overall["fpr"]),
        "test_fnr": float(test_overall["fnr"]),
    }


def summarize_accuracy(acc_rows):
    fields = [
        "threshold", "val_accuracy", "train_acc", "test_acc", "generalization_gap",
        "train_worst_group_acc", "test_worst_group_acc",
        "train_fpr", "train_fnr", "test_fpr", "test_fnr",
    ]
    out = {}
    for field in fields:
        mean, std = _mean_std([float(row[field]) for row in acc_rows])
        out[f"{field}_mean"] = mean
        out[f"{field}_std"] = std
        out[f"{field}_per_seed"] = [float(row[field]) for row in acc_rows]
    return out


def pick_representative(points_per_seed, alpha, runs):
    key = alpha_key(alpha)
    vals = np.array([float(p[key]["worst_group_fnr"]) for p in points_per_seed], dtype=np.float64)
    mean = float(vals.mean())
    idx = int(np.argmin(np.abs(vals - mean)))
    return idx, mean, runs[idx]["seed"]


# ---------------------------------------------------------------------------
# 快速配对聚类 bootstrap（与 src.stats.bootstrap_paired_worst_fnr_diff 逐位一致）
# ---------------------------------------------------------------------------
def make_paired_resamples(calib_ids, test_ids, n_boot, seed):
    """预先按 src.stats 的 RNG 顺序生成 calib/test 配文簇重采样下标。

    重采样下标只取决于 (ids, n_boot, seed)，与模型分数/alpha 无关，因此可在同一
    子实验的所有模型对比间复用，避免重复的簇拼接开销。
    """
    _, calib_clusters = cluster_index(calib_ids)
    _, test_clusters = cluster_index(test_ids)
    rng = np.random.default_rng(seed)
    n_calib, n_test = len(calib_clusters), len(test_clusters)
    calib_res, test_res = [], []
    for _ in range(n_boot):
        pick_c = rng.integers(0, n_calib, n_calib)
        pick_t = rng.integers(0, n_test, n_test)
        calib_res.append(np.concatenate([calib_clusters[i] for i in pick_c]).astype(np.int32))
        test_res.append(np.concatenate([test_clusters[i] for i in pick_t]).astype(np.int32))
    return calib_res, test_res


def fast_paired_worst_fnr_diff(calib_scores_a, calib_scores_b, calib_labels, calib_groups,
                               test_scores_a, test_scores_b, test_labels, test_groups,
                               alpha, resamples):
    """与 bootstrap_paired_worst_fnr_diff 同算法，复用预计算的重采样下标。"""
    calib_labels = np.asarray(calib_labels).astype(bool)
    test_labels = np.asarray(test_labels).astype(bool)
    calib_groups = np.asarray(calib_groups)
    test_groups = np.asarray(test_groups)
    thr_a, _ = calibrate_stratified(
        calib_scores_a, calib_labels, calib_groups, alpha, N_GROUPS, level=LEVEL, delta=DELTA
    )
    thr_b, _ = calibrate_stratified(
        calib_scores_b, calib_labels, calib_groups, alpha, N_GROUPS, level=LEVEL, delta=DELTA
    )
    point_a = worst_group_fnr(test_scores_a, thr_a, test_labels, test_groups, N_GROUPS)
    point_b = worst_group_fnr(test_scores_b, thr_b, test_labels, test_groups, N_GROUPS)
    calib_res, test_res = resamples
    diffs = np.empty(len(calib_res), dtype=np.float64)
    for i in range(len(calib_res)):
        ci = calib_res[i]
        ti = test_res[i]
        labels_c, groups_c = calib_labels[ci], calib_groups[ci]
        ta, _ = calibrate_stratified(
            calib_scores_a[ci], labels_c, groups_c, alpha, N_GROUPS, level=LEVEL, delta=DELTA
        )
        tb, _ = calibrate_stratified(
            calib_scores_b[ci], labels_c, groups_c, alpha, N_GROUPS, level=LEVEL, delta=DELTA
        )
        labels_t, groups_t = test_labels[ti], test_groups[ti]
        fnr_a = worst_group_fnr(test_scores_a[ti], ta, labels_t, groups_t, N_GROUPS)
        fnr_b = worst_group_fnr(test_scores_b[ti], tb, labels_t, groups_t, N_GROUPS)
        diffs[i] = fnr_a - fnr_b
    finite = diffs[np.isfinite(diffs)]
    if finite.size == 0:
        p_value, ci95, se_boot = float("nan"), [float("nan"), float("nan")], float("nan")
    else:
        p_value = 2.0 * min(float(np.mean(finite <= 0.0)), float(np.mean(finite >= 0.0)))
        p_value = float(min(max(p_value, 0.0), 1.0))
        lo, hi = np.percentile(finite, [2.5, 97.5])
        se_boot = float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
        ci95 = [float(lo), float(hi)]
    return {
        "point_a": float(point_a),
        "point_b": float(point_b),
        "diff_point": float(point_a - point_b),
        "ci95": ci95,
        "se_boot": se_boot,
        "p_value": p_value,
        "n_boot": int(len(calib_res)),
        "note": "diff = a - b; 配文聚类配对 bootstrap，同一次抽样同时重采样 calib/test 配文簇并各自独立重校准",
    }


def verify_fast_bootstrap(calib, test, resamples, tag):
    """用同一 seed/n_boot 与 src.stats 原生实现逐字段对照，确保快速路径无偏差。"""
    rng = np.random.default_rng(20261215)
    a_calib = rng.normal(size=len(calib["labels"]))
    a_test = rng.normal(size=len(test["labels"]))
    b_calib = a_calib + rng.normal(scale=0.15, size=a_calib.size)
    b_test = a_test + rng.normal(scale=0.15, size=a_test.size)
    n_check = min(20, len(resamples[0]))
    ref = bootstrap_paired_worst_fnr_diff(
        a_calib, b_calib, calib["labels"], calib["groups"], calib["ids"],
        a_test, b_test, test["labels"], test["groups"], test["ids"],
        0.05, N_GROUPS, level=LEVEL, n_boot=n_check, seed=BOOT_SEED, delta=DELTA,
    )
    fast = fast_paired_worst_fnr_diff(
        a_calib, b_calib, calib["labels"], calib["groups"],
        a_test, b_test, test["labels"], test["groups"],
        0.05, (resamples[0][:n_check], resamples[1][:n_check]),
    )
    for key in ("point_a", "point_b", "diff_point", "se_boot", "p_value"):
        assert abs(float(ref[key]) - float(fast[key])) <= 1e-12, (
            f"{tag} fast bootstrap 与 src.stats 不一致: {key} {ref[key]} vs {fast[key]}"
        )
    assert np.allclose(ref["ci95"], fast["ci95"], atol=1e-12), (
        f"{tag} fast bootstrap ci95 不一致: {ref['ci95']} vs {fast['ci95']}"
    )
    print(f"  [{tag}] 快速配对 bootstrap 与 src.stats 逐字段一致 (n_check={n_check})", flush=True)
    return {
        "verified": True,
        "n_check": int(n_check),
        "keys_checked": ["point_a", "point_b", "diff_point", "se_boot", "p_value", "ci95"],
        "note": "预计算重采样下标, 算法与 src.stats.bootstrap_paired_worst_fnr_diff 一致",
    }


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def train_one(method, rank, arm, lr, seed, device, train_clip, val_clip, group_adjust_c):
    kwargs = dict(
        batch_size=int(CONFIG["batch_size"]),
        max_epochs=int(CONFIG["max_epochs"]),
        patience=int(CONFIG["patience"]),
        reg_type=str(arm["reg_type"]),
        reg_weight=float(arm["reg_weight"]),
        select_metric=str(CONFIG["select_metric"]),
        use_logit_head=bool(CONFIG["use_logit_head"]),
        select_alpha=float(CONFIG["select_alpha"]),
        n_groups=N_GROUPS,
        return_history=True,
    )
    if method == "group_dro":
        return train_lowrank_group_dro(
            train_clip, val_clip, rank, lr, seed, device,
            dro_step_size=float(CONFIG["dro_step_size"]),
            group_adjust_c=float(group_adjust_c),
            **kwargs,
        )
    if method == "erm":
        return train_lowrank_bilinear(train_clip, val_clip, rank, lr, seed, device, **kwargs)
    raise ValueError(f"未知 method: {method}")


def train_sweep(method, rank, arm, device, train_clip, val_clip, calib_clip, test_clip,
                group_adjust_c=0.0):
    """扫 lr × seeds；按 lr 的跨 seed 平均验证集 worst_group_fnr 选 best_lr。"""
    assert CONFIG["select_metric"] in MINIMIZE_METRICS, "本脚本只支持越小越好的选模指标"
    runs_by_lr = {}
    for lr in CONFIG["learning_rates"]:
        seed_runs = []
        for seed in CONFIG["seeds"]:
            scorer, best_val, history = train_one(
                method, int(rank), arm, float(lr), int(seed), device,
                train_clip, val_clip, group_adjust_c,
            )
            last = history[-1] if history else {}
            seed_runs.append({
                "seed": int(seed),
                "lr": float(lr),
                "val_metric": float(best_val),
                "epochs_ran": int(len(history)),
                "final_train_loss": float(last.get("train_loss", float("nan"))),
                "final_delta_fro": float(last.get("delta_fro", float("nan"))),
                "final_delta_nuc": float(last.get("delta_nuc", float("nan"))),
                "final_group_weights": last.get("group_weights"),
                "val_scores": score_clip(scorer, val_clip, device),
                "calib_scores": score_clip(scorer, calib_clip, device),
                "test_scores": score_clip(scorer, test_clip, device),
                "train_scores": score_clip(scorer, train_clip, device),
            })
        runs_by_lr[float(lr)] = seed_runs
    lr_mean = {
        float(lr): float(np.mean([r["val_metric"] for r in runs]))
        for lr, runs in runs_by_lr.items()
    }
    best_lr = min(lr_mean, key=lr_mean.get)
    return {"best_lr": best_lr, "lr_mean": lr_mean, "best_runs": runs_by_lr[best_lr]}


def build_trained_entry(model_name, method, rank, arm, group_adjust_c, sweep,
                        train_clip, val_clip, calib_clip, test_clip, alpha_grid, names):
    """由 best_lr 下全部 seed 的分数构建一条模型结果（含跨 seed 汇总）。"""
    runs = sweep["best_runs"]
    points_per_seed = [
        evaluate_points(r["calib_scores"], r["test_scores"], calib_clip, test_clip, alpha_grid, names)
        for r in runs
    ]
    summary = summarize_points(points_per_seed, alpha_grid, names)
    acc_rows = [
        compute_accuracy_entry(
            r["val_scores"], r["train_scores"], r["test_scores"],
            train_clip, val_clip, test_clip,
        )
        for r in runs
    ]
    accuracy = summarize_accuracy(acc_rows)
    rep_alpha = 0.05 if any(abs(float(a) - 0.05) < 1e-12 for a in alpha_grid) else float(alpha_grid[0])
    rep_idx, rep_mean, _ = pick_representative(points_per_seed, rep_alpha, runs)
    rep_run = runs[rep_idx]
    entry = {
        "model": model_name,
        "method": method,
        "rank": int(rank),
        "arm": str(arm["name"]),
        "reg_type": str(arm["reg_type"]),
        "reg_weight": float(arm["reg_weight"]),
        "group_adjust_c": None if method == "erm" else float(group_adjust_c),
        "selected_lr": float(sweep["best_lr"]),
        "lr_mean_val_metric": [
            {"lr": float(lr), "mean_val_metric": float(value)}
            for lr, value in sweep["lr_mean"].items()
        ],
        "best_lr_mean_val_metric": float(sweep["lr_mean"][sweep["best_lr"]]),
        "seed_count": int(len(runs)),
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "constrained": summary,
        "accuracy": accuracy,
        "representative_seed": int(rep_run["seed"]),
        "representative_seed_note": (
            f"{alpha_key(rep_alpha)} 下最接近跨 seed 平均 worst_group_fnr={rep_mean:.6f} 的 seed"
        ),
        "training_curves": [
            {
                "seed": int(r["seed"]),
                "epochs_ran": int(r["epochs_ran"]),
                "final_train_loss": float(r["final_train_loss"]),
                "final_delta_fro": float(r["final_delta_fro"]),
                "final_delta_nuc": float(r["final_delta_nuc"]),
                "final_group_weights": r["final_group_weights"],
                "best_val_metric": float(r["val_metric"]),
            }
            for r in runs
        ],
    }
    return entry, rep_run


def group_counts(clip, names):
    labels = np.asarray(clip["labels"]).astype(bool)
    groups = np.asarray(clip["groups"])
    out = {}
    for gid, name in names.items():
        mask = groups == gid
        out[name] = {
            "total": int(mask.sum()),
            "true_pairs": int((mask & labels).sum()),
            "false_pairs": int((mask & ~labels).sum()),
        }
    return out


# ---------------------------------------------------------------------------
# 子实验 A
# ---------------------------------------------------------------------------
def run_subexperiment_a(train, val, test, device):
    cfg = CONFIG["subexperiment_a"]
    alpha_grid = [float(a) for a in cfg["alpha_grid"]]
    alpha_report = [float(a) for a in cfg["alpha_report"]]
    rank = int(cfg["rank"])
    dim = int(train["image_features"].shape[1])
    trainable_params = int(cfg["trainable_params"])
    assert trainable_params == 2 * dim * rank, (
        f"trainable_params mismatch: config={trainable_params} vs 2*dim*rank={2 * dim * rank}"
    )
    arms = cfg["arms"]
    methods = list(cfg["methods"])

    mask_path = ROOT / cfg["s2_mask_path"]
    calib_mask = np.load(mask_path)
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    overlap = verify_disjoint_split(train_proper, calib)
    assert overlap["is_disjoint"], f"train_proper 与 calib 存在泄漏: {overlap}"
    assert overlap["caption_overlap"] == 0 and overlap["image_overlap"] == 0
    print(
        f"[A] 加载 {cfg['s2_mask_path']}: train_proper={len(train_proper['labels'])} "
        f"calib={len(calib['labels'])} 零重叠核验={overlap}",
        flush=True,
    )
    print(
        f"[A] 策略轴 train_proper 逐组={group_counts(train_proper, STRATEGY_NAMES_ORDER)}",
        flush=True,
    )
    feas_a = alpha_feasibility(calib["labels"], calib["groups"], N_GROUPS, level=LEVEL, delta=DELTA)

    resamples_a = make_paired_resamples(calib["ids"], test["ids"], N_BOOT, BOOT_SEED)
    boot_check_a = verify_fast_bootstrap(calib, test, resamples_a, "A")

    fractions_out = []
    for frac in cfg["subsample_fracs"]:
        frac = float(frac)
        t_frac = time.time()
        if abs(frac - 1.0) < 1e-12:
            sub = train_proper
            sub_method = "full train_proper (1.00)"
            sub_seed_used = None
        else:
            sub_mask = stratified_calib_mask(
                train_proper, frac, int(cfg["subsample_seed"]), N_GROUPS
            )
            sub = subset_clip(train_proper, sub_mask)
            sub_method = f"stratified_calib_mask(train_proper, {frac}, {int(cfg['subsample_seed'])}, {N_GROUPS}) 的选中掩码"
            sub_seed_used = int(cfg["subsample_seed"])
        sub_overlap = verify_disjoint_split(sub, calib)
        assert sub_overlap["is_disjoint"], f"子采样 {frac} 与 calib 存在泄漏: {sub_overlap}"
        assert sub_overlap["caption_overlap"] == 0 and sub_overlap["image_overlap"] == 0
        n_sub = int(len(sub["labels"]))
        sub_counts = group_counts(sub, STRATEGY_NAMES_ORDER)
        ratio = float(trainable_params) / float(n_sub)
        print(
            f"\n[A] frac={frac:.0%}: n_train_sub={n_sub} 参数/样本比={ratio:.4f} "
            f"逐组={[sub_counts[n]['total'] for n in STRATEGY_NAMES_ORDER.values()]} "
            f"子采样-calib零重叠={sub_overlap}",
            flush=True,
        )

        configs_out = []
        erm_reps = {}
        for method in methods:
            for arm in arms:
                tag = f"{method}_r{rank}_{arm['name']}"
                t0 = time.time()
                sweep = train_sweep(
                    method, rank, arm, device, sub, val, calib, test, group_adjust_c=0.0
                )
                entry, rep_run = build_trained_entry(
                    f"{method}_r{rank}_{arm['name']}", method, rank, arm, 0.0, sweep,
                    sub, val, calib, test, alpha_grid, STRATEGY_NAMES_ORDER,
                )
                if method == "erm":
                    erm_reps[arm["name"]] = rep_run
                elif method == "group_dro":
                    assert arm["name"] in erm_reps, "group_dro 需在同一 frac/arm 下先训练 erm"
                    paired = {}
                    erm_rep = erm_reps[arm["name"]]
                    for alpha in alpha_report:
                        paired[alpha_key(alpha)] = fast_paired_worst_fnr_diff(
                            rep_run["calib_scores"], erm_rep["calib_scores"],
                            calib["labels"], calib["groups"],
                            rep_run["test_scores"], erm_rep["test_scores"],
                            test["labels"], test["groups"],
                            alpha, resamples_a,
                        )
                    paired["diff_definition"] = "group_dro - erm (负值=Group DRO 漏放率更低更好)"
                    entry["paired_vs_erm"] = paired
                configs_out.append(entry)
                c05 = entry["constrained"][alpha_key(0.05)]
                print(
                    f"  [{tag}] lr={entry['selected_lr']} "
                    f"train_acc={entry['accuracy']['train_acc_mean']:.4f} "
                    f"test_acc={entry['accuracy']['test_acc_mean']:.4f} "
                    f"gap={entry['accuracy']['generalization_gap_mean']:+.4f} "
                    f"FNR@.05={c05['worst_group_fnr_mean']:.4f}±{c05['worst_group_fnr_std']:.4f} "
                    f"FPR@.05={c05['worst_group_fpr_mean']:.4f} "
                    f"p+q={c05['p_plus_q_mean']:.4f} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )

        paired_by_arm = {}
        for arm in arms:
            matched = [
                c for c in configs_out
                if c["method"] == "group_dro" and c["arm"] == arm["name"]
            ]
            assert len(matched) == 1
            paired_by_arm[arm["name"]] = matched[0]["paired_vs_erm"]

        fractions_out.append({
            "subsample_frac": frac,
            "subsample_seed": sub_seed_used,
            "subsample_method": sub_method,
            "n_train_sub": n_sub,
            "n_train_per_group": {
                name: sub_counts[name]["total"] for name in STRATEGY_NAMES_ORDER.values()
            },
            "n_train_true_per_group": {
                name: sub_counts[name]["true_pairs"] for name in STRATEGY_NAMES_ORDER.values()
            },
            "trainable_params": trainable_params,
            "total_trainable_params_with_logit_head": trainable_params + 2,
            "param_to_sample_ratio": ratio,
            "subsample_calib_overlap": sub_overlap,
            "configs": configs_out,
            "paired_dro_minus_erm": paired_by_arm,
        })
        print(
            f"[A] frac={frac:.0%} 完成, 用时 {time.time() - t_frac:.1f}s",
            flush=True,
        )

    return {
        "name": cfg["name"],
        "rank": rank,
        "trainable_params": trainable_params,
        "total_trainable_params_with_logit_head": trainable_params + 2,
        "subsample_fracs": [float(f) for f in cfg["subsample_fracs"]],
        "subsample_seed": int(cfg["subsample_seed"]),
        "methods": methods,
        "arms": arms,
        "alpha_grid": alpha_grid,
        "alpha_report": alpha_report,
        "s2_mask_path": cfg["s2_mask_path"],
        "split_overlap": overlap,
        "split_sizes": {
            "train": int(len(train["labels"])),
            "train_proper": int(len(train_proper["labels"])),
            "calib": int(len(calib["labels"])),
            "select_val": int(len(val["labels"])),
            "test": int(len(test["labels"])),
            "test_unique_captions": int(len(np.unique(test["ids"]))),
        },
        "strategy_group_counts": {
            "train_proper": group_counts(train_proper, STRATEGY_NAMES_ORDER),
            "calib": group_counts(calib, STRATEGY_NAMES_ORDER),
            "val": group_counts(val, STRATEGY_NAMES_ORDER),
            "test": group_counts(test, STRATEGY_NAMES_ORDER),
        },
        "calib_feasibility_crc": feas_a,
        "bootstrap_verification": boot_check_a,
        "fractions": fractions_out,
    }


# ---------------------------------------------------------------------------
# 子实验 B
# ---------------------------------------------------------------------------
def build_source_clip(clip, split, source_map, names):
    meta = load_metadata(split)
    source_list = []
    for cid in np.asarray(clip["ids"]).tolist():
        entry = meta.get(str(cid))
        if entry is None:
            raise KeyError(f"metadata[{split}] 缺少配文 {cid}")
        source = entry.get("source")
        if source is None:
            raise ValueError(f"metadata[{split}][{cid}] 缺少 source 字段")
        if source not in source_map:
            raise ValueError(f"未知 source: {source}")
        source_list.append(source)
    source_ids = np.array([source_map[s] for s in source_list], dtype=np.int64)
    out = dict(clip)
    out["groups"] = source_ids
    out["source_names"] = np.array(source_list, dtype=object)
    counts = group_counts(out, names)
    return out, counts


def run_subexperiment_b(train, val, test, device):
    cfg = CONFIG["subexperiment_b"]
    alpha_grid = [float(a) for a in cfg["alpha_grid"]]
    alpha_report = [float(a) for a in cfg["alpha_report"]]
    ranks = [int(r) for r in cfg["ranks"]]
    arms = cfg["arms"]
    dim = int(train["image_features"].shape[1])

    train_src, train_counts = build_source_clip(train, "train", SOURCE_MAP, SOURCE_NAMES_ORDER)
    val_src, val_counts = build_source_clip(val, "val", SOURCE_MAP, SOURCE_NAMES_ORDER)
    test_src, test_counts = build_source_clip(test, "test", SOURCE_MAP, SOURCE_NAMES_ORDER)
    print(
        f"[B] 新闻来源轴三集合样本量/真配对: train={train_counts} val={val_counts} test={test_counts}",
        flush=True,
    )

    mask_src = stratified_calib_mask(
        train_src, float(cfg["calib_fraction"]), int(cfg["calib_seed"]), N_GROUPS
    )
    train_proper_src = subset_clip(train_src, ~mask_src)
    calib_src = subset_clip(train_src, mask_src)
    overlap_src = verify_disjoint_split(train_proper_src, calib_src)
    assert overlap_src["is_disjoint"], f"新闻来源轴切分存在泄漏: {overlap_src}"
    assert overlap_src["caption_overlap"] == 0 and overlap_src["image_overlap"] == 0
    feas_b = alpha_feasibility(
        calib_src["labels"], calib_src["groups"], N_GROUPS, level=LEVEL, delta=DELTA
    )
    feas_b_test = alpha_feasibility(
        test_src["labels"], test_src["groups"], N_GROUPS, level=LEVEL, delta=DELTA
    )
    calib_counts = group_counts(calib_src, SOURCE_NAMES_ORDER)
    train_proper_counts = group_counts(train_proper_src, SOURCE_NAMES_ORDER)
    print(
        f"[B] 切分 mask=stratified_calib_mask(train_src, {cfg['calib_fraction']}, "
        f"{cfg['calib_seed']}, {N_GROUPS}): train_proper={len(train_proper_src['labels'])} "
        f"calib={len(calib_src['labels'])} 零重叠核验={overlap_src}",
        flush=True,
    )
    print(
        f"[B] calib 逐组={calib_counts} train_proper 逐组={train_proper_counts}",
        flush=True,
    )
    print(
        f"[B] alpha_feasibility(CRC, delta={DELTA}) calib 最小组={feas_b['min_group_size']} "
        f"可行下限={feas_b['alpha_lower_bound']:.4%} per_group_true={feas_b['per_group_true_sizes']}",
        flush=True,
    )
    print(
        f"[B] test alpha_feasibility 最小组={feas_b_test['min_group_size']} "
        f"可行下限={feas_b_test['alpha_lower_bound']:.4%} per_group_true={feas_b_test['per_group_true_sizes']}",
        flush=True,
    )

    # 零训练余弦基线（新闻来源轴）
    cosine = LowRankBilinearScorer(dim=dim, rank=0).to(device)
    cos_val = score_clip(cosine, val_src, device)
    cos_calib = score_clip(cosine, calib_src, device)
    cos_test = score_clip(cosine, test_src, device)
    cos_train = score_clip(cosine, train_proper_src, device)
    r0_points = evaluate_points(cos_calib, cos_test, calib_src, test_src, alpha_grid, SOURCE_NAMES_ORDER)
    r0_summary = summarize_points([r0_points], alpha_grid, SOURCE_NAMES_ORDER)
    r0_accuracy = summarize_accuracy([
        compute_accuracy_entry(cos_val, cos_train, cos_test, train_proper_src, val_src, test_src)
    ])
    r0_entry = {
        "model": "r0_cosine",
        "method": "cosine",
        "rank": 0,
        "arm": "reference",
        "reg_type": "none",
        "reg_weight": 0.0,
        "group_adjust_c": None,
        "selected_lr": None,
        "lr_mean_val_metric": [],
        "best_lr_mean_val_metric": None,
        "seed_count": 1,
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "constrained": r0_summary,
        "accuracy": r0_accuracy,
        "representative_seed": None,
        "representative_seed_note": "零训练确定性基线 (rank=0, 起点即余弦, 无随机种子)",
        "training_curves": [],
    }
    r0_rep = {"seed": None, "calib_scores": cos_calib, "test_scores": cos_test}

    resamples_b = make_paired_resamples(calib_src["ids"], test_src["ids"], N_BOOT, BOOT_SEED)
    boot_check_b = verify_fast_bootstrap(calib_src, test_src, resamples_b, "B")

    configs_out = []
    for rank in ranks:
        trainable_params = 2 * dim * rank
        for arm in arms:
            t0 = time.time()
            tag = f"r{rank}_{arm['name']}"
            models_out = {"r0_cosine": r0_entry}
            rep_runs = {"r0_cosine": r0_rep}
            for spec in cfg["models_trained"]:
                name = str(spec["name"])
                method = str(spec["method"])
                adjust_c = 0.0 if method == "erm" else float(spec["group_adjust_c"])
                sweep = train_sweep(
                    method, rank, arm, device, train_proper_src, val_src, calib_src, test_src,
                    group_adjust_c=adjust_c,
                )
                entry, rep_run = build_trained_entry(
                    name, method, rank, arm, adjust_c, sweep,
                    train_proper_src, val_src, calib_src, test_src,
                    alpha_grid, SOURCE_NAMES_ORDER,
                )
                models_out[name] = entry
                rep_runs[name] = rep_run
                c05 = entry["constrained"][alpha_key(0.05)]
                print(
                    f"  [{tag}/{name}] lr={entry['selected_lr']} "
                    f"FPR@.05={c05['worst_group_fpr_mean']:.4f} "
                    f"FNR@.05={c05['worst_group_fnr_mean']:.4f}±{c05['worst_group_fnr_std']:.4f} "
                    f"p+q={c05['p_plus_q_mean']:.4f} "
                    f"per_group_FNR@.05={c05['per_group_fnr_mean']} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )

            paired_vs_erm = {}
            paired_vs_r0 = {}
            for name in ["r0_cosine"] + [str(s["name"]) for s in cfg["models_trained"]]:
                rep = rep_runs[name]
                if name != "erm":
                    paired_vs_erm[name] = {}
                    for alpha in alpha_report:
                        paired_vs_erm[name][alpha_key(alpha)] = fast_paired_worst_fnr_diff(
                            rep["calib_scores"], rep_runs["erm"]["calib_scores"],
                            calib_src["labels"], calib_src["groups"],
                            rep["test_scores"], rep_runs["erm"]["test_scores"],
                            test_src["labels"], test_src["groups"],
                            alpha, resamples_b,
                        )
                if name != "r0_cosine":
                    paired_vs_r0[name] = {}
                    for alpha in alpha_report:
                        paired_vs_r0[name][alpha_key(alpha)] = fast_paired_worst_fnr_diff(
                            rep["calib_scores"], cos_calib,
                            calib_src["labels"], calib_src["groups"],
                            rep["test_scores"], cos_test,
                            test_src["labels"], test_src["groups"],
                            alpha, resamples_b,
                        )
            n_train_b = int(len(train_proper_src["labels"]))
            configs_out.append({
                "rank": int(rank),
                "arm": str(arm["name"]),
                "reg_type": str(arm["reg_type"]),
                "reg_weight": float(arm["reg_weight"]),
                "n_train": n_train_b,
                "trainable_params": trainable_params,
                "total_trainable_params_with_logit_head": trainable_params + 2,
                "param_to_sample_ratio": float(trainable_params) / float(n_train_b),
                "models": models_out,
                "paired_vs_erm": paired_vs_erm,
                "paired_vs_r0_cosine": paired_vs_r0,
                "paired_notes": {
                    "vs_erm": "diff = 本模型 - erm (负值=本模型最坏组漏放率更低更好); 配文聚类配对 bootstrap 95% CI",
                    "vs_r0_cosine": "diff = 本模型 - r0_cosine (负值=本模型最坏组漏放率更低更好); 配文聚类配对 bootstrap 95% CI",
                },
            })
            print(f"[B] {tag} 完成, 用时 {time.time() - t0:.1f}s", flush=True)

    return {
        "name": cfg["name"],
        "source_axis": cfg["source_axis"],
        "source_map": SOURCE_MAP,
        "source_names": SOURCE_NAMES_ORDER,
        "ranks": ranks,
        "arms": arms,
        "alpha_grid": alpha_grid,
        "alpha_report": alpha_report,
        "metadata_dir": str(META_DIR),
        "split_sizes": {
            "train": int(len(train_src["labels"])),
            "train_proper": int(len(train_proper_src["labels"])),
            "calib": int(len(calib_src["labels"])),
            "select_val": int(len(val_src["labels"])),
            "test": int(len(test_src["labels"])),
            "test_unique_captions": int(len(np.unique(test_src["ids"]))),
            "source_axis_calib_mask_seed": int(cfg["calib_seed"]),
            "source_axis_calib_fraction": float(cfg["calib_fraction"]),
        },
        "split_overlap": overlap_src,
        "split_count_note": (
            "train/val/test 为完整 split 的逐来源样本量与真配对数; train_proper/calib 为新闻来源轴 "
            "stratified_calib_mask 切分后的逐来源样本量与真配对数。"
        ),
        "source_axis_group_counts": {
            "train": train_counts,
            "val": val_counts,
            "test": test_counts,
            "train_proper": train_proper_counts,
            "calib": calib_counts,
        },
        "calib_feasibility_crc": feas_b,
        "test_feasibility_crc": feas_b_test,
        "feasibility_note": (
            "calib 最小组 bbc 真配对实际为 588 (跨来源共享图像连通分量整块选入导致略高于 10% 的精确均分估计); "
            "对应 CRC 可行 alpha 下限约 0.74%。任务估计 ~506 条/~0.86% 对应精确 10% 分层时的量级, "
            "这里如实报告 prescribed stratified_calib_mask 实际结果。"
        ),
        "bootstrap_verification": boot_check_b,
        "reference_r0_cosine": r0_entry,
        "configs": configs_out,
    }


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def _find_cfg(fraction_entry, method, arm_name):
    matched = [
        c for c in fraction_entry["configs"]
        if c["method"] == method and c["arm"] == arm_name
    ]
    if len(matched) != 1:
        raise KeyError(f"找不到 method={method} arm={arm_name}")
    return matched[0]


def make_plot(payload):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 7.0))

    # ---------------- 左图：子实验 A ----------------
    fracs = payload["subexperiment_a"]["fractions"]
    x = np.arange(len(fracs))
    arm_colors = {
        "none": "#444444",
        "nuclear_1e-4": "#1f77b4",
        "nuclear_1e-3": "#2ca02c",
        "frobenius_1e-3": "#d62728",
        "nuclear_1e-2": "#9467bd",
    }
    arm_markers = {
        "none": "o",
        "nuclear_1e-4": "s",
        "nuclear_1e-3": "^",
        "frobenius_1e-3": "D",
        "nuclear_1e-2": "v",
    }
    arm_labels = {
        "none": "无正则",
        "nuclear_1e-4": "核范数 1e-4",
        "nuclear_1e-3": "核范数 1e-3",
        "frobenius_1e-3": "Frobenius 1e-3",
        "nuclear_1e-2": "核范数 1e-2",
    }
    for method, linestyle, fill in (("erm", "-", True), ("group_dro", "--", False)):
        method_label = "普通训练 ERM" if method == "erm" else "最坏组 DRO"
        for arm in payload["subexperiment_a"]["arms"]:
            arm_name = arm["name"]
            ys = []
            for fe in fracs:
                cfg = _find_cfg(fe, method, arm_name)
                ys.append(cfg["constrained"][alpha_key(0.05)]["worst_group_fnr_mean"])
            color = arm_colors.get(arm_name, "#333333")
            ax1.plot(
                x, ys, linestyle=linestyle, linewidth=1.9,
                marker=arm_markers.get(arm_name, "o"), markersize=6.5,
                color=color, markerfacecolor=color if fill else "white",
                markeredgewidth=1.4,
                label=f"{method_label} · {arm_labels.get(arm_name, arm_name)}",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([
        f"{fe['subsample_frac']:.0%}\n参/样比={fe['param_to_sample_ratio']:.2f}"
        for fe in fracs
    ])
    ax1.set_xlabel("训练集子采样比例（下行：参数/样本比 = 32,768 / n_train）", fontsize=10)
    ax1.set_ylabel("测试集最坏组漏放率 FNR @ α=0.05", fontsize=10)
    ax1.set_title("A. 过参数化条件：子采样 × 正则臂 × ERM/DRO\n(rank=32, 32,768 矩阵参数, CRC δ=0.05)", fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.0, 1.05)
    ax1.legend(fontsize=7.2, ncol=2, loc="lower left", framealpha=0.92)

    ax1b = ax1.twinx()
    width = 0.36
    gap_colors = {"erm": "#5b8fd1", "group_dro": "#e09a3e"}
    handles_gap = []
    for i, method in enumerate(("erm", "group_dro")):
        gaps = []
        for fe in fracs:
            cfgs = [c for c in fe["configs"] if c["method"] == method]
            gaps.append(float(np.mean([c["accuracy"]["generalization_gap_mean"] for c in cfgs])))
        bars = ax1b.bar(
            x + (i - 0.5) * width, gaps, width=width, alpha=0.28,
            color=gap_colors[method], edgecolor=gap_colors[method], linewidth=0.8,
            label=("泛化间隙 ERM（柱，右轴，跨正则臂均值）" if method == "erm"
                   else "泛化间隙 DRO（柱，右轴，跨正则臂均值）"),
        )
        handles_gap.append(bars)
        for xi, g in zip(x, gaps):
            ax1b.text(xi + (i - 0.5) * width, max(g, 0.0) + 0.004, f"{g:.3f}",
                      ha="center", va="bottom", fontsize=6.5, color="#333333")
    ax1b.set_ylabel("泛化间隙 train_acc − test_acc（跨正则臂均值）", fontsize=10, color="#333333")
    ax1b.set_ylim(0.0, max(0.12, ax1b.get_ylim()[1] * 1.25))
    ax1b.legend(fontsize=7.2, loc="upper right", framealpha=0.92)

    # ---------------- 右图：子实验 B ----------------
    b_cfg = payload["subexperiment_b"]
    model_order = ["r0_cosine", "erm", "group_dro_c0", "group_dro_c1", "group_dro_c2"]
    model_labels = {
        "r0_cosine": "零训练余弦\nr0_cosine",
        "erm": "普通训练\nERM",
        "group_dro_c0": "DRO\nC=0",
        "group_dro_c1": "DRO\nC=1",
        "group_dro_c2": "DRO\nC=2",
    }
    positions = np.arange(len(model_order))
    width_b = 0.36
    alpha_colors = {"0.05": "#2b6cb0", "0.1": "#e07b39"}
    for j, alpha in enumerate((0.05, 0.10)):
        means = []
        stds = []
        for model in model_order:
            vals = [
                float(c["models"][model]["constrained"][alpha_key(alpha)]["worst_group_fnr_mean"])
                for c in b_cfg["configs"]
            ]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        bars = ax2.bar(
            positions + (j - 0.5) * width_b, means, width=width_b, yerr=stds,
            capsize=3.5, color=alpha_colors[str(alpha)], alpha=0.88,
            edgecolor="#222222", linewidth=0.7,
            label=f"α = {alpha:.2f}",
        )
        for xi, value, std in zip(positions + (j - 0.5) * width_b, means, stds):
            ax2.text(xi, value + std + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(positions)
    ax2.set_xticklabels([model_labels[m] for m in model_order])
    ax2.set_ylabel("测试集最坏组漏放率 FNR（新闻来源轴）", fontsize=10)
    ax2.set_title("B. 少数群体条件：新闻来源不等大分组轴\n(rank∈{8,32} × 4 正则臂 × 3 seed 均值±标准差)", fontsize=11)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.set_ylim(0.0, 1.08)
    ax2.legend(fontsize=9, loc="lower right")

    shares = b_cfg["source_axis_group_counts"]["train"]
    total_train = sum(int(v["total"]) for v in shares.values())
    share_text = "训练集来源占比: " + "  ".join(
        f"{name} {int(v['total']) / total_train:.1%} ({v['total']} 行)"
        for name, v in shares.items()
    )
    feas = b_cfg["calib_feasibility_crc"]
    feas_text = (
        f"最小组 bbc 可行 α 下限 (CRC δ=0.05): {feas['alpha_lower_bound']:.2%} "
        f"(calib 真配对 {feas['min_group_size']} 条)"
    )
    ax2.text(
        0.02, 0.98, share_text + "\n" + feas_text,
        transform=ax2.transAxes, va="top", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8dc", edgecolor="#bbbbbb", alpha=0.95),
    )
    ax2.set_xlim(-0.6, len(model_order) - 0.4)

    fig.suptitle(
        "实验任务 2：条件边界实验（训练集子采样 × 新闻来源不等大分组轴）  [CRC level=crc, δ=0.05]",
        fontsize=13, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[plot] 写入 {CONFIG['output_png']}", flush=True)


# ---------------------------------------------------------------------------
# 纯文本摘要表
# ---------------------------------------------------------------------------
def print_tables(payload):
    a = payload["subexperiment_a"]
    print("\n" + "=" * 118, flush=True)
    print("子实验 A：过参数化条件（造假策略轴，rank=32，32,768 矩阵参数，CRC level=crc delta=0.05）", flush=True)
    print("=" * 118, flush=True)
    for fe in a["fractions"]:
        print(
            f"\n[A frac={fe['subsample_frac']:.0%}] n_train_sub={fe['n_train_sub']} "
            f"参数/样本比={fe['param_to_sample_ratio']:.4f} "
            f"逐组样本={fe['n_train_per_group']} 逐组真配对={fe['n_train_true_per_group']} "
            f"子采样-calib零重叠={fe['subsample_calib_overlap']['is_disjoint']}",
            flush=True,
        )
        header = (
            f"{'method':<10} {'arm':<15} {'lr':>6} {'train_acc':>9} {'test_acc':>8} {'gap':>8} "
            f"{'FNR@.05':>8} {'FPR@.05':>8} {'p+q@.05':>8} "
            f"{'FNR@.10':>8} {'FPR@.10':>8} {'p+q@.10':>8}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for c in fe["configs"]:
            c05 = c["constrained"][alpha_key(0.05)]
            c10 = c["constrained"][alpha_key(0.10)]
            print(
                f"{c['method']:<10} {c['arm']:<15} {c['selected_lr']:>6g} "
                f"{c['accuracy']['train_acc_mean']:>9.4f} {c['accuracy']['test_acc_mean']:>8.4f} "
                f"{c['accuracy']['generalization_gap_mean']:>+8.4f} "
                f"{c05['worst_group_fnr_mean']:>8.4f} {c05['worst_group_fpr_mean']:>8.4f} "
                f"{c05['p_plus_q_mean']:>8.4f} "
                f"{c10['worst_group_fnr_mean']:>8.4f} {c10['worst_group_fpr_mean']:>8.4f} "
                f"{c10['p_plus_q_mean']:>8.4f}",
                flush=True,
            )
        print(
            f"  配对差值 DRO - ERM（最接近跨 seed 均值的代表性 seed；负值=DRO 更优）:",
            flush=True,
        )
        for arm_name, paired in fe["paired_dro_minus_erm"].items():
            line = f"    arm={arm_name:<15}"
            for alpha in a["alpha_report"]:
                entry = paired[alpha_key(alpha)]
                line += (
                    f"  {alpha_key(alpha)}: Δ={entry['diff_point']:+.4f} "
                    f"CI95=[{entry['ci95'][0]:+.4f},{entry['ci95'][1]:+.4f}] p={entry['p_value']:.3f}"
                )
            print(line, flush=True)

    b = payload["subexperiment_b"]
    print("\n" + "=" * 118, flush=True)
    print("子实验 B：少数群体条件（新闻来源不等大分组轴，CRC level=crc delta=0.05）", flush=True)
    print("=" * 118, flush=True)
    print(f"切分掩码: stratified_calib_mask(train_src, 0.10, 20261215, 4); 零重叠={b['split_overlap']}", flush=True)
    print(f"calib 最小可行 alpha 下限: {b['calib_feasibility_crc']['alpha_lower_bound']:.4%} "
          f"(min_group_size={b['calib_feasibility_crc']['min_group_size']}, "
          f"per_group_true={b['calib_feasibility_crc']['per_group_true_sizes']})", flush=True)
    print(f"test  最小可行 alpha 下限: {b['test_feasibility_crc']['alpha_lower_bound']:.4%} "
          f"(min_group_size={b['test_feasibility_crc']['min_group_size']}, "
          f"per_group_true={b['test_feasibility_crc']['per_group_true_sizes']})", flush=True)
    for cfg in b["configs"]:
        print(f"\n[B rank={cfg['rank']} arm={cfg['arm']}] 参数/样本比={cfg['param_to_sample_ratio']:.4f}", flush=True)
        header = (
            f"{'model':<14} {'lr':>6} {'FPR@.02':>8} {'FNR@.02':>8} {'p+q@.02':>8} "
            f"{'FPR@.05':>8} {'FNR@.05':>8} {'p+q@.05':>8} "
            f"{'FPR@.10':>8} {'FNR@.10':>8} {'p+q@.10':>8}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for model in ["r0_cosine", "erm", "group_dro_c0", "group_dro_c1", "group_dro_c2"]:
            m = cfg["models"][model]
            row = f"{model:<14} "
            lr = m["selected_lr"]
            row += f"{(f'{lr:g}' if lr is not None else '--'):>6} "
            for alpha in b["alpha_report"]:
                e = m["constrained"][alpha_key(alpha)]
                row += (
                    f"{e['worst_group_fpr_mean']:>8.4f} {e['worst_group_fnr_mean']:>8.4f} "
                    f"{e['p_plus_q_mean']:>8.4f} "
                )
            print(row.rstrip(), flush=True)
        print("  逐来源组漏放率 FNR（alpha=0.02 / 0.05 / 0.10）:", flush=True)
        for model in ["r0_cosine", "erm", "group_dro_c0", "group_dro_c1", "group_dro_c2"]:
            m = cfg["models"][model]
            parts = []
            for alpha in b["alpha_report"]:
                e = m["constrained"][alpha_key(alpha)]
                parts.append(
                    f"{alpha_key(alpha)}: "
                    + ", ".join(f"{g}={e['per_group_fnr_mean'][g]:.4f}" for g in SOURCE_NAMES_ORDER.values())
                )
            print(f"    {model:<14} " + " | ".join(parts), flush=True)
        print("  配对差值（代表性 seed；负值=本模型漏放率更低更好）:", flush=True)
        for model, paired in cfg["paired_vs_erm"].items():
            parts = []
            for alpha in b["alpha_report"]:
                e = paired[alpha_key(alpha)]
                parts.append(
                    f"{alpha_key(alpha)} Δ={e['diff_point']:+.4f} "
                    f"CI95=[{e['ci95'][0]:+.4f},{e['ci95'][1]:+.4f}]"
                )
            print(f"    vs erm  {model:<14} " + " | ".join(parts), flush=True)
        for model, paired in cfg["paired_vs_r0_cosine"].items():
            parts = []
            for alpha in b["alpha_report"]:
                e = paired[alpha_key(alpha)]
                parts.append(
                    f"{alpha_key(alpha)} Δ={e['diff_point']:+.4f} "
                    f"CI95=[{e['ci95'][0]:+.4f},{e['ci95'][1]:+.4f}]"
                )
            print(f"    vs r0   {model:<14} " + " | ".join(parts), flush=True)

    # 紧凑汇总: 子实验 A 各 frac 的 ERM/DRO 跨正则臂均值; 子实验 B 跨 rank/arm 均值。
    print("\n" + "-" * 118, flush=True)
    print("紧凑汇总 A（各 frac 跨 5 正则臂均值 @ alpha=0.05）:", flush=True)
    for fe in a["fractions"]:
        for method in ("erm", "group_dro"):
            vals = [c for c in fe["configs"] if c["method"] == method]
            fnr = np.mean([c["constrained"][alpha_key(0.05)]["worst_group_fnr_mean"] for c in vals])
            gap = np.mean([c["accuracy"]["generalization_gap_mean"] for c in vals])
            tr = np.mean([c["accuracy"]["train_acc_mean"] for c in vals])
            te = np.mean([c["accuracy"]["test_acc_mean"] for c in vals])
            print(
                f"  frac={fe['subsample_frac']:.0%} 参/样比={fe['param_to_sample_ratio']:.2f} "
                f"{method:<10} FNR@.05={fnr:.4f} train_acc={tr:.4f} test_acc={te:.4f} gap={gap:+.4f}",
                flush=True,
            )
    print("\n紧凑汇总 B（跨 rank/arm 均值 @ alpha=0.05 / 0.10）:", flush=True)
    for model in ["r0_cosine", "erm", "group_dro_c0", "group_dro_c1", "group_dro_c2"]:
        parts = []
        for alpha in (0.05, 0.10):
            vals = [c["models"][model]["constrained"][alpha_key(alpha)]["worst_group_fnr_mean"] for c in b["configs"]]
            parts.append(f"FNR@{alpha:.2f}={np.mean(vals):.4f}")
        vals_pq = [c["models"][model]["constrained"][alpha_key(0.05)]["p_plus_q_mean"] for c in b["configs"]]
        print(f"  {model:<14} " + " ".join(parts) + f" p+q@.05={np.mean(vals_pq):.4f}", flush=True)


# ---------------------------------------------------------------------------
def main():
    start = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    train = build_clip_split("train")
    val = build_clip_split("val")
    test = build_clip_split("test")
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    print(
        f"设备={device} 训练样本={len(train['labels'])} val={len(val['labels'])} test={len(test['labels'])} "
        f"level={LEVEL} delta={DELTA} lrs={CONFIG['learning_rates']} seeds={CONFIG['seeds']} "
        f"n_boot_compare={N_BOOT}",
        flush=True,
    )

    sub_a = run_subexperiment_a(train, val, test, device)
    print(f"\n[A] 全部完成，用时 {time.time() - start:.1f}s，开始子实验 B", flush=True)
    sub_b = run_subexperiment_b(train, val, test, device)

    payload = {
        "config": CONFIG,
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "n_groups": N_GROUPS,
        "strategy_names": STRATEGY_NAMES_ORDER,
        "source_names": SOURCE_NAMES_ORDER,
        "bootstrap": {
            "n_boot_compare": N_BOOT,
            "seed": BOOT_SEED,
            "method": "配文聚类配对 bootstrap; 同一次抽样同时重采样 calib/test 配文簇并各自独立重校准; 差值为 a-b",
        },
        "subexperiment_a": sub_a,
        "subexperiment_b": sub_b,
        "total_seconds": time.time() - start,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[write] {CONFIG['output_json']}", flush=True)
    make_plot(payload)
    print_tables(payload)
    print(f"\n总耗时 {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
