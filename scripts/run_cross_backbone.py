"""跨视觉语言骨干对照实验 (CLIP ViT-B/32 512 维 vs CLIP ViT-L/14 768 维)。

协议:
1. 严格复用全局零泄漏校准掩码 data/splits/s2_calib_mask.npy, 断言两个骨干在
   train / val / test 上的 labels / groups / ids / image_ids 逐行一致,
   且 train_proper 与 calib 配文和图像交集均为 0;
2. 统一采用 95% 置信度分层保形风险控制 (level="crc", delta=0.05),
   所有可训练模型与逻辑回归探针均按验证集最坏组漏放率 (select_alpha=0.05) 选超参/早停;
3. Panel A (四策略组内最坏组泛化): 在两套骨干上运行 8 个模型
   (r0_cosine, pure_image, pure_text, linear_probe, lowrank_erm_r8_none,
    lowrank_erm_r16_none, lowrank_erm_r32_nuclear_1e-4, lowrank_group_dro_r8_none),
   评估 alpha in {0.5%, 1%, 2%, 5%, 10%}, 做配文聚类配对 bootstrap (1000 次),
   同时给出骨干内对比与跨骨干 (ViT-L/14 - ViT-B/32) 同配文簇配对检验;
4. Panel B (留一造假策略四折泛化): 在两套骨干上逐折留出每种造假策略 (G_train=3),
   断言每折零泄漏, 评估 r0_cosine / linear_probe / lowrank_erm_r8_none /
   lowrank_erm_r32_nuclear_1e-4 的未见策略迁移表现及跨骨干差值;
5. Panel C (特征空间推理效率): 在同卡 GPU 上对比 512 维与 768 维双线性未合并/合并
   打分延迟、峰值显存、可训练参数量与合并数值误差 (< 1e-5)。

运行: C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts/run_cross_backbone.py
"""

from __future__ import annotations

import functools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    build_backbone_split,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold, evaluate_at
from src.lowrank_scorer import LowRankBilinearScorer
from src.stats import (
    bootstrap_paired_worst_fnr_diff,
    clustered_paired_accuracy_test,
    worst_group_fnr,
    worst_group_fpr,
)
from src.training import score_clip, train_lowrank_bilinear, train_lowrank_group_dro

# 缓存纯函数 _crc_index 以加速 bootstrap 重采样 (结果逐位等价)
_uncached_crc_index = _calibration._crc_index


@functools.lru_cache(maxsize=16384)
def _cached_crc_index(n, alpha, delta_g):
    return _uncached_crc_index(n, alpha, delta_g)


_calibration._crc_index = _cached_crc_index

CONFIG = json.loads((ROOT / "configs" / "exp_cross_backbone.json").read_text(encoding="utf-8"))
OUT_JSON = ROOT / CONFIG["output_json"]
OUT_PNG = ROOT / CONFIG["output_png"]
BACKBONES = list(CONFIG["backbones"])
N_GROUPS = int(CONFIG["n_groups"])
LEVEL = str(CONFIG["calibration_level"])
DELTA = float(CONFIG["calibration_delta"])
ALPHAS = [float(a) for a in CONFIG["alpha_grid"]]
PAIRED_ALPHAS = [float(a) for a in CONFIG["paired_alphas"]]
SELECT_ALPHA = float(CONFIG["select_alpha"])
SELECT_LEVEL = str(CONFIG["select_level"])
SEEDS = [int(s) for s in CONFIG["seeds"]]
LRS = [float(x) for x in CONFIG["learning_rates"]]
N_BOOT = int(CONFIG["n_boot_paired"])
BOOT_SEED = int(CONFIG["bootstrap_seed"])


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


def mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return m, s


def cosine_scores(clip: dict[str, Any]) -> np.ndarray:
    return np.asarray((clip["image_features"] * clip["text_features"]).sum(-1), dtype=np.float64)


def linear_probe_features(clip: dict[str, Any], kind: str) -> np.ndarray:
    if kind == "pure_image":
        return np.asarray(clip["image_features"], dtype=np.float32)
    if kind == "pure_text":
        return np.asarray(clip["text_features"], dtype=np.float32)
    if kind == "linear_probe":
        fi = np.asarray(clip["image_features"], dtype=np.float32)
        ft = np.asarray(clip["text_features"], dtype=np.float32)
        return np.concatenate([fi, ft, fi * ft], axis=1)
    raise ValueError(f"未知探针类型: {kind}")


def bootstrap_paired_auc_diff(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    cluster_ids: np.ndarray,
    mask: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """按配文聚类配对 bootstrap 计算 AUC(A) - AUC(B) 的 95% CI 与双侧 p 值。"""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    cids = np.asarray(cluster_ids)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        sa, sb, y, cids = sa[m], sb[m], y[m], cids[m]

    point_a = float(roc_auc_score(y, sa))
    point_b = float(roc_auc_score(y, sb))
    point_diff = point_a - point_b

    uniq, inv = np.unique(cids, return_inverse=True)
    n_clusters = len(uniq)
    cluster_rows = [np.flatnonzero(inv == i) for i in range(n_clusters)]
    rng = np.random.default_rng(seed)

    diffs = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([cluster_rows[int(c)] for c in draw])
        yb = y[idx]
        if yb.all() or (~yb).all():
            continue
        diffs.append(float(roc_auc_score(yb, sa[idx]) - roc_auc_score(yb, sb[idx])))

    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_pos = float((arr >= 0.0).mean())
    p_neg = float((arr <= 0.0).mean())
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "auc_a": point_a,
        "auc_b": point_b,
        "diff": float(point_diff),
        "ci95": [float(lo), float(hi)],
        "p_value": p_val,
        "n_clusters": int(n_clusters),
        "n_valid_boot": int(arr.size),
    }


def evaluate_run_panel_a(
    scores_val: np.ndarray,
    scores_calib: np.ndarray,
    scores_test: np.ndarray,
    val_clip: dict[str, Any],
    calib_clip: dict[str, Any],
    test_clip: dict[str, Any],
    alphas: list[float],
) -> dict[str, Any]:
    val_y = np.asarray(val_clip["labels"], dtype=bool)
    calib_y = np.asarray(calib_clip["labels"], dtype=bool)
    calib_g = np.asarray(calib_clip["groups"], dtype=np.int64)
    test_y = np.asarray(test_clip["labels"], dtype=bool)
    test_g = np.asarray(test_clip["groups"], dtype=np.int64)

    acc_thr, val_acc = best_accuracy_threshold(scores_val, val_y)
    acc_ev = evaluate_at(scores_test, acc_thr, test_y, test_g, STRATEGY_NAMES)
    overall_auc = float(roc_auc_score(test_y, scores_test))
    per_group_auc = {}
    for gid in range(N_GROUPS):
        m = test_g == gid
        per_group_auc[STRATEGY_NAMES[gid]] = float(roc_auc_score(test_y[m], scores_test[m]))
    worst_group_auc = float(min(per_group_auc.values()))

    by_alpha = {}
    for alpha in alphas:
        thr, ks = calibrate_stratified(
            scores_calib, calib_y, calib_g, alpha, N_GROUPS, level=LEVEL, delta=DELTA
        )
        ev = evaluate_at(scores_test, thr, test_y, test_g, STRATEGY_NAMES)
        p = float(ev["worst_group_fpr"])
        q = float(ev["worst_group_fnr"])
        per_g_fnr = {k: float(v["fnr"]) for k, v in ev["per_group"].items()}
        per_g_fpr = {k: float(v["fpr"]) for k, v in ev["per_group"].items()}
        by_alpha[f"alpha={alpha}"] = {
            "threshold": float(thr),
            "per_group_k": [int(k) for k in ks],
            "worst_group_fpr": p,
            "worst_group_fnr": q,
            "p_plus_q": p + q,
            "beats_trivial": bool(p + q < 1.0),
            "constrained_accuracy": float(ev["overall"]["accuracy"]),
            "per_group_fnr": per_g_fnr,
            "per_group_fpr": per_g_fpr,
        }

    return {
        "val_accuracy_threshold": float(acc_thr),
        "val_accuracy": float(val_acc),
        "test_accuracy": float(acc_ev["overall"]["accuracy"]),
        "overall_auc": overall_auc,
        "worst_group_auc": worst_group_auc,
        "per_group_auc": per_group_auc,
        "by_alpha": by_alpha,
    }


def aggregate_panel_a_runs(runs: list[dict[str, Any]], alphas: list[float]) -> tuple[dict[str, Any], int]:
    """聚合多 seed 结果并挑出最接近 alpha=0.05 FNR 均值的代表 seed 下标。"""
    acc_m, acc_s = mean_std([r["eval"]["test_accuracy"] for r in runs])
    auc_m, auc_s = mean_std([r["eval"]["overall_auc"] for r in runs])
    wauc_m, wauc_s = mean_std([r["eval"]["worst_group_auc"] for r in runs])
    per_g_auc = {}
    for name in STRATEGY_NAMES.values():
        m, s = mean_std([r["eval"]["per_group_auc"][name] for r in runs])
        per_g_auc[name] = {"mean": m, "std": s}

    by_alpha_agg = {}
    for alpha in alphas:
        akey = f"alpha={alpha}"
        p_m, p_s = mean_std([r["eval"]["by_alpha"][akey]["worst_group_fpr"] for r in runs])
        q_m, q_s = mean_std([r["eval"]["by_alpha"][akey]["worst_group_fnr"] for r in runs])
        pq_m, pq_s = mean_std([r["eval"]["by_alpha"][akey]["p_plus_q"] for r in runs])
        cacc_m, cacc_s = mean_std([r["eval"]["by_alpha"][akey]["constrained_accuracy"] for r in runs])
        per_g_fnr = {}
        per_g_fpr = {}
        for name in STRATEGY_NAMES.values():
            fm, fs = mean_std([r["eval"]["by_alpha"][akey]["per_group_fnr"][name] for r in runs])
            pm, ps = mean_std([r["eval"]["by_alpha"][akey]["per_group_fpr"][name] for r in runs])
            per_g_fnr[name] = {"mean": fm, "std": fs}
            per_g_fpr[name] = {"mean": pm, "std": ps}
        by_alpha_agg[akey] = {
            "worst_group_fpr_mean": p_m,
            "worst_group_fpr_std": p_s,
            "worst_group_fnr_mean": q_m,
            "worst_group_fnr_std": q_s,
            "p_plus_q_mean": pq_m,
            "p_plus_q_std": pq_s,
            "beats_trivial": bool(pq_m < 1.0),
            "constrained_accuracy_mean": cacc_m,
            "constrained_accuracy_std": cacc_s,
            "per_group_fnr": per_g_fnr,
            "per_group_fpr": per_g_fpr,
        }

    q05_mean = by_alpha_agg["alpha=0.05"]["worst_group_fnr_mean"]
    rep_idx = int(np.argmin([abs(r["eval"]["by_alpha"]["alpha=0.05"]["worst_group_fnr"] - q05_mean) for r in runs]))
    summary = {
        "n_seeds": len(runs),
        "representative_seed": int(runs[rep_idx]["seed"]),
        "test_accuracy_mean": acc_m,
        "test_accuracy_std": acc_s,
        "overall_auc_mean": auc_m,
        "overall_auc_std": auc_s,
        "worst_group_auc_mean": wauc_m,
        "worst_group_auc_std": wauc_s,
        "per_group_auc": per_g_auc,
        "by_alpha": by_alpha_agg,
        "per_seed": [
            {
                "seed": int(r["seed"]),
                "test_accuracy": float(r["eval"]["test_accuracy"]),
                "overall_auc": float(r["eval"]["overall_auc"]),
                "worst_group_auc": float(r["eval"]["worst_group_auc"]),
                "fnr_at_0.05": float(r["eval"]["by_alpha"]["alpha=0.05"]["worst_group_fnr"]),
                "fpr_at_0.05": float(r["eval"]["by_alpha"]["alpha=0.05"]["worst_group_fpr"]),
                "p_plus_q_at_0.05": float(r["eval"]["by_alpha"]["alpha=0.05"]["p_plus_q"]),
                "best_epoch": r.get("best_epoch"),
                "early_stopped": r.get("early_stopped"),
            }
            for r in runs
        ],
    }
    return summary, rep_idx


def fit_logistic_probe(
    kind: str,
    train_clip: dict[str, Any],
    val_clip: dict[str, Any],
    calib_clip: dict[str, Any],
    test_clip: dict[str, Any],
    n_groups: int,
    extra_clip: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在 train_clip 上拟合逻辑回归探针, 在 val_clip 上按 worst_group_fnr 选 C。"""
    c_grid = [float(c) for c in CONFIG["logistic"]["C_grid"]]
    max_iter = int(CONFIG["logistic"]["max_iter"])

    train_x = linear_probe_features(train_clip, kind)
    scaler = StandardScaler().fit(train_x)
    train_xs = scaler.transform(train_x)
    del train_x
    val_xs = scaler.transform(linear_probe_features(val_clip, kind))
    calib_xs = scaler.transform(linear_probe_features(calib_clip, kind))
    test_xs = scaler.transform(linear_probe_features(test_clip, kind))
    extra_xs = scaler.transform(linear_probe_features(extra_clip, kind)) if extra_clip is not None else None

    train_y = np.asarray(train_clip["labels"], dtype=bool)
    val_y = np.asarray(val_clip["labels"], dtype=bool)
    val_g = np.asarray(val_clip["groups"], dtype=np.int64)

    c_records = []
    best = None
    for c_val in c_grid:
        t0 = time.time()
        clf = LogisticRegression(C=c_val, max_iter=max_iter)
        clf.fit(train_xs, train_y)
        val_s = np.asarray(clf.decision_function(val_xs), dtype=np.float64)
        thr_val, _ = calibrate_stratified(val_s, val_y, val_g, SELECT_ALPHA, n_groups, level=SELECT_LEVEL)
        val_fnr = float(worst_group_fnr(val_s, thr_val, val_y, val_g, n_groups))
        _, val_acc = best_accuracy_threshold(val_s, val_y)
        c_records.append({
            "C": c_val,
            "val_worst_group_fnr": val_fnr,
            "val_accuracy": float(val_acc),
            "fit_seconds": float(time.time() - t0),
        })
        if best is None or val_fnr < best["val_fnr"] - 1e-12:
            best = {"C": c_val, "clf": clf, "val_scores": val_s, "val_fnr": val_fnr, "val_acc": float(val_acc)}

    clf = best["clf"]
    out = {
        "feature_dim": int(train_xs.shape[1]),
        "trainable_params": int(train_xs.shape[1] + 1),
        "selected_C": float(best["C"]),
        "selected_val_worst_group_fnr": float(best["val_fnr"]),
        "c_records": c_records,
        "val_scores": best["val_scores"],
        "calib_scores": np.asarray(clf.decision_function(calib_xs), dtype=np.float64),
        "test_scores": np.asarray(clf.decision_function(test_xs), dtype=np.float64),
    }
    if extra_xs is not None:
        out["extra_scores"] = np.asarray(clf.decision_function(extra_xs), dtype=np.float64)
    return out


def train_lowrank_arm_sweep(
    arm_cfg: dict[str, Any],
    train_clip: dict[str, Any],
    val_clip: dict[str, Any],
    calib_clip: dict[str, Any],
    test_clip: dict[str, Any],
    n_groups: int,
    device: torch.device,
    extra_clip: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按 LRS x SEEDS 扫描学习率, 取 val worst_group_fnr 跨 seed 均值最小者。"""
    tr = CONFIG["training"]
    rank = int(arm_cfg["rank"])
    method = str(arm_cfg["method"])
    reg_type = str(arm_cfg["reg_type"])
    reg_weight = float(arm_cfg["reg_weight"])

    lr_records = []
    best_lr = None
    best_lr_val = float("inf")
    best_runs = None

    for lr in LRS:
        runs_for_lr = []
        val_metrics = []
        t0 = time.time()
        for seed in SEEDS:
            common = dict(
                train_clip=train_clip,
                select_clip=val_clip,
                rank=rank,
                lr=lr,
                seed=seed,
                device=device,
                batch_size=int(tr["batch_size"]),
                max_epochs=int(tr["max_epochs"]),
                patience=int(tr["patience"]),
                reg_type=reg_type,
                reg_weight=reg_weight,
                select_metric=str(tr["select_metric"]),
                use_logit_head=bool(tr["use_logit_head"]),
                init_scale=float(tr["init_scale"]),
                init_bias=float(tr["init_bias"]),
                select_alpha=SELECT_ALPHA,
                n_groups=n_groups,
                return_history=True,
            )
            if method == "group_dro":
                scorer, best_val, history = train_lowrank_group_dro(
                    **common, dro_step_size=float(tr["dro_step_size"])
                )
            else:
                scorer, best_val, history = train_lowrank_bilinear(**common)

            val_s = np.asarray(score_clip(scorer, val_clip, device), dtype=np.float64)
            calib_s = np.asarray(score_clip(scorer, calib_clip, device), dtype=np.float64)
            test_s = np.asarray(score_clip(scorer, test_clip, device), dtype=np.float64)
            extra_s = np.asarray(score_clip(scorer, extra_clip, device), dtype=np.float64) if extra_clip is not None else None
            val_m = float(best_val)
            best_entry = min(history, key=lambda h: float(h["val_metric"])) if history else {"epoch": 0}
            epochs_run = int(history[-1]["epoch"]) if history else 0
            early_stopped = bool(epochs_run < int(tr["max_epochs"]))
            val_metrics.append(val_m)
            run_entry = {
                "seed": int(seed),
                "lr": float(lr),
                "best_val_metric": val_m,
                "best_epoch": int(best_entry["epoch"]),
                "epochs_run": epochs_run,
                "early_stopped": early_stopped,
                "val_scores": val_s,
                "calib_scores": calib_s,
                "test_scores": test_s,
            }
            if extra_s is not None:
                run_entry["extra_scores"] = extra_s
            runs_for_lr.append(run_entry)

        vm_mean, vm_std = mean_std(val_metrics)
        lr_records.append({
            "lr": float(lr),
            "val_worst_group_fnr_mean": vm_mean,
            "val_worst_group_fnr_std": vm_std,
            "seconds": float(time.time() - t0),
        })
        if vm_mean < best_lr_val - 1e-12:
            best_lr_val = vm_mean
            best_lr = float(lr)
            best_runs = runs_for_lr

    dim = int(train_clip["image_features"].shape[1])
    selection = {
        "feature_dim": dim,
        "rank": rank,
        "trainable_matrix_params": int(2 * dim * rank),
        "trainable_total_params": int(2 * dim * rank + 2),
        "selected_lr": best_lr,
        "selected_val_worst_group_fnr_mean": float(best_lr_val),
        "lr_records": lr_records,
    }
    return best_runs, selection


def load_all_backbones() -> dict[str, dict[str, Any]]:
    calib_mask = np.asarray(np.load(ROOT / CONFIG["calib_mask_path"])).astype(bool)
    loaded = {}
    ref = None
    for bb in BACKBONES:
        t0 = time.time()
        train = build_backbone_split("train", backbone=bb)
        val = build_backbone_split("val", backbone=bb)
        test = build_backbone_split("test", backbone=bb)
        assert len(calib_mask) == len(train["labels"])
        train_proper = subset_clip(train, ~calib_mask)
        calib = subset_clip(train, calib_mask)
        overlap = verify_disjoint_split(train_proper, calib)
        assert overlap["is_disjoint"] is True, f"{bb} 切分泄漏: {overlap}"

        if ref is None:
            ref = (train, val, test)
        else:
            for sname, cur, base in zip(("train", "val", "test"), (train, val, test), ref):
                for key in ("labels", "groups", "ids", "image_ids"):
                    assert np.array_equal(cur[key], base[key]), f"{bb} 与基准在 {sname}.{key} 未对齐"

        dim = int(train["image_features"].shape[1])
        loaded[bb] = {
            "dim": dim,
            "train_proper": train_proper,
            "calib": calib,
            "val": val,
            "test": test,
            "split_overlap": overlap,
            "load_seconds": float(time.time() - t0),
        }
        print(
            f"[数据就绪] {bb} (dim={dim}) | train_proper={len(train_proper['labels'])} "
            f"calib={len(calib['labels'])} val={len(val['labels'])} test={len(test['labels'])} | "
            f"overlap={overlap} ({loaded[bb]['load_seconds']:.1f}s)",
            flush=True,
        )
    return loaded


def run_panel_a(data_by_bb: dict[str, dict[str, Any]], device: torch.device) -> dict[str, Any]:
    print("\n================ Panel A: 四策略组内最坏组泛化 (双骨干) ================", flush=True)
    panel_results = {"backbones": {}, "within_backbone_paired": {}, "cross_backbone_paired": {}}
    rep_scores: dict[str, dict[str, dict[str, np.ndarray]]] = {bb: {} for bb in BACKBONES}

    for bb in BACKBONES:
        d = data_by_bb[bb]
        bb_models = {}
        print(f"\n--- Backbone: {bb} (dim={d['dim']}) ---", flush=True)

        # 1. r0_cosine
        cos_val = cosine_scores(d["val"])
        cos_calib = cosine_scores(d["calib"])
        cos_test = cosine_scores(d["test"])
        cos_eval = evaluate_run_panel_a(cos_val, cos_calib, cos_test, d["val"], d["calib"], d["test"], ALPHAS)
        cos_summary, _ = aggregate_panel_a_runs([{"seed": 0, "eval": cos_eval}], ALPHAS)
        cos_summary["feature_dim"] = d["dim"]
        cos_summary["trainable_params"] = 0
        bb_models["r0_cosine"] = cos_summary
        rep_scores[bb]["r0_cosine"] = {
            "val": cos_val, "calib": cos_calib, "test": cos_test,
            "acc_thr": float(cos_eval["val_accuracy_threshold"]),
        }
        a05 = cos_summary["by_alpha"]["alpha=0.05"]
        print(
            f"  [r0_cosine] acc={cos_summary['test_accuracy_mean']:.2%} auc={cos_summary['overall_auc_mean']:.4f} "
            f"g0_auc={cos_summary['per_group_auc'][STRATEGY_NAMES[0]]['mean']:.4f} | "
            f"@5% p={a05['worst_group_fpr_mean']:.2%} q={a05['worst_group_fnr_mean']:.2%} p+q={a05['p_plus_q_mean']:.4f}",
            flush=True,
        )

        # 2. Logistic probes: pure_image, pure_text, linear_probe
        for kind in ("pure_image", "pure_text", "linear_probe"):
            fit = fit_logistic_probe(kind, d["train_proper"], d["val"], d["calib"], d["test"], N_GROUPS)
            ev = evaluate_run_panel_a(
                fit["val_scores"], fit["calib_scores"], fit["test_scores"],
                d["val"], d["calib"], d["test"], ALPHAS,
            )
            summ, _ = aggregate_panel_a_runs([{"seed": 0, "eval": ev}], ALPHAS)
            summ["feature_dim"] = fit["feature_dim"]
            summ["trainable_params"] = fit["trainable_params"]
            summ["selected_C"] = fit["selected_C"]
            summ["c_records"] = fit["c_records"]
            bb_models[kind] = summ
            rep_scores[bb][kind] = {
                "val": fit["val_scores"], "calib": fit["calib_scores"], "test": fit["test_scores"],
                "acc_thr": float(ev["val_accuracy_threshold"]),
            }
            a05 = summ["by_alpha"]["alpha=0.05"]
            print(
                f"  [{kind}] C={fit['selected_C']} acc={summ['test_accuracy_mean']:.2%} "
                f"auc={summ['overall_auc_mean']:.4f} g0_auc={summ['per_group_auc'][STRATEGY_NAMES[0]]['mean']:.4f} | "
                f"@5% p={a05['worst_group_fpr_mean']:.2%} q={a05['worst_group_fnr_mean']:.2%} p+q={a05['p_plus_q_mean']:.4f}",
                flush=True,
            )

        # 3. Low-rank arms (ERM & Group DRO)
        for arm in CONFIG["panel_a_lowrank_arms"]:
            runs, sel = train_lowrank_arm_sweep(
                arm, d["train_proper"], d["val"], d["calib"], d["test"], N_GROUPS, device
            )
            for r in runs:
                r["eval"] = evaluate_run_panel_a(
                    r["val_scores"], r["calib_scores"], r["test_scores"],
                    d["val"], d["calib"], d["test"], ALPHAS,
                )
            summ, rep_idx = aggregate_panel_a_runs(runs, ALPHAS)
            summ.update(sel)
            bb_models[arm["name"]] = summ
            rep_run = runs[rep_idx]
            rep_scores[bb][arm["name"]] = {
                "val": rep_run["val_scores"],
                "calib": rep_run["calib_scores"],
                "test": rep_run["test_scores"],
                "acc_thr": float(rep_run["eval"]["val_accuracy_threshold"]),
            }
            a05 = summ["by_alpha"]["alpha=0.05"]
            print(
                f"  [{arm['name']}] lr={sel['selected_lr']} params={sel['trainable_matrix_params']} "
                f"acc={summ['test_accuracy_mean']:.2%}±{summ['test_accuracy_std']:.2%} "
                f"auc={summ['overall_auc_mean']:.4f} g0_auc={summ['per_group_auc'][STRATEGY_NAMES[0]]['mean']:.4f} | "
                f"@5% p={a05['worst_group_fpr_mean']:.2%}±{a05['worst_group_fpr_std']:.2%} "
                f"q={a05['worst_group_fnr_mean']:.2%}±{a05['worst_group_fnr_std']:.2%} "
                f"p+q={a05['p_plus_q_mean']:.4f}",
                flush=True,
            )

        panel_results["backbones"][bb] = {
            "dim": d["dim"],
            "split_overlap": d["split_overlap"],
            "alpha_feasibility": alpha_feasibility(
                d["calib"]["labels"], d["calib"]["groups"], N_GROUPS, level=LEVEL, delta=DELTA
            ),
            "models": bb_models,
        }

    # --- 配对 bootstrap: 骨干内对比 (vs r0_cosine, 低秩 vs linear_probe) ---
    ref_calib = data_by_bb[BACKBONES[0]]["calib"]
    ref_test = data_by_bb[BACKBONES[0]]["test"]
    g0_mask = np.asarray(ref_test["groups"]) == 0
    model_names = list(panel_results["backbones"][BACKBONES[0]]["models"].keys())

    for bb in BACKBONES:
        within = {}
        for mname in model_names:
            if mname == "r0_cosine":
                continue
            comp_cos = {"by_alpha": {}}
            for alpha in PAIRED_ALPHAS:
                comp_cos["by_alpha"][f"alpha={alpha}"] = bootstrap_paired_worst_fnr_diff(
                    rep_scores[bb][mname]["calib"], rep_scores[bb]["r0_cosine"]["calib"],
                    ref_calib["labels"], ref_calib["groups"], ref_calib["ids"],
                    rep_scores[bb][mname]["test"], rep_scores[bb]["r0_cosine"]["test"],
                    ref_test["labels"], ref_test["groups"], ref_test["ids"],
                    alpha=alpha, n_groups=N_GROUPS, level=LEVEL,
                    n_boot=N_BOOT, seed=BOOT_SEED, delta=DELTA,
                )
            comp_cos["g0_auc_diff"] = bootstrap_paired_auc_diff(
                rep_scores[bb][mname]["test"], rep_scores[bb]["r0_cosine"]["test"],
                ref_test["labels"], ref_test["ids"], mask=g0_mask, n_boot=N_BOOT, seed=BOOT_SEED,
            )
            comp_cos["acc_diff"] = clustered_paired_accuracy_test(
                rep_scores[bb][mname]["test"], rep_scores[bb][mname]["acc_thr"],
                rep_scores[bb]["r0_cosine"]["test"], rep_scores[bb]["r0_cosine"]["acc_thr"],
                ref_test["labels"], ref_test["ids"], n_boot=N_BOOT, seed=BOOT_SEED,
            )
            within[f"{mname}_vs_r0_cosine"] = comp_cos

            if mname.startswith("lowrank_"):
                comp_lp = {"by_alpha": {}}
                for alpha in PAIRED_ALPHAS:
                    comp_lp["by_alpha"][f"alpha={alpha}"] = bootstrap_paired_worst_fnr_diff(
                        rep_scores[bb][mname]["calib"], rep_scores[bb]["linear_probe"]["calib"],
                        ref_calib["labels"], ref_calib["groups"], ref_calib["ids"],
                        rep_scores[bb][mname]["test"], rep_scores[bb]["linear_probe"]["test"],
                        ref_test["labels"], ref_test["groups"], ref_test["ids"],
                        alpha=alpha, n_groups=N_GROUPS, level=LEVEL,
                        n_boot=N_BOOT, seed=BOOT_SEED + 1, delta=DELTA,
                    )
                comp_lp["g0_auc_diff"] = bootstrap_paired_auc_diff(
                    rep_scores[bb][mname]["test"], rep_scores[bb]["linear_probe"]["test"],
                    ref_test["labels"], ref_test["ids"], mask=g0_mask, n_boot=N_BOOT, seed=BOOT_SEED + 1,
                )
                within[f"{mname}_vs_linear_probe"] = comp_lp

        panel_results["within_backbone_paired"][bb] = within

    # --- 配对 bootstrap: 跨骨干对比 (vit_l14 - vit_b32) ---
    cross = {}
    for mname in model_names:
        entry = {"by_alpha": {}}
        for alpha in PAIRED_ALPHAS:
            entry["by_alpha"][f"alpha={alpha}"] = bootstrap_paired_worst_fnr_diff(
                rep_scores["vit_l14"][mname]["calib"], rep_scores["vit_b32"][mname]["calib"],
                ref_calib["labels"], ref_calib["groups"], ref_calib["ids"],
                rep_scores["vit_l14"][mname]["test"], rep_scores["vit_b32"][mname]["test"],
                ref_test["labels"], ref_test["groups"], ref_test["ids"],
                alpha=alpha, n_groups=N_GROUPS, level=LEVEL,
                n_boot=N_BOOT, seed=BOOT_SEED + 2, delta=DELTA,
            )
        entry["g0_auc_diff"] = bootstrap_paired_auc_diff(
            rep_scores["vit_l14"][mname]["test"], rep_scores["vit_b32"][mname]["test"],
            ref_test["labels"], ref_test["ids"], mask=g0_mask, n_boot=N_BOOT, seed=BOOT_SEED + 2,
        )
        entry["overall_auc_diff"] = bootstrap_paired_auc_diff(
            rep_scores["vit_l14"][mname]["test"], rep_scores["vit_b32"][mname]["test"],
            ref_test["labels"], ref_test["ids"], mask=None, n_boot=N_BOOT, seed=BOOT_SEED + 2,
        )
        entry["acc_diff"] = clustered_paired_accuracy_test(
            rep_scores["vit_l14"][mname]["test"], rep_scores["vit_l14"][mname]["acc_thr"],
            rep_scores["vit_b32"][mname]["test"], rep_scores["vit_b32"][mname]["acc_thr"],
            ref_test["labels"], ref_test["ids"], n_boot=N_BOOT, seed=BOOT_SEED + 2,
        )
        cross[mname] = entry
        d05 = entry["by_alpha"]["alpha=0.05"]
        print(
            f"  [跨骨干 Δ(L/14 - B/32)] {mname:28s} | Δq@5%={d05['diff_point']:+.2%} "
            f"[{d05['ci95'][0]:+.2%}, {d05['ci95'][1]:+.2%}] p={d05['p_value']:.4f} | "
            f"Δg0_AUC={entry['g0_auc_diff']['diff']:+.4f} | Δacc={entry['acc_diff']['diff_point']:+.2%}",
            flush=True,
        )
    panel_results["cross_backbone_paired"] = cross
    return panel_results


def _remap_seen_clip(clip: dict[str, Any], seen_gids: list[int]) -> dict[str, Any]:
    mapping = {int(g): i for i, g in enumerate(seen_gids)}
    mask = np.isin(np.asarray(clip["groups"]), seen_gids)
    sub = {k: np.array(v[mask], copy=True) for k, v in clip.items()}
    sub["groups"] = np.array([mapping[int(g)] for g in sub["groups"]], dtype=np.int64)
    return sub


def _eval_unseen_run(
    val_s: np.ndarray,
    calib_s: np.ndarray,
    unseen_s: np.ndarray,
    seen_s: np.ndarray,
    fold_val: dict[str, Any],
    fold_calib: dict[str, Any],
    fold_unseen: dict[str, Any],
    fold_seen: dict[str, Any],
    alphas: list[float],
) -> dict[str, Any]:
    n_train_groups = N_GROUPS - 1
    unseen_y = np.asarray(fold_unseen["labels"], dtype=bool)
    unseen_g = np.zeros(len(unseen_y), dtype=np.int64)
    calib_y = np.asarray(fold_calib["labels"], dtype=bool)
    calib_g = np.asarray(fold_calib["groups"], dtype=np.int64)
    seen_y = np.asarray(fold_seen["labels"], dtype=bool)
    seen_g = np.asarray(fold_seen["groups"], dtype=np.int64)

    acc_thr, _ = best_accuracy_threshold(val_s, np.asarray(fold_val["labels"], dtype=bool))
    unseen_acc = float(((unseen_s > acc_thr) == unseen_y).mean())
    unseen_auc = float(roc_auc_score(unseen_y, unseen_s))

    by_alpha = {}
    for alpha in alphas:
        thr, _ = calibrate_stratified(calib_s, calib_y, calib_g, alpha, n_train_groups, level=LEVEL, delta=DELTA)
        u_fpr = float(worst_group_fpr(unseen_s, thr, unseen_y, unseen_g, 1))
        u_fnr = float(worst_group_fnr(unseen_s, thr, unseen_y, unseen_g, 1))
        s_fpr = float(worst_group_fpr(seen_s, thr, seen_y, seen_g, n_train_groups))
        s_fnr = float(worst_group_fnr(seen_s, thr, seen_y, seen_g, n_train_groups))
        by_alpha[f"alpha={alpha}"] = {
            "threshold": float(thr),
            "unseen_fpr": u_fpr,
            "unseen_fnr": u_fnr,
            "unseen_p_plus_q": u_fpr + u_fnr,
            "seen_worst_fpr": s_fpr,
            "seen_worst_fnr": s_fnr,
        }
    return {
        "unseen_accuracy": unseen_acc,
        "unseen_auc": unseen_auc,
        "by_alpha": by_alpha,
    }


def run_panel_b(data_by_bb: dict[str, dict[str, Any]], device: torch.device) -> dict[str, Any]:
    print("\n================ Panel B: 留一造假策略四折泛化 (双骨干) ================", flush=True)
    panel_alphas = [float(a) for a in CONFIG["panel_b_alphas"]]
    n_train_groups = N_GROUPS - 1
    out = {
        "note": "跨未见造假策略与校准集不具备可交换性，无保形风险控制理论保证，仅报告实测未见策略迁移操作点",
        "backbones": {bb: {"folds": {}, "summary": {}} for bb in BACKBONES},
        "cross_backbone_fold_diff": {},
    }

    model_list = ["r0_cosine", "linear_probe"] + [a["name"] for a in CONFIG["panel_b_lowrank_arms"]]
    fold_rep_scores: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {
        bb: {g: {} for g in range(N_GROUPS)} for bb in BACKBONES
    }

    for held_out in range(N_GROUPS):
        seen_gids = [g for g in range(N_GROUPS) if g != held_out]
        strat_name = STRATEGY_NAMES[held_out]
        print(f"\n--- Fold {held_out}: held_out={strat_name} ---", flush=True)

        for bb in BACKBONES:
            d = data_by_bb[bb]
            f_train = _remap_seen_clip(d["train_proper"], seen_gids)
            f_calib = _remap_seen_clip(d["calib"], seen_gids)
            f_val = _remap_seen_clip(d["val"], seen_gids)
            f_seen = _remap_seen_clip(d["test"], seen_gids)
            unseen_mask = np.asarray(d["test"]["groups"]) == held_out
            f_unseen = {k: np.array(v[unseen_mask], copy=True) for k, v in d["test"].items()}
            f_unseen["groups"] = np.zeros(len(f_unseen["labels"]), dtype=np.int64)

            # 零泄漏断言
            assert verify_disjoint_split(f_train, f_calib)["is_disjoint"] is True
            assert verify_disjoint_split(f_train, f_unseen)["is_disjoint"] is True
            assert verify_disjoint_split(f_calib, f_unseen)["is_disjoint"] is True

            fold_models = {}

            # 1. r0_cosine
            ev = _eval_unseen_run(
                cosine_scores(f_val), cosine_scores(f_calib),
                cosine_scores(f_unseen), cosine_scores(f_seen),
                f_val, f_calib, f_unseen, f_seen, panel_alphas,
            )
            fold_models["r0_cosine"] = _agg_unseen([{"seed": 0, "eval": ev}], panel_alphas)
            fold_rep_scores[bb][held_out]["r0_cosine"] = {
                "calib": cosine_scores(f_calib), "unseen": cosine_scores(f_unseen)
            }

            # 2. linear_probe
            lp = fit_logistic_probe("linear_probe", f_train, f_val, f_calib, f_unseen, n_train_groups, extra_clip=f_seen)
            ev = _eval_unseen_run(
                lp["val_scores"], lp["calib_scores"], lp["test_scores"], lp["extra_scores"],
                f_val, f_calib, f_unseen, f_seen, panel_alphas,
            )
            lp_agg = _agg_unseen([{"seed": 0, "eval": ev}], panel_alphas)
            lp_agg["selected_C"] = lp["selected_C"]
            fold_models["linear_probe"] = lp_agg
            fold_rep_scores[bb][held_out]["linear_probe"] = {
                "calib": lp["calib_scores"], "unseen": lp["test_scores"]
            }

            # 3. Low-rank arms
            for arm in CONFIG["panel_b_lowrank_arms"]:
                runs, sel = train_lowrank_arm_sweep(
                    arm, f_train, f_val, f_calib, f_unseen, n_train_groups, device, extra_clip=f_seen
                )
                for r in runs:
                    r["eval"] = _eval_unseen_run(
                        r["val_scores"], r["calib_scores"], r["test_scores"], r["extra_scores"],
                        f_val, f_calib, f_unseen, f_seen, panel_alphas,
                    )
                agg = _agg_unseen(runs, panel_alphas)
                agg["selected_lr"] = sel["selected_lr"]
                fold_models[arm["name"]] = agg
                q05_mean = agg["by_alpha"]["alpha=0.05"]["unseen_fnr_mean"]
                rep_i = int(np.argmin([abs(r["eval"]["by_alpha"]["alpha=0.05"]["unseen_fnr"] - q05_mean) for r in runs]))
                fold_rep_scores[bb][held_out][arm["name"]] = {
                    "calib": runs[rep_i]["calib_scores"],
                    "unseen": runs[rep_i]["test_scores"],
                }

            out["backbones"][bb]["folds"][str(held_out)] = {
                "held_out_gid": held_out,
                "held_out_strategy": strat_name,
                "models": fold_models,
            }
            line = " | ".join(
                f"{m}: q5={fold_models[m]['by_alpha']['alpha=0.05']['unseen_fnr_mean']:.2%} "
                f"p5={fold_models[m]['by_alpha']['alpha=0.05']['unseen_fpr_mean']:.2%} "
                f"auc={fold_models[m]['unseen_auc_mean']:.4f}"
                for m in model_list
            )
            print(f"  [{bb}] {line}", flush=True)

        # 跨骨干同折配对 bootstrap (alpha=0.05 unseen FNR 与 unseen AUC)
        d0 = data_by_bb[BACKBONES[0]]
        f_calib_ref = _remap_seen_clip(d0["calib"], seen_gids)
        unseen_mask = np.asarray(d0["test"]["groups"]) == held_out
        f_unseen_ref = {k: np.array(v[unseen_mask], copy=True) for k, v in d0["test"].items()}
        f_unseen_ref["groups"] = np.zeros(len(f_unseen_ref["labels"]), dtype=np.int64)

        fold_diff = {}
        for m in model_list:
            # 用 calib(3组) + unseen(1组) 的配文聚类配对 bootstrap
            fnr_diff = _bootstrap_paired_unseen_fnr_diff(
                fold_rep_scores["vit_l14"][held_out][m]["calib"],
                fold_rep_scores["vit_l14"][held_out][m]["unseen"],
                fold_rep_scores["vit_b32"][held_out][m]["calib"],
                fold_rep_scores["vit_b32"][held_out][m]["unseen"],
                f_calib_ref, f_unseen_ref, alpha=0.05, n_train_groups=n_train_groups,
                n_boot=N_BOOT, seed=BOOT_SEED + 100 + held_out,
            )
            auc_diff = bootstrap_paired_auc_diff(
                fold_rep_scores["vit_l14"][held_out][m]["unseen"],
                fold_rep_scores["vit_b32"][held_out][m]["unseen"],
                f_unseen_ref["labels"], f_unseen_ref["ids"],
                n_boot=N_BOOT, seed=BOOT_SEED + 200 + held_out,
            )
            fold_diff[m] = {"unseen_fnr_diff_at_0.05": fnr_diff, "unseen_auc_diff": auc_diff}
        out["cross_backbone_fold_diff"][str(held_out)] = {
            "held_out_strategy": strat_name,
            "models": fold_diff,
        }

    # 四折汇总 (均值与最坏折)
    for bb in BACKBONES:
        summary = {}
        for m in model_list:
            q5_folds = [out["backbones"][bb]["folds"][str(g)]["models"][m]["by_alpha"]["alpha=0.05"]["unseen_fnr_mean"] for g in range(N_GROUPS)]
            p5_folds = [out["backbones"][bb]["folds"][str(g)]["models"][m]["by_alpha"]["alpha=0.05"]["unseen_fpr_mean"] for g in range(N_GROUPS)]
            auc_folds = [out["backbones"][bb]["folds"][str(g)]["models"][m]["unseen_auc_mean"] for g in range(N_GROUPS)]
            worst_g = int(np.argmax(q5_folds))
            summary[m] = {
                "mean_unseen_fnr_at_0.05": float(np.mean(q5_folds)),
                "worst_unseen_fnr_at_0.05": float(q5_folds[worst_g]),
                "worst_unseen_fold": worst_g,
                "worst_unseen_strategy": STRATEGY_NAMES[worst_g],
                "mean_unseen_fpr_at_0.05": float(np.mean(p5_folds)),
                "max_unseen_fpr_at_0.05": float(np.max(p5_folds)),
                "mean_unseen_auc": float(np.mean(auc_folds)),
                "min_unseen_auc": float(np.min(auc_folds)),
            }
        out["backbones"][bb]["summary"] = summary
    return out


def _agg_unseen(runs: list[dict[str, Any]], alphas: list[float]) -> dict[str, Any]:
    acc_m, acc_s = mean_std([r["eval"]["unseen_accuracy"] for r in runs])
    auc_m, auc_s = mean_std([r["eval"]["unseen_auc"] for r in runs])
    by_a = {}
    for alpha in alphas:
        ak = f"alpha={alpha}"
        uf_m, uf_s = mean_std([r["eval"]["by_alpha"][ak]["unseen_fpr"] for r in runs])
        uq_m, uq_s = mean_std([r["eval"]["by_alpha"][ak]["unseen_fnr"] for r in runs])
        upq_m, upq_s = mean_std([r["eval"]["by_alpha"][ak]["unseen_p_plus_q"] for r in runs])
        sq_m, sq_s = mean_std([r["eval"]["by_alpha"][ak]["seen_worst_fnr"] for r in runs])
        by_a[ak] = {
            "unseen_fpr_mean": uf_m,
            "unseen_fpr_std": uf_s,
            "unseen_fnr_mean": uq_m,
            "unseen_fnr_std": uq_s,
            "unseen_p_plus_q_mean": upq_m,
            "unseen_p_plus_q_std": upq_s,
            "seen_worst_fnr_mean": sq_m,
            "seen_worst_fnr_std": sq_s,
        }
    return {
        "n_seeds": len(runs),
        "unseen_accuracy_mean": acc_m,
        "unseen_accuracy_std": acc_s,
        "unseen_auc_mean": auc_m,
        "unseen_auc_std": auc_s,
        "by_alpha": by_a,
    }


def _bootstrap_paired_unseen_fnr_diff(
    calib_a: np.ndarray,
    unseen_a: np.ndarray,
    calib_b: np.ndarray,
    unseen_b: np.ndarray,
    fold_calib: dict[str, Any],
    fold_unseen: dict[str, Any],
    alpha: float,
    n_train_groups: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    cy = np.asarray(fold_calib["labels"], dtype=bool)
    cg = np.asarray(fold_calib["groups"], dtype=np.int64)
    cids = np.asarray(fold_calib["ids"])
    uy = np.asarray(fold_unseen["labels"], dtype=bool)
    ug = np.zeros(len(uy), dtype=np.int64)
    uids = np.asarray(fold_unseen["ids"])

    ta, _ = calibrate_stratified(calib_a, cy, cg, alpha, n_train_groups, level=LEVEL, delta=DELTA)
    tb, _ = calibrate_stratified(calib_b, cy, cg, alpha, n_train_groups, level=LEVEL, delta=DELTA)
    fa = float(worst_group_fnr(unseen_a, ta, uy, ug, 1))
    fb = float(worst_group_fnr(unseen_b, tb, uy, ug, 1))
    point_diff = fa - fb

    c_uniq, c_inv = np.unique(cids, return_inverse=True)
    c_rows = [np.flatnonzero(c_inv == i) for i in range(len(c_uniq))]
    u_uniq, u_inv = np.unique(uids, return_inverse=True)
    u_rows = [np.flatnonzero(u_inv == i) for i in range(len(u_uniq))]
    rng = np.random.default_rng(seed)

    diffs = []
    for _ in range(n_boot):
        c_idx = np.concatenate([c_rows[int(i)] for i in rng.integers(0, len(c_uniq), size=len(c_uniq))])
        u_idx = np.concatenate([u_rows[int(i)] for i in rng.integers(0, len(u_uniq), size=len(u_uniq))])
        ta_b, _ = calibrate_stratified(calib_a[c_idx], cy[c_idx], cg[c_idx], alpha, n_train_groups, level=LEVEL, delta=DELTA)
        tb_b, _ = calibrate_stratified(calib_b[c_idx], cy[c_idx], cg[c_idx], alpha, n_train_groups, level=LEVEL, delta=DELTA)
        fa_b = float(worst_group_fnr(unseen_a[u_idx], ta_b, uy[u_idx], ug[u_idx], 1))
        fb_b = float(worst_group_fnr(unseen_b[u_idx], tb_b, uy[u_idx], ug[u_idx], 1))
        diffs.append(fa_b - fb_b)

    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_pos = float((arr >= 0.0).mean())
    p_neg = float((arr <= 0.0).mean())
    return {
        "fnr_a": fa,
        "fnr_b": fb,
        "diff": float(point_diff),
        "ci95": [float(lo), float(hi)],
        "p_value": float(min(1.0, 2.0 * min(p_pos, p_neg))),
    }


def run_panel_c(device: torch.device) -> dict[str, Any]:
    print("\n================ Panel C: 特征空间推理效率 (512 维 vs 768 维) ================", flush=True)
    eff = CONFIG["efficiency"]
    warmup = int(eff["warmup"])
    repeats = int(eff["repeats"])
    batch_sizes = [int(b) for b in eff["batch_sizes"]]
    ranks = [int(r) for r in eff["ranks"]]
    dims = {"vit_b32": 512, "vit_l14": 768}

    results = {"device": str(device), "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "by_backbone": {}}

    def bench_fn(fn):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for _ in range(warmup):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / repeats * 1000.0
            peak_mb = float(torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0
        return float(dt), peak_mb

    for bb, dim in dims.items():
        bb_eff = {"dim": dim, "models": {}}
        torch.manual_seed(0)
        for bs in batch_sizes:
            fi = torch.randn(bs, dim, device=device)
            ft = torch.randn(bs, dim, device=device)
            fi = torch.nn.functional.normalize(fi, dim=-1)
            ft = torch.nn.functional.normalize(ft, dim=-1)

            # r0_cosine
            ms, mb = bench_fn(lambda: (fi * ft).sum(-1))
            bb_eff["models"].setdefault("r0_cosine", {"trainable_params": 0, "latencies": {}})
            bb_eff["models"]["r0_cosine"]["latencies"][f"bs={bs}"] = {
                "ms_per_batch": ms, "samples_per_sec": float(bs / (ms / 1000.0)), "peak_vram_mb": mb
            }

            # linear_probe
            w_lp = torch.randn(3 * dim, device=device)
            b_lp = torch.zeros(1, device=device)
            ms, mb = bench_fn(lambda: torch.cat([fi, ft, fi * ft], dim=-1) @ w_lp + b_lp)
            bb_eff["models"].setdefault("linear_probe", {"trainable_params": 3 * dim + 1, "latencies": {}})
            bb_eff["models"]["linear_probe"]["latencies"][f"bs={bs}"] = {
                "ms_per_batch": ms, "samples_per_sec": float(bs / (ms / 1000.0)), "peak_vram_mb": mb
            }

            for r in ranks:
                scorer = LowRankBilinearScorer(dim=dim, rank=r).to(device).eval()
                with torch.no_grad():
                    scorer.U.normal_(0.0, 0.05)
                    scorer.V.normal_(0.0, 0.05)
                    m_merged = torch.eye(dim, device=device) + scorer.delta_matrix()
                    max_err = float((scorer(fi, ft) - ((fi @ m_merged) * ft).sum(-1)).abs().max().item())

                ms_u, mb_u = bench_fn(lambda s=scorer: s(fi, ft))
                ms_m, mb_m = bench_fn(lambda m=m_merged: ((fi @ m) * ft).sum(-1))

                ukey = f"lowrank_unmerged_r{r}"
                mkey = f"lowrank_merged_r{r}"
                bb_eff["models"].setdefault(ukey, {"trainable_params": 2 * dim * r, "latencies": {}})
                bb_eff["models"].setdefault(mkey, {"trainable_params": 2 * dim * r, "merged_elements": dim * dim, "max_merge_diff": max_err, "latencies": {}})
                bb_eff["models"][mkey]["max_merge_diff"] = max(bb_eff["models"][mkey]["max_merge_diff"], max_err)
                bb_eff["models"][ukey]["latencies"][f"bs={bs}"] = {
                    "ms_per_batch": ms_u, "samples_per_sec": float(bs / (ms_u / 1000.0)), "peak_vram_mb": mb_u
                }
                bb_eff["models"][mkey]["latencies"][f"bs={bs}"] = {
                    "ms_per_batch": ms_m, "samples_per_sec": float(bs / (ms_m / 1000.0)), "peak_vram_mb": mb_m
                }

        results["by_backbone"][bb] = bb_eff
        print(
            f"  [{bb} dim={dim}] bs=256 ms/batch: cosine={bb_eff['models']['r0_cosine']['latencies']['bs=256']['ms_per_batch']:.4f} | "
            f"r8_merged={bb_eff['models']['lowrank_merged_r8']['latencies']['bs=256']['ms_per_batch']:.4f} | "
            f"r32_merged={bb_eff['models']['lowrank_merged_r32']['latencies']['bs=256']['ms_per_batch']:.4f} | "
            f"max_err={bb_eff['models']['lowrank_merged_r32']['max_merge_diff']:.2e}",
            flush=True,
        )
    return results


def plot_cross_backbone(panel_a: dict[str, Any], panel_b: dict[str, Any], out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=180)
    c_b32 = "#4C78A8"
    c_l14 = "#E45756"

    # (a) Panel A: alpha=0.05 最坏组漏放率对比
    ax = axes[0, 0]
    order = [
        ("r0_cosine", "零样本余弦"),
        ("pure_image", "纯图像探针"),
        ("pure_text", "纯文本探针"),
        ("linear_probe", "线性探针"),
        ("lowrank_erm_r8_none", "低秩 r=8"),
        ("lowrank_erm_r16_none", "低秩 r=16"),
        ("lowrank_erm_r32_nuclear_1e-4", "低秩 r=32\n核范数"),
        ("lowrank_group_dro_r8_none", "最坏组优化\nr=8"),
    ]
    x = np.arange(len(order))
    w = 0.36
    b32_q = [panel_a["backbones"]["vit_b32"]["models"][k]["by_alpha"]["alpha=0.05"]["worst_group_fnr_mean"] * 100 for k, _ in order]
    b32_e = [panel_a["backbones"]["vit_b32"]["models"][k]["by_alpha"]["alpha=0.05"]["worst_group_fnr_std"] * 100 for k, _ in order]
    l14_q = [panel_a["backbones"]["vit_l14"]["models"][k]["by_alpha"]["alpha=0.05"]["worst_group_fnr_mean"] * 100 for k, _ in order]
    l14_e = [panel_a["backbones"]["vit_l14"]["models"][k]["by_alpha"]["alpha=0.05"]["worst_group_fnr_std"] * 100 for k, _ in order]

    bars1 = ax.bar(x - w / 2, b32_q, w, yerr=b32_e, capsize=3, label="ViT-B/32 (512 维)", color=c_b32, alpha=0.9)
    bars2 = ax.bar(x + w / 2, l14_q, w, yerr=l14_e, capsize=3, label="ViT-L/14 (768 维)", color=c_l14, alpha=0.9)
    ax.axhline(95.0, color="#666666", linestyle="--", linewidth=1.1, label="平凡参考线 (1 - α = 95%)")
    for b, err in zip(bars1, b32_e):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + err + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    for b, err in zip(bars2, l14_e):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + err + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.5)
    ax.set_ylabel("最坏组漏放率 (%)，越低越好")
    ax.set_ylim(0, 112)
    ax.set_title("(a) 名义误伤率 5% 约束下最坏组漏放率对比 (95% 置信保形控制)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")

    # (b) alpha 扫描权衡曲线
    ax = axes[0, 1]
    alpha_pct = [a * 100 for a in ALPHAS]
    curve_specs = [
        ("r0_cosine", "零样本余弦", "#7F7F7F", "o"),
        ("linear_probe", "线性探针", "#F58518", "s"),
        ("lowrank_erm_r8_none", "低秩 r=8", "#54A24B", "^"),
        ("lowrank_erm_r32_nuclear_1e-4", "低秩 r=32 核范数", "#E45756", "D"),
    ]
    for mkey, mlbl, col, mk in curve_specs:
        y_b32 = [panel_a["backbones"]["vit_b32"]["models"][mkey]["by_alpha"][f"alpha={a}"]["worst_group_fnr_mean"] * 100 for a in ALPHAS]
        y_l14 = [panel_a["backbones"]["vit_l14"]["models"][mkey]["by_alpha"][f"alpha={a}"]["worst_group_fnr_mean"] * 100 for a in ALPHAS]
        ax.plot(alpha_pct, y_b32, linestyle="--", marker=mk, markersize=4.5, color=col, alpha=0.65, label=f"{mlbl} (B/32)")
        ax.plot(alpha_pct, y_l14, linestyle="-", marker=mk, markersize=5.5, linewidth=2.0, color=col, label=f"{mlbl} (L/14)")
    ax.set_xlabel("名义误伤率上限 α (%)")
    ax.set_ylabel("最坏组漏放率 (%)，越低越好")
    ax.set_ylim(30, 105)
    ax.set_title("(b) 误伤率上限—最坏组漏放率权衡曲线 (虚线 B/32，实线 L/14)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, loc="lower left")

    # (c) 四造假策略分拆漏放率 @ alpha=0.05
    ax = axes[1, 0]
    strat_labels = ["策略0\n图文语义检索", "策略1\n文文语义检索", "策略2\n场景相似检索", "策略3\n人物相似检索"]
    strat_keys = [STRATEGY_NAMES[i] for i in range(4)]
    xs = np.arange(4)
    w2 = 0.20
    m_cos_b32 = [panel_a["backbones"]["vit_b32"]["models"]["r0_cosine"]["by_alpha"]["alpha=0.05"]["per_group_fnr"][k]["mean"] * 100 for k in strat_keys]
    m_lr_b32 = [panel_a["backbones"]["vit_b32"]["models"]["lowrank_erm_r32_nuclear_1e-4"]["by_alpha"]["alpha=0.05"]["per_group_fnr"][k]["mean"] * 100 for k in strat_keys]
    m_cos_l14 = [panel_a["backbones"]["vit_l14"]["models"]["r0_cosine"]["by_alpha"]["alpha=0.05"]["per_group_fnr"][k]["mean"] * 100 for k in strat_keys]
    m_lr_l14 = [panel_a["backbones"]["vit_l14"]["models"]["lowrank_erm_r32_nuclear_1e-4"]["by_alpha"]["alpha=0.05"]["per_group_fnr"][k]["mean"] * 100 for k in strat_keys]

    ax.bar(xs - 1.5 * w2, m_cos_b32, w2, label="余弦 B/32", color="#9ECAE1")
    ax.bar(xs - 0.5 * w2, m_lr_b32, w2, label="低秩 r=32 B/32", color=c_b32)
    ax.bar(xs + 0.5 * w2, m_cos_l14, w2, label="余弦 L/14", color="#FCBBA1")
    ax.bar(xs + 1.5 * w2, m_lr_l14, w2, label="低秩 r=32 L/14", color=c_l14)
    ax.set_xticks(xs)
    ax.set_xticklabels(strat_labels, fontsize=8.5)
    ax.set_ylabel("各策略实测漏放率 (%) @ α=5%")
    ax.set_ylim(0, 112)
    ax.set_title("(c) 四种造假策略分拆表现 (对抗过滤瓶颈组与非瓶颈组)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, ncol=2, loc="upper right")

    # (d) Panel B: 留一造假策略四折未见漏放率 @ alpha=0.05
    ax = axes[1, 1]
    fold_labels = ["折0 留出\n图文语义", "折1 留出\n文文语义", "折2 留出\n场景相似", "折3 留出\n人物相似"]
    xf = np.arange(4)
    u_lp_b32 = [panel_b["backbones"]["vit_b32"]["folds"][str(g)]["models"]["linear_probe"]["by_alpha"]["alpha=0.05"]["unseen_fnr_mean"] * 100 for g in range(4)]
    u_lr_b32 = [panel_b["backbones"]["vit_b32"]["folds"][str(g)]["models"]["lowrank_erm_r32_nuclear_1e-4"]["by_alpha"]["alpha=0.05"]["unseen_fnr_mean"] * 100 for g in range(4)]
    u_lp_l14 = [panel_b["backbones"]["vit_l14"]["folds"][str(g)]["models"]["linear_probe"]["by_alpha"]["alpha=0.05"]["unseen_fnr_mean"] * 100 for g in range(4)]
    u_lr_l14 = [panel_b["backbones"]["vit_l14"]["folds"][str(g)]["models"]["lowrank_erm_r32_nuclear_1e-4"]["by_alpha"]["alpha=0.05"]["unseen_fnr_mean"] * 100 for g in range(4)]

    ax.bar(xf - 1.5 * w2, u_lp_b32, w2, label="线性探针 B/32", color="#9ECAE1")
    ax.bar(xf - 0.5 * w2, u_lr_b32, w2, label="低秩 r=32 B/32", color=c_b32)
    ax.bar(xf + 0.5 * w2, u_lp_l14, w2, label="线性探针 L/14", color="#FCBBA1")
    ax.bar(xf + 1.5 * w2, u_lr_l14, w2, label="低秩 r=32 L/14", color=c_l14)
    ax.set_xticks(xf)
    ax.set_xticklabels(fold_labels, fontsize=8.5)
    ax.set_ylabel("未见策略实测漏放率 (%) @ α=5%")
    ax.set_ylim(0, 112)
    ax.set_title("(d) 留一造假策略四折泛化 (无保形保证，实测迁移漏放率)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, ncol=2, loc="upper right")

    fig.suptitle("跨视觉语言骨干对照实验：基础尺寸 (ViT-B/32, 512 维) vs 大尺寸 (ViT-L/14, 768 维)", fontsize=13, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[图表保存] {out_path}", flush=True)


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device} | 校准口径: {LEVEL} (delta={DELTA}) | seeds={SEEDS}", flush=True)

    data_by_bb = load_all_backbones()
    panel_a = run_panel_a(data_by_bb, device)
    panel_b = run_panel_b(data_by_bb, device)
    panel_c = run_panel_c(device)

    plot_cross_backbone(panel_a, panel_b, OUT_PNG)

    payload = {
        "config": CONFIG,
        "runtime_seconds": float(time.time() - t_all),
        "panel_a_in_distribution": panel_a,
        "panel_b_leave_one_strategy_out": panel_b,
        "panel_c_inference_efficiency": panel_c,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[结果保存] {OUT_JSON} | 总耗时 {payload['runtime_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
