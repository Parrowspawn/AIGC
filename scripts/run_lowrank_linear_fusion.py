"""低秩双线性打分器与 1536 维线性探针轻量融合对照实验。

同时验证两种融合方案:
- 做法一 (分数加权融合): 在验证集上标准化并扫描权重 w in [0, 1] (按最坏组漏放率最小选 w*),
  同时对比零调参等权 w=0.5, 权重固定后在独立校准集按 95% 置信度分层保形风险控制重校准。
- 做法二 (联合训练残差线性分支): LowRankLinearHybridScorer (仅增 1536 个参数, 零初始化起点为余弦),
  在验证集按最坏组漏放率选学习率与早停, 独立校准集保形校准。

覆盖两套面板:
- Panel A: 留一造假策略四折未见泛化 (检验是否兼顾最难未见折与四折均值)
- Panel B: 四策略全训练组内最坏组对照 (检验全可见条件下是否提升最坏组漏放率)

运行: C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts\\run_lowrank_linear_fusion.py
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
from src.evaluation import best_accuracy_threshold
from src.stats import (
    bootstrap_paired_worst_fnr_diff,
    worst_group_fnr,
    worst_group_fpr,
)
from src.training import (
    apply_score_fusion,
    fit_score_fusion,
    score_clip,
    train_lowrank_bilinear,
    train_lowrank_linear_hybrid,
)

def _parse_config_path(default_rel: str) -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=str(ROOT / default_rel))
    args, _ = parser.parse_known_args()
    return Path(args.config)


CONFIG_PATH = _parse_config_path("configs/exp_lowrank_linear_fusion.json")
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
BACKBONE = str(CONFIG.get("backbone", "vit_b32"))
OUT_JSON = ROOT / CONFIG["output_json"]
OUT_PNG = ROOT / CONFIG["output_png"]
N_GROUPS_FULL = int(CONFIG["n_groups_full"])
N_GROUPS_LOSO = int(CONFIG["n_groups_loso"])
HELD_OUT_GIDS = [int(g) for g in CONFIG["held_out_gids"]]
LEVEL = str(CONFIG["calibration_level"])
DELTA = float(CONFIG["calibration_delta"])
ALPHA_GRID = [float(a) for a in CONFIG["alpha_grid"]]
PRIMARY_ALPHA = float(CONFIG["primary_alpha"])
SEEDS = [int(s) for s in CONFIG["seeds"]]
LRS = [float(x) for x in CONFIG["learning_rates"]]
WEIGHT_GRID = [float(w) for w in CONFIG["score_fusion_weight_grid"]]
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
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def clip_overlap(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    cap_ov = len(set(np.asarray(a["ids"]).tolist()) & set(np.asarray(b["ids"]).tolist()))
    img_ov = len(set(np.asarray(a["image_ids"]).tolist()) & set(np.asarray(b["image_ids"]).tolist()))
    return {
        "caption_overlap": int(cap_ov),
        "image_overlap": int(img_ov),
        "is_disjoint": bool(cap_ov == 0 and img_ov == 0),
    }


def unseen_rates(scores, threshold, labels) -> tuple[float, float]:
    pred = np.asarray(scores, dtype=np.float64) > float(threshold)
    labels = np.asarray(labels).astype(bool)
    fpr = float((~pred[labels]).mean()) if labels.any() else float("nan")
    fnr = float(pred[~labels].mean()) if (~labels).any() else float("nan")
    return fpr, fnr


def _clone_clip(clip: dict[str, Any]) -> dict[str, Any]:
    return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in clip.items()}


def _remap_groups(clip: dict[str, Any], mapping: dict[int, int]) -> dict[str, Any]:
    out = _clone_clip(clip)
    out["groups"] = np.array([mapping[int(g)] for g in clip["groups"]], dtype=np.int64)
    return out


def build_linear_features(clip: dict[str, Any]) -> np.ndarray:
    fi = np.asarray(clip["image_features"], dtype=np.float32)
    ft = np.asarray(clip["text_features"], dtype=np.float32)
    return np.concatenate([fi, ft, fi * ft], axis=1)


def load_data() -> dict[str, Any]:
    t0 = time.time()
    train = build_backbone_split("train", backbone=BACKBONE)
    val = build_backbone_split("val", backbone=BACKBONE)
    test = build_backbone_split("test", backbone=BACKBONE)
    calib_mask = np.asarray(np.load(ROOT / CONFIG["calib_mask_path"])).astype(bool)
    if len(calib_mask) != len(train["labels"]):
        raise ValueError(f"calib 掩码长度不匹配: {len(calib_mask)} vs {len(train['labels'])}")
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    split_overlap = verify_disjoint_split(train_proper, calib)
    assert split_overlap["is_disjoint"] is True, f"全局切分存在泄漏: {split_overlap}"
    return {
        "train_proper": train_proper,
        "calib": calib,
        "val": val,
        "test": test,
        "split_overlap": split_overlap,
        "load_seconds": float(time.time() - t0),
    }


def build_fold(global_data: dict[str, Any], held_out_gid: int) -> dict[str, Any]:
    seen_gids = [g for g in range(N_GROUPS_FULL) if g != held_out_gid]
    mapping = {int(g): i for i, g in enumerate(seen_gids)}

    def seen_clip(clip):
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

    for name, a, b in [
        ("fold_train_vs_fold_calib", fold_train, fold_calib),
        ("fold_train_vs_fold_test_unseen", fold_train, fold_test_unseen),
        ("fold_train_vs_fold_val", fold_train, fold_val),
        ("fold_calib_vs_fold_test_unseen", fold_calib, fold_test_unseen),
    ]:
        ov = clip_overlap(a, b)
        assert ov["is_disjoint"] is True, f"fold {held_out_gid} {name} 泄漏: {ov}"

    return {
        "held_out_gid": int(held_out_gid),
        "held_out_strategy": STRATEGY_NAMES[int(held_out_gid)],
        "seen_gids": seen_gids,
        "train": fold_train,
        "calib": fold_calib,
        "val": fold_val,
        "test_unseen": fold_test_unseen,
        "test_seen": fold_test_seen,
        "feasibility": alpha_feasibility(
            fold_calib["labels"], fold_calib["groups"], N_GROUPS_LOSO, level=LEVEL, delta=DELTA
        ),
    }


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


def paired_unseen_bootstrap(
    calib_a, test_a, calib_b, test_b,
    calib_labels, calib_groups, calib_ids,
    test_labels, test_ids,
    alpha, n_groups_calib, n_boot=1000, seed=0,
) -> dict[str, Any]:
    calib_labels = np.asarray(calib_labels).astype(bool)
    calib_groups = np.asarray(calib_groups, dtype=np.int64)
    test_labels = np.asarray(test_labels).astype(bool)

    thr_a, _ = calibrate_stratified(calib_a, calib_labels, calib_groups, alpha, n_groups_calib, level=LEVEL, delta=DELTA)
    thr_b, _ = calibrate_stratified(calib_b, calib_labels, calib_groups, alpha, n_groups_calib, level=LEVEL, delta=DELTA)
    fpr_a, fnr_a = unseen_rates(test_a, thr_a, test_labels)
    fpr_b, fnr_b = unseen_rates(test_b, thr_b, test_labels)
    auc_a = float(roc_auc_score(test_labels, test_a))
    auc_b = float(roc_auc_score(test_labels, test_b))

    c_store, n_c, c_uni = _cluster_rows(calib_ids)
    t_store, n_t, t_uni = _cluster_rows(test_ids)
    rng = np.random.default_rng(seed)
    d_fpr = np.full(n_boot, np.nan, dtype=np.float64)
    d_fnr = np.full(n_boot, np.nan, dtype=np.float64)
    d_pq = np.full(n_boot, np.nan, dtype=np.float64)
    d_auc = np.full(n_boot, np.nan, dtype=np.float64)

    for b in range(n_boot):
        cidx = _resample_rows(c_store, n_c, c_uni, rng)
        tidx = _resample_rows(t_store, n_t, t_uni, rng)
        ta, _ = calibrate_stratified(calib_a[cidx], calib_labels[cidx], calib_groups[cidx], alpha, n_groups_calib, level=LEVEL, delta=DELTA)
        tb, _ = calibrate_stratified(calib_b[cidx], calib_labels[cidx], calib_groups[cidx], alpha, n_groups_calib, level=LEVEL, delta=DELTA)
        fa, qa = unseen_rates(test_a[tidx], ta, test_labels[tidx])
        fb, qb = unseen_rates(test_b[tidx], tb, test_labels[tidx])
        d_fpr[b] = fa - fb
        d_fnr[b] = qa - qb
        d_pq[b] = (fa + qa) - (fb + qb)
        if len(np.unique(test_labels[tidx])) == 2:
            d_auc[b] = float(roc_auc_score(test_labels[tidx], test_a[tidx]) - roc_auc_score(test_labels[tidx], test_b[tidx]))

    return {
        "unseen_fpr": _diff_summary(d_fpr, fpr_a - fpr_b),
        "unseen_fnr": _diff_summary(d_fnr, fnr_a - fnr_b),
        "unseen_p_plus_q": _diff_summary(d_pq, (fpr_a + fnr_a) - (fpr_b + fnr_b)),
        "unseen_auc": _diff_summary(d_auc, auc_a - auc_b),
    }


def fit_linear_probe(train_clip, val_clip, n_groups: int, extra_clips: dict[str, Any]):
    lp_cfg = CONFIG["linear_probe"]
    c_grid = [float(c) for c in lp_cfg["C_grid"]]
    max_iter = int(lp_cfg["max_iter"])
    sel_alpha = float(lp_cfg["selection_alpha"])
    sel_level = str(lp_cfg["selection_level"])

    train_y = np.asarray(train_clip["labels"]).astype(bool)
    val_y = np.asarray(val_clip["labels"]).astype(bool)
    val_g = np.asarray(val_clip["groups"], dtype=np.int64)

    train_x = build_linear_features(train_clip)
    scaler = StandardScaler().fit(train_x)
    train_xs = scaler.transform(train_x)
    del train_x
    val_xs = scaler.transform(build_linear_features(val_clip))

    best = None
    c_records = []
    for c_val in c_grid:
        t0 = time.time()
        clf = LogisticRegression(C=c_val, max_iter=max_iter)
        clf.fit(train_xs, train_y)
        val_scores = np.asarray(clf.decision_function(val_xs), dtype=np.float64)
        thr_v, _ = calibrate_stratified(val_scores, val_y, val_g, sel_alpha, n_groups, level=sel_level)
        wfnr_v = float(worst_group_fnr(val_scores, thr_v, val_y, val_g, n_groups))
        rec = {"C": c_val, "val_worst_group_fnr": wfnr_v, "seconds": float(time.time() - t0)}
        c_records.append(rec)
        print(f"    [linear_probe] C={c_val:<5} val_wFNR={wfnr_v:.5f} ({rec['seconds']:.1f}s)", flush=True)
        if best is None or wfnr_v < best["wfnr"] - 1e-12:
            best = {"C": c_val, "clf": clf, "val_scores": val_scores, "wfnr": wfnr_v}

    clf = best["clf"]
    base_run: dict[str, Any] = {"val_scores": best["val_scores"]}
    for cname, clip in extra_clips.items():
        xs = scaler.transform(build_linear_features(clip))
        base_run[f"{cname}_scores"] = np.asarray(clf.decision_function(xs), dtype=np.float64)

    runs = [dict(base_run, seed=int(s)) for s in SEEDS]
    sel = {"selected_C": best["C"], "best_val_metric": best["wfnr"], "C_records": c_records}
    return runs, sel


def train_select_neural(model_cfg: dict[str, Any], is_hybrid: bool, train_clip, val_clip, n_groups: int, device, extra_clips: dict[str, Any]):
    name = model_cfg["name"]
    runs_by_lr: dict[float, list[dict[str, Any]]] = {}
    for lr in LRS:
        seed_runs = []
        for seed in SEEDS:
            t0 = time.time()
            common = dict(
                rank=int(model_cfg["rank"]),
                lr=float(lr),
                seed=int(seed),
                device=device,
                batch_size=int(CONFIG["batch_size"]),
                max_epochs=int(CONFIG["max_epochs"]),
                patience=int(CONFIG["patience"]),
                reg_type=str(model_cfg["reg_type"]),
                reg_weight=float(model_cfg["reg_weight"]),
                select_metric=str(CONFIG["select_metric"]),
                use_logit_head=bool(CONFIG["use_logit_head"]),
                select_alpha=float(CONFIG["select_alpha"]),
                n_groups=int(n_groups),
                return_history=True,
            )
            if is_hybrid:
                scorer, best_val, history = train_lowrank_linear_hybrid(
                    train_clip, val_clip,
                    linear_l2_weight=float(model_cfg["linear_l2_weight"]),
                    **common,
                )
            else:
                scorer, best_val, history = train_lowrank_bilinear(train_clip, val_clip, **common)
            run: dict[str, Any] = {
                "seed": int(seed),
                "val_metric": float(best_val),
                "epochs_ran": int(len(history)),
                "val_scores": score_clip(scorer, val_clip, device),
                "seconds": float(time.time() - t0),
            }
            for cname, clip in extra_clips.items():
                run[f"{cname}_scores"] = score_clip(scorer, clip, device)
            seed_runs.append(run)
        runs_by_lr[float(lr)] = seed_runs
        mean_val = float(np.mean([r["val_metric"] for r in seed_runs]))
        total_s = sum(r["seconds"] for r in seed_runs)
        print(f"    [{name}] lr={lr:<5} val_wFNR={mean_val:.5f} ({total_s:.1f}s)", flush=True)

    lr_means = {lr: float(np.mean([r["val_metric"] for r in rs])) for lr, rs in runs_by_lr.items()}
    best_lr = min(lr_means, key=lr_means.get)
    sel = {
        "selected_lr": float(best_lr),
        "best_lr_mean_val_metric": float(lr_means[best_lr]),
        "lr_mean_val_metric": [{"lr": float(lr), "mean_val_metric": float(lr_means[lr])} for lr in LRS],
        "epochs_per_seed": [int(r["epochs_ran"]) for r in runs_by_lr[best_lr]],
    }
    return runs_by_lr[best_lr], sel


def build_score_fusion_runs(
    lr_runs: list[dict[str, Any]],
    lp_runs: list[dict[str, Any]],
    val_labels,
    val_groups,
    n_groups: int,
    extra_keys: list[str],
    fixed_weight: float | None = None,
):
    """做法一: 对每个 seed 按 val 拟合标准化参数和融合权重 (或固定 w), 返回 (fused_runs, selection)。"""
    fused_runs = []
    weights_used = []
    val_metrics = []
    for r_lr, r_lp in zip(lr_runs, lp_runs):
        params = fit_score_fusion(
            r_lr["val_scores"], r_lp["val_scores"],
            val_labels, val_groups, n_groups,
            select_alpha=float(CONFIG["select_alpha"]),
            weight_grid=WEIGHT_GRID,
        )
        w_use = float(params["weight"]) if fixed_weight is None else float(fixed_weight)
        weights_used.append(w_use)
        val_metrics.append(float(params["best_val_worst_group_fnr"]))
        run: dict[str, Any] = {
            "seed": int(r_lr["seed"]),
            "fusion_weight": w_use,
            "val_scores": apply_score_fusion(r_lr["val_scores"], r_lp["val_scores"], params, weight=w_use),
        }
        for k in extra_keys:
            run[f"{k}_scores"] = apply_score_fusion(r_lr[f"{k}_scores"], r_lp[f"{k}_scores"], params, weight=w_use)
        fused_runs.append(run)
    sel = {
        "fixed_weight": fixed_weight,
        "weights_per_seed": weights_used,
        "mean_weight": float(np.mean(weights_used)),
        "mean_val_best_fnr": float(np.mean(val_metrics)),
    }
    return fused_runs, sel


def run_panel_loso(global_data: dict[str, Any], device) -> dict[str, Any]:
    print("\n================ PANEL A: 留一造假策略四折泛化 ================", flush=True)
    folds_out: dict[str, Any] = {}
    all_model_order = [
        "linear_probe",
        "lowrank_r8_none",
        "score_fusion_r8_val_w",
        "score_fusion_r8_w0.5",
        "hybrid_r8_lin1e-4",
        "hybrid_r8_lin1e-3",
        "hybrid_r8_lin1e-2",
        "lowrank_r32_nuc1e-4",
        "score_fusion_r32_val_w",
        "score_fusion_r32_w0.5",
        "hybrid_r32_nuc1e-4_lin1e-3",
    ]
    lowrank_ref_map = {
        "score_fusion_r8_val_w": "lowrank_r8_none",
        "score_fusion_r8_w0.5": "lowrank_r8_none",
        "hybrid_r8_lin1e-4": "lowrank_r8_none",
        "hybrid_r8_lin1e-3": "lowrank_r8_none",
        "hybrid_r8_lin1e-2": "lowrank_r8_none",
        "score_fusion_r32_val_w": "lowrank_r32_nuc1e-4",
        "score_fusion_r32_w0.5": "lowrank_r32_nuc1e-4",
        "hybrid_r32_nuc1e-4_lin1e-3": "lowrank_r32_nuc1e-4",
    }

    # 记录 r8 + linear_probe 完整权重扫描曲线 (用于帕累托可视化)
    sweep_per_fold: dict[int, list[dict[str, Any]]] = {}

    for gid in HELD_OUT_GIDS:
        fold = build_fold(global_data, gid)
        print(f"\n--- Fold {gid} (留出未见策略: {fold['held_out_strategy']}) ---", flush=True)
        extra = {"calib": fold["calib"], "unseen": fold["test_unseen"], "seen": fold["test_seen"]}
        val_labels = np.asarray(fold["val"]["labels"]).astype(bool)
        val_groups = np.asarray(fold["val"]["groups"], dtype=np.int64)
        calib_labels = np.asarray(fold["calib"]["labels"]).astype(bool)
        calib_groups = np.asarray(fold["calib"]["groups"], dtype=np.int64)
        calib_ids = fold["calib"]["ids"]
        unseen_labels = np.asarray(fold["test_unseen"]["labels"]).astype(bool)
        unseen_ids = fold["test_unseen"]["ids"]
        seen_labels = np.asarray(fold["test_seen"]["labels"]).astype(bool)
        seen_groups = np.asarray(fold["test_seen"]["groups"], dtype=np.int64)

        runs_map: dict[str, list[dict[str, Any]]] = {}
        sel_map: dict[str, dict[str, Any]] = {}

        runs_map["linear_probe"], sel_map["linear_probe"] = fit_linear_probe(
            fold["train"], fold["val"], N_GROUPS_LOSO, extra
        )
        for bcfg in CONFIG["lowrank_baselines"]:
            r, s = train_select_neural(bcfg, False, fold["train"], fold["val"], N_GROUPS_LOSO, device, extra)
            runs_map[bcfg["name"]] = r
            sel_map[bcfg["name"]] = s
        for hcfg in CONFIG["hybrid_models"]:
            r, s = train_select_neural(hcfg, True, fold["train"], fold["val"], N_GROUPS_LOSO, device, extra)
            runs_map[hcfg["name"]] = r
            sel_map[hcfg["name"]] = s

        # 做法一: 分数加权融合 (val 选权 & 固定 0.5)
        for tag, lr_name in [("r8", "lowrank_r8_none"), ("r32", "lowrank_r32_nuc1e-4")]:
            r_val, s_val = build_score_fusion_runs(
                runs_map[lr_name], runs_map["linear_probe"],
                val_labels, val_groups, N_GROUPS_LOSO, ["calib", "unseen", "seen"], fixed_weight=None,
            )
            runs_map[f"score_fusion_{tag}_val_w"] = r_val
            sel_map[f"score_fusion_{tag}_val_w"] = s_val

            r_half, s_half = build_score_fusion_runs(
                runs_map[lr_name], runs_map["linear_probe"],
                val_labels, val_groups, N_GROUPS_LOSO, ["calib", "unseen", "seen"], fixed_weight=0.5,
            )
            runs_map[f"score_fusion_{tag}_w0.5"] = r_half
            sel_map[f"score_fusion_{tag}_w0.5"] = s_half

        # r8 + linear_probe 完整权重扫描 (alpha=0.05)
        w_curve = []
        for w in WEIGHT_GRID:
            r_w, _ = build_score_fusion_runs(
                runs_map["lowrank_r8_none"], runs_map["linear_probe"],
                val_labels, val_groups, N_GROUPS_LOSO, ["calib", "unseen", "seen"], fixed_weight=w,
            )
            fnrs_w, fprs_w, aucs_w = [], [], []
            for r in r_w:
                thr, _ = calibrate_stratified(r["calib_scores"], calib_labels, calib_groups, 0.05, N_GROUPS_LOSO, level=LEVEL, delta=DELTA)
                fp, fn = unseen_rates(r["unseen_scores"], thr, unseen_labels)
                fprs_w.append(fp)
                fnrs_w.append(fn)
                aucs_w.append(float(roc_auc_score(unseen_labels, r["unseen_scores"])))
            w_curve.append({
                "weight": float(w),
                "unseen_fpr_mean": float(np.mean(fprs_w)),
                "unseen_fnr_mean": float(np.mean(fnrs_w)),
                "unseen_auc_mean": float(np.mean(aucs_w)),
            })
        sweep_per_fold[gid] = w_curve

        models_out: dict[str, Any] = {}
        for mname in all_model_order:
            runs = runs_map[mname]
            seed_metrics = []
            for r in runs:
                acc_thr, _ = best_accuracy_threshold(r["val_scores"], val_labels)
                u_acc = float(((np.asarray(r["unseen_scores"]) > float(acc_thr)) == unseen_labels).mean())
                u_auc = float(roc_auc_score(unseen_labels, r["unseen_scores"]))
                by_alpha = {}
                for alpha in ALPHA_GRID:
                    thr, _ = calibrate_stratified(
                        r["calib_scores"], calib_labels, calib_groups, alpha, N_GROUPS_LOSO, level=LEVEL, delta=DELTA
                    )
                    ufpr, ufnr = unseen_rates(r["unseen_scores"], thr, unseen_labels)
                    sfpr = float(worst_group_fpr(r["seen_scores"], thr, seen_labels, seen_groups, N_GROUPS_LOSO))
                    sfnr = float(worst_group_fnr(r["seen_scores"], thr, seen_labels, seen_groups, N_GROUPS_LOSO))
                    by_alpha[f"alpha={alpha}"] = {
                        "threshold": float(thr),
                        "unseen_fpr": ufpr,
                        "unseen_fnr": ufnr,
                        "unseen_p_plus_q": float(ufpr + ufnr),
                        "seen_worst_fpr": sfpr,
                        "seen_worst_fnr": sfnr,
                        "unseen_auc": u_auc,
                        "unseen_accuracy": u_acc,
                    }
                seed_metrics.append({"seed": int(r["seed"]), "by_alpha": by_alpha})

            p_fnrs = [sm["by_alpha"][f"alpha={PRIMARY_ALPHA}"]["unseen_fnr"] for sm in seed_metrics]
            rep_idx = int(np.argmin([abs(v - float(np.mean(p_fnrs))) for v in p_fnrs]))

            alphas_out: dict[str, Any] = {}
            for alpha in ALPHA_GRID:
                akey = f"alpha={alpha}"
                entry: dict[str, Any] = {}
                for mkey in ["unseen_fpr", "unseen_fnr", "unseen_p_plus_q", "seen_worst_fpr", "seen_worst_fnr", "unseen_auc", "unseen_accuracy"]:
                    vals = [sm["by_alpha"][akey][mkey] for sm in seed_metrics]
                    m_val, s_val = mean_std(vals)
                    entry[f"{mkey}_mean"] = m_val
                    entry[f"{mkey}_std"] = s_val
                    entry[f"{mkey}_per_seed"] = vals

                if mname in lowrank_ref_map and alpha in (0.05, 0.10):
                    lr_ref_name = lowrank_ref_map[mname]
                    rep_run = runs[rep_idx]
                    lr_ref_run = runs_map[lr_ref_name][rep_idx]
                    lp_ref_run = runs_map["linear_probe"][rep_idx]
                    entry["paired_vs_lowrank"] = paired_unseen_bootstrap(
                        rep_run["calib_scores"], rep_run["unseen_scores"],
                        lr_ref_run["calib_scores"], lr_ref_run["unseen_scores"],
                        calib_labels, calib_groups, calib_ids,
                        unseen_labels, unseen_ids,
                        alpha, N_GROUPS_LOSO, n_boot=N_BOOT_PAIRED, seed=300 + gid,
                    )
                    entry["paired_vs_linear_probe"] = paired_unseen_bootstrap(
                        rep_run["calib_scores"], rep_run["unseen_scores"],
                        lp_ref_run["calib_scores"], lp_ref_run["unseen_scores"],
                        calib_labels, calib_groups, calib_ids,
                        unseen_labels, unseen_ids,
                        alpha, N_GROUPS_LOSO, n_boot=N_BOOT_PAIRED, seed=400 + gid,
                    )
                    entry["paired_seed"] = int(rep_run["seed"])
                alphas_out[akey] = entry

            models_out[mname] = {
                "selection": sel_map[mname],
                "representative_seed": int(runs[rep_idx]["seed"]),
                "alphas": alphas_out,
            }
            p5 = alphas_out["alpha=0.05"]
            extra_s = ""
            if "paired_vs_lowrank" in p5:
                dlr = p5["paired_vs_lowrank"]["unseen_fnr"]
                dlp = p5["paired_vs_linear_probe"]["unseen_fnr"]
                extra_s = f" | vs_LR={dlr['diff_point']:+.4f}(p={dlr['p_value']:.3f}) vs_LP={dlp['diff_point']:+.4f}(p={dlp['p_value']:.3f})"
            w_s = f" w={sel_map[mname]['mean_weight']:.2f}" if "mean_weight" in sel_map[mname] else ""
            print(
                f"  -> {mname:<27}{w_s} @5%: uFPR={p5['unseen_fpr_mean']:.4f} uFNR={p5['unseen_fnr_mean']:.4f}±{p5['unseen_fnr_std']:.4f} "
                f"AUC={p5['unseen_auc_mean']:.4f} seen_wFNR={p5['seen_worst_fnr_mean']:.4f}{extra_s}",
                flush=True,
            )

        folds_out[f"fold_{gid}"] = {
            "held_out_gid": int(gid),
            "held_out_strategy": fold["held_out_strategy"],
            "feasibility_crc": fold["feasibility"],
            "weight_sweep_r8_alpha05": w_curve,
            "models": models_out,
        }

    # 跨四折汇总 + 权重扫描帕累托曲线
    summary_by_alpha: dict[str, Any] = {}
    for alpha in ALPHA_GRID:
        akey = f"alpha={alpha}"
        s_models: dict[str, Any] = {}
        for mname in all_model_order:
            fnrs = [folds_out[f"fold_{g}"]["models"][mname]["alphas"][akey]["unseen_fnr_mean"] for g in HELD_OUT_GIDS]
            fprs = [folds_out[f"fold_{g}"]["models"][mname]["alphas"][akey]["unseen_fpr_mean"] for g in HELD_OUT_GIDS]
            pqs = [folds_out[f"fold_{g}"]["models"][mname]["alphas"][akey]["unseen_p_plus_q_mean"] for g in HELD_OUT_GIDS]
            aucs = [folds_out[f"fold_{g}"]["models"][mname]["alphas"][akey]["unseen_auc_mean"] for g in HELD_OUT_GIDS]
            seen_fnrs = [folds_out[f"fold_{g}"]["models"][mname]["alphas"][akey]["seen_worst_fnr_mean"] for g in HELD_OUT_GIDS]
            worst_idx = int(np.argmax(fnrs))
            s_models[mname] = {
                "mean_4fold_unseen_fpr": float(np.mean(fprs)),
                "mean_4fold_unseen_fnr": float(np.mean(fnrs)),
                "mean_4fold_unseen_p_plus_q": float(np.mean(pqs)),
                "mean_4fold_unseen_auc": float(np.mean(aucs)),
                "mean_4fold_seen_worst_fnr": float(np.mean(seen_fnrs)),
                "worst_fold_gid": int(HELD_OUT_GIDS[worst_idx]),
                "worst_fold_unseen_fnr": float(fnrs[worst_idx]),
                "worst_fold_unseen_fpr": float(fprs[worst_idx]),
                "fold0_unseen_fnr": float(fnrs[0]),
                "fold0_unseen_auc": float(aucs[0]),
                "per_fold_unseen_fnr": [float(v) for v in fnrs],
            }
        summary_by_alpha[akey] = s_models

    sweep_summary = []
    for wi, w in enumerate(WEIGHT_GRID):
        f_fnrs = [sweep_per_fold[g][wi]["unseen_fnr_mean"] for g in HELD_OUT_GIDS]
        f_aucs = [sweep_per_fold[g][wi]["unseen_auc_mean"] for g in HELD_OUT_GIDS]
        sweep_summary.append({
            "weight": float(w),
            "fold0_unseen_fnr": float(f_fnrs[0]),
            "worst_fold_unseen_fnr": float(max(f_fnrs)),
            "mean_4fold_unseen_fnr": float(np.mean(f_fnrs)),
            "mean_4fold_unseen_auc": float(np.mean(f_aucs)),
        })

    return {
        "model_order": all_model_order,
        "folds": folds_out,
        "summary": summary_by_alpha,
        "weight_sweep_r8_summary_alpha05": sweep_summary,
    }


def run_panel_full(global_data: dict[str, Any], device) -> dict[str, Any]:
    print("\n================ PANEL B: 四策略全训练组内最坏组对照 ================", flush=True)
    train_proper = global_data["train_proper"]
    val = global_data["val"]
    calib = global_data["calib"]
    test = global_data["test"]

    extra = {"calib": calib, "test": test}
    val_labels = np.asarray(val["labels"]).astype(bool)
    val_groups = np.asarray(val["groups"], dtype=np.int64)
    calib_labels = np.asarray(calib["labels"]).astype(bool)
    calib_groups = np.asarray(calib["groups"], dtype=np.int64)
    calib_ids = calib["ids"]
    test_labels = np.asarray(test["labels"]).astype(bool)
    test_groups = np.asarray(test["groups"], dtype=np.int64)
    test_ids = test["ids"]

    all_model_order = [
        "linear_probe",
        "lowrank_r8_none",
        "score_fusion_r8_val_w",
        "score_fusion_r8_w0.5",
        "hybrid_r8_lin1e-4",
        "hybrid_r8_lin1e-3",
        "hybrid_r8_lin1e-2",
        "lowrank_r32_nuc1e-4",
        "score_fusion_r32_val_w",
        "score_fusion_r32_w0.5",
        "hybrid_r32_nuc1e-4_lin1e-3",
    ]
    lowrank_ref_map = {
        "score_fusion_r8_val_w": "lowrank_r8_none",
        "score_fusion_r8_w0.5": "lowrank_r8_none",
        "hybrid_r8_lin1e-4": "lowrank_r8_none",
        "hybrid_r8_lin1e-3": "lowrank_r8_none",
        "hybrid_r8_lin1e-2": "lowrank_r8_none",
        "score_fusion_r32_val_w": "lowrank_r32_nuc1e-4",
        "score_fusion_r32_w0.5": "lowrank_r32_nuc1e-4",
        "hybrid_r32_nuc1e-4_lin1e-3": "lowrank_r32_nuc1e-4",
    }

    runs_map: dict[str, list[dict[str, Any]]] = {}
    sel_map: dict[str, dict[str, Any]] = {}

    runs_map["linear_probe"], sel_map["linear_probe"] = fit_linear_probe(
        train_proper, val, N_GROUPS_FULL, extra
    )
    for bcfg in CONFIG["lowrank_baselines"]:
        r, s = train_select_neural(bcfg, False, train_proper, val, N_GROUPS_FULL, device, extra)
        runs_map[bcfg["name"]] = r
        sel_map[bcfg["name"]] = s
    for hcfg in CONFIG["hybrid_models"]:
        r, s = train_select_neural(hcfg, True, train_proper, val, N_GROUPS_FULL, device, extra)
        runs_map[hcfg["name"]] = r
        sel_map[hcfg["name"]] = s

    for tag, lr_name in [("r8", "lowrank_r8_none"), ("r32", "lowrank_r32_nuc1e-4")]:
        r_val, s_val = build_score_fusion_runs(
            runs_map[lr_name], runs_map["linear_probe"],
            val_labels, val_groups, N_GROUPS_FULL, ["calib", "test"], fixed_weight=None,
        )
        runs_map[f"score_fusion_{tag}_val_w"] = r_val
        sel_map[f"score_fusion_{tag}_val_w"] = s_val

        r_half, s_half = build_score_fusion_runs(
            runs_map[lr_name], runs_map["linear_probe"],
            val_labels, val_groups, N_GROUPS_FULL, ["calib", "test"], fixed_weight=0.5,
        )
        runs_map[f"score_fusion_{tag}_w0.5"] = r_half
        sel_map[f"score_fusion_{tag}_w0.5"] = s_half

    models_out: dict[str, Any] = {}
    for mname in all_model_order:
        runs = runs_map[mname]
        seed_records = []
        for r in runs:
            acc_thr, _ = best_accuracy_threshold(r["val_scores"], val_labels)
            t_acc = float(((np.asarray(r["test_scores"]) > float(acc_thr)) == test_labels).mean())
            g_aucs = [
                float(roc_auc_score(test_labels[test_groups == g], r["test_scores"][test_groups == g]))
                for g in range(N_GROUPS_FULL)
            ]
            by_alpha = {}
            for alpha in ALPHA_GRID:
                thr, _ = calibrate_stratified(
                    r["calib_scores"], calib_labels, calib_groups, alpha, N_GROUPS_FULL, level=LEVEL, delta=DELTA
                )
                wfpr = float(worst_group_fpr(r["test_scores"], thr, test_labels, test_groups, N_GROUPS_FULL))
                wfnr = float(worst_group_fnr(r["test_scores"], thr, test_labels, test_groups, N_GROUPS_FULL))
                per_g_fnr = []
                for g in range(N_GROUPS_FULL):
                    m = test_groups == g
                    _, gfnr = unseen_rates(r["test_scores"][m], thr, test_labels[m])
                    per_g_fnr.append(gfnr)
                by_alpha[f"alpha={alpha}"] = {
                    "threshold": float(thr),
                    "worst_fpr": wfpr,
                    "worst_fnr": wfnr,
                    "worst_p_plus_q": float(wfpr + wfnr),
                    "per_group_fnr": per_g_fnr,
                    "accuracy": t_acc,
                    "g0_auc": g_aucs[0],
                    "worst_auc": min(g_aucs),
                }
            seed_records.append({"seed": int(r["seed"]), "by_alpha": by_alpha})

        p_fnrs = [sr["by_alpha"][f"alpha={PRIMARY_ALPHA}"]["worst_fnr"] for sr in seed_records]
        rep_idx = int(np.argmin([abs(v - float(np.mean(p_fnrs))) for v in p_fnrs]))

        alphas_out: dict[str, Any] = {}
        for alpha in ALPHA_GRID:
            akey = f"alpha={alpha}"
            entry: dict[str, Any] = {}
            for mkey in ["worst_fpr", "worst_fnr", "worst_p_plus_q", "accuracy", "g0_auc", "worst_auc"]:
                vals = [sr["by_alpha"][akey][mkey] for sr in seed_records]
                m_val, s_val = mean_std(vals)
                entry[f"{mkey}_mean"] = m_val
                entry[f"{mkey}_std"] = s_val
                entry[f"{mkey}_per_seed"] = vals
            entry["per_group_fnr_mean"] = [
                float(np.mean([sr["by_alpha"][akey]["per_group_fnr"][g] for sr in seed_records]))
                for g in range(N_GROUPS_FULL)
            ]

            if mname in lowrank_ref_map and alpha in (0.05, 0.10):
                lr_ref_name = lowrank_ref_map[mname]
                rep_run = runs[rep_idx]
                lr_ref_run = runs_map[lr_ref_name][rep_idx]
                lp_ref_run = runs_map["linear_probe"][rep_idx]
                entry["paired_vs_lowrank_worst_fnr"] = bootstrap_paired_worst_fnr_diff(
                    rep_run["calib_scores"], lr_ref_run["calib_scores"],
                    calib_labels, calib_groups, calib_ids,
                    rep_run["test_scores"], lr_ref_run["test_scores"],
                    test_labels, test_groups, test_ids,
                    alpha=alpha, n_groups=N_GROUPS_FULL, level=LEVEL,
                    n_boot=N_BOOT_PAIRED, seed=500, delta=DELTA,
                )
                entry["paired_vs_linear_probe_worst_fnr"] = bootstrap_paired_worst_fnr_diff(
                    rep_run["calib_scores"], lp_ref_run["calib_scores"],
                    calib_labels, calib_groups, calib_ids,
                    rep_run["test_scores"], lp_ref_run["test_scores"],
                    test_labels, test_groups, test_ids,
                    alpha=alpha, n_groups=N_GROUPS_FULL, level=LEVEL,
                    n_boot=N_BOOT_PAIRED, seed=600, delta=DELTA,
                )
                entry["paired_seed"] = int(rep_run["seed"])
            alphas_out[akey] = entry

        models_out[mname] = {
            "selection": sel_map[mname],
            "representative_seed": int(runs[rep_idx]["seed"]),
            "alphas": alphas_out,
        }
        p5 = alphas_out["alpha=0.05"]
        extra_s = ""
        if "paired_vs_lowrank_worst_fnr" in p5:
            dlr = p5["paired_vs_lowrank_worst_fnr"]
            dlp = p5["paired_vs_linear_probe_worst_fnr"]
            extra_s = f" | vs_LR={dlr['diff_point']:+.4f} CI[{dlr['ci95'][0]:+.4f},{dlr['ci95'][1]:+.4f}](p={dlr['p_value']:.3f}) vs_LP={dlp['diff_point']:+.4f}(p={dlp['p_value']:.3f})"
        w_s = f" w={sel_map[mname]['mean_weight']:.2f}" if "mean_weight" in sel_map[mname] else ""
        print(
            f"  -> {mname:<27}{w_s} @5%: wFPR={p5['worst_fpr_mean']:.4f} wFNR={p5['worst_fnr_mean']:.4f}±{p5['worst_fnr_std']:.4f} "
            f"p+q={p5['worst_p_plus_q_mean']:.4f} g0AUC={p5['g0_auc_mean']:.4f} acc={p5['accuracy_mean']:.4f}{extra_s}",
            flush=True,
        )

    return {
        "model_order": all_model_order,
        "feasibility_crc": alpha_feasibility(calib["labels"], calib["groups"], N_GROUPS_FULL, level=LEVEL, delta=DELTA),
        "models": models_out,
    }


def plot_results(results: dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    loso = results["panel_a_leave_one_strategy_out"]
    s5 = loso["summary"]["alpha=0.05"]
    sweep = loso["weight_sweep_r8_summary_alpha05"]
    full_m = results["panel_b_full_4strategy"]["models"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=200)

    # 左图: 留一四折 最坏折 FNR vs 四折均值 FNR 权衡图 (左下角越优!)
    ax = axes[0]
    sw_x = [pt["mean_4fold_unseen_fnr"] * 100 for pt in sweep]
    sw_y = [pt["worst_fold_unseen_fnr"] * 100 for pt in sweep]
    ax.plot(sw_x, sw_y, "-o", color="#4A7C59", linewidth=1.8, markersize=4.5, alpha=0.85, label="做法一：秩8与线性探针分数权重扫描 (0→1)")
    sweep_offsets = {0.2: (-34, -4), 0.5: (6, 2), 0.6: (6, -3), 0.7: (6, 4), 0.8: (4, 6)}
    for pt in sweep:
        if pt["weight"] in sweep_offsets:
            ax.annotate(
                f"权={pt['weight']:.1f}",
                (pt["mean_4fold_unseen_fnr"] * 100, pt["worst_fold_unseen_fnr"] * 100),
                textcoords="offset points", xytext=sweep_offsets[pt["weight"]], fontsize=7.5, color="#2D5238",
            )

    points_spec = [
        ("linear_probe", "线性探针", "#1D3557", "s", (7, -3)),
        ("lowrank_r8_none", "低秩秩8基线", "#C84B31", "D", (-65, -10)),
        ("lowrank_r32_nuc1e-4", "低秩秩32核范数", "#E07A5F", "D", (-38, -16)),
        ("score_fusion_r8_val_w", "做法一(秩8选权)", "#2A9D8F", "^", (7, -10)),
        ("score_fusion_r32_val_w", "做法一(秩32选权)", "#264653", "^", (-18, 10)),
        ("hybrid_r8_lin1e-4", "做法二(秩8 1e-4)", "#7B2CBF", "*", (6, -4) if BACKBONE == "vit_l14" else (-78, 3)),
        ("hybrid_r8_lin1e-3", "做法二(秩8 1e-3)", "#9D4EDD", "*", (-42, -16)),
        ("hybrid_r8_lin1e-2", "做法二(秩8 1e-2)", "#C77DFF", "*", (-74, 8)),
        ("hybrid_r32_nuc1e-4_lin1e-3", "做法二(秩32融合)", "#D62828", "P", (-28, 12)),
    ]
    all_px = list(sw_x)
    all_py = list(sw_y)
    for mname, label, color, marker, offset in points_spec:
        px = s5[mname]["mean_4fold_unseen_fnr"] * 100
        py = s5[mname]["worst_fold_unseen_fnr"] * 100
        all_px.append(px)
        all_py.append(py)
        ms = 10 if marker == "*" else 7.5
        ax.scatter([px], [py], color=color, marker=marker, s=ms * 10, zorder=5, edgecolors="white", linewidths=0.6)
        ax.annotate(label, (px, py), textcoords="offset points", xytext=offset, fontsize=7.5, color=color, fontweight="normal")

    x_pad = max(1.2, (max(all_px) - min(all_px)) * 0.18)
    y_pad = max(0.8, (max(all_py) - min(all_py)) * 0.18)
    ax.set_xlim(min(all_px) - x_pad, max(all_px) + x_pad)
    ax.set_ylim(min(all_py) - y_pad, max(all_py) + y_pad)
    ax.set_title("留一四折未见泛化：最坏折与四折均值权衡（名义误伤率上限 5%，左下越优）", fontsize=10.5)
    ax.set_xlabel("四折未见策略平均漏放率（%，越低越好）", fontsize=9.5)
    ax.set_ylabel("最坏未见折漏放率（%，越低越好）", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)

    # 右图: 四策略全训练组内最坏组 FNR 与 p+q 柱状图
    ax = axes[1]
    show_models = [
        ("linear_probe", "线性探针"),
        ("lowrank_r8_none", "低秩秩8\n基线"),
        ("score_fusion_r8_val_w", "做法一\n秩8选权"),
        ("score_fusion_r8_w0.5", "做法一\n秩8等权"),
        ("hybrid_r8_lin1e-4", "做法二\n秩8 1e-4"),
        ("hybrid_r8_lin1e-3", "做法二\n秩8 1e-3"),
        ("hybrid_r8_lin1e-2", "做法二\n秩8 1e-2"),
        ("lowrank_r32_nuc1e-4", "低秩秩32\n基线"),
        ("score_fusion_r32_val_w", "做法一\n秩32选权"),
        ("hybrid_r32_nuc1e-4_lin1e-3", "做法二\n秩32融合"),
    ]
    x = np.arange(len(show_models))
    w = 0.38
    fnr_vals = [full_m[m]["alphas"]["alpha=0.05"]["worst_fnr_mean"] * 100 for m, _ in show_models]
    fnr_stds = [full_m[m]["alphas"]["alpha=0.05"]["worst_fnr_std"] * 100 for m, _ in show_models]
    pq_vals = [full_m[m]["alphas"]["alpha=0.05"]["worst_p_plus_q_mean"] * 100 for m, _ in show_models]

    b1 = ax.bar(x - w / 2, fnr_vals, width=w, yerr=fnr_stds, capsize=2.5, color="#2A6F97", alpha=0.9, label="组内最坏组漏放率")
    b2 = ax.bar(x + w / 2, pq_vals, width=w, color="#F4D35E", edgecolor="#555555", linewidth=0.7, label="最坏组误伤率与漏放率之和")
    ax.axhline(fnr_vals[1], color="#2A6F97", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axhline(100.0, color="#666666", linestyle=":", linewidth=1.0, label="平凡操作点边界（100%）")
    ax.set_title("四策略全训练组内最坏组对照（名义误伤率上限 5%，95% 置信保形校准）", fontsize=10.5)
    ax.set_ylabel("百分比（%，越低越好）", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in show_models], fontsize=8)
    y1_min = max(0.0, min(fnr_vals + pq_vals) - 10.0)
    y1_max = max(103.5, max(fnr_vals + pq_vals) + 6.0)
    ax.set_ylim(y1_min, y1_max)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)
    for bar, val, err in zip(b1, fnr_vals, fnr_stds):
        ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0, color="#184E77")
    for bar, val in zip(b2, pq_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0, color="#444444")

    bb_tag = "（大尺寸 768 维骨干）" if BACKBONE == "vit_l14" else ""
    fig.suptitle(f"低秩双线性打分器与线性探针轻量融合对照（做法一分数加权 vs 做法二联合残差分支）{bb_tag}", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    t_all = time.time()
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Level: {LEVEL} | Delta: {DELTA}", flush=True)
    global_data = load_data()
    print(f"Data loaded in {global_data['load_seconds']:.1f}s | overlap={global_data['split_overlap']}", flush=True)

    panel_a = run_panel_loso(global_data, device)
    panel_b = run_panel_full(global_data, device)

    results = {
        "experiment": CONFIG["experiment"],
        "description": CONFIG["description"],
        "protocol": {
            "device": str(device),
            "calibration_level": LEVEL,
            "calibration_delta": DELTA,
            "alpha_grid": ALPHA_GRID,
            "seeds": SEEDS,
            "learning_rates": LRS,
            "batch_size": int(CONFIG["batch_size"]),
            "max_epochs": int(CONFIG["max_epochs"]),
            "patience": int(CONFIG["patience"]),
            "select_metric": str(CONFIG["select_metric"]),
            "select_alpha": float(CONFIG["select_alpha"]),
            "n_boot_paired": N_BOOT_PAIRED,
            "global_split_overlap": global_data["split_overlap"],
            "non_exchangeability_note": "跨未见造假策略不具备统计可交换性，无保形风险控制保证，留一结果仅如实报告实测操作点迁移。",
        },
        "panel_a_leave_one_strategy_out": panel_a,
        "panel_b_full_4strategy": panel_b,
        "total_seconds": float(time.time() - t_all),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(json_safe(results), ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(results, OUT_PNG)

    print(f"\nDone in {results['total_seconds']:.1f}s -> {OUT_JSON} & {OUT_PNG}", flush=True)
    print("\n=== 留一四折汇总 (alpha=0.05) ===", flush=True)
    for mname in panel_a["model_order"]:
        s = panel_a["summary"]["alpha=0.05"][mname]
        print(
            f"{mname:<27} | Worst(F0) FNR={s['worst_fold_unseen_fnr']:.4f} F0_AUC={s['fold0_unseen_auc']:.4f} "
            f"| 4-Fold Mean FNR={s['mean_4fold_unseen_fnr']:.4f} Mean AUC={s['mean_4fold_unseen_auc']:.4f} "
            f"| Seen wFNR={s['mean_4fold_seen_worst_fnr']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
