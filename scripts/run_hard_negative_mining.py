"""在线批内难负样本挖掘对照实验：留一造假策略四折泛化 + 四策略全训练对照。

协议:
* 零泄漏切分: 复用 data/splits/s2_calib_mask.npy, 断言配文与图像双零重叠。
* 难负样本挖掘严格仅在当前训练子集 (fold_train 或 train_proper) 批次真配对内部进行,
  自动屏蔽自身、同配文编号、同图像编号及近重复图像 (余弦 >= 0.995), 绝不接触校准/验证/测试集。
* 统一 95% 置信度分层保形风险控制 (level="crc", delta=0.05); 验证集选 best_lr 与早停
  (worst_group_fnr@0.05), 校准集定单阈值, 测试集报数。
* 配文聚类配对 bootstrap (1000 次) 检验 (难负样本模型 - 对应无难负样本基线) 的差值 95% CI。

运行: C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts\\run_hard_negative_mining.py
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
from src.training import score_clip, train_lowrank_bilinear

def _parse_config_path(default_rel: str) -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=str(ROOT / default_rel))
    args, _ = parser.parse_known_args()
    return Path(args.config)


CONFIG_PATH = _parse_config_path("configs/exp_hard_negative_mining.json")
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
N_BOOT_PAIRED = int(CONFIG["n_boot_paired"])

# 运行时缓存纯函数 _crc_index, 降低 bootstrap 重校准重复计算开销 (不改 src 实现)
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
    """配文聚类配对 bootstrap: 差值 = a - b (负值表示 a 漏放率更低)。"""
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
        "diff_note": "diff = 当前难负样本模型 - 对应基线 (FNR/FPR/p+q 负值更好, AUC 正值更好)",
        "unseen_fpr": _diff_summary(d_fpr, fpr_a - fpr_b),
        "unseen_fnr": _diff_summary(d_fnr, fnr_a - fnr_b),
        "unseen_p_plus_q": _diff_summary(d_pq, (fpr_a + fnr_a) - (fpr_b + fnr_b)),
        "unseen_auc": _diff_summary(d_auc, auc_a - auc_b),
    }


def train_select_model(model_cfg: dict[str, Any], train_clip, val_clip, n_groups: int, device, extra_clips: dict[str, Any]):
    """在 learning_rates 上跨 3 个种子训练并按 val 均值选 best_lr, 返回 (best_runs, selection)。"""
    name = model_cfg["name"]
    runs_by_lr: dict[float, list[dict[str, Any]]] = {}
    for lr in LRS:
        seed_runs = []
        for seed in SEEDS:
            t0 = time.time()
            scorer, best_val, history = train_lowrank_bilinear(
                train_clip,
                val_clip,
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
                hard_neg_weight=float(model_cfg["hard_neg_weight"]),
                hard_neg_mode=str(model_cfg["hard_neg_mode"]),
                hard_neg_topk=int(model_cfg["hard_neg_topk"]),
                hard_neg_exclude_dup_sim=float(CONFIG["hard_neg_exclude_dup_sim"]),
                hard_neg_pool_size=int(CONFIG["hard_neg_pool_size"]),
            )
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
    selection = {
        "selected_lr": float(best_lr),
        "best_lr_mean_val_metric": float(lr_means[best_lr]),
        "lr_mean_val_metric": [{"lr": float(lr), "mean_val_metric": float(lr_means[lr])} for lr in LRS],
        "epochs_per_seed": [int(r["epochs_ran"]) for r in runs_by_lr[best_lr]],
    }
    return runs_by_lr[best_lr], selection


def run_panel_loso(global_data: dict[str, Any], device) -> dict[str, Any]:
    print("\n================ PANEL A: 留一造假策略四折泛化 ================", flush=True)
    folds_out: dict[str, Any] = {}
    model_cfgs = CONFIG["models"]

    for gid in HELD_OUT_GIDS:
        fold = build_fold(global_data, gid)
        print(f"\n--- Fold {gid} (留出未见策略: {fold['held_out_strategy']}) ---", flush=True)
        extra = {
            "calib": fold["calib"],
            "unseen": fold["test_unseen"],
            "seen": fold["test_seen"],
        }
        trained_runs: dict[str, list[dict[str, Any]]] = {}
        selections: dict[str, dict[str, Any]] = {}
        for mcfg in model_cfgs:
            runs, sel = train_select_model(mcfg, fold["train"], fold["val"], N_GROUPS_LOSO, device, extra)
            trained_runs[mcfg["name"]] = runs
            selections[mcfg["name"]] = sel

        val_labels = np.asarray(fold["val"]["labels"]).astype(bool)
        calib_labels = np.asarray(fold["calib"]["labels"]).astype(bool)
        calib_groups = np.asarray(fold["calib"]["groups"], dtype=np.int64)
        calib_ids = fold["calib"]["ids"]
        unseen_labels = np.asarray(fold["test_unseen"]["labels"]).astype(bool)
        unseen_ids = fold["test_unseen"]["ids"]
        seen_labels = np.asarray(fold["test_seen"]["labels"]).astype(bool)
        seen_groups = np.asarray(fold["test_seen"]["groups"], dtype=np.int64)

        models_out: dict[str, Any] = {}
        for mcfg in model_cfgs:
            mname = mcfg["name"]
            runs = trained_runs[mname]
            ref_name = mcfg.get("baseline_ref")
            ref_runs = trained_runs[ref_name] if ref_name else None

            seed_metrics = []
            for r in runs:
                acc_thr, _ = best_accuracy_threshold(r["val_scores"], val_labels)
                u_acc = float(((np.asarray(r["unseen_scores"]) > float(acc_thr)) == unseen_labels).mean())
                u_auc = float(roc_auc_score(unseen_labels, r["unseen_scores"]))
                by_alpha = {}
                for alpha in ALPHA_GRID:
                    thr, ks = calibrate_stratified(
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

            # 选最接近 primary_alpha 均值的代表 seed 做配对检验, 同时报全 3 seeds 均值差
            pkey = f"alpha={PRIMARY_ALPHA}"
            p_fnrs = [sm["by_alpha"][pkey]["unseen_fnr"] for sm in seed_metrics]
            rep_idx = int(np.argmin([abs(v - float(np.mean(p_fnrs))) for v in p_fnrs]))

            alphas_out: dict[str, Any] = {}
            for alpha in ALPHA_GRID:
                akey = f"alpha={alpha}"
                entry: dict[str, Any] = {}
                for mkey in [
                    "unseen_fpr", "unseen_fnr", "unseen_p_plus_q",
                    "seen_worst_fpr", "seen_worst_fnr", "unseen_auc", "unseen_accuracy",
                ]:
                    vals = [sm["by_alpha"][akey][mkey] for sm in seed_metrics]
                    m_val, s_val = mean_std(vals)
                    entry[f"{mkey}_mean"] = m_val
                    entry[f"{mkey}_std"] = s_val
                    entry[f"{mkey}_per_seed"] = vals

                if ref_runs is not None:
                    # 3-seed 平均差值
                    ref_fnrs_a = []
                    ref_aucs_a = []
                    for rr in ref_runs:
                        rthr, _ = calibrate_stratified(
                            rr["calib_scores"], calib_labels, calib_groups, alpha, N_GROUPS_LOSO, level=LEVEL, delta=DELTA
                        )
                        _, rfnr = unseen_rates(rr["unseen_scores"], rthr, unseen_labels)
                        ref_fnrs_a.append(rfnr)
                        ref_aucs_a.append(float(roc_auc_score(unseen_labels, rr["unseen_scores"])))
                    entry["mean_diff_vs_baseline_fnr"] = float(entry["unseen_fnr_mean"] - float(np.mean(ref_fnrs_a)))
                    entry["mean_diff_vs_baseline_auc"] = float(entry["unseen_auc_mean"] - float(np.mean(ref_aucs_a)))
                    entry["per_seed_diff_vs_baseline_fnr"] = [
                        float(entry["unseen_fnr_per_seed"][i] - ref_fnrs_a[i]) for i in range(len(SEEDS))
                    ]
                    if alpha in (0.05, 0.10):
                        # 同 seed 配对 (rep_idx 对应同一 seed)
                        rep_run = runs[rep_idx]
                        ref_run = ref_runs[rep_idx]
                        entry["paired_vs_baseline"] = paired_unseen_bootstrap(
                            rep_run["calib_scores"], rep_run["unseen_scores"],
                            ref_run["calib_scores"], ref_run["unseen_scores"],
                            calib_labels, calib_groups, calib_ids,
                            unseen_labels, unseen_ids,
                            alpha, N_GROUPS_LOSO, n_boot=N_BOOT_PAIRED, seed=100 + gid,
                        )
                        entry["paired_seed"] = int(rep_run["seed"])
                alphas_out[akey] = entry

            models_out[mname] = {
                "config": mcfg,
                "selection": selections[mname],
                "representative_seed": int(runs[rep_idx]["seed"]),
                "alphas": alphas_out,
            }
            p5 = alphas_out["alpha=0.05"]
            diff_str = ""
            if "paired_vs_baseline" in p5:
                df = p5["paired_vs_baseline"]["unseen_fnr"]
                diff_str = f" | dFNR_mean={p5['mean_diff_vs_baseline_fnr']:+.4f} rep={df['diff_point']:+.4f} CI[{df['ci95'][0]:+.4f},{df['ci95'][1]:+.4f}] p={df['p_value']:.3f}"
            print(
                f"  -> {mname:<30} @5%: uFPR={p5['unseen_fpr_mean']:.4f} uFNR={p5['unseen_fnr_mean']:.4f}±{p5['unseen_fnr_std']:.4f} "
                f"AUC={p5['unseen_auc_mean']:.4f} seen_wFNR={p5['seen_worst_fnr_mean']:.4f}{diff_str}",
                flush=True,
            )

        folds_out[f"fold_{gid}"] = {
            "held_out_gid": int(gid),
            "held_out_strategy": fold["held_out_strategy"],
            "feasibility_crc": fold["feasibility"],
            "models": models_out,
        }

    # 跨四折汇总
    summary_by_alpha: dict[str, Any] = {}
    for alpha in ALPHA_GRID:
        akey = f"alpha={alpha}"
        s_models: dict[str, Any] = {}
        for mcfg in model_cfgs:
            mname = mcfg["name"]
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
                "worst_fold_unseen_p_plus_q": float(pqs[worst_idx]),
                "fold0_unseen_fnr": float(fnrs[0]),
                "fold0_unseen_fpr": float(fprs[0]),
                "fold0_unseen_auc": float(aucs[0]),
                "per_fold_unseen_fnr": [float(v) for v in fnrs],
            }
        summary_by_alpha[akey] = s_models

    return {"folds": folds_out, "summary": summary_by_alpha}


def run_panel_full(global_data: dict[str, Any], device) -> dict[str, Any]:
    print("\n================ PANEL B: 四策略全训练组内最坏组对照 ================", flush=True)
    train_proper = global_data["train_proper"]
    val = global_data["val"]
    calib = global_data["calib"]
    test = global_data["test"]

    model_cfgs = CONFIG["models"]
    extra = {"calib": calib, "test": test}
    trained_runs: dict[str, list[dict[str, Any]]] = {}
    selections: dict[str, dict[str, Any]] = {}
    for mcfg in model_cfgs:
        runs, sel = train_select_model(mcfg, train_proper, val, N_GROUPS_FULL, device, extra)
        trained_runs[mcfg["name"]] = runs
        selections[mcfg["name"]] = sel

    val_labels = np.asarray(val["labels"]).astype(bool)
    calib_labels = np.asarray(calib["labels"]).astype(bool)
    calib_groups = np.asarray(calib["groups"], dtype=np.int64)
    calib_ids = calib["ids"]
    test_labels = np.asarray(test["labels"]).astype(bool)
    test_groups = np.asarray(test["groups"], dtype=np.int64)
    test_ids = test["ids"]

    models_out: dict[str, Any] = {}
    for mcfg in model_cfgs:
        mname = mcfg["name"]
        runs = trained_runs[mname]
        ref_name = mcfg.get("baseline_ref")
        ref_runs = trained_runs[ref_name] if ref_name else None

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
                per_g_fpr = []
                for g in range(N_GROUPS_FULL):
                    m = test_groups == g
                    gfpr, gfnr = unseen_rates(r["test_scores"][m], thr, test_labels[m])
                    per_g_fpr.append(gfpr)
                    per_g_fnr.append(gfnr)
                by_alpha[f"alpha={alpha}"] = {
                    "threshold": float(thr),
                    "worst_fpr": wfpr,
                    "worst_fnr": wfnr,
                    "worst_p_plus_q": float(wfpr + wfnr),
                    "per_group_fpr": per_g_fpr,
                    "per_group_fnr": per_g_fnr,
                    "accuracy": t_acc,
                    "g0_auc": g_aucs[0],
                    "worst_auc": min(g_aucs),
                }
            seed_records.append({"seed": int(r["seed"]), "by_alpha": by_alpha})

        pkey = f"alpha={PRIMARY_ALPHA}"
        p_fnrs = [sr["by_alpha"][pkey]["worst_fnr"] for sr in seed_records]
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
            entry["per_group_fpr_mean"] = [
                float(np.mean([sr["by_alpha"][akey]["per_group_fpr"][g] for sr in seed_records]))
                for g in range(N_GROUPS_FULL)
            ]

            if ref_runs is not None:
                ref_wfnrs = []
                for rr in ref_runs:
                    rthr, _ = calibrate_stratified(
                        rr["calib_scores"], calib_labels, calib_groups, alpha, N_GROUPS_FULL, level=LEVEL, delta=DELTA
                    )
                    ref_wfnrs.append(float(worst_group_fnr(rr["test_scores"], rthr, test_labels, test_groups, N_GROUPS_FULL)))
                entry["mean_diff_vs_baseline_worst_fnr"] = float(entry["worst_fnr_mean"] - float(np.mean(ref_wfnrs)))
                entry["per_seed_diff_vs_baseline_worst_fnr"] = [
                    float(entry["worst_fnr_per_seed"][i] - ref_wfnrs[i]) for i in range(len(SEEDS))
                ]
                if alpha in (0.05, 0.10):
                    rep_run = runs[rep_idx]
                    ref_run = ref_runs[rep_idx]
                    entry["paired_vs_baseline_worst_fnr"] = bootstrap_paired_worst_fnr_diff(
                        rep_run["calib_scores"], ref_run["calib_scores"],
                        calib_labels, calib_groups, calib_ids,
                        rep_run["test_scores"], ref_run["test_scores"],
                        test_labels, test_groups, test_ids,
                        alpha=alpha, n_groups=N_GROUPS_FULL, level=LEVEL,
                        n_boot=N_BOOT_PAIRED, seed=200, delta=DELTA,
                    )
                    entry["paired_seed"] = int(rep_run["seed"])
            alphas_out[akey] = entry

        models_out[mname] = {
            "config": mcfg,
            "selection": selections[mname],
            "representative_seed": int(runs[rep_idx]["seed"]),
            "alphas": alphas_out,
        }
        p5 = alphas_out["alpha=0.05"]
        diff_str = ""
        if "paired_vs_baseline_worst_fnr" in p5:
            df = p5["paired_vs_baseline_worst_fnr"]
            diff_str = f" | dFNR_mean={p5['mean_diff_vs_baseline_worst_fnr']:+.4f} rep={df['diff_point']:+.4f} CI[{df['ci95'][0]:+.4f},{df['ci95'][1]:+.4f}] p={df['p_value']:.3f}"
        print(
            f"  -> {mname:<30} @5%: wFPR={p5['worst_fpr_mean']:.4f} wFNR={p5['worst_fnr_mean']:.4f}±{p5['worst_fnr_std']:.4f} "
            f"p+q={p5['worst_p_plus_q_mean']:.4f} g0AUC={p5['g0_auc_mean']:.4f} acc={p5['accuracy_mean']:.4f}{diff_str}",
            flush=True,
        )

    return {
        "feasibility_crc": alpha_feasibility(calib["labels"], calib["groups"], N_GROUPS_FULL, level=LEVEL, delta=DELTA),
        "models": models_out,
    }


def plot_results(results: dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    labels_map = {
        "baseline_r8_none": "秩8基线\n(无难负样本)",
        "hn_cosine_w0.25_top5_r8": "秩8+余弦\n权0.25 前5",
        "hn_cosine_w0.5_top1_r8": "秩8+余弦\n权0.50 第1",
        "hn_cosine_w0.5_top5_r8": "秩8+余弦\n权0.50 前5",
        "hn_cosine_w1.0_top5_r8": "秩8+余弦\n权1.00 前5",
        "hn_model_w0.5_top5_r8": "秩8+动态模型\n权0.50 前5",
        "baseline_r32_nuc1e-4": "秩32核范数\n基线",
        "hn_cosine_w0.5_top5_r32_nuc1e-4": "秩32核范数\n+余弦 权0.50",
    }
    names = [m["name"] for m in CONFIG["models"]]
    xlabels = [labels_map[n] for n in names]
    x = np.arange(len(names))

    loso_sum = results["panel_a_leave_one_strategy_out"]["summary"]["alpha=0.05"]
    full_m = results["panel_b_full_4strategy"]["models"]

    wf_fnr = [loso_sum[n]["worst_fold_unseen_fnr"] * 100 for n in names]
    m4_fnr = [loso_sum[n]["mean_4fold_unseen_fnr"] * 100 for n in names]

    full_fnr = [full_m[n]["alphas"]["alpha=0.05"]["worst_fnr_mean"] * 100 for n in names]
    full_std = [full_m[n]["alphas"]["alpha=0.05"]["worst_fnr_std"] * 100 for n in names]
    full_pq = [full_m[n]["alphas"]["alpha=0.05"]["worst_p_plus_q_mean"] * 100 for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=200)

    # 左图: 留一未见策略 (最难未见折 vs 四折均值)
    ax = axes[0]
    w = 0.36
    b1 = ax.bar(x - w / 2, wf_fnr, width=w, color="#C84B31", alpha=0.88, label="最难未见折漏放率")
    b2 = ax.bar(x + w / 2, m4_fnr, width=w, color="#2D4263", alpha=0.85, label="四折未见策略均值")
    ax.axhline(wf_fnr[0], color="#C84B31", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_title("留一造假策略未见泛化（名义误伤率上限 5%，95% 置信保形校准）", fontsize=11)
    ax.set_ylabel("未见策略漏放率（%，越低越好）", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    y0_min = max(0.0, min(wf_fnr + m4_fnr) - 10.0)
    y0_max = min(105.0, max(wf_fnr + m4_fnr) + 6.0)
    ax.set_ylim(y0_min, y0_max)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9)
    for bar, val in zip(b1, wf_fnr):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#8A2B17")
    for bar, val in zip(b2, m4_fnr):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1D2D44")

    # 右图: 四策略全训练组内最坏组
    ax = axes[1]
    b3 = ax.bar(x - w / 2, full_fnr, width=w, yerr=full_std, capsize=3, color="#346751", alpha=0.88, label="组内最坏组漏放率")
    b4 = ax.bar(x + w / 2, full_pq, width=w, color="#ECDBBA", edgecolor="#555555", linewidth=0.8, label="最坏组误伤率与漏放率之和")
    ax.axhline(full_fnr[0], color="#346751", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.axhline(100.0, color="#666666", linestyle=":", linewidth=1.0, label="平凡操作点边界（100%）")
    ax.set_title("四策略全训练组内最坏组对照（名义误伤率上限 5%，95% 置信保形校准）", fontsize=11)
    ax.set_ylabel("百分比（%，越低越好）", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    y1_min = max(0.0, min(full_fnr + full_pq) - 10.0)
    y1_max = max(103.5, max(full_fnr + full_pq) + 5.0)
    ax.set_ylim(y1_min, y1_max)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9)
    for bar, val, err in zip(b3, full_fnr, full_std):
        ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1F4535")
    for bar, val in zip(b4, full_pq):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#444444")

    bb_tag = "（大尺寸 768 维骨干）" if BACKBONE == "vit_l14" else ""
    fig.suptitle(f"在线批内难负样本挖掘对未见策略泛化与组内最坏组漏放率的影响{bb_tag}", fontsize=12.5, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    start_all = time.time()
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Level: {LEVEL} | Delta: {DELTA}", flush=True)
    global_data = load_data()
    print(f"Data loaded in {global_data['load_seconds']:.1f}s | global overlap: {global_data['split_overlap']}", flush=True)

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
            "hard_neg_exclude_dup_sim": float(CONFIG["hard_neg_exclude_dup_sim"]),
            "hard_neg_pool_size": int(CONFIG["hard_neg_pool_size"]),
            "n_boot_paired": N_BOOT_PAIRED,
            "global_split_overlap": global_data["split_overlap"],
            "non_exchangeability_note": "跨未见造假策略不具备统计可交换性，无保形风险控制保证，留一结果仅如实报告实测操作点迁移。",
        },
        "panel_a_leave_one_strategy_out": panel_a,
        "panel_b_full_4strategy": panel_b,
        "total_seconds": float(time.time() - start_all),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(json_safe(results), ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(results, OUT_PNG)

    print(f"\nDone in {results['total_seconds']:.1f}s -> {OUT_JSON} & {OUT_PNG}", flush=True)
    print("\n=== 跨四折汇总 (alpha=0.05) ===", flush=True)
    for mcfg in CONFIG["models"]:
        n = mcfg["name"]
        s = panel_a["summary"]["alpha=0.05"][n]
        print(
            f"{n:<30} | Fold0 FNR={s['fold0_unseen_fnr']:.4f} FPR={s['fold0_unseen_fpr']:.4f} AUC={s['fold0_unseen_auc']:.4f} "
            f"| 4-Fold Mean FNR={s['mean_4fold_unseen_fnr']:.4f} AUC={s['mean_4fold_unseen_auc']:.4f} "
            f"| Seen wFNR={s['mean_4fold_seen_worst_fnr']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
