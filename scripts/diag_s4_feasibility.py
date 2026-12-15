"""S4 可行性独立诊断 + 协议/统计审查 (审查负责人产出, 不修改任何既有实现)。

回答两件事:
  1. 冻结 CLIP 特征上, "单阈值 + 最坏组误伤率 <= alpha" 的漏放率天花板在哪里;
     上帝按组挑阈值的 oracle 天花板离已知可达点有多远; alpha 进训练有没有非平凡解空间。
  2. 四分协议 / 配文聚类 bootstrap / McNemar / 校准口径 的实测审查证据。

所有数字标口径: split、冻结 CLIP ViT-B/32、alpha 口径 (每组 alpha 或 alpha/G)、
指标定义 (FPR=真配对判假比例, FNR=假配对判真比例, pred = score > threshold)。

运行: .venv\Scripts\python.exe scripts\diag_s4_feasibility.py
产出: data/results/s4_feasibility.json
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calibration import calibrate_pooled, calibrate_stratified
from src.datasets import (STRATEGY_NAMES, build_clip_split, load_annotations,
                          stratified_calib_mask, subset_clip)
from src.evaluation import best_accuracy_threshold
from src.lowrank_scorer import LowRankBilinearScorer
from src.stats import bootstrap_accuracy, bootstrap_worst_fnr, cluster_index, mcnemar
from src.training import score_clip, train_lowrank_bilinear

N_GROUPS = 4
ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
OUT = ROOT / "data" / "results" / "s4_feasibility.json"
S3_CONFIG = json.loads((ROOT / "configs" / "s3_reg_arms.json").read_text(encoding="utf-8"))
PROBE_ARM = {"rank": 8, "reg_type": "nuclear", "reg_weight": 0.001, "lr": 0.001, "seed": 0}
MODEL_SPECS = [
    ("cosine_r0", None),
    ("s2_lowrank_erm_r8_bce", {"rank": 8, "lr": 0.01, "seed": 20261125, "reg_type": "none",
                               "reg_weight": 0.0, "select_metric": "bce"}),
    ("s3_r8_nuclear_0.001", {"rank": 8, "lr": 0.001, "seed": 0, "reg_type": "nuclear",
                             "reg_weight": 0.001, "select_metric": "accuracy"}),
    ("s3_r32_none", {"rank": 32, "lr": 0.001, "seed": 1, "reg_type": "none",
                     "reg_weight": 0.0, "select_metric": "accuracy"}),
]


def cosine_scores(clip):
    return (clip["image_features"].astype(np.float64) * clip["text_features"].astype(np.float64)).sum(-1)


def roc_prefix(scores, labels):
    """按分数降序的前缀 = 判真集合。返回 (order, 误伤率曲线, 漏放率曲线)。
    误伤率 = 真配对被判假比例 = 1 - TP/n_true; 漏放率 = 假配对被判真比例 = FP/n_false。
    前缀越长, 误伤率单调不增, 漏放率单调不减。
    """
    order = np.argsort(-scores, kind="stable")
    sorted_labels = np.asarray(labels).astype(bool)[order]
    n_true = int(sorted_labels.sum())
    n_false = int((~sorted_labels).sum())
    false_alarm = 1.0 - np.cumsum(sorted_labels) / n_true
    miss = np.cumsum(~sorted_labels) / n_false
    return order, false_alarm, miss


def exact_best_fnr(scores, labels, alpha):
    """组内上帝阈值: 在实测 FPR <= alpha 的所有阈值里取最小 FNR (精确 ROC, 不是分位数近似)。"""
    labels = np.asarray(labels).astype(bool)
    order, false_alarm, miss = roc_prefix(scores, labels)
    ok = np.flatnonzero(false_alarm <= alpha)
    if len(ok) == 0:
        return {"threshold": float("inf"), "fpr": 1.0, "fnr": 0.0, "one_minus_fnr": 1.0}
    idx = int(ok[0])
    threshold = float(np.nextafter(scores[order[idx]], -np.inf))
    pred = scores > threshold
    fnr = float(pred[~labels].mean())
    return {"threshold": threshold, "fpr": float((~pred[labels]).mean()), "fnr": fnr, "one_minus_fnr": 1.0 - fnr}


def diagonal_crossing(scores, labels):
    """非平凡解要赢过平凡解, 需要该组工作点满足 p+q < 1 (误伤率+漏放率 < 1)。
    返回该组首次稳定做到 p+q<1 的 alpha, 以及 alpha=0.5 处的 (p, q)。
    """
    _, false_alarm, miss = roc_prefix(scores, labels)
    grid = np.arange(1, 100) / 100.0
    below = []
    for alpha in grid:
        ok = np.flatnonzero(false_alarm <= alpha)
        if len(ok):
            idx = int(ok[0])
            below.append(bool(false_alarm[idx] + miss[idx] < 1.0))
        else:
            below.append(False)
    first = next((float(grid[i]) for i, flag in enumerate(below) if flag and all(below[i:])), None)
    ok50 = np.flatnonzero(false_alarm <= 0.5)
    idx50 = int(ok50[0]) if len(ok50) else None
    return {"first_alpha_stably_p_plus_q_lt_1": first,
            "p_at_alpha_0.5": float(false_alarm[idx50]) if idx50 is not None else None,
            "q_at_alpha_0.5": float(miss[idx50]) if idx50 is not None else None,
            "n_alpha_with_p_plus_q_lt_1": int(sum(below))}


def per_group_rates(scores, threshold, labels, groups):
    labels = np.asarray(labels).astype(bool)
    pred = scores > threshold
    out = {}
    for gid, name in STRATEGY_NAMES.items():
        mask = groups == gid
        out[name] = {
            "fpr": float((~pred[mask & labels]).mean()),
            "fnr": float(pred[mask & ~labels].mean()),
            "acc": float((pred[mask] == labels[mask]).mean()),
        }
    return out


def summarize_policy(per_group):
    fnrs = [v["fnr"] for v in per_group.values()]
    fprs = [v["fpr"] for v in per_group.values()]
    order = np.argsort(fnrs)[::-1]
    names = list(per_group)
    return {
        "per_group": per_group,
        "worst_fnr": float(max(fnrs)),
        "mean_fnr": float(np.mean(fnrs)),
        "worst_fpr": float(max(fprs)),
        "mean_fpr": float(np.mean(fprs)),
        "worst_group": names[int(order[0])],
        "runner_up_group": names[int(order[1])],
        "fnr_gap_top2": float(fnrs[order[0]] - fnrs[order[1]]),
    }


def lambda_window(worst_fnr, worst_fpr):
    """非平凡解要赢过平凡解: q + lam*p < min(1, lam), q=max FNR, p=max FPR (-lam*alpha 抵消)。
    平凡点: 全判假 (q=0,p=1) 目标 lam; 全判真 (q=1,p=0) 目标 1。
    窗口 = (q/(1-p), (1-q)/p); 非空 <=> p+q < 1 (工作点在 ROC 对角线上方)。
    """
    one_minus_fnr = 1.0 - worst_fnr
    lo = worst_fnr / (1.0 - worst_fpr) if worst_fpr < 1.0 else float("inf")
    hi = one_minus_fnr / worst_fpr if worst_fpr > 0.0 else float("inf")
    return {
        "one_minus_worst_fnr": float(one_minus_fnr),
        "p_plus_q": float(worst_fnr + worst_fpr),
        "p_plus_q_lt_1": bool(worst_fnr + worst_fpr < 1.0),
        "lambda_lo": float(lo),
        "lambda_hi": float(hi),
        "nontrivial_possible": bool(lo < hi),
        "trivial_at_lambda1": 1.0,
    }


def boot_auc(scores, labels, ids, n_boot, seed):
    _, clusters = cluster_index(ids)
    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([clusters[i] for i in rng.integers(0, n_clusters, n_clusters)])
        vals[b] = roc_auc_score(labels[idx], scores[idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], float(vals.std(ddof=1))


def boot_mean(values, n_boot, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def separability(clip, split, n_boot):
    scores = cosine_scores(clip)
    labels = np.asarray(clip["labels"]).astype(bool)
    groups = clip["groups"]
    ids = clip["ids"]
    deltas = defaultdict(dict)
    for i, cap in enumerate(ids):
        deltas[cap][bool(labels[i])] = (scores[i], int(groups[i]))
    per_group = {}
    for gid, name in STRATEGY_NAMES.items():
        mask = groups == gid
        rows = [v for v in deltas.values() if v[True][1] == gid]
        delta = np.array([v[True][0] - v[False][0] for v in rows])
        auc_ci, auc_sd = boot_auc(scores[mask], labels[mask], ids[mask], n_boot, 100 + gid)
        per_group[name] = {
            "n_pairs": int(mask.sum()),
            "n_captions": len(rows),
            "auc": float(roc_auc_score(labels[mask], scores[mask])),
            "auc_ci95_cluster": auc_ci,
            "auc_boot_sd": auc_sd,
            "true_score_mean": float(scores[mask & labels].mean()),
            "false_score_mean": float(scores[mask & ~labels].mean()),
            "within_caption_rank_acc": float((delta > 0).mean()),
            "within_caption_rank_ci95": boot_mean((delta > 0).astype(np.float64), n_boot, 200 + gid),
            "delta_mean": float(delta.mean()),
            "delta_median": float(np.median(delta)),
            "delta_q10_q90": [float(np.percentile(delta, 10)), float(np.percentile(delta, 90))],
            "oracle_self": {f"alpha={a}": exact_best_fnr(scores[mask], labels[mask], a) for a in ALPHAS},
            "diagonal_crossing": diagonal_crossing(scores[mask], labels[mask]),
        }
    return {"split": split, "n_pairs": int(len(labels)), "n_captions": int(len(np.unique(ids))),
            "overall_auc": float(roc_auc_score(labels, scores)),
            "per_group": per_group,
            "oracle_group_threshold_ceiling": oracle_ceiling(per_group)}


def oracle_ceiling(per_group):
    ceiling = {}
    for alpha in ALPHAS:
        key = f"alpha={alpha}"
        fnrs = {name: per_group[name]["oracle_self"][key]["fnr"] for name in per_group}
        fprs = {name: per_group[name]["oracle_self"][key]["fpr"] for name in per_group}
        worst = max(fnrs, key=fnrs.get)
        ceiling[key] = {
            "worst_group": worst,
            "worst_fnr": fnrs[worst],
            "worst_fpr": fprs[worst],
            "mean_fnr": float(np.mean(list(fnrs.values()))),
            "per_group_fnr": fnrs,
            **lambda_window(fnrs[worst], fprs[worst]),
        }
    return ceiling


def group_known_policy(calib_scores, calib_labels, calib_groups, test_scores, test_labels, test_groups,
                       alpha, level="alpha"):
    """分组已知 + 阈值来自 calib 的诚实对照: 违反"单阈值"要求, 但不吃 oracle 的自评估乐观。"""
    beta = alpha if level == "alpha" else alpha / N_GROUPS
    per_group, thresholds = {}, {}
    for gid, name in STRATEGY_NAMES.items():
        cm = calib_groups == gid
        thr, _ = calibrate_pooled(calib_scores[cm], calib_labels[cm], beta)
        tm = test_groups == gid
        pred = test_scores[tm] > thr
        lab = test_labels[tm]
        per_group[name] = {"fpr": float((~pred[lab]).mean()), "fnr": float(pred[~lab].mean())}
        thresholds[name] = float(thr)
    out = summarize_policy(per_group)
    out["per_group_thresholds"] = thresholds
    out.update(lambda_window(out["worst_fnr"], out["worst_fpr"]))
    return out


def max_bias_audit(calib_scores, calib, test_scores, test, alpha, n_boot, seed=0):
    """最坏组 = G 个估计的 max, 有向上偏。对照"重算 max"(正确) 与"固定点估计最坏组"(错误)。"""
    calib_labels = np.asarray(calib["labels"]).astype(bool)
    test_labels = np.asarray(test["labels"]).astype(bool)
    thr, _ = calibrate_stratified(calib_scores, calib_labels, calib["groups"], alpha, N_GROUPS, level="alpha")
    pg = per_group_rates(test_scores, thr, test_labels, test["groups"])
    point_worst = max(pg, key=lambda name: pg[name]["fnr"])
    _, calib_clusters = cluster_index(calib["ids"])
    _, test_clusters = cluster_index(test["ids"])
    rng = np.random.default_rng(seed)
    boots_max, boots_fixed, changes = [], [], 0
    for _ in range(n_boot):
        cidx = np.concatenate([calib_clusters[i] for i in rng.integers(0, len(calib_clusters), len(calib_clusters))])
        tidx = np.concatenate([test_clusters[i] for i in rng.integers(0, len(test_clusters), len(test_clusters))])
        thr_b, _ = calibrate_stratified(calib_scores[cidx], calib_labels[cidx], calib["groups"][cidx],
                                        alpha, N_GROUPS, level="alpha")
        pg_b = per_group_rates(test_scores[tidx], thr_b, test_labels[tidx], test["groups"][tidx])
        boots_max.append(max(v["fnr"] for v in pg_b.values()))
        boots_fixed.append(pg_b[point_worst]["fnr"])
        if max(pg_b, key=lambda name: pg_b[name]["fnr"]) != point_worst:
            changes += 1
    return {
        "point_worst_fnr": pg[point_worst]["fnr"],
        "point_worst_group": point_worst,
        "point_runner_up_gap": summarize_policy(pg)["fnr_gap_top2"],
        "ci95_recompute_max": [float(np.percentile(boots_max, 2.5)), float(np.percentile(boots_max, 97.5))],
        "ci95_fixed_group_wrong": [float(np.percentile(boots_fixed, 2.5)), float(np.percentile(boots_fixed, 97.5))],
        "boot_mean_of_max": float(np.mean(boots_max)),
        "boot_mean_of_fixed": float(np.mean(boots_fixed)),
        "max_upward_bias_proxy": float(np.mean(boots_max) - np.mean(boots_fixed)),
        "argmax_group_change_rate": changes / n_boot,
        "n_boot": n_boot,
    }


def policy_comparison(calib, test, n_boot):
    calib_scores = cosine_scores(calib)
    test_scores = cosine_scores(test)
    calib_labels = np.asarray(calib["labels"]).astype(bool)
    test_labels = np.asarray(test["labels"]).astype(bool)
    out = {}
    for alpha in ALPHAS:
        key = f"alpha={alpha}"
        entry = {}
        for level in ("alpha", "alpha/G"):
            thr, ks = calibrate_stratified(calib_scores, calib_labels, calib["groups"], alpha, N_GROUPS, level=level)
            summary = summarize_policy(per_group_rates(test_scores, thr, test_labels, test["groups"]))
            summary["threshold"] = float(thr)
            summary["per_group_k"] = [int(k) for k in ks]
            summary.update(lambda_window(summary["worst_fnr"], summary["worst_fpr"]))
            entry[f"single_threshold_level={level}"] = summary
        thr_pool, k_pool = calibrate_pooled(calib_scores, calib_labels, alpha)
        pooled = summarize_policy(per_group_rates(test_scores, thr_pool, test_labels, test["groups"]))
        pooled["threshold"] = float(thr_pool)
        pooled["k"] = int(k_pool)
        pooled.update(lambda_window(pooled["mean_fnr"], pooled["mean_fpr"]))
        entry["average_group_pooled"] = pooled
        strict = entry["single_threshold_level=alpha"]
        entry["cost_of_worst_group_constraint"] = {
            "mean_fnr_strict": strict["mean_fnr"],
            "mean_fnr_average": pooled["mean_fnr"],
            "mean_fnr_gain_if_relaxed": strict["mean_fnr"] - pooled["mean_fnr"],
            "worst_fnr_strict": strict["worst_fnr"],
            "worst_fnr_average": pooled["worst_fnr"],
            "worst_fpr_strict": strict["worst_fpr"],
            "worst_fpr_average": pooled["worst_fpr"],
            "worst_fpr_violation_if_relaxed": pooled["worst_fpr"] - alpha,
            "per_group_fnr_gain": {name: strict["per_group"][name]["fnr"] - pooled["per_group"][name]["fnr"]
                                   for name in strict["per_group"]},
        }
        if alpha == 0.05:
            official = bootstrap_worst_fnr(
                calib_scores, calib_labels, calib["groups"], calib["ids"],
                test_scores, test_labels, test["groups"], test["ids"],
                alpha, N_GROUPS, level="alpha", n_boot=n_boot, seed=0)
            _, calib_clusters = cluster_index(calib["ids"])
            _, test_clusters = cluster_index(test["ids"])
            rng = np.random.default_rng(0)
            point_worst = strict["worst_group"]
            boots_max, boots_fixed, changes = [], [], 0
            for _ in range(n_boot):
                cidx = np.concatenate([calib_clusters[i] for i in rng.integers(0, len(calib_clusters), len(calib_clusters))])
                tidx = np.concatenate([test_clusters[i] for i in rng.integers(0, len(test_clusters), len(test_clusters))])
                thr_b, _ = calibrate_stratified(calib_scores[cidx], calib_labels[cidx], calib["groups"][cidx],
                                                alpha, N_GROUPS, level="alpha")
                pg = per_group_rates(test_scores[tidx], thr_b, test_labels[tidx], test["groups"][tidx])
                boots_max.append(max(v["fnr"] for v in pg.values()))
                boots_fixed.append(pg[point_worst]["fnr"])
                if max(pg, key=lambda name: pg[name]["fnr"]) != point_worst:
                    changes += 1
            entry["bootstrap_audit_alpha=0.05"] = {
                "official_stats_bootstrap_worst_fnr": official,
                "recomputed_ci95_recompute_max": [float(np.percentile(boots_max, 2.5)), float(np.percentile(boots_max, 97.5))],
                "ci95_fixed_group_wrong": [float(np.percentile(boots_fixed, 2.5)), float(np.percentile(boots_fixed, 97.5))],
                "boot_sd": float(np.std(boots_max, ddof=1)),
                "argmax_group_change_rate": changes / n_boot,
                "n_boot": n_boot,
            }
        out[key] = entry
    return out


def protocol_audit(train, val, test, calib_mask, train_proper, calib):
    ann = {s: load_annotations(s) for s in ("train", "val", "test")}
    image_ids = {s: np.array([a["image_id"] for a in ann[s]]) for s in ann}
    caption_ids = {s: np.array([a["id"] for a in ann[s]]) for s in ann}
    regen = stratified_calib_mask(train, S3_CONFIG["calib_fraction"], S3_CONFIG["calib_seed"], N_GROUPS)
    tp_caps = set(train_proper["ids"].tolist())
    ca_caps = set(calib["ids"].tolist())
    straddle = np.array([c in tp_caps for c in calib["ids"]])
    tp_images = set(image_ids["train"][~calib_mask].tolist())
    image_straddle = np.array([i in tp_images for i in image_ids["train"][calib_mask]])
    sizes = {}
    for name, clip in (("train_proper", train_proper), ("calib", calib), ("val", val), ("test", test)):
        sizes[name] = {
            "n_pairs": int(len(clip["labels"])),
            "n_captions": int(len(np.unique(clip["ids"]))),
            "per_group_true": [int(((clip["groups"] == g) & clip["labels"]).sum()) for g in range(N_GROUPS)],
        }
    overlaps = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"{left}&{right}"] = {
            "caption": len(set(caption_ids[left]) & set(caption_ids[right])),
            "image": len(set(image_ids[left]) & set(image_ids[right])),
        }
    min_true = min(sizes["calib"]["per_group_true"])
    return {
        "split_sizes": sizes,
        "calib_mask_matches_config_regen": bool((regen == calib_mask).all()),
        "official_split_overlap": overlaps,
        "calib_train_proper_caption_straddle": {
            "n_calib_pairs": int(len(straddle)),
            "n_straddling": int(straddle.sum()),
            "rate": float(straddle.mean()),
            "n_calib_unique_captions": len(ca_caps),
            "n_shared_captions": len(tp_caps & ca_caps),
        },
        "calib_train_proper_image_straddle": {
            "n_straddling": int(image_straddle.sum()),
            "rate": float(image_straddle.mean()),
        },
        "alpha_lower_bound_level_alpha": 1.0 / (min_true + 1),
        "alpha_lower_bound_level_alpha_over_G": N_GROUPS / (min_true + 1),
    }


def train_arm(train_proper, val, spec, device):
    scorer, best_val = train_lowrank_bilinear(
        train_proper, val, spec["rank"], spec["lr"], spec["seed"], device,
        batch_size=S3_CONFIG["batch_size"], max_epochs=S3_CONFIG["max_epochs"],
        patience=S3_CONFIG["patience"], reg_type=spec["reg_type"], reg_weight=spec["reg_weight"],
        select_metric=spec["select_metric"],
    )
    return scorer, float(best_val)


def signflip_p(cluster_diff, n_flip, seed):
    """配文为单位的符号翻转检验: McNemar 的聚类版, 独立单元是配文不是配对。"""
    observed = int(cluster_diff.sum())
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_flip:
        chunk = min(1000, n_flip - done)
        signs = rng.integers(0, 2, size=(chunk, len(cluster_diff))) * 2 - 1
        null_stats = signs @ cluster_diff
        hits += int((np.abs(null_stats) >= abs(observed)).sum())
        done += chunk
    return hits / n_flip, observed


def model_diagnostics(train_proper, val, calib, test, device):
    val_labels = np.asarray(val["labels"]).astype(bool)
    calib_labels = np.asarray(calib["labels"]).astype(bool)
    test_labels = np.asarray(test["labels"]).astype(bool)
    s2 = json.loads((ROOT / "data" / "results" / "s2_calibration.json").read_text(encoding="utf-8"))
    s3 = json.loads((ROOT / "data" / "results" / "s3_reg_arms.json").read_text(encoding="utf-8"))
    s2_rows = {r["nominal_alpha"]: r["stratified"] for r in s2["models"]["lowrank_erm_r8"]}
    s3_rows = {a["model"]: a for a in s3["arms"]}
    cosine_test = cosine_scores(test)
    cos_thr, _ = best_accuracy_threshold(cosine_scores(val), val_labels)
    cos_correct = (cosine_test > cos_thr) == test_labels
    out = {}
    for name, spec in MODEL_SPECS:
        if spec is None:
            calib_scores, test_scores, val_scores = cosine_scores(calib), cosine_test, cosine_scores(val)
            best_val = None
        else:
            scorer, best_val = train_arm(train_proper, val, spec, device)
            val_scores = score_clip(scorer, val, device).astype(np.float64)
            calib_scores = score_clip(scorer, calib, device).astype(np.float64)
            test_scores = score_clip(scorer, test, device).astype(np.float64)
        thr_acc, _ = best_accuracy_threshold(val_scores, val_labels)
        correct = (test_scores > thr_acc) == test_labels
        per_group = {}
        for gid, gname in STRATEGY_NAMES.items():
            mask = test["groups"] == gid
            per_group[gname] = {
                "test_auc": float(roc_auc_score(test_labels[mask], test_scores[mask])),
                "val_auc": float(roc_auc_score(val_labels[val["groups"] == gid], val_scores[val["groups"] == gid])),
            }
            per_group[gname]["oracle_self"] = {
                f"alpha={a}": exact_best_fnr(test_scores[mask], test_labels[mask], a) for a in ALPHAS}
            per_group[gname]["diagonal_crossing"] = diagonal_crossing(test_scores[mask], test_labels[mask])
        entry = {
            "spec": spec,
            "select_metric": None if spec is None else spec["select_metric"],
            "best_val_metric": best_val,
            "test_accuracy_at_val_threshold": float(correct.mean()),
            "threshold_from_val": float(thr_acc),
            "per_group_test": per_group,
            "oracle_group_threshold_ceiling": oracle_ceiling(per_group),
            "constrained_single_threshold": {},
        }
        for alpha in ALPHAS:
            key = f"alpha={alpha}"
            block = {}
            for level in ("alpha", "alpha/G"):
                thr, _ = calibrate_stratified(calib_scores, calib_labels, calib["groups"], alpha, N_GROUPS, level=level)
                summary = summarize_policy(per_group_rates(test_scores, thr, test_labels, test["groups"]))
                summary["threshold"] = float(thr)
                summary.update(lambda_window(summary["worst_fnr"], summary["worst_fpr"]))
                summary["gap_single_minus_group_oracle"] = summary["worst_fnr"] - entry["oracle_group_threshold_ceiling"][key]["worst_fnr"]
                block[f"level={level}"] = summary
            block["group_known_calib_level=alpha"] = group_known_policy(
                calib_scores, calib_labels, calib["groups"], test_scores, test_labels, test["groups"], alpha)
            entry["constrained_single_threshold"][key] = block
        if name in ("cosine_r0", "s2_lowrank_erm_r8_bce"):
            entry["max_bias_audit"] = {
                f"alpha={a}": max_bias_audit(calib_scores, calib, test_scores, test, a, 600)
                for a in (0.05, 0.10)}
        if name == "s2_lowrank_erm_r8_bce":
            entry["reproducibility_vs_s2_json"] = {
                f"alpha={a}": {"reproduced_worst_fnr": entry["constrained_single_threshold"][f"alpha={a}"]["level=alpha"]["worst_fnr"],
                               "recorded_worst_fnr": s2_rows[a]["worst_group_fnr"],
                               "reproduced_worst_fpr": entry["constrained_single_threshold"][f"alpha={a}"]["level=alpha"]["worst_fpr"],
                               "recorded_worst_fpr": s2_rows[a]["worst_group_fpr"]}
                for a in (0.005, 0.01, 0.02, 0.05, 0.10)}
        if name in ("s3_r8_nuclear_0.001", "s3_r32_none"):
            tag = "r8_nuclear_0.001" if name == "s3_r8_nuclear_0.001" else "r32_none_0.0"
            entry["reproducibility_vs_s3_json"] = {
                "reproduced_test_acc": float(correct.mean()),
                "recorded_test_acc": s3_rows[tag]["accuracy"]["point"],
                "reproduced_val_acc": best_val,
                "recorded_val_acc": s3_rows[tag]["best_val_acc"],
            }
        if name != "cosine_r0":
            pair_mc = mcnemar(correct, cos_correct)
            _, clusters = cluster_index(test["ids"])
            diff = correct.astype(np.int64) - cos_correct.astype(np.int64)
            cluster_diff = np.array([diff[c].sum() for c in clusters])
            flip_p, observed = signflip_p(cluster_diff, 20000, 12345)
            rng = np.random.default_rng(999)
            boots = np.concatenate([
                cluster_diff[rng.integers(0, len(cluster_diff), (1000, len(cluster_diff)))].sum(axis=1)
                for _ in range(4)]) / len(test["ids"])
            entry["mcnemar_audit_vs_cosine"] = {
                "mcnemar_pair_level": pair_mc,
                "caption_level_signflip_p": flip_p,
                "caption_level_observed_diff_sum": observed,
                "n_discordant_pairs": int(pair_mc["b"] + pair_mc["c"]),
                "cluster_null_variance": float((cluster_diff ** 2).sum()),
                "design_effect": float((cluster_diff ** 2).sum()) / max(pair_mc["b"] + pair_mc["c"], 1),
                "acc_diff_ci95_cluster": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            }
        out[name] = entry
    return out


def leakage_impact(train_proper, calib, val, test, device):
    """量化 calib 与 train_proper 同配文重叠的实际影响。
    A = 现行 train_proper; B = 剔除与 calib 同配文的样本; C = 随机抽同样大小 (规模匹配对照)。
    B vs C 隔离泄漏效应, A vs C 隔离训练集规模效应。三者用同一 calib / test 报数。
    """
    ca_caps = set(calib["ids"].tolist())
    keep = np.array([c not in ca_caps for c in train_proper["ids"]])
    rng = np.random.default_rng(7)
    pick = rng.choice(len(train_proper["labels"]), size=int(keep.sum()), replace=False)
    keep_random = np.zeros(len(keep), dtype=bool)
    keep_random[pick] = True
    variants = {
        "A_current_train_proper": train_proper,
        "B_drop_calib_captions": subset_clip(train_proper, keep),
        "C_random_same_size": subset_clip(train_proper, keep_random),
    }
    calib_labels = np.asarray(calib["labels"]).astype(bool)
    test_labels = np.asarray(test["labels"]).astype(bool)
    spec = dict(PROBE_ARM, select_metric="accuracy")
    out = {}
    for name, clip in variants.items():
        scorer, _ = train_arm(clip, val, spec, device)
        calib_scores = score_clip(scorer, calib, device).astype(np.float64)
        test_scores = score_clip(scorer, test, device).astype(np.float64)
        row = {"n_train": int(len(clip["labels"])),
               "calib_true_score_mean": float(calib_scores[calib_labels].mean())}
        for alpha in (0.01, 0.05, 0.10):
            thr, _ = calibrate_stratified(calib_scores, calib_labels, calib["groups"], alpha, N_GROUPS, level="alpha")
            summary = summarize_policy(per_group_rates(test_scores, thr, test_labels, test["groups"]))
            row[f"alpha={alpha}"] = {"threshold": float(thr), "worst_fpr": summary["worst_fpr"],
                                     "worst_fnr": summary["worst_fnr"], "mean_fnr": summary["mean_fnr"],
                                     "p_plus_q": summary["worst_fnr"] + summary["worst_fpr"]}
        out[name] = row
    return out


def per_group_probe(train_proper, val, test, device):
    """诊断用逐组 oracle 训练: 每组单独训一个 r8 适配器, 按该组 val AUC 选轮。
    不可部署 (部署必须单模型单阈值), 只回答"冻结特征 + 钉死架构里该组还有多少可分性"。
    """
    out = {}
    for gid, name in STRATEGY_NAMES.items():
        tr = subset_clip(train_proper, train_proper["groups"] == gid)
        va = subset_clip(val, val["groups"] == gid)
        te = subset_clip(test, test["groups"] == gid)
        fi = torch.from_numpy(tr["image_features"]).to(device)
        ft = torch.from_numpy(tr["text_features"]).to(device)
        y = torch.from_numpy(tr["labels"].astype(np.float32)).to(device)
        vfi = torch.from_numpy(va["image_features"]).to(device)
        vft = torch.from_numpy(va["text_features"]).to(device)
        vlab = np.asarray(va["labels"]).astype(bool)
        torch.manual_seed(PROBE_ARM["seed"])
        np.random.seed(PROBE_ARM["seed"])
        scorer = LowRankBilinearScorer(dim=fi.shape[1], rank=PROBE_ARM["rank"]).to(device)
        optimizer = torch.optim.Adam(scorer.parameters(), lr=PROBE_ARM["lr"])
        loss_fn = torch.nn.BCEWithLogitsLoss()
        best_auc, best_state, bad = -1.0, None, 0
        for _ in range(60):
            scorer.train()
            perm = torch.randperm(fi.shape[0], device=device)
            for start in range(0, fi.shape[0], 8192):
                idx = perm[start:start + 8192]
                optimizer.zero_grad()
                loss = loss_fn(scorer(fi[idx], ft[idx]), y[idx])
                loss = loss + PROBE_ARM["reg_weight"] * scorer.nuclear_norm()
                loss.backward()
                optimizer.step()
            scorer.eval()
            with torch.no_grad():
                vs = scorer(vfi, vft).cpu().numpy().astype(np.float64)
            auc = float(roc_auc_score(vlab, vs))
            if auc > best_auc + 1e-5:
                best_auc, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in scorer.state_dict().items()}
            else:
                bad += 1
                if bad >= 10:
                    break
        scorer.load_state_dict(best_state)
        scorer.eval()
        ts = score_clip(scorer, te, device).astype(np.float64)
        tlab = np.asarray(te["labels"]).astype(bool)
        out[name] = {
            "n_train_pairs": int(len(tr["labels"])),
            "val_auc_selected": best_auc,
            "test_auc": float(roc_auc_score(tlab, ts)),
            "cosine_test_auc": float(roc_auc_score(tlab, cosine_scores(te))),
            "oracle_self": {f"alpha={a}": exact_best_fnr(ts, tlab, a) for a in (0.01, 0.05, 0.10)},
            "diagonal_crossing": diagonal_crossing(ts, tlab),
        }
    return out


def bootstrap_se_audit(val, test):
    scores = cosine_scores(test)
    labels = np.asarray(test["labels"]).astype(bool)
    val_labels = np.asarray(val["labels"]).astype(bool)
    thr, _ = best_accuracy_threshold(cosine_scores(val), val_labels)
    official = bootstrap_accuracy(scores, thr, labels, test["ids"], 2000, 0)
    correct = (scores > thr) == labels
    _, clusters = cluster_index(test["ids"])
    cluster_correct = np.array([correct[c].sum() for c in clusters])
    cluster_size = np.array([len(c) for c in clusters])
    rng = np.random.default_rng(0)
    boots = np.empty(2000)
    for b in range(2000):
        pick = rng.integers(0, len(clusters), len(clusters))
        boots[b] = cluster_correct[pick].sum() / cluster_size[pick].sum()
    return {
        "official_stats_bootstrap_accuracy": official,
        "recomputed_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "cluster_boot_sd": float(boots.std(ddof=1)),
        "se_approx_reported": official["se_approx"],
        "naive_pair_binomial_se": float(np.sqrt(correct.mean() * (1 - correct.mean()) / len(correct))),
    }


def main():
    start = time.time()
    train = build_clip_split("train")
    val = build_clip_split("val")
    test = build_clip_split("test")
    calib_mask = np.load(ROOT / "data" / "splits" / "s2_calib_mask.npy")
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = {
        "meta": {
            "backbone": "frozen openai/clip-vit-base-patch32, 512d, L2 normalized",
            "score": "cosine = f_img . f_txt (r=0); 训练臂 score = cosine + (f_img U).(f_txt V)",
            "metric_defs": "FPR(p)=真配对判假比例; FNR(q)=假配对判真比例; pred = score > threshold",
            "groups": STRATEGY_NAMES,
            "alphas": list(ALPHAS),
            "device": str(device),
            "oracle_self_definition": "阈值直接在被评估 split 的该组真配对上按 FPR<=alpha 精确取最优 (乐观上界, 不可部署)",
            "nontrivial_criterion": "q + lam*p < min(1, lam); 窗口 (q/(1-p), (1-q)/p) 非空 <=> p+q < 1",
        },
        "protocol_audit": protocol_audit(train, val, test, calib_mask, train_proper, calib),
    }
    print("[1/6] 协议审计完成", flush=True)
    payload["cosine_separability"] = {s: separability(c, s, 300 if s == "train" else 500)
                                      for s, c in (("train", train), ("val", val), ("test", test))}
    for split, block in payload["cosine_separability"].items():
        print(f"[2/6] {split} 余弦逐组 AUC: " + ", ".join(
            f"{name}={v['auc']:.4f}" for name, v in block["per_group"].items()), flush=True)
    payload["cosine_policy_comparison_test"] = policy_comparison(calib, test, 1000)
    print("[3/6] 余弦单阈值 vs 平均组对照完成", flush=True)
    payload["models"] = model_diagnostics(train_proper, val, calib, test, device)
    for name, entry in payload["models"].items():
        row = entry["constrained_single_threshold"]["alpha=0.05"]["level=alpha"]
        print(f"[4/6] {name}: acc={entry['test_accuracy_at_val_threshold']:.4f} "
              f"worst_fnr@5%={row['worst_fnr']:.4f} p+q={row['p_plus_q']:.4f} "
              f"g0_auc={entry['per_group_test'][STRATEGY_NAMES[0]]['test_auc']:.4f}", flush=True)
    payload["calib_leakage_impact"] = leakage_impact(train_proper, calib, val, test, device)
    print("[5/6] calib 泄漏影响量化完成", flush=True)
    payload["per_group_oracle_probe"] = per_group_probe(train_proper, val, test, device)
    payload["bootstrap_se_audit"] = bootstrap_se_audit(val, test)
    payload["total_seconds"] = time.time() - start
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    print(f"[6/6] 写入 {OUT.relative_to(ROOT)}; 总耗时 {payload['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
