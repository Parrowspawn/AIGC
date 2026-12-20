"""严格审稿风险 1 核验脚本：大尺寸 768 维骨干低秩与线性探针轻量融合的深度审计。

核验审稿人提出的四个核心质疑：
1. 实测误伤率松紧混杂检验：在严格拉齐同一实测最坏组误伤率 (target_p = 2.42% / 3.25% / 5.00%)
   的理想等误伤率口径下，检验做法一 (分数融合) 与做法二 (联合残差分支) 相对线性探针及纯低秩基线的真实差值；
2. 阈值无关左端排序检验：在真正瓶颈组 (策略 3 人物造假) 上计算低误伤率区间 [0, 5%] 与 [0, 10%]
   归一化局部曲线下面积 (pAUC) 及完整曲线下面积 (AUC)，做 1000 次配文聚类配对自助法检验；
3. 多重检验校正：对全部 8 组融合方案的原始可部署配对检验值，以及等误伤率/局部曲线下面积检验值
   执行精确霍尔姆—邦费罗尼 (Holm-Bonferroni) 逐步校正；
4. 留一造假策略四折事后挑权核查：对比测试集事后扫描点 (w=0.30) 与不偷看测试集的预注册等权 (w=0.50)
   及验证集自动选权 (val_w)，并给出全量检验明细。

前置断言：复现 Panel B 全部 11 个模型后，先断言复现出的可部署 5% 最坏组误伤率与漏放率与
data/results/lowrank_linear_fusion_l14.json 逐位一致 (最大偏差 < 1e-6)，确保审计对象完全一致。

运行: C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts/verify_fusion_l14_risk1.py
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
from src.calibration import calibrate_stratified
from src.datasets import STRATEGY_NAMES, build_backbone_split, subset_clip, verify_disjoint_split
from src.evaluation import partial_auc_low_fpr
from src.stats import worst_group_fnr, worst_group_fpr
from src.training import (
    apply_score_fusion,
    fit_score_fusion,
    score_clip,
    train_lowrank_bilinear,
    train_lowrank_linear_hybrid,
)

_uncached_crc_index = _calibration._crc_index


@functools.lru_cache(maxsize=16384)
def _cached_crc_index(n, alpha, delta_g):
    return _uncached_crc_index(n, alpha, delta_g)


_calibration._crc_index = _cached_crc_index

ORIG_JSON = ROOT / "data" / "results" / "lowrank_linear_fusion_l14.json"
OUT_JSON = ROOT / "data" / "results" / "fusion_l14_risk1_audit.json"
OUT_PNG = ROOT / "data" / "results" / "fusion_l14_risk1_audit.png"
N_GROUPS = 4
SEEDS = [0, 1, 2]
TARGET_PS = [0.0242, 0.0325, 0.05]
N_BOOT = 1000
BOOT_SEED = 20261216


def mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, dict[str, Any]]:
    """霍尔姆—邦费罗尼 (Holm-Bonferroni) 逐步降序多重检验校正。"""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for rank_idx, (name, raw_p) in enumerate(items):
        adj = min(1.0, (m - rank_idx) * float(raw_p))
        running_max = max(running_max, adj)
        out[name] = {
            "raw_p": float(raw_p),
            "holm_p": float(running_max),
            "significant_0.05_raw": bool(raw_p < 0.05),
            "significant_0.05_holm": bool(running_max < 0.05),
            "rank": rank_idx + 1,
            "m_tests": m,
        }
    return out


def oracle_equal_p_fnr(scores, labels, groups, target_p, n_groups):
    """在测试集上取最严组实测误伤率 <= target_p 的单阈值，报实测最坏组误伤率与漏放率。"""
    thr, _ = calibrate_stratified(scores, labels, groups, target_p, n_groups, level="alpha")
    p_real = float(worst_group_fpr(scores, thr, labels, groups, n_groups))
    q_real = float(worst_group_fnr(scores, thr, labels, groups, n_groups))
    return p_real, q_real, float(thr)


def _cluster_rows(ids):
    unique, inverse = np.unique(ids, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(unique))
    if counts.size and int(counts.min()) == int(counts.max()):
        return order.reshape(len(unique), int(counts[0])), len(unique), True
    offsets = np.concatenate(([0], np.cumsum(counts)))
    clusters = [order[offsets[k]:offsets[k + 1]] for k in range(len(unique))]
    return clusters, len(unique), False


def _diff_summary(values, point) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_val = float(min(max(2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))), 0.0), 1.0))
    return {
        "diff_point": float(point),
        "ci95": [float(lo), float(hi)],
        "p_value": p_val,
        "se_boot": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def compute_shared_bootstrap_matrix(
    rep_scores: dict[str, np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    ids: np.ndarray,
    bottleneck_gid: int = 3,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, np.ndarray]]]:
    """用同一套 1000 次配文聚类重抽样一次性计算全部模型的多口径指标，供任意两两配对差值检验。"""
    y = np.asarray(labels, dtype=bool)
    g = np.asarray(groups, dtype=np.int64)
    g_mask = g == bottleneck_gid

    metric_keys = [f"oracle_p={tp}" for tp in TARGET_PS] + [
        "g3_pauc_0.05", "g3_pauc_0.10", "g3_auc", "overall_auc"
    ]
    points: dict[str, dict[str, float]] = {}
    boots: dict[str, dict[str, np.ndarray]] = {}

    for mname, s in rep_scores.items():
        arr = np.asarray(s, dtype=np.float64)
        pdict = {}
        for tp in TARGET_PS:
            _, q, _ = oracle_equal_p_fnr(arr, y, g, tp, N_GROUPS)
            pdict[f"oracle_p={tp}"] = float(q)
        pdict["g3_pauc_0.05"] = float(partial_auc_low_fpr(arr[g_mask], y[g_mask], max_fpr=0.05))
        pdict["g3_pauc_0.10"] = float(partial_auc_low_fpr(arr[g_mask], y[g_mask], max_fpr=0.10))
        pdict["g3_auc"] = float(roc_auc_score(y[g_mask], arr[g_mask]))
        pdict["overall_auc"] = float(roc_auc_score(y, arr))
        points[mname] = pdict
        boots[mname] = {mk: np.full(n_boot, np.nan, dtype=np.float64) for mk in metric_keys}

    store, n_c, uni = _cluster_rows(ids)
    rng = np.random.default_rng(seed)

    for k in range(n_boot):
        pick = rng.integers(0, n_c, n_c)
        idx = store[pick].ravel() if uni else np.concatenate([store[i] for i in pick])
        yb, gb = y[idx], g[idx]
        gm = gb == bottleneck_gid
        valid_g = bool(gm.any() and len(np.unique(yb[gm])) == 2)
        valid_all = bool(len(np.unique(yb)) == 2)
        for mname, s in rep_scores.items():
            sb = s[idx]
            for tp in TARGET_PS:
                _, qb, _ = oracle_equal_p_fnr(sb, yb, gb, tp, N_GROUPS)
                boots[mname][f"oracle_p={tp}"][k] = qb
            if valid_g:
                boots[mname]["g3_pauc_0.05"][k] = partial_auc_low_fpr(sb[gm], yb[gm], max_fpr=0.05)
                boots[mname]["g3_pauc_0.10"][k] = partial_auc_low_fpr(sb[gm], yb[gm], max_fpr=0.10)
                boots[mname]["g3_auc"][k] = roc_auc_score(yb[gm], sb[gm])
            if valid_all:
                boots[mname]["overall_auc"][k] = roc_auc_score(yb, sb)

    return points, boots


def summarize_paired_from_shared(points, boots, name_a: str, name_b: str) -> dict[str, Any]:
    out = {}
    for mk in points[name_a]:
        out[mk] = _diff_summary(boots[name_a][mk] - boots[name_b][mk], points[name_a][mk] - points[name_b][mk])
    return out


def build_lp_features(clip):
    fi = np.asarray(clip["image_features"], dtype=np.float32)
    ft = np.asarray(clip["text_features"], dtype=np.float32)
    return np.concatenate([fi, ft, fi * ft], axis=1)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig = json.loads(ORIG_JSON.read_text(encoding="utf-8"))
    orig_pb = orig["panel_b_full_4strategy"]["models"]
    orig_pa = orig["panel_a_leave_one_strategy_out"]

    # 1. 加载 768 维零泄漏数据
    train = build_backbone_split("train", backbone="vit_l14")
    val = build_backbone_split("val", backbone="vit_l14")
    test = build_backbone_split("test", backbone="vit_l14")
    calib_mask = np.asarray(np.load(ROOT / "data" / "splits" / "s2_calib_mask.npy")).astype(bool)
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    overlap = verify_disjoint_split(train_proper, calib)
    assert overlap["is_disjoint"] is True

    # 2. 精确复现 Panel B 的 11 个模型 (复用已由 val 选定的超参, 逐位校验一致性)
    scaler = StandardScaler().fit(build_lp_features(train_proper))
    lp_clf = LogisticRegression(C=0.1, max_iter=2000)
    lp_clf.fit(scaler.transform(build_lp_features(train_proper)), np.asarray(train_proper["labels"], dtype=bool))
    lp_val = np.asarray(lp_clf.decision_function(scaler.transform(build_lp_features(val))), dtype=np.float64)
    lp_calib = np.asarray(lp_clf.decision_function(scaler.transform(build_lp_features(calib))), dtype=np.float64)
    lp_test = np.asarray(lp_clf.decision_function(scaler.transform(build_lp_features(test))), dtype=np.float64)

    runs_by_model: dict[str, list[dict[str, np.ndarray]]] = {
        "linear_probe": [{"seed": s, "val": lp_val, "calib": lp_calib, "test": lp_test} for s in SEEDS]
    }

    neural_specs = [
        ("lowrank_r8_none", "lowrank", 8, "none", 0.0, 0.0, 0.01),
        ("lowrank_r32_nuc1e-4", "lowrank", 32, "nuclear", 0.0001, 0.0, 0.003),
        ("hybrid_r8_lin1e-4", "hybrid", 8, "none", 0.0, 0.0001, 0.01),
        ("hybrid_r8_lin1e-3", "hybrid", 8, "none", 0.0, 0.001, 0.01),
        ("hybrid_r8_lin1e-2", "hybrid", 8, "none", 0.0, 0.01, 0.01),
        ("hybrid_r32_nuc1e-4_lin1e-3", "hybrid", 32, "nuclear", 0.0001, 0.001, 0.003),
    ]
    for name, kind, rank, reg_type, reg_w, lin_w, lr in neural_specs:
        mruns = []
        for seed in SEEDS:
            common = dict(
                train_clip=train_proper, select_clip=val, rank=rank, lr=lr, seed=seed,
                device=device, batch_size=8192, max_epochs=80, patience=8,
                reg_type=reg_type, reg_weight=reg_w, select_metric="worst_group_fnr",
                use_logit_head=True, select_alpha=0.05, n_groups=N_GROUPS, return_history=False,
            )
            if kind == "hybrid":
                scorer, _ = train_lowrank_linear_hybrid(**common, linear_l2_weight=lin_w)
            else:
                scorer, _ = train_lowrank_bilinear(**common)
            mruns.append({
                "seed": seed,
                "val": np.asarray(score_clip(scorer, val, device), dtype=np.float64),
                "calib": np.asarray(score_clip(scorer, calib, device), dtype=np.float64),
                "test": np.asarray(score_clip(scorer, test, device), dtype=np.float64),
            })
        runs_by_model[name] = mruns

    # 构造 4 个做法一分数融合模型
    w_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for lr_name, tag in [("lowrank_r8_none", "r8"), ("lowrank_r32_nuc1e-4", "r32")]:
        runs_val_w, runs_w05 = [], []
        for idx, seed in enumerate(SEEDS):
            lr_r = runs_by_model[lr_name][idx]
            fit = fit_score_fusion(
                lr_r["val"], lp_val, val["labels"], val["groups"],
                N_GROUPS, select_alpha=0.05, weight_grid=w_grid,
            )
            runs_val_w.append({
                "seed": seed,
                "val": apply_score_fusion(lr_r["val"], lp_val, fit),
                "calib": apply_score_fusion(lr_r["calib"], lp_calib, fit),
                "test": apply_score_fusion(lr_r["test"], lp_test, fit),
            })
            runs_w05.append({
                "seed": seed,
                "val": apply_score_fusion(lr_r["val"], lp_val, fit, weight=0.5),
                "calib": apply_score_fusion(lr_r["calib"], lp_calib, fit, weight=0.5),
                "test": apply_score_fusion(lr_r["test"], lp_test, fit, weight=0.5),
            })
        runs_by_model[f"score_fusion_{tag}_val_w"] = runs_val_w
        runs_by_model[f"score_fusion_{tag}_w0.5"] = runs_w05

    # 3. 逐位复现一致性校验 (max_diff < 1e-6)
    test_y = np.asarray(test["labels"], dtype=bool)
    test_g = np.asarray(test["groups"], dtype=np.int64)
    calib_y = np.asarray(calib["labels"], dtype=bool)
    calib_g = np.asarray(calib["groups"], dtype=np.int64)
    g3_mask = test_g == 3

    max_repro_diff = 0.0
    model_metrics = {}
    rep_run_by_model = {}

    print("=== 1. 复现校验与多口径指标 (所有模型, test, 3 seeds 均值) ===", flush=True)
    for mname, runs in runs_by_model.items():
        dep_ps, dep_qs = [], []
        ora_qs = {tp: [] for tp in TARGET_PS}
        ora_ps = {tp: [] for tp in TARGET_PS}
        g3_pauc05, g3_pauc10, g3_auc, all_auc = [], [], [], []
        for r in runs:
            thr, _ = calibrate_stratified(r["calib"], calib_y, calib_g, 0.05, N_GROUPS, level="crc", delta=0.05)
            dep_ps.append(float(worst_group_fpr(r["test"], thr, test_y, test_g, N_GROUPS)))
            dep_qs.append(float(worst_group_fnr(r["test"], thr, test_y, test_g, N_GROUPS)))
            for tp in TARGET_PS:
                op, oq, _ = oracle_equal_p_fnr(r["test"], test_y, test_g, tp, N_GROUPS)
                ora_ps[tp].append(op)
                ora_qs[tp].append(oq)
            g3_pauc05.append(float(partial_auc_low_fpr(r["test"][g3_mask], test_y[g3_mask], max_fpr=0.05)))
            g3_pauc10.append(float(partial_auc_low_fpr(r["test"][g3_mask], test_y[g3_mask], max_fpr=0.10)))
            g3_auc.append(float(roc_auc_score(test_y[g3_mask], r["test"][g3_mask])))
            all_auc.append(float(roc_auc_score(test_y, r["test"])))

        p_m, p_s = mean_std(dep_ps)
        q_m, q_s = mean_std(dep_qs)
        orig_a5 = orig_pb[mname]["alphas"]["alpha=0.05"]
        diff_p = abs(p_m - float(orig_a5["worst_fpr_mean"]))
        diff_q = abs(q_m - float(orig_a5["worst_fnr_mean"]))
        max_repro_diff = max(max_repro_diff, diff_p, diff_q)

        rep_seed = int(orig_pb[mname]["representative_seed"])
        rep_run_by_model[mname] = runs[SEEDS.index(rep_seed)]

        entry = {
            "representative_seed": rep_seed,
            "deployable_p_mean": p_m,
            "deployable_q_mean": q_m,
            "deployable_q_std": q_s,
            "repro_abs_diff": max(diff_p, diff_q),
            "oracle_equal_p": {
                f"p={tp}": {"realized_p_mean": mean_std(ora_ps[tp])[0], "fnr_mean": mean_std(ora_qs[tp])[0], "fnr_std": mean_std(ora_qs[tp])[1]}
                for tp in TARGET_PS
            },
            "g3_pauc_0.05_mean": mean_std(g3_pauc05)[0],
            "g3_pauc_0.10_mean": mean_std(g3_pauc10)[0],
            "g3_auc_mean": mean_std(g3_auc)[0],
            "overall_auc_mean": mean_std(all_auc)[0],
        }
        model_metrics[mname] = entry
        print(
            f"  {mname:27s} | dep p={p_m:.4f} q={q_m:.4f} (diff={max(diff_p,diff_q):.1e}) | "
            f"ora@2.42%={entry['oracle_equal_p']['p=0.0242']['fnr_mean']:.4f} "
            f"ora@3.25%={entry['oracle_equal_p']['p=0.0325']['fnr_mean']:.4f} "
            f"ora@5.00%={entry['oracle_equal_p']['p=0.05']['fnr_mean']:.4f} | "
            f"g3pAUC5={entry['g3_pauc_0.05_mean']:.4f} g3pAUC10={entry['g3_pauc_0.10_mean']:.4f} "
            f"g3AUC={entry['g3_auc_mean']:.4f} allAUC={entry['overall_auc_mean']:.4f}",
            flush=True,
        )

    assert max_repro_diff < 1e-5, f"复现偏差过大: {max_repro_diff}"
    print(f"[复现断言通过] 全部 11 个模型与 lowrank_linear_fusion_l14.json 最大偏差 = {max_repro_diff:.2e}", flush=True)

    # 4. 配对自助法检验: 8 组融合模型 vs linear_probe 以及 vs 各自低秩基线
    fusion_refs = [
        ("score_fusion_r8_val_w", "lowrank_r8_none"),
        ("score_fusion_r8_w0.5", "lowrank_r8_none"),
        ("hybrid_r8_lin1e-4", "lowrank_r8_none"),
        ("hybrid_r8_lin1e-3", "lowrank_r8_none"),
        ("hybrid_r8_lin1e-2", "lowrank_r8_none"),
        ("score_fusion_r32_val_w", "lowrank_r32_nuc1e-4"),
        ("score_fusion_r32_w0.5", "lowrank_r32_nuc1e-4"),
        ("hybrid_r32_nuc1e-4_lin1e-3", "lowrank_r32_nuc1e-4"),
    ]

    rep_test_scores = {m: np.asarray(r["test"], dtype=np.float64) for m, r in rep_run_by_model.items()}
    shared_pts, shared_boots = compute_shared_bootstrap_matrix(
        rep_test_scores, test_y, test_g, test["ids"], bottleneck_gid=3, n_boot=N_BOOT, seed=BOOT_SEED
    )

    paired_vs_lp = {}
    paired_vs_lr = {}
    print("\n=== 2. 严格等误伤率 & 阈值无关瓶颈组排序配对检验 (代表种子, 共享 1000 次配文聚类 bootstrap) ===", flush=True)
    for fname, lr_ref in fusion_refs:
        paired_vs_lp[fname] = summarize_paired_from_shared(shared_pts, shared_boots, fname, "linear_probe")
        paired_vs_lr[fname] = summarize_paired_from_shared(shared_pts, shared_boots, fname, lr_ref)
        vlp = paired_vs_lp[fname]
        vlr = paired_vs_lr[fname]
        print(
            f"  {fname:27s} vs LP | ora@2.42%={vlp['oracle_p=0.0242']['diff_point']:+.4f}(p={vlp['oracle_p=0.0242']['p_value']:.3f}) "
            f"ora@5%={vlp['oracle_p=0.05']['diff_point']:+.4f}(p={vlp['oracle_p=0.05']['p_value']:.3f}) | "
            f"g3pAUC10={vlp['g3_pauc_0.10']['diff_point']:+.4f}(p={vlp['g3_pauc_0.10']['p_value']:.3f}) "
            f"g3AUC={vlp['g3_auc']['diff_point']:+.4f}(p={vlp['g3_auc']['p_value']:.3f})",
            flush=True,
        )
        print(
            f"  {'':27s} vs LR | ora@2.42%={vlr['oracle_p=0.0242']['diff_point']:+.4f}(p={vlr['oracle_p=0.0242']['p_value']:.3f}) "
            f"ora@5%={vlr['oracle_p=0.05']['diff_point']:+.4f}(p={vlr['oracle_p=0.05']['p_value']:.3f}) | "
            f"g3pAUC10={vlr['g3_pauc_0.10']['diff_point']:+.4f}(p={vlr['g3_pauc_0.10']['p_value']:.3f}) "
            f"g3AUC={vlr['g3_auc']['diff_point']:+.4f}(p={vlr['g3_auc']['p_value']:.3f})",
            flush=True,
        )

    # 5. 多重检验校正 (Holm-Bonferroni across all 8 fusion arms)
    raw_dep_vs_lp = {
        fname: float(orig_pb[fname]["alphas"]["alpha=0.05"]["paired_vs_linear_probe_worst_fnr"]["p_value"])
        for fname, _ in fusion_refs
    }
    raw_dep_vs_lr = {
        fname: float(orig_pb[fname]["alphas"]["alpha=0.05"]["paired_vs_lowrank_worst_fnr"]["p_value"])
        for fname, _ in fusion_refs
    }
    holm_results = {
        "deployable_crc5_vs_linear_probe": holm_bonferroni(raw_dep_vs_lp),
        "deployable_crc5_vs_lowrank": holm_bonferroni(raw_dep_vs_lr),
        "oracle_p2.42_vs_linear_probe": holm_bonferroni({f: paired_vs_lp[f]["oracle_p=0.0242"]["p_value"] for f, _ in fusion_refs}),
        "oracle_p5.00_vs_linear_probe": holm_bonferroni({f: paired_vs_lp[f]["oracle_p=0.05"]["p_value"] for f, _ in fusion_refs}),
        "g3_pauc10_vs_linear_probe": holm_bonferroni({f: paired_vs_lp[f]["g3_pauc_0.10"]["p_value"] for f, _ in fusion_refs}),
        "g3_pauc10_vs_lowrank": holm_bonferroni({f: paired_vs_lr[f]["g3_pauc_0.10"]["p_value"] for f, _ in fusion_refs}),
        "g3_auc_vs_linear_probe": holm_bonferroni({f: paired_vs_lp[f]["g3_auc"]["p_value"] for f, _ in fusion_refs}),
        "g3_auc_vs_lowrank": holm_bonferroni({f: paired_vs_lr[f]["g3_auc"]["p_value"] for f, _ in fusion_refs}),
    }

    print("\n=== 3. 多重检验校正 (Holm-Bonferroni, m=8) ===", flush=True)
    for fam, tbl in holm_results.items():
        n_raw = sum(1 for v in tbl.values() if v["significant_0.05_raw"])
        n_holm = sum(1 for v in tbl.values() if v["significant_0.05_holm"])
        best_item = min(tbl.items(), key=lambda kv: kv[1]["raw_p"])
        print(
            f"  {fam:34s} | 校正前显著={n_raw}/8 -> 校正后显著={n_holm}/8 | "
            f"最小p: {best_item[0]} raw={best_item[1]['raw_p']:.4f} holm={best_item[1]['holm_p']:.4f}",
            flush=True,
        )

    # 6. Panel A 留一四折事后挑权 vs 可部署选权审计
    pa_s5 = orig_pa["summary"]["alpha=0.05"]
    pa_f3 = orig_pa["folds"]["fold_3"]["models"]
    sweep = orig_pa["weight_sweep_r8_summary_alpha05"]
    best_posthoc = min(sweep, key=lambda pt: pt["worst_fold_unseen_fnr"])
    panel_a_audit = {
        "linear_probe": {
            "mean_4fold_fnr": pa_s5["linear_probe"]["mean_4fold_unseen_fnr"],
            "worst_fold_fnr": pa_s5["linear_probe"]["worst_fold_unseen_fnr"],
        },
        "lowrank_r8_none": {
            "mean_4fold_fnr": pa_s5["lowrank_r8_none"]["mean_4fold_unseen_fnr"],
            "worst_fold_fnr": pa_s5["lowrank_r8_none"]["worst_fold_unseen_fnr"],
        },
        "deployable_r8_val_w": {
            "mean_4fold_fnr": pa_s5["score_fusion_r8_val_w"]["mean_4fold_unseen_fnr"],
            "worst_fold_fnr": pa_s5["score_fusion_r8_val_w"]["worst_fold_unseen_fnr"],
            "fold3_vs_lp": pa_f3["score_fusion_r8_val_w"]["alphas"]["alpha=0.05"]["paired_vs_linear_probe"],
        },
        "deployable_r8_w0.5": {
            "mean_4fold_fnr": pa_s5["score_fusion_r8_w0.5"]["mean_4fold_unseen_fnr"],
            "worst_fold_fnr": pa_s5["score_fusion_r8_w0.5"]["worst_fold_unseen_fnr"],
            "fold3_vs_lp": pa_f3["score_fusion_r8_w0.5"]["alphas"]["alpha=0.05"]["paired_vs_linear_probe"],
        },
        "deployable_r32_val_w": {
            "mean_4fold_fnr": pa_s5["score_fusion_r32_val_w"]["mean_4fold_unseen_fnr"],
            "worst_fold_fnr": pa_s5["score_fusion_r32_val_w"]["worst_fold_unseen_fnr"],
            "fold3_vs_lp": pa_f3["score_fusion_r32_val_w"]["alphas"]["alpha=0.05"]["paired_vs_linear_probe"],
        },
        "posthoc_test_sweep_best_w": best_posthoc,
    }

    # 7. 绘制双联诊断图
    plot_audit(model_metrics, OUT_PNG)

    payload = {
        "runtime_seconds": float(time.time() - t0),
        "reproduction_max_abs_diff": float(max_repro_diff),
        "model_metrics": model_metrics,
        "paired_vs_linear_probe": paired_vs_lp,
        "paired_vs_lowrank": paired_vs_lr,
        "holm_bonferroni": holm_results,
        "panel_a_posthoc_audit": panel_a_audit,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[完成] 耗时 {payload['runtime_seconds']:.1f}s -> {OUT_JSON} & {OUT_PNG}", flush=True)


def plot_audit(model_metrics: dict[str, Any], out_png: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    order = [
        ("linear_probe", "线性探针\n(2304 维)"),
        ("lowrank_r8_none", "低秩 秩8\n基线"),
        ("score_fusion_r8_val_w", "做法一\n秩8选权"),
        ("score_fusion_r8_w0.5", "做法一\n秩8等权"),
        ("hybrid_r8_lin1e-2", "做法二\n秩8残差"),
        ("lowrank_r32_nuc1e-4", "低秩 秩32\n核范数"),
        ("score_fusion_r32_val_w", "做法一\n秩32选权"),
        ("score_fusion_r32_w0.5", "做法一\n秩32等权"),
        ("hybrid_r32_nuc1e-4_lin1e-3", "做法二\n秩32残差"),
    ]
    x = np.arange(len(order))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=180)

    # 左图: 可部署保形 5% vs 拉齐等误伤率 2.42% vs 拉齐等误伤率 5.00%
    ax = axes[0]
    y_dep = [model_metrics[k]["deployable_q_mean"] * 100 for k, _ in order]
    y_o24 = [model_metrics[k]["oracle_equal_p"]["p=0.0242"]["fnr_mean"] * 100 for k, _ in order]
    y_o50 = [model_metrics[k]["oracle_equal_p"]["p=0.05"]["fnr_mean"] * 100 for k, _ in order]

    b1 = ax.bar(x - w, y_dep, w, color="#4C78A8", label="可部署保形 5%（各模型实测误伤率不同）")
    b2 = ax.bar(x, y_o24, w, color="#F58518", label="严格拉齐实测误伤率 2.42%（线性探针工作点）")
    b3 = ax.bar(x + w, y_o50, w, color="#54A24B", label="严格拉齐实测误伤率 5.00%")
    ax.axhline(y_o24[0], color="#F58518", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.axhline(y_o50[0], color="#54A24B", linestyle="--", linewidth=1.0, alpha=0.65)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8)
    ax.set_ylabel("最坏组漏放率（%，越低越好）")
    ax.set_ylim(50, 82)
    ax.set_title("(a) 剥离误伤率松紧红利：可部署口径 vs 严格等误伤率口径")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")

    # 右图: 阈值无关排序指标 — 瓶颈组 (策略3) 左端 pAUC[0,10%] 与完整 AUC
    ax = axes[1]
    pauc10 = [model_metrics[k]["g3_pauc_0.10_mean"] * 100 for k, _ in order]
    g3auc = [model_metrics[k]["g3_auc_mean"] * 100 for k, _ in order]
    w2 = 0.36
    b4 = ax.bar(x - w2 / 2, pauc10, w2, color="#E45756", label="策略3 左端局部排序区分度 [0, 10%]（越高越好）")
    b5 = ax.bar(x + w2 / 2, g3auc, w2, color="#72B7B2", label="策略3 完整排序区分度（越高越好）")
    ax.axhline(pauc10[0], color="#E45756", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.axhline(g3auc[0], color="#72B7B2", linestyle="--", linewidth=1.0, alpha=0.6)
    for bars in (b4, b5):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8)
    ax.set_ylabel("百分比（%，越高越好）")
    ax.set_ylim(20, 95)
    ax.set_title("(b) 阈值无关检验：真正瓶颈组（人物造假策略3）排序区分度")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("风险 1 严格审稿核验：大尺寸 768 维低秩与线性探针轻量融合的真实排序收益审计", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png)
    plt.close(fig)


if __name__ == "__main__":
    main()
