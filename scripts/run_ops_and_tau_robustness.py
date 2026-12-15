"""实验任务 4: 低基率运营指标换算 + 约束训练温度超参三随机种子稳健性。

两部分互相独立, 默认一次全跑:
1. ``ops``: 只读现有干净结果 JSON, 把零泄漏 95% 置信度 CRC (level="crc",
   delta=0.05) 下的最坏组/总体实测 (p, q) 换算到 100 万条/日、低假信息基率
   (0.1%/1%/5%/10%) 的内容治理平台运营指标: 送审总量、误伤/抓获绝对条数、
   送审精度、人工每抓 1 条需审阅条数、误伤/抓获比, 以及固定人工审核预算
   (1 万/5 万条) 下的承载能力与均匀截断保留召回。
2. ``tau``: 零泄漏连通分量切分 + CRC 口径下, tau in
   [0.03,0.05,0.06,0.07,0.08,0.10,0.12] x seeds [0,1,2] 重跑约束替代损失训练
   (rank=8, lam=1.5, lr=0.001, hinge + hardmax_tieavg, max_epochs=150,
   patience=8), 并与带独立标量校准头的秩 8 低秩 ERM 强基线 (3 seeds) 做
   (a) 可部署校准配对 dq (alpha=0.05/0.10) 与 (b) oracle 同实测误伤率
   target_p=0.05 的诊断 dq; 差值 95% CI 一律用配文聚类配对 bootstrap.
3. 输出左右两幅图: 左=治理运营视角 (alpha=5% 送审精度与每抓1条审阅条数),
   右=温度稳健性 (alpha=0.05 test 最坏组漏阵率 3 seed 误差棒 + 强基线参考线).

运行: .venv\\Scripts\\python.exe scripts\\run_ops_and_tau_robustness.py
可选: --stage all|ops|tau|plot (调试用; 默认 all 全跑并写三个输出文件)
不修改 src/ tests/ 文档, 不写除本任务声明的输出外的任何文件, 不 git commit。
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from src import calibration as _calibration
from src.calibration import calibrate_stratified
from src.constrained import (
    calibrated_report,
    per_group_auc,
    oracle_group_thresholds,
    train_constrained,
)
from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    subset_clip,
    verify_disjoint_split,
)
from src.stats import (
    bootstrap_paired_worst_fnr_diff,
    cluster_index,
)
from src.training import score_clip, train_lowrank_bilinear

# CRC 的阶数 k 只取决于 (n, alpha, delta/G), 与分数取值无关。配文聚类 bootstrap
# 每次都要重校准, 重采样后的 n 高度重复; 给纯函数加 lru_cache 可显著加速 (不改变结果)。
# 与 scripts/run_s3_reg_arms.py 相同做法, 只在运行期 patch 模块内引用, 不改 src 文件。
_uncached_crc_index = _calibration._crc_index


@functools.lru_cache(maxsize=16384)
def _cached_crc_index(n, alpha, delta_g):
    return _uncached_crc_index(n, alpha, delta_g)


_calibration._crc_index = _cached_crc_index

CONFIG = json.loads((ROOT / "configs" / "exp_ops_and_tau.json").read_text(encoding="utf-8"))
N_GROUPS = int(CONFIG["n_groups"])
LEVEL = str(CONFIG["calibration_level"])
DELTA = float(CONFIG["calibration_delta"])
DEVICE = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")


def load_json(rel_path: str) -> dict[str, Any]:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def alpha_key(alpha: float) -> str:
    return f"alpha={float(alpha):g}"


def mean_std(values: list[float]) -> tuple[float, float]:
    """跨 seed 均值与样本标准差 (ddof=1, n>1); n<=1 时标准差记 0.0。"""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean()) if arr.size else float("nan")
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def fmt_pct(value: Any, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "nan"
    return f"{100.0 * float(value):.{digits}f}%"


# ===========================================================================
# 第一部分: 治理场景低基率运营指标
# ===========================================================================


def test_group_counts_from_s4(s4: dict[str, Any]) -> tuple[dict[int, int], dict[int, int]]:
    """从 s4 main_runs 任一 alpha 报告的 per_group 读取 test 各组真/假样本数。"""
    for run in s4.get("main_runs", []):
        reports = run.get("reports", {})
        for rep in reports.values():
            per_group = rep.get("per_group", {})
            if per_group and all("n_true" in v and "n_false" in v for v in per_group.values()):
                n_true = {int(k): int(v["n_true"]) for k, v in per_group.items()}
                n_false = {int(k): int(v["n_false"]) for k, v in per_group.items()}
                return n_true, n_false
    # 回退: 直接从 test split 数
    test = build_clip_split("test")
    labels = np.asarray(test["labels"]).astype(bool)
    groups = np.asarray(test["groups"])
    n_true = {g: int(((groups == g) & labels).sum()) for g in range(N_GROUPS)}
    n_false = {g: int(((groups == g) & (~labels)).sum()) for g in range(N_GROUPS)}
    return n_true, n_false


def overall_from_per_group(
    per_group: dict[str, Any],
    name_to_gid: dict[str, int],
    n_true: dict[int, int],
    n_false: dict[int, int],
) -> tuple[float, float]:
    """按组样本数加权的 test 总体 FPR/FNR (微平均)。"""
    p_num = p_den = 0.0
    q_num = q_den = 0.0
    for key, value in per_group.items():
        key_str = str(key)
        gid = int(key_str) if key_str.isdigit() else int(name_to_gid[key_str])
        if "fpr" in value and value["fpr"] is not None:
            p_num += float(value["fpr"]) * n_true[gid]
            p_den += n_true[gid]
        if "fnr" in value and value["fnr"] is not None:
            q_num += float(value["fnr"]) * n_false[gid]
            q_den += n_false[gid]
    p_overall = p_num / p_den if p_den > 0 else float("nan")
    q_overall = q_num / q_den if q_den > 0 else float("nan")
    return float(p_overall), float(q_overall)


def extract_model_operating_points(
    spec: dict[str, Any],
    sources: dict[str, dict[str, Any]],
    name_to_gid: dict[str, int],
    n_true: dict[int, int],
    n_false: dict[int, int],
    alphas: list[float],
) -> dict[str, Any]:
    name = spec["name"]
    source = spec["source"]
    aggregation = spec["aggregation"]
    out: dict[str, Any] = {
        "model": name,
        "display": spec.get("display", name),
        "source_file": CONFIG["sources"][source],
        "locator": spec.get("locator", ""),
        "aggregation": aggregation,
        "alphas": {},
    }

    if source == "s1_baselines":
        entry = next(b for b in sources["s1_baselines"]["baselines"] if b.get("model") == name)
        cp = entry["constrained_protocol"]
        out["source_model_field"] = entry.get("model")
        if aggregation == "single":
            out["overall_basis"] = "单模型 test 逐组率按 test 组样本数加权 (微平均)"
        else:
            out["overall_basis"] = (
                "JSON 仅保存代表 seed 的逐组率; 总体按代表 seed 的 per_group 加权, "
                "最坏组取 3 seed 均值 (worst_group_fpr_mean/fnr_mean)"
            )
        for alpha in alphas:
            key = alpha_key(alpha)
            cp_a = cp[key]
            if "worst_group_fpr_mean" in cp_a:
                p_w = float(cp_a["worst_group_fpr_mean"])
                q_w = float(cp_a["worst_group_fnr_mean"])
                extra = {
                    "p_worst_std": float(cp_a.get("worst_group_fpr_std", float("nan"))),
                    "q_worst_std": float(cp_a.get("worst_group_fnr_std", float("nan"))),
                    "representative_seed": cp_a.get("representative_seed"),
                    "seed_count": 3,
                }
                rep = cp_a.get("representative")
                if rep and isinstance(rep, dict) and "per_group" in rep:
                    p_o, q_o = overall_from_per_group(rep["per_group"], name_to_gid, n_true, n_false)
                else:
                    p_o = q_o = None
            else:
                p_w = float(cp_a["worst_group_fpr"])
                q_w = float(cp_a["worst_group_fnr"])
                extra = {"seed_count": 1}
                if "per_group" in cp_a:
                    p_o, q_o = overall_from_per_group(cp_a["per_group"], name_to_gid, n_true, n_false)
                else:
                    p_o = q_o = None
            out["alphas"][key] = {
                "alpha": float(alpha),
                "p_worst": p_w,
                "q_worst": q_w,
                "p_plus_q_worst": p_w + q_w,
                "p_overall": p_o,
                "q_overall": q_o,
                "p_plus_q_overall": (p_o + q_o) if (p_o is not None and q_o is not None) else None,
                "overall_available": bool(p_o is not None and q_o is not None),
                "overall_note": (
                    None if (p_o is not None and q_o is not None)
                    else "该 JSON 记录未保存逐组率, 总体口径不可得"
                ),
                **extra,
            }
        return out

    if source == "fewshot_prompt":
        cp = sources["fewshot_prompt"]["prompt_ensemble"]["constrained_protocol"]
        out["overall_basis"] = "单模型 test 逐组率按 test 组样本数加权 (微平均)"
        out["source_model_field"] = "prompt_ensemble_zero_shot"
        for alpha in alphas:
            key = alpha_key(alpha)
            cp_a = cp[key]
            p_w = float(cp_a["worst_group_fpr"])
            q_w = float(cp_a["worst_group_fnr"])
            p_o, q_o = overall_from_per_group(cp_a["per_group"], name_to_gid, n_true, n_false)
            out["alphas"][key] = {
                "alpha": float(alpha),
                "p_worst": p_w,
                "q_worst": q_w,
                "p_plus_q_worst": p_w + q_w,
                "p_overall": p_o,
                "q_overall": q_o,
                "p_plus_q_overall": p_o + q_o,
                "overall_available": True,
                "seed_count": 1,
            }
        return out

    if source == "s3_reg_arms":
        arm = next(
            a for a in sources["s3_reg_arms"]["arms"] if a.get("model") == "erm_r32_nuclear_0.0001"
        )
        out["source_model_field"] = arm.get("model")
        out["s3_selected_lr"] = arm.get("selected_lr")
        out["overall_basis"] = "s3_reg_arms.json 仅保存最坏组 3 seed 均值, 未保存逐组率, 总体口径不可得"
        for alpha in alphas:
            key = alpha_key(alpha)
            c = arm["constrained"][key]
            p_w = float(c["worst_group_fpr_mean"])
            q_w = float(c["worst_group_fnr_mean"])
            out["alphas"][key] = {
                "alpha": float(alpha),
                "p_worst": p_w,
                "q_worst": q_w,
                "p_plus_q_worst": p_w + q_w,
                "p_worst_std": float(c.get("worst_group_fpr_std", float("nan"))),
                "q_worst_std": float(c.get("worst_group_fnr_std", float("nan"))),
                "p_overall": None,
                "q_overall": None,
                "p_plus_q_overall": None,
                "overall_available": False,
                "overall_note": "s3_reg_arms.json 未保存逐组率/总体实测; 仅报最坏组口径",
                "seed_count": 3,
            }
        return out

    if source == "s4_constrained":
        lam = float(spec.get("lambda", 1.5))
        seeds = [int(s) for s in CONFIG["tau"]["seeds"]]
        runs = [
            r
            for r in sources["s4_constrained"]["main_runs"]
            if abs(float(r["lambda"]) - lam) < 1e-12 and int(r["seed"]) in seeds
        ]
        runs.sort(key=lambda r: int(r["seed"]))
        if not runs:
            raise ValueError(f"s4_constrained 中找不到 lambda={lam} 的 main_runs")
        out["lambda"] = lam
        out["seeds"] = [int(r["seed"]) for r in runs]
        out["overall_basis"] = "3 seed 均值; 每个 seed 的总体由 per_group*fpr/fnr 按 n_true/n_false 加权, 再跨 seed 平均"
        for alpha in alphas:
            key = alpha_key(alpha)
            p_ws, q_ws, p_os, q_os = [], [], [], []
            per_seed = []
            for r in runs:
                rep = r["reports"][key]
                p_w = float(rep["p"])
                q_w = float(rep["q"])
                p_o, q_o = overall_from_per_group(
                    rep["per_group"], name_to_gid, n_true, n_false
                )
                p_ws.append(p_w)
                q_ws.append(q_w)
                p_os.append(p_o)
                q_os.append(q_o)
                per_seed.append(
                    {"seed": int(r["seed"]), "p_worst": p_w, "q_worst": q_w,
                     "p_overall": p_o, "q_overall": q_o}
                )
            p_w_mean, p_w_std = mean_std(p_ws)
            q_w_mean, q_w_std = mean_std(q_ws)
            p_o_mean, p_o_std = mean_std(p_os)
            q_o_mean, q_o_std = mean_std(q_os)
            out["alphas"][key] = {
                "alpha": float(alpha),
                "p_worst": p_w_mean,
                "q_worst": q_w_mean,
                "p_plus_q_worst": p_w_mean + q_w_mean,
                "p_worst_std": p_w_std,
                "q_worst_std": q_w_std,
                "p_worst_plus_q_std": mean_std([p + q for p, q in zip(p_ws, q_ws)])[1],
                "p_overall": p_o_mean,
                "q_overall": q_o_mean,
                "p_plus_q_overall": p_o_mean + q_o_mean,
                "p_overall_std": p_o_std,
                "q_overall_std": q_o_std,
                "overall_available": True,
                "seed_count": len(runs),
                "per_seed": per_seed,
            }
        return out

    raise ValueError(f"未知 source: {source}")


def scenario_metrics(p: float, q: float, n_total: float, prevalence: float) -> dict[str, Any]:
    """按任务给定公式换算单一 (p, q) 操作点的运营指标。"""
    n_fake = n_total * prevalence
    n_real = n_total * (1.0 - prevalence)
    tp = n_fake * (1.0 - q)
    fn = n_fake * q
    fp = n_real * p
    flagged = tp + fp
    review_precision = (tp / flagged) if flagged > 0 else 0.0
    reviews_per_hit = (flagged / tp) if tp > 0 else None
    fp_to_tp_ratio = (fp / tp) if tp > 0 else None
    return {
        "p": float(p),
        "q": float(q),
        "prevalence": float(prevalence),
        "N_total": float(n_total),
        "N_fake": float(n_fake),
        "N_real": float(n_real),
        "TP": float(tp),
        "FN": float(fn),
        "FP": float(fp),
        "flagged": float(flagged),
        "flagged_rate": float(flagged / n_total) if n_total > 0 else None,
        "recall": float(1.0 - q),
        "review_precision": float(review_precision),
        "reviews_per_hit": float(reviews_per_hit) if reviews_per_hit is not None else None,
        "fp_to_tp_ratio": float(fp_to_tp_ratio) if fp_to_tp_ratio is not None else None,
    }


def fixed_budget_metrics(
    p: float, q: float, n_total: float, budget: float, prevalence: float
) -> dict[str, Any]:
    """固定人工审核预算视角: 标出超载与均匀截断后的保留召回 (中性/保守估计)。"""
    base = scenario_metrics(p, q, n_total, prevalence)
    flagged = base["flagged"]
    tp = base["TP"]
    fp = base["FP"]
    budget = float(budget)
    exceeds = bool(flagged > budget + 1e-9)
    if exceeds and flagged > 0:
        truncation_fraction = budget / flagged
        retained_tp = tp * truncation_fraction
        retained_fp = fp * truncation_fraction
        retained_recall = (1.0 - q) * truncation_fraction
    else:
        truncation_fraction = 1.0
        retained_tp = tp
        retained_fp = fp
        retained_recall = 1.0 - q
    return {
        "prevalence": float(prevalence),
        "p": float(p),
        "q": float(q),
        "budget": budget,
        "budget_rate": float(budget / n_total),
        "TP_before_truncation": float(tp),
        "FP_before_truncation": float(fp),
        "flagged": float(flagged),
        "review_precision": base["review_precision"],
        "exceeds_budget": exceeds,
        "overflow_factor": float(flagged / budget) if budget > 0 else None,
        "truncation_fraction": float(truncation_fraction),
        "retained_TP_uniform": float(retained_tp),
        "retained_FP_uniform": float(retained_fp),
        "retained_recall_uniform": float(retained_recall),
        "note": (
            "单点 (p,q) 只有一个操作点, 无法算按分数 top-B 截断后的真实召回; "
            "这里按送审集合均匀截断给出期望保留召回 (中性/保守); "
            "真实按分数从高到低截断时有效召回通常不低于该均匀期望"
        ),
    }


def budget_capacity_summary(p: float, q: float, n_total: float, budget: float) -> dict[str, Any]:
    """给定 (p, q, budget): 求不超过预算的最大假信息基率 (解析解)。"""
    budget_rate = budget / n_total
    if p > budget_rate + 1e-15:
        return {
            "p_alone_exceeds_budget": True,
            "max_prevalence_within_budget": None,
            "always_within_budget": False,
            "note": "误伤率 p 本身已超过预算率 B/N: 即使假信息基率为 0 也会超载",
        }
    slope = 1.0 - p - q
    if slope <= 1e-15:
        return {
            "p_alone_exceeds_budget": False,
            "max_prevalence_within_budget": 1.0,
            "always_within_budget": True,
            "note": "flagged_rate 随基率不增且基率 0 时已<=预算率: 任意基率都在预算内",
        }
    max_prev = (budget_rate - p) / slope
    always = bool(max_prev >= 1.0)
    return {
        "p_alone_exceeds_budget": False,
        "max_prevalence_within_budget": float(min(1.0, max_prev)),
        "always_within_budget": always,
        "note": "flagged_rate(prevalence)=p+prevalence*(1-p-q), 解 flagged_rate<=B/N",
    }


def compute_ops_metrics() -> dict[str, Any]:
    t0 = time.time()
    ops_cfg = CONFIG["ops"]
    sources = {
        "s1_baselines": load_json(CONFIG["sources"]["s1_baselines"]),
        "fewshot_prompt": load_json(CONFIG["sources"]["fewshot_prompt"]),
        "s3_reg_arms": load_json(CONFIG["sources"]["s3_reg_arms"]),
        "s4_constrained": load_json(CONFIG["sources"]["s4_constrained"]),
    }
    n_true, n_false = test_group_counts_from_s4(sources["s4_constrained"])
    strategy_names = sources["s1_baselines"].get("strategy_names") or {
        str(k): v for k, v in STRATEGY_NAMES.items()
    }
    name_to_gid = {str(v): int(k) for k, v in strategy_names.items()}

    n_total = float(ops_cfg["platform_daily_total"])
    prevalences = [float(x) for x in ops_cfg["prevalences"]]
    alphas = [float(x) for x in ops_cfg["alphas"]]
    budgets = [float(x) for x in ops_cfg["review_budgets"]]

    operating_points: dict[str, Any] = {}
    operating_points_flat: dict[str, Any] = {}
    fixed_budget: dict[str, Any] = {}

    for spec in ops_cfg["models"]:
        model = spec["name"]
        point = extract_model_operating_points(
            spec, sources, name_to_gid, n_true, n_false, alphas
        )
        operating_points[model] = point
        operating_points_flat[model] = {k: v for k, v in point.items() if k != "alphas"}

        fb_model: dict[str, Any] = {}
        for alpha in alphas:
            key = alpha_key(alpha)
            pa = point["alphas"][key]
            views = {"worst_group": {"p": pa["p_worst"], "q": pa["q_worst"]}}
            if pa["overall_available"]:
                views["overall"] = {"p": pa["p_overall"], "q": pa["q_overall"]}
            fb_alpha: dict[str, Any] = {"alpha": float(alpha), "views": {}}
            for view_name, pq in views.items():
                p, q = float(pq["p"]), float(pq["q"])
                prev_metrics = {}
                for prev in prevalences:
                    prev_metrics[f"{prev:g}"] = scenario_metrics(p, q, n_total, prev)
                pa_metrics: dict[str, Any] = {
                    "p": p,
                    "q": q,
                    "prevalences": prev_metrics,
                }
                # 同时放入 operating_points 便于直接查
                for prev in prevalences:
                    plist = pa.setdefault("prevalences", {})
                    prev_entry = plist.setdefault(f"{prev:g}", {})
                    prev_entry[view_name] = prev_metrics[f"{prev:g}"]
                    if "overall" not in prev_entry:
                        prev_entry["overall"] = None
                budgets_payload = {}
                for budget in budgets:
                    bkey = str(int(budget))
                    cap = budget_capacity_summary(p, q, n_total, budget)
                    per_prev = {}
                    for prev in prevalences:
                        per_prev[f"{prev:g}"] = fixed_budget_metrics(
                            p, q, n_total, budget, prev
                        )
                    budgets_payload[bkey] = {
                        "budget": budget,
                        "budget_rate": float(budget / n_total),
                        **cap,
                        "exceeds_at_any_configured_prevalence": bool(
                            any(v["exceeds_budget"] for v in per_prev.values())
                        ),
                        "per_prevalence": per_prev,
                    }
                pa_metrics["budgets"] = budgets_payload
                fb_alpha["views"][view_name] = pa_metrics
            fb_model[key] = fb_alpha
        fixed_budget[model] = fb_model

    # 超出人工承载能力清单 (固定预算视角, 便于直接阅读)
    exceeded_cases = []
    for model, fb_model in fixed_budget.items():
        for akey, alpha_block in fb_model.items():
            for view_name, view_block in alpha_block["views"].items():
                for bkey, bblock in view_block["budgets"].items():
                    for prev_key, prev_block in bblock["per_prevalence"].items():
                        if prev_block["exceeds_budget"]:
                            exceeded_cases.append(
                                {
                                    "model": model,
                                    "alpha_key": akey,
                                    "view": view_name,
                                    "budget": float(bblock["budget"]),
                                    "prevalence": float(prev_key),
                                    "flagged": prev_block["flagged"],
                                    "overflow_factor": prev_block["overflow_factor"],
                                    "truncation_fraction": prev_block["truncation_fraction"],
                                    "retained_recall_uniform": prev_block["retained_recall_uniform"],
                                }
                            )

    payload = {
        "task": "实验任务 4.1: 治理场景低基率运营指标换算",
        "config": ops_cfg,
        "calibration_protocol": {
            "level": LEVEL,
            "delta": DELTA,
            "note": "所有 (p,q) 来自零泄漏 95% 置信度 CRC 校准后 test 实测; p=误伤率(FPR), q=漏放率(FNR)",
        },
        "test_group_sizes": {
            "n_true": {str(k): int(v) for k, v in n_true.items()},
            "n_false": {str(k): int(v) for k, v in n_false.items()},
        },
        "definitions": {
            "N_fake": "N * prevalence",
            "N_real": "N * (1 - prevalence)",
            "TP": "N_fake * (1 - q)",
            "FN": "N_fake * q",
            "FP": "N_real * p",
            "flagged": "TP + FP",
            "review_precision": "TP / flagged (flagged==0 记 0.0)",
            "reviews_per_hit": "flagged / TP (TP==0 记 null)",
            "fp_to_tp_ratio": "FP / TP (TP==0 记 null)",
            "worst_group_view": "用 test 最坏组实测 (p_worst, q_worst) 当作全平台率, 是保守上界口径",
            "overall_view": "用 test 总体实测 (p_overall, q_overall) 微平均加权",
            "fixed_budget": "每日人工复核预算 B; 均匀截断保留召回为中性/保守估计 (非 top-B 排序召回)",
        },
        "operating_points": operating_points,
        "operating_points_summary": operating_points_flat,
        "fixed_review_budget": fixed_budget,
        "exceeded_cases": exceeded_cases,
        "compute_seconds": time.time() - t0,
    }
    return jsonable(payload)


def print_ops_tables(payload: dict[str, Any]) -> None:
    ops_cfg = CONFIG["ops"]
    alphas = [float(x) for x in ops_cfg["alphas"]]
    prevalences = [float(x) for x in ops_cfg["prevalences"]]
    models = [m["name"] for m in ops_cfg["models"]]

    print("\n==================== 运营指标: 代表模型操作点 (test) ====================", flush=True)
    for alpha in [0.05]:
        key = alpha_key(alpha)
        print(f"-- alpha={alpha:g} (CRC delta=0.05) --", flush=True)
        print(
            f"{'model':32s} {'p_worst':>9s} {'q_worst':>9s} {'p+q':>8s} "
            f"{'p_overall':>10s} {'q_overall':>10s}",
            flush=True,
        )
        for m in models:
            pa = payload["operating_points"][m]["alphas"][key]
            print(
                f"{m:32s} {fmt_pct(pa['p_worst']):>9s} {fmt_pct(pa['q_worst']):>9s} "
                f"{fmt_pct(pa['p_plus_q_worst']):>8s} "
                f"{fmt_pct(pa['p_overall']):>10s} {fmt_pct(pa['q_overall']):>10s}",
                flush=True,
            )

    print("\n==================== 运营指标: 低基率场景 (最坏组口径, alpha=0.05) ====================", flush=True)
    key = alpha_key(0.05)
    for prev in prevalences:
        print(f"-- prevalence={prev:.3%} (N=1,000,000) --", flush=True)
        print(
            f"{'model':32s} {'flagged':>11s} {'review_prec':>12s} {'rev/hit':>10s} "
            f"{'FP/TP':>9s} {'TP':>10s} {'FP':>11s}",
            flush=True,
        )
        for m in models:
            sc = payload["operating_points"][m]["alphas"][key]["prevalences"][f"{prev:g}"]["worst_group"]
            print(
                f"{m:32s} {sc['flagged']:11.0f} {fmt_pct(sc['review_precision'], 3):>12s} "
                f"{(sc['reviews_per_hit'] if sc['reviews_per_hit'] is not None else float('nan')):10.2f} "
                f"{(sc['fp_to_tp_ratio'] if sc['fp_to_tp_ratio'] is not None else float('nan')):9.2f} "
                f"{sc['TP']:10.1f} {sc['FP']:11.1f}",
                flush=True,
            )

    print("\n==================== 固定人工预算视角 (最坏组口径, alpha=0.05) ====================", flush=True)
    for budget in [float(x) for x in ops_cfg["review_budgets"]]:
        bkey = str(int(budget))
        print(f"-- B_review={int(budget)} 条/日 (送审率上限 {budget / ops_cfg['platform_daily_total']:.1%}) --", flush=True)
        print(
            f"{'model':32s} {'B':>7s} {'max_prev':>9s} {'exceed@0.1%':>12s} {'exce@1%':>8s} "
            f"{'trunc@0.1%':>11s} {'recall_after@0.1%':>18s}",
            flush=True,
        )
        for m in models:
            bblock = payload["fixed_review_budget"][m][key]["views"]["worst_group"]["budgets"][bkey]
            p01 = bblock["per_prevalence"]["0.001"]
            p1 = bblock["per_prevalence"]["0.01"]
            max_prev = bblock["max_prevalence_within_budget"]
            print(
                f"{m:32s} {int(budget):7d} "
                f"{(f'{max_prev:.4f}' if max_prev is not None else 'p>B/N'):>9s} "
                f"{str(p01['exceeds_budget']):>12s} {str(p1['exceeds_budget']):>8s} "
                f"{p01['truncation_fraction']:11.3f} {fmt_pct(p01['retained_recall_uniform'], 2):>18s}",
                flush=True,
            )


# ===========================================================================
# 第二部分: 温度超参三随机种子稳健性
# ===========================================================================


def load_four_way_split() -> dict[str, Any]:
    t0 = time.time()
    train = build_clip_split("train")
    val = build_clip_split("val")
    test = build_clip_split("test")
    mask = np.load(ROOT / CONFIG["sources"]["s2_calib_mask"]).astype(bool)
    if len(mask) != len(train["labels"]):
        raise ValueError("calib 掩码长度与 train 不一致")
    train_proper = subset_clip(train, ~mask)
    calib = subset_clip(train, mask)
    overlap = verify_disjoint_split(train_proper, calib)
    assert overlap["caption_overlap"] == 0 and overlap["image_overlap"] == 0, (
        f"截分泄漏, 拒绝开跑: {overlap}"
    )
    print(
        f"零泄漏校验: caption_overlap={overlap['caption_overlap']} "
        f"image_overlap={overlap['image_overlap']} is_disjoint={overlap['is_disjoint']}",
        flush=True,
    )
    per_group_true = [
        int((calib["labels"] & (calib["groups"] == g)).sum()) for g in range(N_GROUPS)
    ]
    data = {
        "train_proper": train_proper,
        "calib": calib,
        "val": val,
        "test": test,
        "calib_mask": mask,
        "split_overlap": overlap,
        "split_sizes": {
            "train": int(len(train["labels"])),
            "train_proper": int(len(train_proper["labels"])),
            "calib": int(len(calib["labels"])),
            "select_val": int(len(val["labels"])),
            "test": int(len(test["labels"])),
            "test_unique_captions": int(len(np.unique(test["ids"]))),
        },
        "calib_per_group_true": per_group_true,
        "load_seconds": time.time() - t0,
    }
    print(
        f"数据: train_proper={data['split_sizes']['train_proper']} "
        f"calib={data['split_sizes']['calib']} val={data['split_sizes']['select_val']} "
        f"test={data['split_sizes']['test']} test唯一配文={data['split_sizes']['test_unique_captions']} "
        f"calib每组真配对={per_group_true}",
        flush=True,
    )
    return data


def evaluate_scores_on_alphas(
    calib_scores: np.ndarray,
    test_scores: np.ndarray,
    data: dict[str, Any],
    alphas: list[float],
) -> dict[str, Any]:
    out: dict[str, Any] = {"alphas": {}}
    calib, test = data["calib"], data["test"]
    for alpha in alphas:
        rep = calibrated_report(
            calib_scores, calib["labels"], calib["groups"],
            test_scores, test["labels"], test["groups"],
            alpha, N_GROUPS, LEVEL, delta=DELTA,
        )
        out["alphas"][alpha_key(alpha)] = {
            "alpha": float(alpha),
            "p": float(rep["p"]),
            "q": float(rep["q"]),
            "p_plus_q": float(rep["p_plus_q"]),
            "threshold": float(rep["threshold"]),
            "per_group_k": [int(k) for k in rep["per_group_k"]],
            "worst_group_fpr_id": int(rep["worst_group_fpr_id"]),
            "worst_group_fnr_id": int(rep["worst_group_fnr_id"]),
        }
    auc = per_group_auc(test_scores, test["labels"], test["groups"], N_GROUPS)
    out["g0_auc"] = float(auc["0"]["auc"])
    out["per_group_auc"] = {str(k): float(v["auc"]) for k, v in auc.items()}
    return out


def summarize_alpha_table(
    evals: list[dict[str, Any]], alphas: list[float]
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for alpha in alphas:
        key = alpha_key(alpha)
        ps = [float(e["alphas"][key]["p"]) for e in evals]
        qs = [float(e["alphas"][key]["q"]) for e in evals]
        sums = [float(e["alphas"][key]["p_plus_q"]) for e in evals]
        p_mean, p_std = mean_std(ps)
        q_mean, q_std = mean_std(qs)
        s_mean, s_std = mean_std(sums)
        summary[key] = {
            "alpha": float(alpha),
            "p_mean": p_mean,
            "p_std": p_std,
            "q_mean": q_mean,
            "q_std": q_std,
            "p_plus_q_mean": s_mean,
            "p_plus_q_std": s_std,
            "p_per_seed": ps,
            "q_per_seed": qs,
            "p_plus_q_per_seed": sums,
            "n_seeds": len(evals),
            "std_ddof": 1,
        }
    return summary


def bootstrap_oracle_paired_diff(
    test_scores_a: np.ndarray,
    test_scores_b: np.ndarray,
    test: dict[str, Any],
    target_p: float,
    n_boot: int,
    seed: int,
    n_groups: int = N_GROUPS,
) -> dict[str, Any]:
    """Oracle 同实测误伤率诊断: 两模型都在 test 上按组挑阈值使 FPR<=target_p,
    再对最坏组 q 差值 (A-B) 做配文聚类配对 bootstrap。只作乐观诊断, 不可部署。"""
    labels = np.asarray(test["labels"]).astype(bool)
    groups = np.asarray(test["groups"])
    ids = np.asarray(test["ids"])
    a = np.asarray(test_scores_a, dtype=np.float64)
    b = np.asarray(test_scores_b, dtype=np.float64)
    point_a = oracle_group_thresholds(a, labels, groups, target_p, n_groups)
    point_b = oracle_group_thresholds(b, labels, groups, target_p, n_groups)
    _, clusters = cluster_index(ids)
    rng = np.random.default_rng(seed)
    diffs_q = np.empty(n_boot)
    diffs_p = np.empty(n_boot)
    n_clusters = len(clusters)
    for i in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        tidx = np.concatenate([clusters[j] for j in pick])
        tl = labels[tidx]
        tg = groups[tidx]
        ra = oracle_group_thresholds(a[tidx], tl, tg, target_p, n_groups)
        rb = oracle_group_thresholds(b[tidx], tl, tg, target_p, n_groups)
        diffs_q[i] = ra["q"] - rb["q"]
        diffs_p[i] = ra["p"] - rb["p"]

    def summarize(diffs: np.ndarray) -> dict[str, Any]:
        finite = diffs[np.isfinite(diffs)]
        if finite.size == 0:
            return {"ci95": [None, None], "se_boot": None, "p_value": None}
        p_value = 2.0 * min(float(np.mean(finite <= 0.0)), float(np.mean(finite >= 0.0)))
        p_value = float(min(max(p_value, 0.0), 1.0))
        lo, hi = np.percentile(finite, [2.5, 97.5])
        se = float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
        return {"ci95": [float(lo), float(hi)], "se_boot": se, "p_value": p_value}

    return {
        "target_p": float(target_p),
        "point_a": {
            "realized_p": float(point_a["p"]),
            "realized_q": float(point_a["q"]),
            "p_plus_q": float(point_a["p_plus_q"]),
            "thresholds": [float(x) for x in point_a["thresholds"]],
        },
        "point_b": {
            "realized_p": float(point_b["p"]),
            "realized_q": float(point_b["q"]),
            "p_plus_q": float(point_b["p_plus_q"]),
            "thresholds": [float(x) for x in point_b["thresholds"]],
        },
        "diff_point": float(point_a["q"] - point_b["q"]),
        **summarize(diffs_q),
        "p_diff_point": float(point_a["p"] - point_b["p"]),
        "p_diff": summarize(diffs_p),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_clusters": int(n_clusters),
        "note": "test 标签/分数挑选分组阈值, 自评估乐观上界, 只作诊断不可部署",
    }


def oracle_point_diff(
    test_scores_a: np.ndarray,
    test_scores_b: np.ndarray,
    test: dict[str, Any],
    target_p: float,
) -> dict[str, Any]:
    labels = np.asarray(test["labels"]).astype(bool)
    groups = np.asarray(test["groups"])
    ra = oracle_group_thresholds(np.asarray(test_scores_a, dtype=np.float64), labels, groups, target_p, N_GROUPS)
    rb = oracle_group_thresholds(np.asarray(test_scores_b, dtype=np.float64), labels, groups, target_p, N_GROUPS)
    return {
        "q_a": float(ra["q"]),
        "q_b": float(rb["q"]),
        "dq_oracle": float(ra["q"] - rb["q"]),
        "p_a": float(ra["p"]),
        "p_b": float(rb["p"]),
        "dp_oracle": float(ra["p"] - rb["p"]),
    }


def ci_sign(ci: list[float] | None) -> str:
    if ci is None or len(ci) != 2 or ci[0] is None or ci[1] is None:
        return "unavailable"
    if ci[1] < 0:
        return "ci_upper_lt_0"
    if ci[0] > 0:
        return "ci_lower_gt_0"
    return "ci_includes_0"


def compute_tau_robustness() -> dict[str, Any]:
    tau_cfg = CONFIG["tau"]
    t_start = time.time()
    data = load_four_way_split()
    alphas = [float(x) for x in tau_cfg["alpha_grid"]]
    paired_alphas = [float(x) for x in tau_cfg["paired_alphas"]]
    seeds = [int(x) for x in tau_cfg["seeds"]]
    rep_seed = int(tau_cfg["representative_seed"])
    target_p = float(tau_cfg["oracle_target_p"])
    tau_grid = [float(x) for x in tau_cfg["tau_grid"]]

    # ---- 强基线: 带标量校准头的秩 8 低秩普通训练 (3 seeds) ----
    base_spec = tau_cfg["baseline"]
    baseline_scores: dict[int, dict[str, np.ndarray]] = {}
    baseline_evals: dict[int, dict[str, Any]] = {}
    baseline_seed_rows = []
    print(
        f"\n强基线 {base_spec['name']}: rank={base_spec['rank']} lr={base_spec['lr']} "
        f"seeds={base_spec['seeds']} use_logit_head={base_spec['use_logit_head']} "
        f"select_metric={base_spec['select_metric']} select_alpha={base_spec['select_alpha']}",
        flush=True,
    )
    for seed in [int(s) for s in base_spec["seeds"]]:
        t0 = time.time()
        scorer, best_val, history = train_lowrank_bilinear(
            data["train_proper"], data["val"], int(base_spec["rank"]), float(base_spec["lr"]),
            seed, DEVICE, batch_size=int(base_spec["batch_size"]),
            max_epochs=int(base_spec["max_epochs"]), patience=int(base_spec["patience"]),
            reg_type=base_spec["reg_type"], reg_weight=float(base_spec["reg_weight"]),
            select_metric=base_spec["select_metric"], select_alpha=float(base_spec["select_alpha"]),
            use_logit_head=bool(base_spec["use_logit_head"]), n_groups=N_GROUPS,
            return_history=True,
        )
        calib_scores = score_clip(scorer, data["calib"], DEVICE)
        test_scores = score_clip(scorer, data["test"], DEVICE)
        evalr = evaluate_scores_on_alphas(calib_scores, test_scores, data, alphas)
        baseline_scores[seed] = {"calib": calib_scores, "test": test_scores}
        baseline_evals[seed] = evalr
        row = {
            "seed": seed,
            "seed_tag": f"lowrank_erm_r8_with_head_seed{seed}",
            "best_val_metric": float(best_val),
            "epochs_run": int(len(history)),
            "train_seconds": time.time() - t0,
            **evalr,
        }
        baseline_seed_rows.append(row)
        print(
            f"[baseline] seed={seed} ep={len(history)} g0AUC={evalr['g0_auc']:.4f} "
            f"a5%: p={fmt_pct(evalr['alphas']['alpha=0.05']['p'])} "
            f"q={fmt_pct(evalr['alphas']['alpha=0.05']['q'])} "
            f"({row['train_seconds']:.1f}s)",
            flush=True,
        )

    baseline_alpha_summary = summarize_alpha_table(list(baseline_evals.values()), alphas)
    base_g0_mean, base_g0_std = mean_std([e["g0_auc"] for e in baseline_evals.values()])
    baseline_payload: dict[str, Any] = {
        "name": base_spec["name"],
        "spec": base_spec,
        "seeds": [int(s) for s in base_spec["seeds"]],
        "runs": baseline_seed_rows,
        "alpha_summary": baseline_alpha_summary,
        "g0_auc_mean": base_g0_mean,
        "g0_auc_std": base_g0_std,
        "g0_auc_per_seed": [
            {"seed": r["seed"], "g0_auc": r["g0_auc"]} for r in baseline_seed_rows
        ],
    }

    # 复现校验: 与 s4_constrained.json / npz 中已保存的同配置基线逐 seed 对照
    repro: dict[str, Any] = {"available": False}
    try:
        s4 = load_json(CONFIG["sources"]["s4_constrained"])
        s4_runs = {int(r["seed"]): r for r in s4["baseline"]["runs"]
                   if str(r["tag"]).startswith("lowrank_erm_r8_with_head_seed")}
        p_diffs, q_diffs = [], []
        per_seed_check = []
        for r in baseline_seed_rows:
            stored = s4_runs.get(int(r["seed"]))
            if not stored:
                continue
            for alpha in alphas:
                key = alpha_key(alpha)
                rep = stored["reports"][key]
                dp = abs(float(r["alphas"][key]["p"]) - float(rep["p"]))
                dq = abs(float(r["alphas"][key]["q"]) - float(rep["q"]))
                p_diffs.append(dp)
                q_diffs.append(dq)
                per_seed_check.append(
                    {"seed": int(r["seed"]), "alpha": float(alpha), "p_abs_diff": dp, "q_abs_diff": dq}
                )
        score_diffs = {}
        arrays_path = ROOT / CONFIG["sources"]["s4_arrays"]
        if arrays_path.exists():
            with np.load(arrays_path) as arr:
                for seed in [int(s) for s in base_spec["seeds"]]:
                    key = f"scores__lowrank_erm_r8_with_head_seed{seed}__test"
                    if key in arr:
                        score_diffs[str(seed)] = float(
                            np.max(np.abs(np.asarray(arr[key]) - baseline_scores[seed]["test"]))
                        )
        repro = {
            "available": True,
            "vs_s4_json_baseline_reports": {
                "per_seed_alpha": per_seed_check,
                "max_abs_diff_p": float(max(p_diffs)) if p_diffs else None,
                "max_abs_diff_q": float(max(q_diffs)) if q_diffs else None,
                "exact_match_p_and_q": bool(p_diffs and max(p_diffs) < 1e-12 and max(q_diffs) < 1e-12),
            },
            "vs_s4_arrays_test_scores_max_abs_diff": score_diffs,
            "exact_match_test_scores": bool(
                score_diffs and all(v < 1e-12 for v in score_diffs.values())
            ),
            "note": "同配置 (rank=8, lr=0.003, use_logit_head=True, select_metric=worst_group_fnr, seeds 0/1/2) 重新训练的对照",
        }
        print(
            f"基线复现校验: json max|dp|={repro['vs_s4_json_baseline_reports']['max_abs_diff_p']} "
            f"max|dq|={repro['vs_s4_json_baseline_reports']['max_abs_diff_q']} "
            f"test scores max|diff|={score_diffs}",
            flush=True,
        )
    except Exception as exc:  # 校验不阻断主实验, 但如实记录
        repro["error"] = repr(exc)
        print(f"基线复现校验跳过/失败: {exc!r}", flush=True)
    baseline_payload["reproduction_check_vs_s4"] = repro

    # ---- tau x seed 约束替代损失训练 ----
    tau_rows = []
    print(
        f"\ntau 稳健性: tau_grid={tau_grid}, seeds={seeds}, rank={tau_cfg['rank']}, "
        f"lam={tau_cfg['lam']}, lr={tau_cfg['lr']}, surrogate={tau_cfg['surrogate']}, "
        f"aggregation={tau_cfg['aggregation']}, max_epochs={tau_cfg['max_epochs']}, "
        f"patience={tau_cfg['patience']}",
        flush=True,
    )
    for tau_idx, tau in enumerate(tau_grid):
        seed_eval_list = []
        seed_rows = []
        tau_scores_map: dict[int, dict[str, np.ndarray]] = {}
        for seed in seeds:
            t0 = time.time()
            run = train_constrained(
                data["train_proper"], data["val"],
                int(tau_cfg["rank"]), float(tau_cfg["lam"]), float(tau_cfg["lr"]), seed, DEVICE,
                tau=float(tau), rho=float(tau_cfg["rho"]), reg_type=tau_cfg["reg_type"],
                surrogate=tau_cfg["surrogate"], aggregation=tau_cfg["aggregation"],
                beta=float(tau_cfg["beta_lse"]), batch_size=int(tau_cfg["batch_size"]),
                max_epochs=int(tau_cfg["max_epochs"]), patience=int(tau_cfg["patience"]),
                init_t=float(tau_cfg["init_t"]), n_groups=N_GROUPS,
            )
            calib_scores = score_clip(run.scorer, data["calib"], DEVICE)
            test_scores = score_clip(run.scorer, data["test"], DEVICE)
            evalr = evaluate_scores_on_alphas(calib_scores, test_scores, data, alphas)
            tau_scores_map[seed] = {"calib": calib_scores, "test": test_scores}
            seed_eval_list.append(evalr)
            row = {
                "seed": int(seed),
                "tag": f"tau{tau:g}_seed{seed}",
                "best_epoch": int(run.best_epoch),
                "epochs_run": int(run.epochs_run),
                "early_stopped": bool(run.early_stopped),
                "train_t": float(run.train_t),
                "best_val_loss": float(run.best_val_loss),
                "train_seconds": time.time() - t0,
                **evalr,
            }
            seed_rows.append(row)
            a5 = evalr["alphas"]["alpha=0.05"]
            print(
                f"[tau] tau={tau:g} seed={seed} best_ep={run.best_epoch} "
                f"epochs={run.epochs_run} early_stop={run.early_stopped} "
                f"g0AUC={evalr['g0_auc']:.4f} "
                f"p@5%={fmt_pct(a5['p'])} q@5%={fmt_pct(a5['q'])} "
                f"p+q@5%={fmt_pct(a5['p_plus_q'])} ({row['train_seconds']:.1f}s)",
                flush=True,
            )

        alpha_summary = summarize_alpha_table(seed_eval_list, alphas)
        g0_mean, g0_std = mean_std([e["g0_auc"] for e in seed_eval_list])
        best_epochs = [int(r["best_epoch"]) for r in seed_rows]
        epochs_runs = [int(r["epochs_run"]) for r in seed_rows]
        be_mean, be_std = mean_std([float(x) for x in best_epochs])
        er_mean, er_std = mean_std([float(x) for x in epochs_runs])
        mean_block: dict[str, Any] = {
            "alphas": alpha_summary,
            "g0_auc_mean": g0_mean,
            "g0_auc_std": g0_std,
            "g0_auc_per_seed": [
                {"seed": r["seed"], "g0_auc": r["g0_auc"]} for r in seed_rows
            ],
            "best_epoch_mean": be_mean,
            "best_epoch_std": be_std,
            "best_epoch_per_seed": best_epochs,
            "epochs_run_mean": er_mean,
            "epochs_run_std": er_std,
            "epochs_run_per_seed": epochs_runs,
            "early_stopped_all": bool(all(r["early_stopped"] for r in seed_rows)),
            "early_stopped_count": int(sum(bool(r["early_stopped"]) for r in seed_rows)),
            "std_ddof": 1,
        }

        # ---- 代表性 seed (seed 0) 与强基线 seed 0 的配对检验 ----
        tau_rep = tau_scores_map[rep_seed]
        base_rep = baseline_scores[rep_seed]
        deployable_paired: dict[str, Any] = {}
        for a_idx, alpha in enumerate(paired_alphas):
            key = alpha_key(alpha)
            seed_boot = int(tau_cfg["paired_seed"]) + tau_idx * 100 + a_idx * 17
            res = bootstrap_paired_worst_fnr_diff(
                tau_rep["calib"], base_rep["calib"],
                data["calib"]["labels"], data["calib"]["groups"], data["calib"]["ids"],
                tau_rep["test"], base_rep["test"],
                data["test"]["labels"], data["test"]["groups"], data["test"]["ids"],
                alpha, N_GROUPS, level=LEVEL, delta=DELTA,
                n_boot=int(tau_cfg["n_boot_paired"]), seed=seed_boot,
            )
            tau_pa = next(r for r in seed_rows if r["seed"] == rep_seed)["alphas"][key]
            base_pa = baseline_evals[rep_seed]["alphas"][key]
            deployable_paired[key] = {
                "alpha": float(alpha),
                "direction": "tau_minus_baseline; negative dq means tau lower worst-group FNR (better)",
                "diff_point": float(res["diff_point"]),
                "ci95": [float(res["ci95"][0]), float(res["ci95"][1])],
                "se_boot": float(res["se_boot"]),
                "p_value": float(res["p_value"]),
                "ci_sign": ci_sign([float(res["ci95"][0]), float(res["ci95"][1])]),
                "tau_point_q": float(res["point_a"]),
                "baseline_point_q": float(res["point_b"]),
                "tau_realized_p": float(tau_pa["p"]),
                "baseline_realized_p": float(base_pa["p"]),
                "tau_p_plus_q": float(tau_pa["p_plus_q"]),
                "baseline_p_plus_q": float(base_pa["p_plus_q"]),
                "n_boot": int(tau_cfg["n_boot_paired"]),
                "seed": seed_boot,
            }

        oracle_seed_boot = int(tau_cfg["oracle_seed"]) + tau_idx * 101
        oracle_paired = bootstrap_oracle_paired_diff(
            tau_rep["test"], base_rep["test"], data["test"], target_p,
            n_boot=int(tau_cfg["n_boot_oracle"]), seed=oracle_seed_boot, n_groups=N_GROUPS,
        )
        oracle_paired["ci_sign"] = ci_sign(oracle_paired["ci95"])
        oracle_paired["direction"] = (
            "tau_minus_baseline; negative dq_oracle means tau lower worst-group FNR at equal realized FPR"
        )

        # ---- 跨 3 种子一致性: 每个 seed 与同 seed 强基线的点估计差值 ----
        seed_consistency: dict[str, Any] = {
            "paired_by_same_seed": True,
            "deployable_dq_by_alpha": {},
            "oracle_dq_by_seed": [],
        }
        for alpha in paired_alphas:
            key = alpha_key(alpha)
            per_seed_dq = []
            per_seed_p_diff = []
            for seed in seeds:
                tau_pa = next(r for r in seed_rows if r["seed"] == seed)["alphas"][key]
                base_pa = baseline_evals[seed]["alphas"][key]
                per_seed_dq.append(float(tau_pa["q"] - base_pa["q"]))
                per_seed_p_diff.append(float(tau_pa["p"] - base_pa["p"]))
            seed_consistency["deployable_dq_by_alpha"][key] = {
                "dq_per_seed": per_seed_dq,
                "p_diff_per_seed": per_seed_p_diff,
                "n_seeds_dq_negative": int(sum(d < 0 for d in per_seed_dq)),
                "n_seeds_dq_positive": int(sum(d > 0 for d in per_seed_dq)),
                "mean_dq": float(np.mean(per_seed_dq)),
                "std_dq": float(np.std(per_seed_dq, ddof=1)) if len(per_seed_dq) > 1 else 0.0,
            }
        for seed in seeds:
            o = oracle_point_diff(
                tau_scores_map[seed]["test"], baseline_scores[seed]["test"], data["test"], target_p
            )
            seed_consistency["oracle_dq_by_seed"].append(
                {"seed": int(seed), **o}
            )
        seed_consistency["oracle_dq_per_seed"] = [
            float(x["dq_oracle"]) for x in seed_consistency["oracle_dq_by_seed"]
        ]
        seed_consistency["n_seeds_oracle_dq_negative"] = int(
            sum(d < 0 for d in seed_consistency["oracle_dq_per_seed"])
        )
        seed_consistency["n_seeds_oracle_dq_positive"] = int(
            sum(d > 0 for d in seed_consistency["oracle_dq_per_seed"])
        )
        seed_consistency["mean_oracle_dq"] = float(np.mean(seed_consistency["oracle_dq_per_seed"]))
        seed_consistency["std_oracle_dq"] = (
            float(np.std(seed_consistency["oracle_dq_per_seed"], ddof=1))
            if len(seeds) > 1 else 0.0
        )

        a5_mean = alpha_summary["alpha=0.05"]
        print(
            f"  => tau={tau:g} 3seed a5%: p={fmt_pct(a5_mean['p_mean'])}±{fmt_pct(a5_mean['p_std'])} "
            f"q={fmt_pct(a5_mean['q_mean'])}±{fmt_pct(a5_mean['q_std'])} "
            f"p+q={fmt_pct(a5_mean['p_plus_q_mean'])}±{fmt_pct(a5_mean['p_plus_q_std'])} "
            f"g0AUC={g0_mean:.4f}±{g0_std:.4f} ep={be_mean:.1f}±{be_std:.1f}",
            flush=True,
        )
        for key in [alpha_key(a) for a in paired_alphas]:
            d = deployable_paired[key]
            print(
                f"     deployable {key} seed0: dq={d['diff_point']:+.4f} "
                f"CI95=[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] ({d['ci_sign']}) "
                f"tau_p={fmt_pct(d['tau_realized_p'])} vs base_p={fmt_pct(d['baseline_realized_p'])}",
                flush=True,
            )
        print(
            f"     oracle target_p={target_p:g} seed0: dq_oracle={oracle_paired['diff_point']:+.4f} "
            f"CI95=[{oracle_paired['ci95'][0]:+.4f},{oracle_paired['ci95'][1]:+.4f}] "
            f"({oracle_paired['ci_sign']})",
            flush=True,
        )

        tau_rows.append(
            {
                "tau": float(tau),
                "representative_seed": rep_seed,
                "representative_seed_note": (
                    f"配对检验用 seed {rep_seed}; 跨 {len(seeds)} 种子点估计符号一致性见 seed_consistency"
                ),
                "seeds": seed_rows,
                "mean": mean_block,
                "paired_seed0_vs_baseline": {
                    "deployable": deployable_paired,
                    "oracle_equal_p_target": oracle_paired,
                },
                "seed_consistency": seed_consistency,
            }
        )
        # 每档 tau 落一次盘 (写到允许的输出文件, 最终完整结果会覆盖), 防后续异常丢训练
        try:
            partial_path = ROOT / CONFIG["output_json_tau"]
            partial_path.write_text(
                json.dumps(
                    jsonable({"partial": True, "tau_rows": tau_rows, "baseline": baseline_payload}),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception as exc:  # 落盘失败不阻断主流程
            print(f"partial checkpoint 写入失败: {exc!r}", flush=True)

    # ---- 跨整个 tau 网格的稳健性汇总 ----
    robustness: dict[str, Any] = {
        "tau_grid": tau_grid,
        "baseline_q_mean_at_alpha_0.05": baseline_alpha_summary["alpha=0.05"]["q_mean"],
        "baseline_q_std_at_alpha_0.05": baseline_alpha_summary["alpha=0.05"]["q_std"],
        "baseline_q_mean_at_alpha_0.10": baseline_alpha_summary["alpha=0.1"]["q_mean"],
        "baseline_q_std_at_alpha_0.10": baseline_alpha_summary["alpha=0.1"]["q_std"],
        "deployable_by_alpha": {},
        "oracle_by_target": {},
        "tau_q_mean_range_at_alpha_0.05": [
            float(min(r["mean"]["alphas"]["alpha=0.05"]["q_mean"] for r in tau_rows)),
            float(max(r["mean"]["alphas"]["alpha=0.05"]["q_mean"] for r in tau_rows)),
        ],
    }
    for alpha in paired_alphas:
        key = alpha_key(alpha)
        rows = []
        for r in tau_rows:
            d = r["paired_seed0_vs_baseline"]["deployable"][key]
            rows.append(
                {"tau": r["tau"], "diff_point": d["diff_point"], "ci95": d["ci95"],
                 "ci_sign": d["ci_sign"], "p_value": d["p_value"]}
            )
        robustness["deployable_by_alpha"][key] = {
            "per_tau": rows,
            "n_tau": len(rows),
            "n_ci_upper_lt_0_tau_better": int(sum(x["ci_sign"] == "ci_upper_lt_0" for x in rows)),
            "n_ci_lower_gt_0_tau_worse": int(sum(x["ci_sign"] == "ci_lower_gt_0" for x in rows)),
            "n_ci_includes_0": int(sum(x["ci_sign"] == "ci_includes_0" for x in rows)),
        }
    oracle_rows = []
    for r in tau_rows:
        o = r["paired_seed0_vs_baseline"]["oracle_equal_p_target"]
        oracle_rows.append(
            {"tau": r["tau"], "diff_point": o["diff_point"], "ci95": o["ci95"],
             "ci_sign": o["ci_sign"], "p_value": o["p_value"]}
        )
    robustness["oracle_by_target"] = {
        "target_p": target_p,
        "per_tau": oracle_rows,
        "n_tau": len(oracle_rows),
        "n_ci_upper_lt_0_tau_better": int(sum(x["ci_sign"] == "ci_upper_lt_0" for x in oracle_rows)),
        "n_ci_lower_gt_0_tau_worse": int(sum(x["ci_sign"] == "ci_lower_gt_0" for x in oracle_rows)),
        "n_ci_includes_0": int(sum(x["ci_sign"] == "ci_includes_0" for x in oracle_rows)),
    }
    robust_neg = bool(
        robustness["deployable_by_alpha"]["alpha=0.05"]["n_ci_upper_lt_0_tau_better"] == 0
        and robustness["deployable_by_alpha"]["alpha=0.1"]["n_ci_upper_lt_0_tau_better"] == 0
        and robustness["oracle_by_target"]["n_ci_upper_lt_0_tau_better"] == 0
    )
    robustness["negative_conclusion_robust_across_tau_grid"] = robust_neg
    robustness["negative_conclusion_definition"] = (
        "阴性结论=约束训练相对带独立标量校准头的秩8低秩ERM强基线无稳健等p优势; "
        "稳健成立当且仅当全 tau 网格上可部署 alpha=0.05/0.10 与 oracle target_p=5% 均没有任何 "
        "tau 的配对 dq 95% CI 上界 < 0 (即无统计显著的 tau 改善)"
    )
    robustness["n_tau_with_any_significant_improvement"] = int(
        len(
            {
                x["tau"]
                for x in robustness["deployable_by_alpha"]["alpha=0.05"]["per_tau"]
                if x["ci_sign"] == "ci_upper_lt_0"
            }
            | {
                x["tau"]
                for x in robustness["deployable_by_alpha"]["alpha=0.1"]["per_tau"]
                if x["ci_sign"] == "ci_upper_lt_0"
            }
            | {
                x["tau"]
                for x in robustness["oracle_by_target"]["per_tau"]
                if x["ci_sign"] == "ci_upper_lt_0"
            }
        )
    )
    # 每 tau 的 3-seed 点估计是否有 q <= 强基线均值 (仅描述)
    robustness["per_tau_mean_q_le_baseline_mean_at_alpha_0.05"] = {
        f"{r['tau']:g}": bool(
            r["mean"]["alphas"]["alpha=0.05"]["q_mean"]
            <= baseline_alpha_summary["alpha=0.05"]["q_mean"]
        )
        for r in tau_rows
    }
    robustness["compute_seconds"] = time.time() - t_start

    payload = {
        "task": "实验任务 4.2: 约束训练温度超参三随机种子稳健性",
        "config": tau_cfg,
        "calibration_protocol": {
            "level": LEVEL,
            "delta": DELTA,
            "calibration_split": "calib",
            "report_split": "test",
            "selection_split": "val (仅 train_constrained 早停/选模)",
            "n_groups": N_GROUPS,
        },
        "strategy_names": {str(k): v for k, v in STRATEGY_NAMES.items()},
        "split_overlap": data["split_overlap"],
        "split_sizes": data["split_sizes"],
        "calib_per_group_true": data["calib_per_group_true"],
        "alphas": alphas,
        "baseline": baseline_payload,
        "tau_rows": tau_rows,
        "robustness_summary": robustness,
        "compute_seconds": time.time() - t_start,
    }
    return jsonable(payload)


def print_tau_tables(payload: dict[str, Any]) -> None:
    alphas = [float(x) for x in payload["alphas"]]
    paired_alphas = [float(x) for x in CONFIG["tau"]["paired_alphas"]]
    base = payload["baseline"]
    bs = base["alpha_summary"]

    print("\n==================== 强基线 (3 seeds) ====================", flush=True)
    print(
        f"{'alpha':>7s} {'p_mean':>8s} {'p_std':>8s} {'q_mean':>8s} {'q_std':>8s} "
        f"{'p+q_mean':>9s} {'p+q_std':>8s}",
        flush=True,
    )
    for alpha in alphas:
        a = bs[alpha_key(alpha)]
        print(
            f"{alpha:7.2f} {fmt_pct(a['p_mean']):>8s} {fmt_pct(a['p_std']):>8s} "
            f"{fmt_pct(a['q_mean']):>8s} {fmt_pct(a['q_std']):>8s} "
            f"{fmt_pct(a['p_plus_q_mean']):>9s} {fmt_pct(a['p_plus_q_std']):>8s}",
            flush=True,
        )
    print(
        f"baseline g0_auc={base['g0_auc_mean']:.4f}±{base['g0_auc_std']:.4f}",
        flush=True,
    )

    print("\n==================== 7 档 tau x 3 seeds 完整稳健性表 (test, CRC delta=0.05) ====================", flush=True)
    header = f"{'tau':>5s} {'g0_auc':>15s} {'best_ep':>11s} {'epochs':>11s} {'early':>6s} "
    for alpha in alphas:
        header += f"{'a' + str(alpha) + ' p':>15s} {'q':>15s} {'p+q':>15s} "
    print(header, flush=True)
    for row in payload["tau_rows"]:
        m = row["mean"]
        line = (
            f"{row['tau']:5.2f} "
            f"{m['g0_auc_mean']:.4f}±{m['g0_auc_std']:.4f} "
            f"{m['best_epoch_mean']:5.1f}±{m['best_epoch_std']:4.1f} "
            f"{m['epochs_run_mean']:5.1f}±{m['epochs_run_std']:4.1f} "
            f"{str(m['early_stopped_count']) + '/3':>6s} "
        )
        for alpha in alphas:
            a = m["alphas"][alpha_key(alpha)]
            line += (
                f"{fmt_pct(a['p_mean']) + '±' + fmt_pct(a['p_std']):>15s} "
                f"{fmt_pct(a['q_mean']) + '±' + fmt_pct(a['q_std']):>15s} "
                f"{fmt_pct(a['p_plus_q_mean']) + '±' + fmt_pct(a['p_plus_q_std']):>15s} "
            )
        print(line, flush=True)

    print("\n==================== 配对差值 (seed0 vs 强基线 seed0, 配文聚类 bootstrap 95% CI) ====================", flush=True)
    print(
        f"{'tau':>5s} "
        + " ".join(
            f"{'dep dq@' + str(a):>14s} {'CI95':>22s}" for a in paired_alphas
        )
        + f" {'oracle dq@p=0.05':>18s} {'CI95':>22s} {'seeds<0 dep@5/orc':>18s}",
        flush=True,
    )
    for row in payload["tau_rows"]:
        pair = row["paired_seed0_vs_baseline"]
        line = f"{row['tau']:5.2f} "
        for alpha in paired_alphas:
            d = pair["deployable"][alpha_key(alpha)]
            line += (
                f"{d['diff_point']:+14.4f} "
                f"[{d['ci95'][0]:+7.4f},{d['ci95'][1]:+7.4f}]   "
            )
        o = pair["oracle_equal_p_target"]
        sc = row["seed_consistency"]
        dep5_neg = sc["deployable_dq_by_alpha"]["alpha=0.05"]["n_seeds_dq_negative"]
        orc_neg = sc["n_seeds_oracle_dq_negative"]
        line += (
            f"{o['diff_point']:+18.4f} "
            f"[{o['ci95'][0]:+7.4f},{o['ci95'][1]:+7.4f}] "
            f"{str(dep5_neg) + '/3  ' + str(orc_neg) + '/3':>18s}"
        )
        print(line, flush=True)

    rs = payload["robustness_summary"]
    print("\n==================== 稳健性汇总 ====================", flush=True)
    for alpha in paired_alphas:
        key = alpha_key(alpha)
        b = rs["deployable_by_alpha"][key]
        print(
            f"deployable {key}: tau_better_CI<0={b['n_ci_upper_lt_0_tau_better']}/{b['n_tau']}, "
            f"tau_worse_CI>0={b['n_ci_lower_gt_0_tau_worse']}/{b['n_tau']}, "
            f"CI跨0={b['n_ci_includes_0']}/{b['n_tau']}",
            flush=True,
        )
    o = rs["oracle_by_target"]
    print(
        f"oracle target_p={o['target_p']:g}: tau_better_CI<0={o['n_ci_upper_lt_0_tau_better']}/{o['n_tau']}, "
        f"tau_worse_CI>0={o['n_ci_lower_gt_0_tau_worse']}/{o['n_tau']}, "
        f"CI跨0={o['n_ci_includes_0']}/{o['n_tau']}",
        flush=True,
    )
    print(
        f"negative_conclusion_robust_across_tau_grid="
        f"{rs['negative_conclusion_robust_across_tau_grid']} "
        f"(n_tau_with_any_significant_improvement={rs['n_tau_with_any_significant_improvement']})",
        flush=True,
    )
    print(
        f"tau 3seed mean q@5% range={fmt_pct(rs['tau_q_mean_range_at_alpha_0.05'][0])}.."
        f"{fmt_pct(rs['tau_q_mean_range_at_alpha_0.05'][1])}; "
        f"baseline q@5%={fmt_pct(rs['baseline_q_mean_at_alpha_0.05'])}±"
        f"{fmt_pct(rs['baseline_q_std_at_alpha_0.05'])}",
        flush=True,
    )


# ===========================================================================
# 第三部分: 可视化
# ===========================================================================


def plot_ops_and_tau(ops_payload: dict[str, Any], tau_payload: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    plot_cfg = CONFIG.get("plot", {})
    figsize = tuple(plot_cfg.get("figsize", [14.5, 5.8]))
    dpi = int(plot_cfg.get("dpi", 180))
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize)

    # ---------------- 左图: 治理运营视角 (alpha=5%) ----------------
    ops_cfg = CONFIG["ops"]
    plot_alpha = float(ops_cfg.get("plot_alpha", 0.05))
    akey = alpha_key(plot_alpha)
    prevalences = [float(x) for x in ops_cfg["prevalences"]]
    plot_models = list(ops_cfg.get("plot_models", []))
    colors = {
        "r0_cosine": "#d62728",
        "linear_probe": "#1f77b4",
        "lowrank_erm_r8": "#2ca02c",
        "lowrank_erm_r32_nuclear_1e-4": "#ff7f0e",
    }
    short_names = {
        "r0_cosine": "零样本余弦 r0",
        "linear_probe": "线性探针",
        "lowrank_erm_r8": "低秩 ERM r8",
        "lowrank_erm_r32_nuclear_1e-4": "低秩 ERM r32 (核范数 1e-4)",
    }
    ax_left2 = ax_left.twinx()
    prec_handles = []
    annotate_offsets = [(6, 4), (6, -11), (6, 8), (6, -11)]
    for m_idx, m in enumerate(plot_models):
        color = colors.get(m, None)
        pa = ops_payload["operating_points"][m]["alphas"][akey]
        xs, prec, rph = [], [], []
        for prev in prevalences:
            sc = pa["prevalences"][f"{prev:g}"]["worst_group"]
            xs.append(prev)
            prec.append(max(sc["review_precision"] * 100.0, 1e-6))
            rph.append(
                sc["reviews_per_hit"] if sc["reviews_per_hit"] is not None else float("nan")
            )
        (line,) = ax_left.plot(
            xs, prec, marker="o", markersize=6.5, linewidth=2.1, color=color,
            label=short_names.get(m, m),
        )
        prec_handles.append(line)
        ax_left2.plot(
            xs, rph, marker="s", markersize=5.5, linewidth=1.5, linestyle="--",
            color=color, alpha=0.70,
        )
        # 在 0.1% 处标注送审精度
        label_zero = "0 (TP=0)" if prec[0] <= 2e-6 else f"{prec[0]:.2f}%"
        ax_left.annotate(
            label_zero, (xs[0], prec[0]), textcoords="offset points",
            xytext=annotate_offsets[m_idx % len(annotate_offsets)], fontsize=7.6, color=color,
        )
    ax_left.set_xscale("log")
    ax_left.set_xticks(prevalences)
    ax_left.set_xticklabels([f"{p * 100:g}%" for p in prevalences])
    ax_left.set_yscale("log")
    ymin_left = min(
        max(
            ops_payload["operating_points"][m]["alphas"][akey]["prevalences"][f"{prev:g}"]["worst_group"]["review_precision"] * 100.0,
            1e-6,
        )
        for m in plot_models for prev in prevalences
    )
    ymax_left = max(
        ops_payload["operating_points"][m]["alphas"][akey]["prevalences"][f"{prev:g}"]["worst_group"]["review_precision"] * 100.0
        for m in plot_models for prev in prevalences
    )
    ax_left.set_ylim(ymin_left * 0.55, ymax_left * 2.2)
    ax_left.set_xlabel("假信息真实基率（日总量 N = 1,000,000）", fontsize=10.5)
    ax_left.set_ylabel("送审精度 = TP / flagged（%，左轴，对数）", fontsize=10.5)
    ax_left.set_title(
        f"治理运营视角：低基率下送审精度与人工负载（α={plot_alpha:.0%} 名义误伤率，CRC δ=0.05）",
        fontsize=11.5, pad=8,
    )
    ax_left.grid(True, which="both", alpha=0.25, linestyle=":")
    ax_left.legend(handles=prec_handles, fontsize=8.2, loc="lower left", framealpha=0.92,
                   title="实线=送审精度（左轴）")
    ax_left2.set_yscale("log")
    ax_left2.set_ylabel("每抓 1 条假内容需人工审阅条数 = flagged / TP（右轴，对数）", fontsize=10.5)
    rph_all = [
        ops_payload["operating_points"][m]["alphas"][akey]["prevalences"][f"{prev:g}"]["worst_group"]["reviews_per_hit"]
        for m in plot_models for prev in prevalences
    ]
    rph_finite = [v for v in rph_all if v is not None and np.isfinite(v) and v > 0]
    if rph_finite:
        ax_left2.set_ylim(min(rph_finite) * 0.55, max(rph_finite) * 2.2)
    # 图例说明虚线
    from matplotlib.lines import Line2D
    ax_left2.legend(
        handles=[Line2D([0], [0], color="gray", linestyle="--", marker="s", markersize=5,
                        label="虚线=每抓 1 条需审阅条数（右轴）")],
        fontsize=7.8, loc="upper right", framealpha=0.92,
    )

    # ---------------- 右图: 温度超参稳健性 (alpha=0.05) ----------------
    rows = tau_payload["tau_rows"]
    taus = [float(r["tau"]) for r in rows]
    q_mean = [float(r["mean"]["alphas"]["alpha=0.05"]["q_mean"]) for r in rows]
    q_std = [float(r["mean"]["alphas"]["alpha=0.05"]["q_std"]) for r in rows]
    base_alpha = tau_payload["baseline"]["alpha_summary"]["alpha=0.05"]
    base_q = float(base_alpha["q_mean"])
    base_q_std = float(base_alpha["q_std"])

    ax_right.axhspan(
        base_q - base_q_std, base_q + base_q_std, color="#d62728", alpha=0.10,
        label=f"强基线 ±1 标准差 ({fmt_pct(base_q - base_q_std)}..{fmt_pct(base_q + base_q_std)})",
    )
    ax_right.axhline(
        base_q, color="#d62728", linestyle="--", linewidth=1.9,
        label=f"强基线 r8+校准头 3-seed 均值 q={fmt_pct(base_q)}",
    )
    # 逐 seed 散点
    seed_x, seed_y = [], []
    for r in rows:
        for sr in r["seeds"]:
            seed_x.append(float(r["tau"]))
            seed_y.append(float(sr["alphas"]["alpha=0.05"]["q"]))
    ax_right.scatter(seed_x, seed_y, s=18, color="#7f7f7f", alpha=0.45, zorder=2,
                     label="逐 seed 实测 (3 seeds)")
    ax_right.errorbar(
        taus, q_mean, yerr=q_std, fmt="o-", color="#1f77b4", ecolor="#1f77b4",
        elinewidth=1.6, capsize=4.5, markersize=6.5, linewidth=2.1, zorder=3,
        label="约束训练 r8 (3 seed 均值 ± 标准差)",
    )
    ax_right.set_xticks(taus)
    ax_right.set_xticklabels([f"{t:g}" for t in taus], fontsize=9)
    ax_right.set_xlabel("代理损失温度 τ（hinge 斜率参数）", fontsize=10.5)
    ax_right.set_ylabel("测试集最坏组漏放率 q @ α=0.05（越低越好）", fontsize=10.5)
    ax_right.set_title(
        "温度超参稳健性：7 档 τ × 3 随机种子（零泄漏 CRC δ=0.05）",
        fontsize=11.5, pad=8,
    )
    ax_right.grid(True, alpha=0.25, linestyle=":")
    ax_right.legend(fontsize=7.9, loc="best", framealpha=0.92)
    y_all = [v for v in seed_y if v is not None] + q_mean + [base_q]
    ax_right.set_ylim(min(y_all) - 0.025, max(y_all) + 0.025)

    fig.tight_layout()
    out_path = ROOT / CONFIG["output_png"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"\n图已写入 {CONFIG['output_png']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="实验任务 4: 运营指标 + 温度超参三随机种子稳健性")
    parser.add_argument("--stage", choices=["all", "ops", "tau", "plot"], default="all")
    args = parser.parse_args()

    ops_payload = None
    tau_payload = None
    ops_path = ROOT / CONFIG["output_json_ops"]
    tau_path = ROOT / CONFIG["output_json_tau"]
    ops_path.parent.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "ops"):
        print("=" * 78, flush=True)
        print("第一部分: 治理场景低基率运营指标换算", flush=True)
        print("=" * 78, flush=True)
        ops_payload = compute_ops_metrics()
        ops_path.write_text(json.dumps(ops_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"写入 {CONFIG['output_json_ops']}", flush=True)
        print_ops_tables(ops_payload)
    elif args.stage in ("plot",):
        ops_payload = json.loads(ops_path.read_text(encoding="utf-8"))

    if args.stage in ("all", "tau"):
        print("\n" + "=" * 78, flush=True)
        print("第二部分: 约束训练温度超参三随机种子稳健性", flush=True)
        print("=" * 78, flush=True)
        tau_payload = compute_tau_robustness()
        tau_path.write_text(json.dumps(tau_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"写入 {CONFIG['output_json_tau']}", flush=True)
        print_tau_tables(tau_payload)
    elif args.stage in ("plot",):
        tau_payload = json.loads(tau_path.read_text(encoding="utf-8"))

    if args.stage in ("all", "plot"):
        if ops_payload is None:
            ops_payload = json.loads(ops_path.read_text(encoding="utf-8"))
        if tau_payload is None:
            tau_payload = json.loads(tau_path.read_text(encoding="utf-8"))
        plot_ops_and_tau(ops_payload, tau_payload)

    print("\n全部完成。", flush=True)


if __name__ == "__main__":
    main()
