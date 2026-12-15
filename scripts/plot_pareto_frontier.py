"""绘制双口径成本—误差帕累托前沿 (任务书第 2 阶段核心图)。

输入 (只读):
* data/results/s1_baselines.json       零泄漏四分 + CRC 95% 下 S1 基线全家桶
* data/results/fewshot_prompt.json     少样本提示对照
* data/results/s3_reg_arms.json        正则 / Group DRO / 最坏组对比
* data/results/s4_constrained.json     约束替代损失训练重跑 (含秩敏感性 4x3)
* data/results/inference_efficiency.json 推理延迟与显存基准

输出:
* data/results/pareto_cost_error.png   两幅子图
* data/results/pareto_cost_error.json  图中所有点与帕累托前沿的汇总数据

左图: 适配+校准合并预算 cost(r, alpha) (src.constrained.merged_cost) vs
      95% 置信度保形风险控制 (CRC, delta=0.05) 下的最坏组漏放率 q。
右图: 单样本推理延迟 (score stage, CUDA batch=1) vs 名义误伤率 5% 下的
      最坏组检出率 1 - q；区分低秩未合并 (与秩相关) 与离线合并 (与秩解耦)。

运行: .venv\\Scripts\\python.exe scripts\\plot_pareto_frontier.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constrained import merged_cost

RESULTS = ROOT / "data" / "results"
S1_PATH = RESULTS / "s1_baselines.json"
FEWSHOT_PATH = RESULTS / "fewshot_prompt.json"
S3_PATH = RESULTS / "s3_reg_arms.json"
S4_PATH = RESULTS / "s4_constrained.json"
INFERENCE_PATH = RESULTS / "inference_efficiency.json"
OUT_PNG = RESULTS / "pareto_cost_error.png"
OUT_JSON = RESULTS / "pareto_cost_error.json"

N_GROUPS = 4
DELTA = 0.05
ALPHA_GRID = [0.005, 0.01, 0.02, 0.05, 0.1]
RIGHT_ALPHA = 0.05
RANKS = [4, 8, 16, 32]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _alpha_key(alpha: float) -> str:
    return f"alpha={alpha}"


def _baseline_metric(entry: dict[str, Any]) -> tuple[float, float]:
    """S1/fewshot 的单模型条目 -> (worst_group_fpr, worst_group_fnr)。"""
    if "worst_group_fpr_mean" in entry:
        return float(entry["worst_group_fpr_mean"]), float(entry["worst_group_fnr_mean"])
    return float(entry["worst_group_fpr"]), float(entry["worst_group_fnr"])


def nondominated(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """(cost, q) 双目标都越小越好时的非支配点; 并列 cost 只保留 q 最小者。"""
    ordered = sorted(points, key=lambda p: (p["cost"], p["q"]))
    frontier: list[dict[str, Any]] = []
    best_q = float("inf")
    for point in ordered:
        if point["q"] < best_q - 1e-12:
            frontier.append(point)
            best_q = point["q"]
    return frontier


def left_points(s4: dict[str, Any], s1: dict[str, Any], s3: dict[str, Any]) -> dict[str, Any]:
    """左图候选点: 约束训练秩扫描为主, 普通训练与两个基线版本作参照。"""
    rank_block = s4.get("sensitivity", {}).get("rank_sensitivity", {})
    rank_summary = rank_block.get("rank_summary", {})
    constrained_points: list[dict[str, Any]] = []
    for rank in RANKS:
        summary = rank_summary.get(str(rank))
        if not summary:
            continue
        for alpha in ALPHA_GRID:
            entry = summary["alpha_summary"].get(_alpha_key(alpha))
            if not entry:
                continue
            lr = summary.get("selected_lr", rank_block.get("lr"))
            constrained_points.append(
                {
                    "source": "s4_constrained_rank_scan",
                    "rank": int(rank),
                    "alpha": float(alpha),
                    "lr": float(lr) if lr is not None else None,
                    "tau": float(rank_block.get("tau")),
                    "lambda": float(rank_block.get("lambda")),
                    "cost": float(entry["merged_cost"]),
                    "q": float(entry["q_mean"]),
                    "p": float(entry["p_mean"]),
                    "p_plus_q": float(entry["p_plus_q_mean"]),
                    "q_std": float(entry["q_std"]),
                    "n_seeds": int(entry["n_seeds"]),
                    "degenerate": bool(alpha <= 0.005 + 1e-12),
                }
            )

    # 普通训练 (S3 无正则 ERM, 带标量校准头) 参照点
    ordinary_points: list[dict[str, Any]] = []
    for arm in s3.get("arms", []):
        if arm.get("method") != "erm" or arm.get("reg_type") != "none":
            continue
        if int(arm.get("rank", -1)) not in (8, 32):
            continue
        for alpha in (0.02, 0.05, 0.1):
            entry = arm.get("constrained", {}).get(_alpha_key(alpha))
            if not entry:
                continue
            ordinary_points.append(
                {
                    "source": "s3_ordinary_training",
                    "model": arm["model"],
                    "rank": int(arm["rank"]),
                    "alpha": float(alpha),
                    "cost": float(entry["merged_cost"]),
                    "q": float(entry["worst_group_fnr_mean"]),
                    "p": float(entry["worst_group_fpr_mean"]),
                    "p_plus_q": float(entry["p_plus_q_mean"]),
                    "n_seeds": int(arm.get("seed_count", 3)),
                }
            )

    baseline_versions: dict[str, list[dict[str, Any]]] = {}
    for name, variant in s4.get("baseline", {}).get("variants", {}).items():
        rows = []
        for alpha in ALPHA_GRID:
            entry = variant.get("alpha_summary", {}).get(_alpha_key(alpha))
            if not entry:
                continue
            rows.append(
                {
                    "source": f"baseline:{name}",
                    "name": name,
                    "rank": int(variant["rank"]),
                    "lr": float(variant["lr"]),
                    "use_logit_head": bool(variant["use_logit_head"]),
                    "select_metric": variant["select_metric"],
                    "alpha": float(alpha),
                    "cost": float(entry["merged_cost"]),
                    "q": float(entry["q_mean"]),
                    "p": float(entry["p_mean"]),
                    "p_plus_q": float(entry["p_plus_q_mean"]),
                    "n_seeds": int(entry["n_seeds"]),
                }
            )
        baseline_versions[name] = rows

    frontier = nondominated(constrained_points)
    per_alpha = {}
    for alpha in ALPHA_GRID:
        subset = [p for p in constrained_points if abs(p["alpha"] - alpha) < 1e-12]
        per_alpha[str(alpha)] = nondominated(subset)
    return {
        "constrained_rank_scan": constrained_points,
        "ordinary_training_reference": ordinary_points,
        "baselines": baseline_versions,
        "pareto_frontier": frontier,
        "per_alpha_frontier": per_alpha,
        "cost_definition": "src.constrained.merged_cost(rank, alpha, n_groups=4, delta=0.05); "
                           "训练项权重 2/3, 校准项权重 1/3, 参考点 (r=8, alpha=0.05) total_cost=1.0",
    }


def right_points(s1: dict[str, Any], fewshot: dict[str, Any], inference: dict[str, Any]) -> dict[str, Any]:
    """右图候选点: 延迟取自 inference_efficiency.json 的 score stage (CUDA, batch=1)。"""
    records = inference.get("score_stage_records", [])
    latency = {}
    for rec in records:
        if rec.get("device") != "cuda" or int(rec.get("batch_size", -1)) != 1:
            continue
        latency[rec["model"]] = float(rec["latency_ms_per_sample"])

    s1_models = {b["model"]: b for b in s1.get("baselines", [])}

    def s1_point(model: str, label: str, kind: str) -> dict[str, Any] | None:
        model_entry = s1_models.get(model)
        if not model_entry:
            return None
        entry = model_entry.get("constrained_protocol", {}).get(_alpha_key(RIGHT_ALPHA))
        if not entry:
            return None
        p, q = _baseline_metric(entry)
        return {
            "source": "s1_baselines",
            "model": model,
            "label": label,
            "kind": kind,
            "latency_ms": latency.get(model),
            "p": p,
            "q": q,
            "detection_rate": 1.0 - q,
            "nominal_alpha": RIGHT_ALPHA,
        }

    points = []
    for model, label, kind in (
        ("r0_cosine", "零训练余弦 (r=0)", "cosine"),
        ("linear_probe", "线性探针", "linear_probe"),
    ):
        point = s1_point(model, label, kind)
        if point:
            points.append(point)

    # 提示集成: 5 个模板的文本向量离线平均后只做一次余弦, 延迟与零训练余弦同构。
    prompt_entry = fewshot.get("prompt_ensemble", {}).get("constrained_protocol", {}).get(_alpha_key(RIGHT_ALPHA))
    if prompt_entry:
        p_prompt, q_prompt = _baseline_metric(prompt_entry)
        points.append(
            {
                "source": "fewshot_prompt",
                "model": "prompt_ensemble_zero_shot",
                "label": "提示集成 (5 模板, 离线平均)",
                "kind": "prompt_ensemble",
                "latency_ms": latency.get("r0_cosine"),
                "p": p_prompt,
                "q": q_prompt,
                "detection_rate": 1.0 - q_prompt,
                "nominal_alpha": RIGHT_ALPHA,
                "n_templates": int(fewshot["prompt_ensemble"].get("n_templates", 5)),
                "test_accuracy": float(fewshot["prompt_ensemble"]["accuracy_protocol"]["test_accuracy"]),
                "latency_note": "模板集成在离线阶段把 5 个模板的文本向量平均成一个, 部署打分与余弦同构; "
                                "这里沿用 r0 余弦的实测 score-stage 延迟",
            }
        )
    # 少样本原型: 取测试准确率最高的 k (并列取小 k), 推理期支持集折叠为两个类质心。
    prototype_rows = [r for r in fewshot.get("fewshot", []) if r.get("model") == "fewshot_prototype"]
    if prototype_rows:
        best_proto = max(
            prototype_rows,
            key=lambda r: (float(r["accuracy_protocol"]["test_accuracy_mean"]), -int(r["k_per_group_class"])),
        )
        entry = best_proto["constrained_protocol"][_alpha_key(RIGHT_ALPHA)]
        points.append(
            {
                "source": "fewshot_prompt",
                "model": "fewshot_prototype",
                "label": f"少样本原型 (k={best_proto['k_per_group_class']}/组/类)",
                "kind": "fewshot_prototype",
                "latency_ms": latency.get("linear_probe"),
                "latency_note": "支持集在推理期折叠为两个 1536 维类质心, 打分与 linear_probe 同为一次线性头; "
                                "这里沿用 linear_probe 的实测 score-stage 延迟, 不另算检索开销 (完全离线, 无检索)",
                "p": float(entry["worst_group_fpr_mean"]),
                "q": float(entry["worst_group_fnr_mean"]),
                "detection_rate": 1.0 - float(entry["worst_group_fnr_mean"]),
                "nominal_alpha": RIGHT_ALPHA,
                "support_size": int(best_proto.get("support_size", 0)),
                "test_accuracy": float(best_proto["accuracy_protocol"]["test_accuracy_mean"]),
            }
        )

    # 低秩打分器: 未合并 (秩相关) 与离线合并 (秩解耦) 都画
    merged_pairs = []
    for rank in RANKS:
        model = f"lowrank_erm_r{rank}"
        model_entry = s1_models.get(model)
        if not model_entry:
            continue
        entry = model_entry["constrained_protocol"][_alpha_key(RIGHT_ALPHA)]
        p, q = _baseline_metric(entry)
        merged_lat = latency.get(f"lowrank_merged_r{rank}")
        unmerged_lat = latency.get(f"lowrank_unmerged_r{rank}")
        points.append(
            {
                "source": "s1_baselines",
                "model": model,
                "label": f"低秩 r={rank} (合并后)",
                "kind": "lowrank_merged",
                "rank": rank,
                "latency_ms": merged_lat,
                "p": p,
                "q": q,
                "detection_rate": 1.0 - q,
                "nominal_alpha": RIGHT_ALPHA,
            }
        )
        points.append(
            {
                "source": "s1_baselines",
                "model": f"lowrank_unmerged_r{rank}",
                "label": f"低秩 r={rank} (未合并)",
                "kind": "lowrank_unmerged",
                "rank": rank,
                "latency_ms": unmerged_lat,
                "p": p,
                "q": q,
                "detection_rate": 1.0 - q,
                "nominal_alpha": RIGHT_ALPHA,
            }
        )
        merged_pairs.append(
            {
                "rank": rank,
                "latency_unmerged_ms": unmerged_lat,
                "latency_merged_ms": merged_lat,
                "latency_speedup": (unmerged_lat / merged_lat) if merged_lat else None,
                "q": q,
                "detection_rate": 1.0 - q,
            }
        )

    # 秩解耦核验: 合并后延迟的极差相对中位数
    merged_lats = [p["latency_ms"] for p in points if p["kind"] == "lowrank_merged" and p["latency_ms"]]
    unmerged_lats = [p["latency_ms"] for p in points if p["kind"] == "lowrank_unmerged" and p["latency_ms"]]
    decoupling = {
        "merged_latency_min_ms": float(np.min(merged_lats)) if merged_lats else None,
        "merged_latency_max_ms": float(np.max(merged_lats)) if merged_lats else None,
        "merged_latency_median_ms": float(np.median(merged_lats)) if merged_lats else None,
        "unmerged_latency_min_ms": float(np.min(unmerged_lats)) if unmerged_lats else None,
        "unmerged_latency_max_ms": float(np.max(unmerged_lats)) if unmerged_lats else None,
        "unmerged_latency_median_ms": float(np.median(unmerged_lats)) if unmerged_lats else None,
        "rank_4_to_32_merged_ratio": (float(np.max(merged_lats) / np.min(merged_lats))
                                      if merged_lats else None),
        "rank_4_to_32_unmerged_ratio": (float(np.max(unmerged_lats) / np.min(unmerged_lats))
                                        if unmerged_lats else None),
        "note": "合并后推理只做一次 512x512 矩阵乘加, 延迟与训练秩基本无关; 未合并需两次秩投影, 与 r 相关。"
                "batch=1 的微秒级测量有噪声, 秩 4/8/16/32 的合并延迟极差不应解读为真实秩效应。",
    }
    return {
        "points": points,
        "merged_unmerged_pairs": merged_pairs,
        "rank_decoupling": decoupling,
        "latency_source": "data/results/inference_efficiency.json, score_stage_records, device=cuda, batch_size=1",
    }


def plot(left: dict[str, Any], right: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)

    # ---- 左图: 适配+校准合并预算 vs 最坏组漏放率 ----
    cmap = plt.get_cmap("viridis")
    alpha_colors = {a: cmap(i / (len(ALPHA_GRID) - 1)) for i, a in enumerate(ALPHA_GRID)}
    rank_markers = {4: "o", 8: "s", 16: "^", 32: "D"}
    for point in left["constrained_rank_scan"]:
        ax1.scatter(
            point["cost"], 100.0 * point["q"],
            color=alpha_colors[point["alpha"]],
            marker=rank_markers[point["rank"]],
            s=46, edgecolor="black" if point["degenerate"] else "none",
            linewidth=1.1 if point["degenerate"] else 0.0, zorder=3,
        )
    # 普通训练参照
    ordinary = left["ordinary_training_reference"]
    ax1.scatter(
        [p["cost"] for p in ordinary], [100.0 * p["q"] for p in ordinary],
        marker="X", s=58, facecolor="none", edgecolor="0.45", linewidth=1.2,
        label="普通训练 (S3 ERM, r=8/32)", zorder=2,
    )
    # 两个强基线版本 (只画 alpha=2%/5%/10%)
    style_by_name = {
        "lowrank_erm_r8_with_head": ("tab:red", "o", "-", "带标量校准头 ERM r8"),
        "lowrank_erm_r8_legacy": ("tab:orange", "v", "--", "无校准头 ERM r8 (旧版)"),
    }
    for name, rows in left["baselines"].items():
        rows_plot = [r for r in rows if r["alpha"] >= 0.02 - 1e-12]
        if not rows_plot:
            continue
        color, marker, linestyle, label = style_by_name.get(name, ("0.3", ".", ":", name))
        ax1.plot(
            [r["cost"] for r in rows_plot], [100.0 * r["q"] for r in rows_plot],
            color=color, marker=marker, linestyle=linestyle, ms=5, lw=1.2,
            label=label, zorder=4,
        )
    # 全局非支配前沿
    frontier = left["pareto_frontier"]
    if frontier:
        ax1.step(
            [p["cost"] for p in frontier], [100.0 * p["q"] for p in frontier],
            where="post", color="black", lw=1.6, alpha=0.8, label="约束训练非支配前沿", zorder=5,
        )
        for p in frontier:
            ax1.annotate(
                f"r{p['rank']}, α={p['alpha']:g}",
                (p["cost"], 100.0 * p["q"]),
                textcoords="offset points", xytext=(5, 5), fontsize=7.5, color="black",
            )
    ax1.set_xlabel("合并预算 cost(r, alpha)  (参考点 r=8, alpha=0.05 记为 1.0)")
    ax1.set_ylabel("最坏组漏放率 q (%)  @ CRC 95%, delta=0.05")
    ax1.set_title("左: 适配 + 标注校准合并成本前沿\n(α 越严, 校准成本越高; 点色为 α, 形状为秩)")
    ax1.grid(True, alpha=0.28)
    handles, labels = ax1.get_legend_handles_labels()
    alpha_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=alpha_colors[a],
               markeredgecolor="none", markersize=6, label=f"α={a:g}")
        for a in ALPHA_GRID
    ]
    rank_handles = [
        Line2D([0], [0], marker=rank_markers[r], color="none", markerfacecolor="0.6",
               markeredgecolor="0.2", markersize=6, label=f"秩 {r}")
        for r in RANKS
    ]
    ax1.legend(handles + alpha_handles + rank_handles, labels + [h.get_label() for h in alpha_handles + rank_handles],
               fontsize=6.6, ncol=2, loc="best", framealpha=0.9)

    # ---- 右图: 推理延迟 vs 检出率 ----
    point_styles = {
        "cosine": ("tab:gray", "o", 95, "零训练余弦"),
        "linear_probe": ("tab:brown", "P", 85, "线性探针"),
        "prompt_ensemble": ("tab:purple", "*", 150, "提示集成 (5 模板)"),
        "fewshot_prototype": ("tab:olive", "X", 90, "少样本原型"),
        "lowrank_merged": ("tab:blue", "o", 58, "低秩 (离线合并)"),
        "lowrank_unmerged": ("tab:cyan", "o", 46, "低秩 (未合并)"),
    }
    for point in right["points"]:
        if point["latency_ms"] is None:
            continue
        color, marker, size, label = point_styles[point["kind"]]
        filled = point["kind"] != "lowrank_unmerged"
        ax2.scatter(
            point["latency_ms"], 100.0 * point["detection_rate"],
            marker=marker, s=size, color=color,
            facecolor=color if filled else "none", edgecolor=color, linewidth=1.3,
            zorder=3, label=label,
        )
        if point["kind"] in ("lowrank_merged", "lowrank_unmerged"):
            ax2.annotate(
                f"r{point['rank']}", (point["latency_ms"], 100.0 * point["detection_rate"]),
                textcoords="offset points", xytext=(4, 4), fontsize=7,
            )
    for pair in right["merged_unmerged_pairs"]:
        if pair["latency_unmerged_ms"] and pair["latency_merged_ms"]:
            ax2.annotate(
                "", xy=(pair["latency_merged_ms"], 100.0 * pair["detection_rate"]),
                xytext=(pair["latency_unmerged_ms"], 100.0 * pair["detection_rate"]),
                arrowprops={"arrowstyle": "->", "color": "0.55", "lw": 1.0, "ls": "--"},
            )
    ax2.set_xlabel("单样本推理延迟 (ms, score stage, CUDA batch=1)")
    ax2.set_ylabel("最坏组检出率 1 - q (%)  @ 名义 α=5%")
    ax2.set_title("右: 推理开销—检测性能前沿\n(虚线箭头: 未合并 → 离线合并, 合并后与秩解耦)")
    ax2.grid(True, alpha=0.28)
    handles, labels = ax2.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax2.legend(unique.values(), unique.keys(), fontsize=7.5, loc="best")

    fig.suptitle("双口径成本—误差帕累托前沿 (NewsCLIPpings Merged/Balanced, 冻结 CLIP ViT-B/32, 零泄漏四分)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)


def main() -> None:
    s1 = load_json(S1_PATH)
    fewshot = load_json(FEWSHOT_PATH)
    s3 = load_json(S3_PATH)
    s4 = load_json(S4_PATH)
    inference = load_json(INFERENCE_PATH)

    left = left_points(s4, s1, s3)
    right = right_points(s1, fewshot, inference)
    plot(left, right)

    s4_alphas = sorted({p["alpha"] for p in left["constrained_rank_scan"]})
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calibration_level": "crc",
        "calibration_delta": DELTA,
        "nominal_alpha_for_right": RIGHT_ALPHA,
        "inputs": {
            "s1_baselines": str(S1_PATH.relative_to(ROOT)).replace("\\", "/"),
            "fewshot_prompt": str(FEWSHOT_PATH.relative_to(ROOT)).replace("\\", "/"),
            "s3_reg_arms": str(S3_PATH.relative_to(ROOT)).replace("\\", "/"),
            "s4_constrained": str(S4_PATH.relative_to(ROOT)).replace("\\", "/"),
            "inference_efficiency": str(INFERENCE_PATH.relative_to(ROOT)).replace("\\", "/"),
        },
        "left_cost_error": left,
        "right_latency_detection": right,
        "summary": {
            "left_axis": "合并预算 cost(r, alpha) = (2/3)*(r/8) + (1/3)*(n_calib(alpha)/85), "
                         "n_calib(alpha)=ceil(log(4/0.05)/(-log(1-alpha)))-1; 参考点 r=8, alpha=0.05 为 1.0",
            "right_axis": "score stage 单样本延迟 (ms, CUDA batch=1); 不含 CLIP 编码器前向",
            "left_frontier_size": len(left["pareto_frontier"]),
            "left_frontier": [
                {"rank": p["rank"], "alpha": p["alpha"], "cost": p["cost"], "q": p["q"], "p": p["p"]}
                for p in left["pareto_frontier"]
            ],
            "left_alphas_present": s4_alphas,
            "merged_latency_range_ms": [
                right["rank_decoupling"]["merged_latency_min_ms"],
                right["rank_decoupling"]["merged_latency_max_ms"],
            ],
            "unmerged_latency_range_ms": [
                right["rank_decoupling"]["unmerged_latency_min_ms"],
                right["rank_decoupling"]["unmerged_latency_max_ms"],
            ],
            "right_points": [
                {"label": p["label"], "latency_ms": p["latency_ms"],
                 "q": p["q"], "detection_rate": p["detection_rate"]}
                for p in right["points"]
            ],
            "honesty_notes": [
                "左图横轴是训练+校准合并预算, 不是实测 FLOPs 或训练秒数; 秩越大、alpha 越严, 预算越高。",
                "跨 alpha 比较 q 时要注意约束本身不同: alpha 越严, 漏放率天然越高; 左图同时给出 p 与 alpha 供核对。",
                "右图延迟是 score stage 微秒级测量, batch=1 有噪声; 结论应看合并/未合并的量级差, 而不是秩间微小排序。",
                "提示集成与少样本原型都没有单独的延迟测量: 前者离线平均模板后与余弦同构, 后者折叠成线性头, "
                "分别沿用 r0 余弦与 linear_probe 的实测延迟, 并在 JSON 中逐点标注。",
            ],
        },
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"图写入 {OUT_PNG}")
    print(f"汇总写入 {OUT_JSON}")
    if left["pareto_frontier"]:
        print("左图非支配前沿:")
        for p in left["pareto_frontier"]:
            print(f"  r={p['rank']} alpha={p['alpha']:g} cost={p['cost']:.3f} "
                  f"p={100*p['p']:.2f}% q={100*p['q']:.2f}%")
    print("右图合并延迟范围: "
          f"{right['rank_decoupling']['merged_latency_min_ms']:.4f}–"
          f"{right['rank_decoupling']['merged_latency_max_ms']:.4f} ms; "
          f"未合并 {right['rank_decoupling']['unmerged_latency_min_ms']:.4f}–"
          f"{right['rank_decoupling']['unmerged_latency_max_ms']:.4f} ms")


if __name__ == "__main__":
    main()
