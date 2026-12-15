"""S4 主运行: lambda 扫描 x alpha 校准 x 强基线对照 (hinge 代理 + 硬 max)。

流程 (docs/S4_数学模型.md §3.7/§5.4/§6):
1. 四分数据: train_proper / calib / val / test, 复用 S2 掩码。
2. 复现 S2 低秩 ERM r8 强基线 (lr=0.01, 无正则, val BCE 选模)。
3. lr 扫描 (pilot tau) -> tau 扫描 (val 两折交叉校准选 tau) -> 必要时重扫 lr。
4. 主实验: lambda 网格 x 3 seeds; 每个 (lambda, alpha) 在 calib 上重新校准, test 报
   realized p/q/p+q + 配文聚类 bootstrap CI; 逐组 AUC; 训练曲线与 Delta M。
5. 诚实版 lambda*(alpha) 用 val 选; test 版只作诊断展示。
6. 自适应诊断: d_rel/d_within/d_between, 率差配对 bootstrap, McNemar; 预注册判据照判。
7. 辅助: 秩敏感性 / rho 敏感性 / logistic 消融 / tau 敏感性; 全部标口径。

运行: .venv\\Scripts\\python.exe scripts\\run_s4_constrained.py
不修改任何既有 .py / configs / 实验记录.md; 只写本脚本声明的输出文件。
"""

from __future__ import annotations

import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calibration import calibrate_stratified
from src.constrained import (
    aggregate_groups,
    amplitude_factors,
    auc_binary,
    bootstrap_auc,
    bootstrap_pq,
    calibrated_report,
    delta_distance,
    merged_cost,
    oracle_group_thresholds,
    per_group_auc,
    real_group_rates,
    train_constrained,
)
from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold
from src.stats import bootstrap_accuracy, cluster_index, mcnemar
from src.training import score_clip, train_lowrank_bilinear

CONFIG = json.loads((ROOT / "configs" / "s4_constrained.json").read_text(encoding="utf-8"))
OUT_JSON = ROOT / CONFIG["output_json"]
OUT_ARRAYS = ROOT / CONFIG["output_arrays"]
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
N_GROUPS = CONFIG["n_groups"]
LEVEL = CONFIG["calibration_level"]
DELTA = float(CONFIG.get("calibration_delta", 0.05))
ALPHA_GRID = CONFIG["alpha_grid"]
ALPHA_MAIN = CONFIG["alpha_main"]
LAMBDA_GRID = CONFIG["lambda_grid"]
SEEDS = CONFIG["seeds"]
DEVICE = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def fmt_pct(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "nan"
    return f"{100.0 * value:.{digits}f}%"


def load_data() -> dict[str, Any]:
    start = time.time()
    train = build_clip_split("train")
    val = build_clip_split("val")
    test = build_clip_split("test")
    mask_path = ROOT / "data" / "splits" / "s2_calib_mask.npy"
    if CONFIG.get("use_s2_mask") and mask_path.exists():
        calib_mask = np.load(mask_path)
    else:
        from src.datasets import stratified_calib_mask

        calib_mask = stratified_calib_mask(train, CONFIG["calib_fraction"], CONFIG["calib_seed"], N_GROUPS)
    if len(calib_mask) != len(train["labels"]):
        raise ValueError("calib 掩码长度与 train 不一致")
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    # 零泄漏断言: train_proper 与 calib 的配文 (annotation.id) 与图像 (image_id) 都不相交。
    split_overlap = verify_disjoint_split(train_proper, calib)
    if split_overlap["caption_overlap"] != 0 or split_overlap["image_overlap"] != 0:
        raise AssertionError(f"截分泄漏, 拒绝开跑: {split_overlap}")
    per_group_true = [int(((calib["labels"]) & (calib["groups"] == g)).sum()) for g in range(N_GROUPS)]
    min_true = min(per_group_true)
    if LEVEL == "alpha":
        alpha_lower = 1.0 / (min_true + 1)
    elif LEVEL in ("alpha/G", "bonferroni"):
        alpha_lower = float(N_GROUPS) / (min_true + 1)
    elif LEVEL == "crc":
        # 可行下限: (1-alpha)^(n_min+1) >= delta/G, 即 alpha >= 1-(delta/G)^(1/(n_min+1))
        alpha_lower = 1.0 - (DELTA / N_GROUPS) ** (1.0 / (min_true + 1))
    else:
        raise ValueError(f"未知 calibration_level: {LEVEL}")
    data = {
        "train_proper": train_proper,
        "calib": calib,
        "val": val,
        "test": test,
        "calib_mask": calib_mask,
        "split_overlap": split_overlap,
        "split_sizes": {
            "train_proper": int(len(train_proper["labels"])),
            "calib": int(len(calib["labels"])),
            "select_val": int(len(val["labels"])),
            "test": int(len(test["labels"])),
            "test_unique_captions": int(len(np.unique(test["ids"]))),
        },
        "calib_per_group_true": per_group_true,
        "alpha_lower_bound": float(alpha_lower),
        "load_seconds": time.time() - start,
    }
    print(
        f"数据: train_proper={data['split_sizes']['train_proper']} calib={data['split_sizes']['calib']} "
        f"val={data['split_sizes']['select_val']} test={data['split_sizes']['test']} "
        f"test唯一配文={data['split_sizes']['test_unique_captions']}",
        flush=True,
    )
    print(
        f"calib 每组真配对={per_group_true} level={LEVEL} delta={DELTA} "
        f"alpha下限={fmt_pct(alpha_lower, 3)} 耗时={data['load_seconds']:.1f}s",
        flush=True,
    )
    print(
        f"零泄漏校验: caption_overlap={split_overlap['caption_overlap']} "
        f"image_overlap={split_overlap['image_overlap']} is_disjoint={split_overlap['is_disjoint']}",
        flush=True,
    )
    return data


def cosine_scores(clip: dict[str, np.ndarray]) -> np.ndarray:
    return (clip["image_features"] * clip["text_features"]).sum(-1).astype(np.float32)


def caption_split(ids: np.ndarray, seed: int = 0, fraction: float = 0.5) -> np.ndarray:
    """按配文 (annotation.id) 整簇分成两折; 同一条配文的两条配对必在同一折。"""
    unique = np.unique(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique))
    take = int(round(len(unique) * fraction))
    chosen = set(unique[perm[:take]].tolist())
    return np.array([item in chosen for item in ids], dtype=bool)


def val_crossfit_report(
    val_scores: np.ndarray,
    val: dict[str, np.ndarray],
    alpha_grid: list[float],
    delta: float = DELTA,
) -> dict[str, Any]:
    """val 两折交叉校准: 一折 calib 定阈, 另一折评估; 两端平均。只用于选 tau/lambda。"""
    labels = np.asarray(val["labels"]).astype(bool)
    groups = np.asarray(val["groups"])
    ids = np.asarray(val["ids"])
    fold = caption_split(ids, seed=0)
    out: dict[str, Any] = {}
    for alpha in alpha_grid:
        rows = []
        for cal_mask, ev_mask in ((fold, ~fold), (~fold, fold)):
            thr, _ = calibrate_stratified(
                val_scores[cal_mask], labels[cal_mask], groups[cal_mask], alpha, N_GROUPS,
                level=LEVEL, delta=delta,
            )
            rr = real_group_rates(val_scores[ev_mask], labels[ev_mask], groups[ev_mask], thr, N_GROUPS)
            rows.append(rr)
        p = float(np.mean([r["worst_group_fpr"] for r in rows]))
        q = float(np.mean([r["worst_group_fnr"] for r in rows]))
        out[f"alpha={alpha}"] = {
            "p": p,
            "q": q,
            "p_plus_q": p + q,
            "folds": [
                {"p": float(r["worst_group_fpr"]), "q": float(r["worst_group_fnr"])} for r in rows
            ],
        }
    return out


def score_stats(scores: dict[str, np.ndarray]) -> dict[str, Any]:
    out = {}
    for split, arr in scores.items():
        arr = np.asarray(arr)
        out[split] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return out


def evaluate_scores(
    scores: dict[str, np.ndarray],
    data: dict[str, Any],
    tag: str,
    n_boot_pq: int | None = None,
    n_boot_auc: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """给一个冻结打分器算 alpha 全表的校准/报数、AUC、val 选模量。"""
    n_boot_pq = CONFIG["n_boot_pq"] if n_boot_pq is None else n_boot_pq
    n_boot_auc = CONFIG["n_boot_auc"] if n_boot_auc is None else n_boot_auc
    calib, test, val = data["calib"], data["test"], data["val"]
    labels_c = np.asarray(calib["labels"]).astype(bool)
    groups_c = np.asarray(calib["groups"])
    labels_t = np.asarray(test["labels"]).astype(bool)
    groups_t = np.asarray(test["groups"])
    tag_seed = zlib.crc32(tag.encode("utf-8"))
    reports: dict[str, Any] = {}
    for idx, alpha in enumerate(ALPHA_GRID):
        base = calibrated_report(
            scores["calib"], labels_c, groups_c, scores["test"], labels_t, groups_t,
            alpha, N_GROUPS, LEVEL, delta=DELTA,
        )
        boot = bootstrap_pq(
            scores["calib"], labels_c, groups_c, calib["ids"],
            scores["test"], labels_t, groups_t, test["ids"],
            alpha, N_GROUPS, LEVEL, delta=DELTA, n_boot=n_boot_pq, seed=1009 + idx * 131 + tag_seed % 997,
        )
        base["bootstrap"] = boot["bootstrap"]
        reports[f"alpha={alpha}"] = base
    auc = per_group_auc(scores["test"], labels_t, groups_t, N_GROUPS)
    g0_mask = groups_t == 0
    g0_ids = np.asarray(test["ids"])[g0_mask]
    g0_ci = bootstrap_auc(
        np.asarray(scores["test"])[g0_mask], labels_t[g0_mask], g0_ids,
        n_boot=n_boot_auc, seed=4241 + zlib.crc32(tag.encode("utf-8")) % 1009,
    )
    val_cross = val_crossfit_report(scores["val"], val, ALPHA_GRID)
    summary = {
        "tag": tag,
        "reports": reports,
        "per_group_auc": auc,
        "g0_auc": float(auc["0"]["auc"]),
        "g0_auc_ci95": g0_ci["ci95"],
        "val_crossfit": val_cross,
        "score_stats": score_stats(scores),
    }
    if verbose:
        q50 = reports["alpha=0.05"]
        print(
            f"[{tag}] g0AUC={summary['g0_auc']:.4f} "
            f"a5%: p={fmt_pct(q50['p'])} q={fmt_pct(q50['q'])} p+q={fmt_pct(q50['p_plus_q'])} "
            f"CI[p+q]={fmt_pct(q50['bootstrap']['p_plus_q_ci95'][0])}..{fmt_pct(q50['bootstrap']['p_plus_q_ci95'][1])}",
            flush=True,
        )
    return summary


def evaluate_scorer(
    scorer: torch.nn.Module,
    data: dict[str, Any],
    tag: str,
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scores = {
        "val": score_clip(scorer, data["val"], DEVICE),
        "calib": score_clip(scorer, data["calib"], DEVICE),
        "test": score_clip(scorer, data["test"], DEVICE),
    }
    summary = evaluate_scores(scores, data, tag, verbose=verbose)
    return scores, summary


# ---------------------------------------------------------------------------
# 强基线
# ---------------------------------------------------------------------------


def _baseline_variant_summary(name: str, spec: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """把同一基线版本的 3–4 个种子聚合成 alpha 表 (含合并成本)。"""
    alphas = {}
    for alpha in ALPHA_GRID:
        key = f"alpha={alpha}"
        ps = [r["reports"][key]["p"] for r in runs]
        qs = [r["reports"][key]["q"] for r in runs]
        sums = [r["reports"][key]["p_plus_q"] for r in runs]
        alphas[key] = {
            "p_mean": float(np.mean(ps)),
            "q_mean": float(np.mean(qs)),
            "p_plus_q_mean": float(np.mean(sums)),
            "p_std": float(np.std(ps)),
            "q_std": float(np.std(qs)),
            "n_seeds": len(runs),
            "merged_cost": float(
                merged_cost(spec["rank"], alpha, n_groups=N_GROUPS, delta=DELTA)["total_cost"]
            ),
            "merged_cost_detail": merged_cost(spec["rank"], alpha, n_groups=N_GROUPS, delta=DELTA),
        }
    return {
        "name": name,
        "rank": int(spec["rank"]),
        "lr": float(spec["lr"]),
        "reg_type": spec["reg_type"],
        "reg_weight": float(spec["reg_weight"]),
        "select_metric": spec["select_metric"],
        "select_alpha": float(spec.get("select_alpha", 0.05)),
        "use_logit_head": bool(spec["use_logit_head"]),
        "seeds": [int(s) for s in spec["seeds"]],
        "run_tags": [r["tag"] for r in runs],
        "g0_auc_mean": float(np.mean([r["g0_auc"] for r in runs])),
        "g0_auc_per_seed": [{"seed": r["seed"], "g0_auc": r["g0_auc"]} for r in runs],
        "alpha_summary": alphas,
        "note": spec.get("note", ""),
    }


def run_baselines(data: dict[str, Any]) -> dict[str, Any]:
    """复现两个低秩普通训练基线, 并按时髦口径统一报数。

    - ``lowrank_erm_r8_with_head``: 带独立标量校准头 (use_logit_head=True) +
      val 最坏组漏放率选模, 本次新修复后的强基线;
    - ``lowrank_erm_r8_legacy``: 无校准头 (use_logit_head=False) + val BCE 选模,
      便于与 12 月 11 日旧报告纵向对照。
    两个版本都只做普通 ERM, 不做约束替代损失训练。
    """
    out: dict[str, Any] = {"variants": {}, "runs": [], "scores": {}, "deltas": {}}
    for spec in CONFIG["baselines"]:
        name = spec["name"]
        variant_runs = []
        for seed in spec["seeds"]:
            start = time.time()
            scorer, best_val = train_lowrank_bilinear(
                data["train_proper"], data["val"], spec["rank"], spec["lr"], seed, DEVICE,
                batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"],
                patience=CONFIG["patience"], reg_type=spec["reg_type"],
                reg_weight=spec["reg_weight"], select_metric=spec["select_metric"],
                select_alpha=float(spec.get("select_alpha", 0.05)),
                use_logit_head=bool(spec["use_logit_head"]),
            )
            tag = f"{name}_seed{seed}"
            scores, summary = evaluate_scorer(scorer, data, tag)
            summary["seed"] = int(seed)
            summary["baseline_name"] = name
            summary["best_val_loss"] = float(best_val)
            summary["train_seconds"] = time.time() - start
            out["runs"].append(summary)
            variant_runs.append(summary)
            out["scores"][tag] = scores
            out["deltas"][tag] = scorer.delta_matrix().detach().cpu().numpy().astype(np.float32)
            print(
                f"[{tag}] g0AUC={summary['g0_auc']:.4f} "
                f"a5%: p={fmt_pct(summary['reports']['alpha=0.05']['p'])} "
                f"q={fmt_pct(summary['reports']['alpha=0.05']['q'])} "
                f"done in {summary['train_seconds']:.1f}s",
                flush=True,
            )
        out["variants"][name] = _baseline_variant_summary(name, spec, variant_runs)
        v = out["variants"][name]["alpha_summary"]["alpha=0.05"]
        print(
            f"[{name}] 跨 {len(variant_runs)} seeds: a5% p={fmt_pct(v['p_mean'])} "
            f"q={fmt_pct(v['q_mean'])} p+q={fmt_pct(v['p_plus_q_mean'])} "
            f"g0AUC={out['variants'][name]['g0_auc_mean']:.4f}",
            flush=True,
        )
    # 历史 S2 参考点 (只读既有 json, 不重算; 口径以它自己的 calibration_level 为准)
    s2_path = ROOT / "data" / "results" / "s2_calibration.json"
    if s2_path.exists():
        s2 = json.loads(s2_path.read_text(encoding="utf-8"))
        rows = []
        for row in s2.get("models", {}).get("lowrank_erm_r8", []):
            rows.append(
                {
                    "alpha": row["nominal_alpha"],
                    "threshold": row["stratified"]["threshold"],
                    "p": row["stratified"]["worst_group_fpr"],
                    "q": row["stratified"]["worst_group_fnr"],
                    "p_plus_q": row["stratified"]["worst_group_fpr"] + row["stratified"]["worst_group_fnr"],
                }
            )
        out["s2_reference"] = {"calibration_level": s2.get("calibration_level"), "rows": rows}
    return out


# ---------------------------------------------------------------------------
# lr / tau 扫描
# ---------------------------------------------------------------------------


def lr_scan(data: dict[str, Any], tau: float) -> dict[str, Any]:
    rows = []
    for lr in CONFIG["learning_rate_candidates"]:
        for seed in SEEDS:
            start = time.time()
            run = train_constrained(
                data["train_proper"], data["val"], CONFIG["rank"], CONFIG["lr_scan_lambda"], lr, seed, DEVICE,
                tau=tau, rho=CONFIG["rho"], reg_type=CONFIG["reg_type"],
                surrogate=CONFIG["surrogate"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
                batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
                init_t=CONFIG["init_t"], n_groups=N_GROUPS,
            )
            val_scores = score_clip(run.scorer, data["val"], DEVICE)
            cross = val_crossfit_report(val_scores, data["val"], ALPHA_GRID)
            rows.append(
                {
                    "lr": lr,
                    "seed": seed,
                    "best_val_loss": float(run.best_val_loss),
                    "best_epoch": int(run.best_epoch),
                    "epochs_run": int(run.epochs_run),
                    "early_stopped": bool(run.early_stopped),
                    "train_t": float(run.train_t),
                    "val_crossfit": cross,
                    "train_seconds": time.time() - start,
                }
            )
            print(
                f"[lr_scan] lr={lr} seed={seed} best_epoch={run.best_epoch}/{run.epochs_run} "
                f"val_loss={run.best_val_loss:.6f} t={run.train_t:.4f}",
                flush=True,
            )
    means = {}
    for lr in CONFIG["learning_rate_candidates"]:
        vals = [r["best_val_loss"] for r in rows if r["lr"] == lr]
        means[str(lr)] = float(np.mean(vals)) if vals else float("inf")
    best_lr = min(CONFIG["learning_rate_candidates"], key=lambda x: means[str(x)])
    return {"tau": tau, "rows": rows, "mean_best_val_loss": means, "selected_lr": best_lr}


def tau_scan(data: dict[str, Any], lr: float) -> dict[str, Any]:
    rows = []
    for tau in CONFIG["tau_grid"]:
        start = time.time()
        run = train_constrained(
            data["train_proper"], data["val"], CONFIG["rank"], CONFIG["lr_scan_lambda"], lr, SEEDS[0], DEVICE,
            tau=tau, rho=CONFIG["rho"], reg_type=CONFIG["reg_type"],
            surrogate=CONFIG["surrogate"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
            batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
            init_t=CONFIG["init_t"], n_groups=N_GROUPS,
        )
        val_scores = score_clip(run.scorer, data["val"], DEVICE)
        cross = val_crossfit_report(val_scores, data["val"], ALPHA_GRID)
        amp = amplitude_factors(val_scores, data["val"]["labels"], data["val"]["groups"], run.train_t, tau,
                                CONFIG["surrogate"], N_GROUPS)
        test_rep = {}
        calib_scores = score_clip(run.scorer, data["calib"], DEVICE)
        test_scores = score_clip(run.scorer, data["test"], DEVICE)
        for alpha in ALPHA_GRID:
            test_rep[f"alpha={alpha}"] = calibrated_report(
                calib_scores, data["calib"]["labels"], data["calib"]["groups"],
                test_scores, data["test"]["labels"], data["test"]["groups"],
                alpha, N_GROUPS, LEVEL, delta=DELTA,
            )
        row = {
            "tau": float(tau),
            "best_val_loss": float(run.best_val_loss),
            "best_epoch": int(run.best_epoch),
            "epochs_run": int(run.epochs_run),
            "early_stopped": bool(run.early_stopped),
            "train_t": float(run.train_t),
            "val_crossfit": cross,
            "amplification": amp,
            "test_only_for_reporting": test_rep,
            "train_seconds": time.time() - start,
        }
        rows.append(row)
        feasible = all(
            cross[f"alpha={a}"]["p"] <= a for a in CONFIG["tau_required_alpha"]
        ) and (not np.isfinite(amp["A_FPR"]) or amp["A_FPR"] <= CONFIG["tau_max_amplification"])
        row["val_feasible"] = bool(feasible)
        print(
            f"[tau_scan] tau={tau:.6f} feasible={feasible} A_FPR={amp['A_FPR']:.2f} "
            f"val p/q@5%={fmt_pct(cross['alpha=0.05']['p'])}/{fmt_pct(cross['alpha=0.05']['q'])} "
            f"test p/q@5%={fmt_pct(test_rep['alpha=0.05']['p'])}/{fmt_pct(test_rep['alpha=0.05']['q'])}",
            flush=True,
        )
    feasible_rows = [r for r in rows if r.get("val_feasible")]
    pool = feasible_rows if feasible_rows else rows
    mean_q = {
        str(r["tau"]): float(np.mean([r["val_crossfit"][f"alpha={a}"]["q"] for a in ALPHA_MAIN]))
        for r in pool
    }
    tau_star = min(pool, key=lambda r: (mean_q[str(r["tau"])], r["tau"]))["tau"]
    return {
        "lr": lr,
        "rows": rows,
        "selection_pool": "val_feasible" if feasible_rows else "all_fallback",
        "mean_val_q_main": mean_q,
        "selected_tau": float(tau_star),
    }


# ---------------------------------------------------------------------------
# 主 lambda 扫描
# ---------------------------------------------------------------------------


def run_main_grid(data: dict[str, Any], lr: float, tau: float) -> dict[str, Any]:
    runs = []
    scores_store: dict[str, dict[str, np.ndarray]] = {}
    deltas: dict[str, np.ndarray] = {}
    for lam in LAMBDA_GRID:
        for seed in SEEDS:
            start = time.time()
            run = train_constrained(
                data["train_proper"], data["val"], CONFIG["rank"], lam, lr, seed, DEVICE,
                tau=tau, rho=CONFIG["rho"], reg_type=CONFIG["reg_type"],
                surrogate=CONFIG["surrogate"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
                batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
                init_t=CONFIG["init_t"], n_groups=N_GROUPS,
            )
            tag = f"lam{lam:g}_seed{seed}"
            scores, summary = evaluate_scorer(run.scorer, data, tag)
            policy = real_group_rates(
                scores["val"], data["val"]["labels"], data["val"]["groups"], run.train_t, N_GROUPS
            )
            summary.update(
                {
                    "lambda": float(lam),
                    "seed": int(seed),
                    "rank": int(CONFIG["rank"]),
                    "rho": float(CONFIG["rho"]),
                    "tau": float(tau),
                    "lr": float(lr),
                    "surrogate": CONFIG["surrogate"],
                    "aggregation": CONFIG["aggregation"],
                    "best_val_loss": float(run.best_val_loss),
                    "best_epoch": int(run.best_epoch),
                    "epochs_run": int(run.epochs_run),
                    "early_stopped": bool(run.early_stopped),
                    "train_t": float(run.train_t),
                    "policy_rates_val": {
                        "p": policy["worst_group_fpr"],
                        "q": policy["worst_group_fnr"],
                        "p_plus_q": policy["worst_group_fpr"] + policy["worst_group_fnr"],
                    },
                    "curves": run.curves,
                    "train_seconds": time.time() - start,
                }
            )
            runs.append(summary)
            scores_store[tag] = scores
            deltas[tag] = run.scorer.delta_matrix().detach().cpu().numpy().astype(np.float32)
            print(
                f"[main] lam={lam} seed={seed} ep={run.best_epoch}/{run.epochs_run} "
                f"t={run.train_t:.4f} g0AUC={summary['g0_auc']:.4f}",
                flush=True,
            )
    return {"runs": runs, "scores": scores_store, "deltas": deltas}


# ---------------------------------------------------------------------------
# lambda*(alpha) 与预注册判据
# ---------------------------------------------------------------------------


def aggregate_by_lambda(runs: list[dict[str, Any]], key: str) -> dict[float, dict[str, Any]]:
    """把 runs 按 lambda 聚合; key='val_crossfit' 或 'reports'。"""
    out: dict[float, dict[str, Any]] = {}
    for lam in LAMBDA_GRID:
        subset = [r for r in runs if r["lambda"] == lam]
        if not subset:
            continue
        agg = {}
        for alpha in ALPHA_GRID:
            ps = [r[key][f"alpha={alpha}"]["p"] for r in subset]
            qs = [r[key][f"alpha={alpha}"]["q"] for r in subset]
            agg[f"alpha={alpha}"] = {
                "mean_p": float(np.mean(ps)),
                "mean_q": float(np.mean(qs)),
                "sd_p": float(np.std(ps)),
                "sd_q": float(np.std(qs)),
                "n": len(subset),
            }
        out[lam] = agg
    return out


def choose_lambda_star(agg: dict[float, dict[str, Any]], alpha: float) -> dict[str, Any]:
    candidates = []
    for lam, rows in agg.items():
        row = rows[f"alpha={alpha}"]
        if row["mean_p"] <= alpha + 1e-12:
            candidates.append((row["mean_q"], lam, row))
    if not candidates:
        fallback = min(
            ((rows[f"alpha={alpha}"]["mean_q"], lam, rows[f"alpha={alpha}"]) for lam, rows in agg.items()),
            key=lambda x: x[0],
        )
        return {"lambda": float(fallback[1]), "feasible": False,
                "mean_p": float(fallback[2]["mean_p"]), "mean_q": float(fallback[2]["mean_q"])}
    best = min(candidates, key=lambda x: (x[0], x[1]))
    return {"lambda": float(best[1]), "feasible": True,
            "mean_p": float(best[2]["mean_p"]), "mean_q": float(best[2]["mean_q"])}


def choose_seed_for_lambda(runs: list[dict[str, Any]], lam: float, alpha: float) -> int:
    subset = [r for r in runs if r["lambda"] == lam]
    feasible = [r for r in subset if r["val_crossfit"][f"alpha={alpha}"]["p"] <= alpha + 1e-12]
    pool = feasible if feasible else subset
    best = min(pool, key=lambda r: r["val_crossfit"][f"alpha={alpha}"]["q"])
    return int(best["seed"])


def delta_within_between(
    runs: list[dict[str, Any]], deltas: dict[str, np.ndarray], n_boot: int = 1000
) -> dict[str, Any]:
    """d_within(lam) 与 d_between(lam_i, lam_j) 的中位数 + 种子 bootstrap CI。

    先算一次全部 run 两两的 d_rel 矩阵, bootstrap 只在该矩阵上索引;
    不在每次重采样里重算 512x512 矩阵距离 (否则 405k 次范数会慢到不可用)。
    """
    entries: list[tuple[float, int, np.ndarray]] = []
    by_lam: dict[float, list[int]] = {}
    for r in runs:
        lam = float(r["lambda"])
        seed = int(r["seed"])
        entries.append((lam, seed, deltas[f"lam{lam:g}_seed{seed}"]))
        by_lam.setdefault(lam, []).append(len(entries) - 1)
    n = len(entries)
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = delta_distance(entries[i][2], entries[j][2])
            dist[i, j] = dist[j, i] = d

    within: dict[str, Any] = {}
    for lam, idxs in by_lam.items():
        ds = [float(dist[idxs[a], idxs[b]]) for a in range(len(idxs)) for b in range(a + 1, len(idxs))]
        within[f"{lam:g}"] = {"median": float(np.median(ds)) if ds else float("nan"), "all": ds}
    lambdas = sorted(by_lam)
    between: dict[str, Any] = {}
    matrix = np.zeros((len(lambdas), len(lambdas)))
    for i, a in enumerate(lambdas):
        for j, b in enumerate(lambdas):
            if j <= i:
                continue
            ds = [float(dist[ia, ib]) for ia in by_lam[a] for ib in by_lam[b]]
            med = float(np.median(ds)) if ds else float("nan")
            between[f"{a:g}|{b:g}"] = {"median": med, "all": ds}
            matrix[i, j] = matrix[j, i] = med

    rng = np.random.default_rng(20261202)
    within_ci: dict[str, list[float]] = {}
    for lam, idxs in by_lam.items():
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(idxs, size=len(idxs), replace=True)
            ds = [float(dist[pick[a], pick[b]]) for a in range(len(pick)) for b in range(a + 1, len(pick))]
            boots.append(np.median(ds) if ds else 0.0)
        within_ci[f"{lam:g}"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    between_ci: dict[str, list[float]] = {}
    for i, a in enumerate(lambdas):
        for b in lambdas[i + 1 :]:
            boots = []
            for _ in range(n_boot):
                pa = rng.choice(by_lam[a], size=len(by_lam[a]), replace=True)
                pb = rng.choice(by_lam[b], size=len(by_lam[b]), replace=True)
                ds = dist[np.ix_(pa, pb)].ravel()
                boots.append(float(np.median(ds)))
            between_ci[f"{a:g}|{b:g}"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return {
        "within": within,
        "within_ci95": within_ci,
        "between": between,
        "between_ci95": between_ci,
        "lambdas": [float(x) for x in lambdas],
        "median_distance_matrix": matrix.tolist(),
    }


def compare_models(
    scores_a: dict[str, np.ndarray],
    scores_b: dict[str, np.ndarray],
    data: dict[str, Any],
    alpha: float,
    label_a: str,
    label_b: str,
    n_boot: int = 500,
) -> dict[str, Any]:
    """A vs B 在同一 alpha、同一 calib 校准下的差值 + McNemar; q 越低越好。"""
    from src.constrained import paired_cluster_bootstrap_difference

    diff = paired_cluster_bootstrap_difference(
        scores_a["calib"], scores_b["calib"],
        data["calib"]["labels"], data["calib"]["groups"], data["calib"]["ids"],
        scores_a["test"], scores_b["test"],
        data["test"]["labels"], data["test"]["groups"], data["test"]["ids"],
        alpha, N_GROUPS, LEVEL, delta=DELTA, n_boot=n_boot, seed=7001 + int(alpha * 1e6),
    )
    thr_a, _ = calibrate_stratified(
        scores_a["calib"], data["calib"]["labels"], data["calib"]["groups"], alpha, N_GROUPS,
        level=LEVEL, delta=DELTA,
    )
    thr_b, _ = calibrate_stratified(
        scores_b["calib"], data["calib"]["labels"], data["calib"]["groups"], alpha, N_GROUPS,
        level=LEVEL, delta=DELTA,
    )
    labels_t = np.asarray(data["test"]["labels"]).astype(bool)
    correct_a = (np.asarray(scores_a["test"]) > thr_a) == labels_t
    correct_b = (np.asarray(scores_b["test"]) > thr_b) == labels_t
    mc = mcnemar(correct_a, correct_b)
    diff["mcnemar"] = mc
    diff["labels"] = {"a": label_a, "b": label_b, "better_is_lower_q": True}
    return diff


def summarize_criteria(
    data: dict[str, Any],
    main: dict[str, Any],
    lr_info: dict[str, Any],
    tau_info: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    runs = main["runs"]
    agg_val = aggregate_by_lambda(runs, "val_crossfit")
    agg_test = aggregate_by_lambda(runs, "reports")
    lambda_star_val = {f"alpha={a}": choose_lambda_star(agg_val, a) for a in ALPHA_GRID}
    lambda_star_test = {f"alpha={a}": choose_lambda_star(agg_test, a) for a in ALPHA_GRID}

    # 判据 1: 分离存在性
    separation_hits = []
    for r in runs:
        for alpha in ALPHA_GRID:
            rep = r["reports"][f"alpha={alpha}"]
            boot = rep["bootstrap"]
            if rep["p_plus_q"] < 1.0 and boot["p_plus_q_ci95"][1] < 1.0:
                separation_hits.append(
                    {
                        "lambda": r["lambda"], "seed": r["seed"], "alpha": alpha,
                        "p": rep["p"], "q": rep["q"], "p_plus_q": rep["p_plus_q"],
                        "ci95": boot["p_plus_q_ci95"], "p_le_alpha": rep["p"] <= alpha,
                    }
                )
    # 判据 2: 自适应/模型变化
    lam_star_values = sorted({v["lambda"] for v in lambda_star_val.values()})
    delta = delta_within_between(runs, main["deltas"])
    between_ci = delta["between_ci95"]
    within_ci = delta["within_ci95"]
    distance_adaptive = False
    distance_examples = []
    for i, a in enumerate(lam_star_values):
        for b in lam_star_values[i + 1 :]:
            key = f"{a:g}|{b:g}"
            if key in between_ci:
                lo = between_ci[key][0]
                noise_hi = max(within_ci[f"{a:g}"][1], within_ci[f"{b:g}"][1])
                ok = lo > noise_hi
                distance_adaptive = distance_adaptive or ok
                distance_examples.append({"pair": key, "between_ci": between_ci[key],
                                          "within_noise_upper": float(noise_hi), "above_noise": bool(ok)})
    # 判据 2b: 选模 vs 固定 lambda=1.2 的率差
    fixed_lambda = 1.2 if 1.2 in LAMBDA_GRID else LAMBDA_GRID[len(LAMBDA_GRID) // 2]
    rate_adaptive = False
    rate_examples = []
    for alpha in ALPHA_GRID:
        sel = lambda_star_val[f"alpha={alpha}"]
        lam = sel["lambda"]
        seed = choose_seed_for_lambda(runs, lam, alpha)
        tag_sel = f"lam{lam:g}_seed{seed}"
        tag_fixed = f"lam{fixed_lambda:g}_seed{seed}"
        if tag_sel == tag_fixed:
            continue
        cmp = compare_models(main["scores"][tag_sel], main["scores"][tag_fixed], data, alpha,
                             tag_sel, tag_fixed, n_boot=CONFIG["n_boot_compare"])
        diff_q = cmp["q_difference_a_minus_b"]
        # 判据 2b 说的是 q 显著更低; McNemar 是准确率口径的配对检验, 只有 q 差值方向也为负时
        # 才把它当作"按 alpha 选模更好"的补充证据, 避免准确率与约束口径方向相反时误判。
        better = diff_q["ci95"][1] < 0 or (
            diff_q["point"] < 0
            and cmp["mcnemar"]["p_value"] < 0.05
            and cmp["mcnemar"]["b"] > cmp["mcnemar"]["c"]
        )
        rate_adaptive = rate_adaptive or better
        rate_examples.append({"alpha": alpha, "lambda_star": lam, "seed": seed,
                              "q_diff": diff_q["point"], "q_diff_ci95": diff_q["ci95"],
                              "mcnemar": cmp["mcnemar"], "better_than_fixed": bool(better)})
    # 判据 2c / 3: p(lambda) 趋势 (用训练 t 处的真实 val p, 不用重校准的 p)
    mean_policy_p = []
    mean_policy_q = []
    for lam in LAMBDA_GRID:
        subset = [r for r in runs if r["lambda"] == lam]
        mean_policy_p.append(float(np.mean([r["policy_rates_val"]["p"] for r in subset])))
        mean_policy_q.append(float(np.mean([r["policy_rates_val"]["q"] for r in subset])))
    rho_p, pval_p = sstats.spearmanr(LAMBDA_GRID, mean_policy_p)
    monotone_pairs = int(sum(mean_policy_p[i + 1] <= mean_policy_p[i] + 1e-9 for i in range(len(mean_policy_p) - 1)))
    p_lambda_monotone = bool((np.isfinite(rho_p) and rho_p < -0.5) or monotone_pairs >= len(mean_policy_p) - 3)
    # 判据 3: 优化可信性
    early_all = all(r["early_stopped"] for r in runs)
    seeds_ok = len(SEEDS) >= 3
    lr_ok = lr_info.get("selected_lr") is not None
    criterion3 = bool(early_all and seeds_ok and lr_ok and p_lambda_monotone)
    criterion1 = len(separation_hits) > 0
    criterion2 = bool(distance_adaptive or rate_adaptive)
    decision = (
        "判据 3 满足且判据 1/2 至少一条成立: 非平凡解/自适应有证据"
        if criterion3 and (criterion1 or criterion2)
        else "判据 3 满足而判据 1、2 均不成立: 按退路改口径为工作特性曲线"
        if criterion3
        else "判据 3 不满足: 先补优化, 不许下阴性结论"
    )
    # 选定 lambda 的 test 表 (诚实版由 val 选)
    selected_test = {}
    for alpha in ALPHA_GRID:
        sel = lambda_star_val[f"alpha={alpha}"]
        lam = sel["lambda"]
        subset = [r for r in runs if r["lambda"] == lam]
        ps = [r["reports"][f"alpha={alpha}"]["p"] for r in subset]
        qs = [r["reports"][f"alpha={alpha}"]["q"] for r in subset]
        sums = [r["reports"][f"alpha={alpha}"]["p_plus_q"] for r in subset]
        selected_test[f"alpha={alpha}"] = {
            "lambda": lam,
            "mean_p": float(np.mean(ps)),
            "mean_q": float(np.mean(qs)),
            "mean_p_plus_q": float(np.mean(sums)),
            "sd_p": float(np.std(ps)),
            "sd_q": float(np.std(qs)),
            "per_seed": [{"seed": r["seed"], "p": r["reports"][f"alpha={alpha}"]["p"],
                          "q": r["reports"][f"alpha={alpha}"]["q"],
                          "p_plus_q": r["reports"][f"alpha={alpha}"]["p_plus_q"]} for r in subset],
        }
    return {
        "lambda_star_val": lambda_star_val,
        "lambda_star_test_diagnostic": lambda_star_test,
        "selected_test": selected_test,
        "separation_hits": separation_hits,
        "criterion1_separation": bool(criterion1),
        "criterion2_adaptivity": bool(criterion2),
        "criterion2_components": {
            "distance_adaptive": bool(distance_adaptive),
            "distance_examples": distance_examples,
            "rate_adaptive": bool(rate_adaptive),
            "rate_examples": rate_examples,
            "p_lambda_monotone": p_lambda_monotone,
            "spearman_p_vs_lambda": {"rho": float(rho_p) if np.isfinite(rho_p) else None,
                                     "p_value": float(pval_p) if np.isfinite(pval_p) else None},
            "monotone_adjacent_pairs": monotone_pairs,
        },
        "criterion3_optimization_credibility": bool(criterion3),
        "criterion3_components": {
            "all_early_stopped": bool(early_all),
            "n_seeds": len(SEEDS),
            "lr_scan": lr_info.get("selected_lr"),
            "p_lambda_monotone": p_lambda_monotone,
        },
        "decision": decision,
        "delta_m": delta,
    }


# ---------------------------------------------------------------------------
# 辅助实验: logistic 消融 / rank / rho 敏感性
# ---------------------------------------------------------------------------


def run_small_sensitivity(
    data: dict[str, Any], lr: float, tau: float, rank_lambda: float
) -> dict[str, Any]:
    """辅助实验: logistic 消融 / 秩敏感性 (4 秩 × 3 seeds) / rho 敏感性。

    秩敏感性固定 val 规则选出的 lambda 与 lr/tau, 每个秩跑 3 个种子, 为
    「训练+校准合并预算 vs 最坏组漏放率」帕累托前沿提供完整数据点。
    """
    out: dict[str, Any] = {
        "logistic_ablation": [],
        "rank_sensitivity": {},
        "rho_sensitivity": [],
        "rank_sensitivity_seeds": [int(s) for s in CONFIG["rank_sensitivity_seeds"]],
        "rank_sensitivity_lambda": float(rank_lambda),
        "rank_sensitivity_lr": float(lr),
        "rank_sensitivity_tau": float(tau),
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
    }
    scores_out: dict[str, np.ndarray] = {}
    # logistic 消融: 主 tau 与默认 tau 各一, lambda=1.2, seed=0
    for log_tau, label in ((tau, f"tau={tau:.6g}"), (CONFIG["tau_grid"][0], "tau=0.05*std")):
        run = train_constrained(
            data["train_proper"], data["val"], CONFIG["rank"], 1.2, lr, SEEDS[0], DEVICE,
            tau=log_tau, rho=0.0, reg_type=CONFIG["reg_type"],
            surrogate=CONFIG["surrogate_ablation"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
            batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
            init_t=CONFIG["init_t"], n_groups=N_GROUPS,
        )
        tag = f"logistic_{label}_lam1.2_seed0"
        scores, summary = evaluate_scorer(run.scorer, data, tag, verbose=False)
        out["logistic_ablation"].append(
            {"label": label, "tau": float(log_tau), "best_epoch": int(run.best_epoch),
             "epochs_run": int(run.epochs_run), "early_stopped": bool(run.early_stopped),
             "g0_auc": summary["g0_auc"],
             "alpha=0.05": {"p": summary["reports"]["alpha=0.05"]["p"],
                            "q": summary["reports"]["alpha=0.05"]["q"],
                            "p_plus_q": summary["reports"]["alpha=0.05"]["p_plus_q"]}}
        )
        print(f"[logistic] {label} g0AUC={summary['g0_auc']:.4f} "
              f"p+q@5%={fmt_pct(summary['reports']['alpha=0.05']['p_plus_q'])}", flush=True)

    # rank 敏感性: 逐秩扫 lr 后, 4 秩 x 3 seeds
    rank_block, rank_scores = _score_rank_block(data, rank_lambda, tau)
    out["rank_sensitivity"] = rank_block
    scores_out.update(rank_scores)

    # rho 敏感性: 1 seed, lambda=1.2
    for rho in CONFIG["rho_sensitivity"]:
        if rho == 0.0:
            continue
        run = train_constrained(
            data["train_proper"], data["val"], CONFIG["rank"], 1.2, lr, SEEDS[0], DEVICE,
            tau=tau, rho=rho, reg_type=CONFIG["reg_type"],
            surrogate=CONFIG["surrogate"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
            batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
            init_t=CONFIG["init_t"], n_groups=N_GROUPS,
        )
        tag = f"rho{rho}_lam1.2_seed0"
        scores, summary = evaluate_scorer(run.scorer, data, tag, verbose=False)
        out["rho_sensitivity"].append(
            {"rho": rho, "g0_auc": summary["g0_auc"], "best_epoch": int(run.best_epoch),
             "alpha=0.05": {"p": summary["reports"]["alpha=0.05"]["p"],
                            "q": summary["reports"]["alpha=0.05"]["q"],
                            "p_plus_q": summary["reports"]["alpha=0.05"]["p_plus_q"]}}
        )
        print(f"[rho] rho={rho} g0AUC={summary['g0_auc']:.4f} "
              f"p+q@5%={fmt_pct(summary['reports']['alpha=0.05']['p_plus_q'])}", flush=True)
    out["scores"] = scores_out
    return out


# ---------------------------------------------------------------------------
# 等 p 比较 (只读已保存的分数, 不重训)
# ---------------------------------------------------------------------------


def load_result_and_arrays() -> tuple[dict[str, Any], np.lib.npyio.NpzFile]:
    if not OUT_JSON.exists() or not OUT_ARRAYS.exists():
        raise FileNotFoundError("缺少 s4_constrained.json 或 s4_constrained_arrays.npz")
    payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    arrays = np.load(OUT_ARRAYS)
    return payload, arrays


def scores_for_tag(arrays: np.lib.npyio.NpzFile, tag: str) -> dict[str, np.ndarray]:
    return {split: np.asarray(arrays[f"scores__{tag}__{split}"]) for split in ("val", "calib", "test")}


def calibrated_at_target(
    scores: dict[str, np.ndarray], data: dict[str, Any], target: float
) -> tuple[dict[str, Any], float]:
    calib = data["calib"]
    test = data["test"]
    thr, _ = calibrate_stratified(
        scores["calib"], calib["labels"], calib["groups"], target, N_GROUPS, level=LEVEL, delta=DELTA
    )
    rr = real_group_rates(scores["test"], test["labels"], test["groups"], thr, N_GROUPS)
    return rr, float(thr)


def oracle_at_target(scores: dict[str, np.ndarray], data: dict[str, Any], target: float) -> dict[str, Any]:
    test = data["test"]
    return oracle_group_thresholds(scores["test"], test["labels"], test["groups"], target, N_GROUPS)


def _bootstrap_cluster_indices(ids: np.ndarray, n_boot: int, seed: int):
    _, clusters = cluster_index(ids)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        n = len(clusters)
        yield np.concatenate([clusters[i] for i in rng.integers(0, n, n)])


def bootstrap_deployable_equal_p(
    s4_scores: dict[str, np.ndarray],
    s2_scores: dict[str, np.ndarray],
    data: dict[str, Any],
    target: float,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """可部署等 p: 两模型都在 calib 上按 target 校准, test 上报 realized p/q。"""
    point4, thr4 = calibrated_at_target(s4_scores, data, target)
    point2, thr2 = calibrated_at_target(s2_scores, data, target)
    calib = data["calib"]
    test = data["test"]
    q_diffs, p_diffs = [], []
    for cidx, tidx in zip(
        _bootstrap_cluster_indices(calib["ids"], n_boot, seed),
        _bootstrap_cluster_indices(test["ids"], n_boot, seed + 17),
    ):
        t4, _ = calibrate_stratified(s4_scores["calib"][cidx], calib["labels"][cidx], calib["groups"][cidx],
                                     target, N_GROUPS, level=LEVEL, delta=DELTA)
        t2, _ = calibrate_stratified(s2_scores["calib"][cidx], calib["labels"][cidx], calib["groups"][cidx],
                                     target, N_GROUPS, level=LEVEL, delta=DELTA)
        r4 = real_group_rates(s4_scores["test"][tidx], test["labels"][tidx], test["groups"][tidx], t4, N_GROUPS)
        r2 = real_group_rates(s2_scores["test"][tidx], test["labels"][tidx], test["groups"][tidx], t2, N_GROUPS)
        q_diffs.append(r4["worst_group_fnr"] - r2["worst_group_fnr"])
        p_diffs.append(r4["worst_group_fpr"] - r2["worst_group_fpr"])
    return {
        "target_p": float(target),
        "s4": {"threshold": thr4, "realized_p": point4["worst_group_fpr"],
               "realized_q": point4["worst_group_fnr"], "p_plus_q": point4["worst_group_fpr"] + point4["worst_group_fnr"]},
        "s2": {"threshold": thr2, "realized_p": point2["worst_group_fpr"],
               "realized_q": point2["worst_group_fnr"], "p_plus_q": point2["worst_group_fpr"] + point2["worst_group_fnr"]},
        "q_diff": float(point4["worst_group_fnr"] - point2["worst_group_fnr"]),
        "q_diff_ci95": [float(np.percentile(q_diffs, 2.5)), float(np.percentile(q_diffs, 97.5))],
        "p_diff": float(point4["worst_group_fpr"] - point2["worst_group_fpr"]),
        "p_diff_ci95": [float(np.percentile(p_diffs, 2.5)), float(np.percentile(p_diffs, 97.5))],
        "n_boot": int(n_boot),
    }


def bootstrap_oracle_equal_p(
    s4_scores: dict[str, np.ndarray],
    s2_scores: dict[str, np.ndarray],
    data: dict[str, Any],
    target: float,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Oracle 等 p: 在 test 上按组挑阈值; 自评估乐观, 只作诊断。"""
    point4 = oracle_at_target(s4_scores, data, target)
    point2 = oracle_at_target(s2_scores, data, target)
    test = data["test"]
    q_diffs, p_diffs = [], []
    for tidx in _bootstrap_cluster_indices(test["ids"], n_boot, seed):
        r4 = oracle_group_thresholds(
            np.asarray(s4_scores["test"])[tidx], np.asarray(test["labels"])[tidx],
            np.asarray(test["groups"])[tidx], target, N_GROUPS,
        )
        r2 = oracle_group_thresholds(
            np.asarray(s2_scores["test"])[tidx], np.asarray(test["labels"])[tidx],
            np.asarray(test["groups"])[tidx], target, N_GROUPS,
        )
        q_diffs.append(r4["q"] - r2["q"])
        p_diffs.append(r4["p"] - r2["p"])
    return {
        "target_p": float(target),
        "s4": {"realized_p": point4["p"], "realized_q": point4["q"], "p_plus_q": point4["p_plus_q"],
               "thresholds": point4["thresholds"]},
        "s2": {"realized_p": point2["p"], "realized_q": point2["q"], "p_plus_q": point2["p_plus_q"],
               "thresholds": point2["thresholds"]},
        "q_diff": float(point4["q"] - point2["q"]),
        "q_diff_ci95": [float(np.percentile(q_diffs, 2.5)), float(np.percentile(q_diffs, 97.5))],
        "p_diff": float(point4["p"] - point2["p"]),
        "p_diff_ci95": [float(np.percentile(p_diffs, 2.5)), float(np.percentile(p_diffs, 97.5))],
        "n_boot": int(n_boot),
        "note": "thresholds 用 test 标签/分数挑选; 乐观上界, 不可部署",
    }


def select_s4_for_target(
    payload: dict[str, Any], arrays: np.lib.npyio.NpzFile, data: dict[str, Any], target: float
) -> dict[str, Any]:
    """按 val 两折交叉校准选 lambda 与 seed; 只用 val。"""
    rows = []
    for r in payload["main_runs"]:
        val_scores = np.asarray(arrays[f"scores__{r['tag']}__val"])
        cross = val_crossfit_report(val_scores, data["val"], [target])
        row = cross[f"alpha={target}"]
        rows.append({"lambda": float(r["lambda"]), "seed": int(r["seed"]), "tag": r["tag"],
                     "val_p": row["p"], "val_q": row["q"]})
    by_lam: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_lam.setdefault(row["lambda"], []).append(row)
    agg = {lam: {"mean_p": float(np.mean([x["val_p"] for x in rs])),
                 "mean_q": float(np.mean([x["val_q"] for x in rs]))} for lam, rs in by_lam.items()}
    feasible = [(v["mean_q"], lam, v) for lam, v in agg.items() if v["mean_p"] <= target + 1e-12]
    if feasible:
        mean_q, lam, _ = min(feasible, key=lambda x: (x[0], x[1]))
        feasible_flag = True
    else:
        mean_q, lam, _ = min(((v["mean_q"], lam, v) for lam, v in agg.items()), key=lambda x: (x[0], x[1]))
        feasible_flag = False
    seed_rows = by_lam[lam]
    seed_feasible = [x for x in seed_rows if x["val_p"] <= target + 1e-12]
    pool = seed_feasible if seed_feasible else seed_rows
    chosen_seed = min(pool, key=lambda x: x["val_q"])
    return {
        "lambda": float(lam),
        "seed": int(chosen_seed["seed"]),
        "tag": chosen_seed["tag"],
        "val_p": float(chosen_seed["val_p"]),
        "val_q": float(chosen_seed["val_q"]),
        "lambda_mean_val_p": float(agg[lam]["mean_p"]),
        "lambda_mean_val_q": float(agg[lam]["mean_q"]),
        "feasible": bool(feasible_flag),
        "all_seed_tags": [x["tag"] for x in seed_rows],
    }


def run_equal_p() -> None:
    data = load_data()
    payload, arrays = load_result_and_arrays()
    p_grid = CONFIG.get("equal_p_grid", [0.01, 0.02, 0.03, 0.05, 0.08, 0.10])
    n_boot = int(CONFIG.get("n_boot_equal_p", 500))
    baseline_name = CONFIG["baseline_primary"]
    baseline_tag = f"{baseline_name}_seed20261125"
    legacy_tag = f"{CONFIG['baseline_legacy']}_seed20261125"
    baseline_scores = scores_for_tag(arrays, baseline_tag)
    print(
        f"等 p 比较: p_grid={p_grid}, 强基线={baseline_tag} "
        f"(旧版对照={legacy_tag}), n_boot={n_boot}",
        flush=True,
    )

    rows = []
    for idx, target in enumerate(p_grid):
        sel = select_s4_for_target(payload, arrays, data, target)
        s4_scores = scores_for_tag(arrays, sel["tag"])
        dep = bootstrap_deployable_equal_p(
            s4_scores, baseline_scores, data, target, n_boot=n_boot, seed=3001 + idx * 97
        )
        orc = bootstrap_oracle_equal_p(
            s4_scores, baseline_scores, data, target, n_boot=n_boot, seed=4001 + idx * 101
        )
        # 同一 lambda 的 3-seed 均值 (选模 lambda 固定, seed 只给波动参考)
        seed_dep_p, seed_dep_q, seed_orc_p, seed_orc_q = [], [], [], []
        for tag in sel["all_seed_tags"]:
            sc = scores_for_tag(arrays, tag)
            r_dep, _ = calibrated_at_target(sc, data, target)
            r_orc = oracle_at_target(sc, data, target)
            seed_dep_p.append(r_dep["worst_group_fpr"])
            seed_dep_q.append(r_dep["worst_group_fnr"])
            seed_orc_p.append(r_orc["p"])
            seed_orc_q.append(r_orc["q"])
        row = {
            "target_p": float(target),
            "s4_selection": sel,
            "deployable": dep,
            "oracle": orc,
            "s4_seed_mean_deployable": {
                "p": float(np.mean(seed_dep_p)), "q": float(np.mean(seed_dep_q)),
                "p_plus_q": float(np.mean(seed_dep_p) + np.mean(seed_dep_q)),
                "sd_p": float(np.std(seed_dep_p)), "sd_q": float(np.std(seed_dep_q)),
            },
            "s4_seed_mean_oracle": {
                "p": float(np.mean(seed_orc_p)), "q": float(np.mean(seed_orc_q)),
                "p_plus_q": float(np.mean(seed_orc_p) + np.mean(seed_orc_q)),
                "sd_p": float(np.std(seed_orc_p)), "sd_q": float(np.std(seed_orc_q)),
            },
        }
        rows.append(row)
        print(
            f"[equal_p] target={target:.2%} S4 lam={sel['lambda']:g} seed={sel['seed']} "
            f"dep: p={dep['s4']['realized_p']:.3f} q={dep['s4']['realized_q']:.3f} "
            f"qdiff={dep['q_diff']*100:+.2f}pp CI[{dep['q_diff_ci95'][0]*100:+.2f},{dep['q_diff_ci95'][1]*100:+.2f}] "
            f"| oracle: q={orc['s4']['realized_q']:.3f} qdiff={orc['q_diff']*100:+.2f}pp "
            f"CI[{orc['q_diff_ci95'][0]*100:+.2f},{orc['q_diff_ci95'][1]*100:+.2f}]",
            flush=True,
        )

    # 固定 lambda=1.5 的部分 ROC (诊断曲线; 选模族另表)
    fixed_tag = None
    for r in payload["main_runs"]:
        if r["lambda"] == 1.5 and r["seed"] == 0:
            fixed_tag = r["tag"]
            break
    roc_targets = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    fixed_scores = scores_for_tag(arrays, fixed_tag) if fixed_tag else None
    partial_roc = {"s4_tag": fixed_tag, "baseline_tag": baseline_tag, "targets": roc_targets,
                   "deployable_s4": [], "deployable_baseline": [],
                   "oracle_s4": [], "oracle_baseline": []}
    if fixed_scores is not None:
        for target in roc_targets:
            r4, thr4 = calibrated_at_target(fixed_scores, data, target)
            r2, thr2 = calibrated_at_target(baseline_scores, data, target)
            o4 = oracle_at_target(fixed_scores, data, target)
            o2 = oracle_at_target(baseline_scores, data, target)
            partial_roc["deployable_s4"].append({"target": target, "realized_p": r4["worst_group_fpr"],
                                                 "q": r4["worst_group_fnr"], "p_plus_q": r4["worst_group_fpr"] + r4["worst_group_fnr"]})
            partial_roc["deployable_baseline"].append({"target": target, "realized_p": r2["worst_group_fpr"],
                                                       "q": r2["worst_group_fnr"], "p_plus_q": r2["worst_group_fpr"] + r2["worst_group_fnr"]})
            partial_roc["oracle_s4"].append({"target": target, "realized_p": o4["p"],
                                             "q": o4["q"], "p_plus_q": o4["p_plus_q"]})
            partial_roc["oracle_baseline"].append({"target": target, "realized_p": o2["p"],
                                                   "q": o2["q"], "p_plus_q": o2["p_plus_q"]})

    legacy_scores = scores_for_tag(arrays, legacy_tag) if f"scores__{legacy_tag}__test" in arrays else None
    legacy_reference = None
    if legacy_scores is not None:
        r5, _ = calibrated_at_target(legacy_scores, data, 0.05)
        legacy_reference = {
            "tag": legacy_tag,
            "calibration_note": "同一 test split、crc 口径, 只作纵向对照; 该版本无校准头、按 BCE 选模",
            "alpha=0.05": {"p": r5["worst_group_fpr"], "q": r5["worst_group_fnr"],
                           "p_plus_q": r5["worst_group_fpr"] + r5["worst_group_fnr"]},
        }

    payload["equal_p"] = {
        "description": "等 p 比较: (a) calib 定阈、test 报数, calib 上等 target, test realized p 有采样偏差; "
                       "(b) test 上按组挑阈值的 oracle 自评估, 乐观不可部署. "
                       "参考基线 = 带独立标量校准头的低秩普通训练 (lowrank_erm_r8_with_head)。",
        "p_grid": [float(x) for x in p_grid],
        "baseline_model": baseline_tag,
        "legacy_reference": legacy_reference,
        "rows": rows,
        "partial_roc": partial_roc,
    }
    OUT_JSON.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_equal_p(rows, partial_roc)
    print(f"equal_p 写入 {OUT_JSON}", flush=True)


def _plot_equal_p(rows: list[dict[str, Any]], partial_roc: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "data" / "results" / "s4_equal_p_roc.png"
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for key, label, style in (
        ("deployable_s4", "S4 deployable (fixed lambda=1.5, seed 0)", "o-"),
        ("deployable_baseline", "lowrank ERM r8 with head", "s--"),
    ):
        xs = [100 * r["realized_p"] for r in partial_roc[key]]
        ys = [100 * r["q"] for r in partial_roc[key]]
        ax.plot(xs, ys, style, label=label, ms=4)
    for key, label, color in (
        ("oracle_s4", "S4 oracle per-group", "tab:blue"),
        ("oracle_baseline", "baseline oracle per-group", "tab:orange"),
    ):
        xs = [100 * r["realized_p"] for r in partial_roc[key]]
        ys = [100 * r["q"] for r in partial_roc[key]]
        ax.scatter(xs, ys, marker="x", color=color, label=label, s=35)
    ax.set_xlabel("realized worst-group FPR p (%)")
    ax.set_ylabel("worst-group FNR q (%)")
    ax.set_title("Equal-p trade-off: deployable vs oracle")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# tau 稳健性 (3 seeds; lambda=1.2, rank=8)
# ---------------------------------------------------------------------------


def run_tau_robustness() -> None:
    data = load_data()
    payload, arrays = load_result_and_arrays()
    lr = float(payload["selection"]["selected_lr"])
    lam = float(CONFIG.get("tau_robustness_lambda", 1.2))
    rank = int(CONFIG.get("tau_robustness_rank", 8))
    # S2 参考 q 必须与本次同口径 (level=LEVEL/delta); 不能沿用旧 alpha 口径的硬编码值。
    baseline_tag = f"{CONFIG['baseline_primary']}_seed20261125"
    baseline_scores = {split: np.asarray(arrays[f"scores__{baseline_tag}__{split}"]) for split in ("val", "calib", "test")}
    s2_r5, _ = calibrated_at_target(baseline_scores, data, 0.05)
    s2_r10, _ = calibrated_at_target(baseline_scores, data, 0.10)
    s2_q5 = float(s2_r5["worst_group_fnr"])
    s2_q10 = float(s2_r10["worst_group_fnr"])
    print(f"带标量头低秩基线同口径参考 (level={LEVEL}, delta={DELTA}): q@5%={fmt_pct(s2_q5)} q@10%={fmt_pct(s2_q10)}", flush=True)
    rows = []
    arrays_out: dict[str, np.ndarray] = {}
    print(f"tau 稳健性: lambda={lam}, rank={rank}, lr={lr}, seeds={SEEDS}, tau_grid={CONFIG['tau_grid']}", flush=True)
    for tau in CONFIG["tau_grid"]:
        seed_rows = []
        for seed in SEEDS:
            start = time.time()
            run = train_constrained(
                data["train_proper"], data["val"], rank, lam, lr, seed, DEVICE,
                tau=tau, rho=CONFIG["rho"], reg_type=CONFIG["reg_type"],
                surrogate=CONFIG["surrogate"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
                batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
                init_t=CONFIG["init_t"], n_groups=N_GROUPS,
            )
            val_scores = score_clip(run.scorer, data["val"], DEVICE)
            calib_scores = score_clip(run.scorer, data["calib"], DEVICE)
            test_scores = score_clip(run.scorer, data["test"], DEVICE)
            val_cross = val_crossfit_report(val_scores, data["val"], ALPHA_GRID)
            test_reports = {}
            for alpha in ALPHA_GRID:
                test_reports[f"alpha={alpha}"] = calibrated_report(
                    calib_scores, data["calib"]["labels"], data["calib"]["groups"],
                    test_scores, data["test"]["labels"], data["test"]["groups"],
                    alpha, N_GROUPS, LEVEL, delta=DELTA,
                )
            auc = per_group_auc(test_scores, data["test"]["labels"], data["test"]["groups"], N_GROUPS)
            tag = f"tau{tau:g}_seed{seed}"
            arrays_out[f"scores__{tag}__val"] = np.asarray(val_scores, dtype=np.float32)
            arrays_out[f"scores__{tag}__calib"] = np.asarray(calib_scores, dtype=np.float32)
            arrays_out[f"scores__{tag}__test"] = np.asarray(test_scores, dtype=np.float32)
            row = {
                "seed": int(seed), "tag": tag,
                "best_epoch": int(run.best_epoch), "epochs_run": int(run.epochs_run),
                "early_stopped": bool(run.early_stopped), "train_t": float(run.train_t),
                "best_val_loss": float(run.best_val_loss),
                "val_crossfit": val_cross,
                "test_reports": test_reports,
                "g0_auc": float(auc["0"]["auc"]),
                "train_seconds": time.time() - start,
            }
            seed_rows.append(row)
            print(
                f"[tau_robust] tau={tau:.6f} seed={seed} ep={run.best_epoch}/{run.epochs_run} "
                f"val p/q@5%={val_cross['alpha=0.05']['p']:.3f}/{val_cross['alpha=0.05']['q']:.3f} "
                f"test p/q@5%={test_reports['alpha=0.05']['p']:.3f}/{test_reports['alpha=0.05']['q']:.3f} "
                f"g0={auc['0']['auc']:.4f}",
                flush=True,
            )
        means = {}
        for alpha in ALPHA_GRID:
            means[f"alpha={alpha}"] = {
                "val_p": float(np.mean([r["val_crossfit"][f"alpha={alpha}"]["p"] for r in seed_rows])),
                "val_q": float(np.mean([r["val_crossfit"][f"alpha={alpha}"]["q"] for r in seed_rows])),
                "test_p": float(np.mean([r["test_reports"][f"alpha={alpha}"]["p"] for r in seed_rows])),
                "test_q": float(np.mean([r["test_reports"][f"alpha={alpha}"]["q"] for r in seed_rows])),
                "test_p_plus_q": float(np.mean([r["test_reports"][f"alpha={alpha}"]["p_plus_q"] for r in seed_rows])),
            }
        means["g0_auc"] = float(np.mean([r["g0_auc"] for r in seed_rows]))
        means["early_stopped_all"] = bool(all(r["early_stopped"] for r in seed_rows))
        rows.append({"tau": float(tau), "seeds": seed_rows, "mean": means})
        # 每个 tau 落一次盘, 防止后续汇总/写 JSON 出错时丢掉 27 次训练
        np.savez_compressed(ROOT / "data" / "results" / "s4_tau_robustness_arrays.npz", **arrays_out)
        (ROOT / "data" / "results" / "s4_tau_robustness_partial.json").write_text(
            json.dumps(jsonable({"rows": rows}), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    stable = []
    for row in rows:
        m = row["mean"]
        if m["alpha=0.05"]["val_p"] <= 0.05 + 1e-12 and m["alpha=0.05"]["test_q"] < s2_q5 \
                and m["alpha=0.1"]["val_p"] <= 0.10 + 1e-12 and m["alpha=0.1"]["test_q"] < s2_q10 \
                and m["g0_auc"] > 0.5:
            stable.append(row["tau"])
    payload["tau_robustness"] = {
        "description": "lambda=1.2, rank=8, lr 取自最终 selection, 3 seeds, hinge + 硬 max; "
                       f"每个 tau 报 val 交叉校准指标与 test p/q/g0 AUC (口径 level={LEVEL}, delta={DELTA}). "
                       "只作稳健性, 不重新选 tau.",
        "calibration_level": LEVEL, "calibration_delta": DELTA,
        "lambda": lam, "rank": rank, "lr": lr, "tau_grid": CONFIG["tau_grid"],
        "s2_reference_q_at_5": s2_q5, "s2_reference_q_at_10": s2_q10,
        "baseline_reference_tag": baseline_tag,
        "baseline_reference_q_at_5": s2_q5, "baseline_reference_q_at_10": s2_q10,
        "rows": rows,
        "stable_taus": [float(x) for x in stable],
        "summary": "稳定区间定义: 3-seed 均值 val p@5<=5%, test q@5< 同口径 S2, val p@10<=10%, test q@10< 同口径 S2, g0 AUC>0.5.",
    }
    np.savez_compressed(ROOT / "data" / "results" / "s4_tau_robustness_arrays.npz", **arrays_out)
    OUT_JSON.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"tau 稳健性写入 {OUT_JSON}; stable_taus={stable}", flush=True)


# ---------------------------------------------------------------------------
# 秩敏感性 (per-rank lr 扫描 + 4 秩 x 3 seeds; 可单独重跑, 不重训主网格)
# ---------------------------------------------------------------------------


def _score_rank_block(
    data: dict[str, Any],
    rank_lambda: float,
    tau: float,
    lrs: list[float] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """逐秩扫 lr 并跑 3 seeds, 返回 (rank_sensitivity 块, 新增分数数组)。"""
    seeds = [int(s) for s in CONFIG["rank_sensitivity_seeds"]]
    lrs = [float(x) for x in (lrs or CONFIG["learning_rate_candidates"])]
    lr_scan_rows: list[dict[str, Any]] = []
    selected_lr: dict[int, float] = {}
    for rank in CONFIG["rank_sensitivity"]:
        rank_scan = []
        for lr in lrs:
            start = time.time()
            run = train_constrained(
                data["train_proper"], data["val"], int(rank), rank_lambda, lr, seeds[0], DEVICE,
                tau=tau, rho=0.0, reg_type=CONFIG["reg_type"],
                surrogate=CONFIG["surrogate"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
                batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
                init_t=CONFIG["init_t"], n_groups=N_GROUPS,
            )
            row = {
                "rank": int(rank),
                "lr": float(lr),
                "seed": seeds[0],
                "best_val_loss": float(run.best_val_loss),
                "best_epoch": int(run.best_epoch),
                "epochs_run": int(run.epochs_run),
                "early_stopped": bool(run.early_stopped),
                "train_seconds": time.time() - start,
            }
            lr_scan_rows.append(row)
            rank_scan.append(row)
            print(
                f"[rank_lr] r={rank} lr={lr} valJ={run.best_val_loss:.6f} "
                f"ep={run.best_epoch}/{run.epochs_run} early={run.early_stopped}",
                flush=True,
            )
        best = min(rank_scan, key=lambda r: (r["best_val_loss"], r["lr"]))
        selected_lr[int(rank)] = float(best["lr"])
        print(f"[rank_lr] 选中 r={rank} lr={best['lr']} (valJ={best['best_val_loss']:.6f})", flush=True)

    rows: list[dict[str, Any]] = []
    rank_summary: dict[str, Any] = {}
    scores_out: dict[str, np.ndarray] = {}
    for rank in CONFIG["rank_sensitivity"]:
        lr = selected_lr[int(rank)]
        per_seed = []
        for seed in seeds:
            start = time.time()
            run = train_constrained(
                data["train_proper"], data["val"], int(rank), rank_lambda, lr, int(seed), DEVICE,
                tau=tau, rho=0.0, reg_type=CONFIG["reg_type"],
                surrogate=CONFIG["surrogate"], aggregation=CONFIG["aggregation"], beta=CONFIG["beta_lse"],
                batch_size=CONFIG["batch_size"], max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"],
                init_t=CONFIG["init_t"], n_groups=N_GROUPS,
            )
            tag = f"rank{rank}_lr{lr:g}_lam{rank_lambda:g}_seed{seed}"
            scores, summary = evaluate_scorer(run.scorer, data, tag, verbose=False)
            for split, arr in scores.items():
                scores_out[f"scores__{tag}__{split}"] = np.asarray(arr, dtype=np.float32)
            row = {
                "rank": int(rank),
                "seed": int(seed),
                "tag": tag,
                "lambda": float(rank_lambda),
                "lr": float(lr),
                "tau": float(tau),
                "g0_auc": summary["g0_auc"],
                "g0_auc_ci95": summary["g0_auc_ci95"],
                "best_epoch": int(run.best_epoch),
                "epochs_run": int(run.epochs_run),
                "early_stopped": bool(run.early_stopped),
                "train_t": float(run.train_t),
                "best_val_loss": float(run.best_val_loss),
                "reports": summary["reports"],
                "val_crossfit": summary["val_crossfit"],
                "train_seconds": time.time() - start,
            }
            rows.append(row)
            per_seed.append(row)
            a5 = summary["reports"]["alpha=0.05"]
            print(
                f"[rank] r={rank} lr={lr:g} seed={seed} g0AUC={summary['g0_auc']:.4f} "
                f"p/q@5%={fmt_pct(a5['p'])}/{fmt_pct(a5['q'])}"
                f" p+q@5%={fmt_pct(a5['p_plus_q'])}",
                flush=True,
            )
        alpha_summary = {}
        for alpha in ALPHA_GRID:
            key = f"alpha={alpha}"
            ps = [r["reports"][key]["p"] for r in per_seed]
            qs = [r["reports"][key]["q"] for r in per_seed]
            sums = [r["reports"][key]["p_plus_q"] for r in per_seed]
            cost = merged_cost(int(rank), alpha, n_groups=N_GROUPS, delta=DELTA)
            alpha_summary[key] = {
                "p_mean": float(np.mean(ps)),
                "q_mean": float(np.mean(qs)),
                "p_plus_q_mean": float(np.mean(sums)),
                "p_std": float(np.std(ps)),
                "q_std": float(np.std(qs)),
                "n_seeds": len(per_seed),
                "merged_cost": float(cost["total_cost"]),
                "merged_cost_detail": cost,
            }
        rank_summary[str(rank)] = {
            "rank": int(rank),
            "selected_lr": float(lr),
            "n_seeds": len(per_seed),
            "g0_auc_mean": float(np.mean([r["g0_auc"] for r in per_seed])),
            "early_stopped_all": bool(all(r["early_stopped"] for r in per_seed)),
            "alpha_summary": alpha_summary,
        }
        print(
            f"[rank] r={rank} lr={lr:g} 3-seed a5%: "
            f"p={fmt_pct(alpha_summary['alpha=0.05']['p_mean'])} "
            f"q={fmt_pct(alpha_summary['alpha=0.05']['q_mean'])} "
            f"g0AUC={rank_summary[str(rank)]['g0_auc_mean']:.4f}",
            flush=True,
        )
    block = {
        "lambda": float(rank_lambda),
        "tau": float(tau),
        "seeds": seeds,
        "ranks": [int(r) for r in CONFIG["rank_sensitivity"]],
        "lr_candidates": lrs,
        "lr_selection_rule": "每个秩只用 seed0 扫 lr_candidates, 取 val 代理 J 最小者(并列取小 lr); 再用选中 lr 跑 3 seeds",
        "lr_scan": lr_scan_rows,
        "selected_lr_per_rank": {str(k): float(v) for k, v in selected_lr.items()},
        "rows": rows,
        "rank_summary": rank_summary,
        "cost_definition": "src.constrained.merged_cost(rank, alpha, n_groups=4, delta=0.05); 参考点 (r=8, alpha=0.05) total_cost=1.0",
    }
    return block, scores_out


def run_rank_sensitivity() -> None:
    """独立 stage: 按秩扫 lr 后重跑 4 秩 x 3 seeds, 覆盖主流程里的全局 lr 版本。"""
    data = load_data()
    payload, arrays = load_result_and_arrays()
    rank_lambda = float(payload["selection"]["rank_sensitivity_lambda"])
    tau = float(payload["selection"]["selected_tau"])
    block, scores_out = _score_rank_block(data, rank_lambda, tau)
    payload["sensitivity"]["rank_sensitivity"] = block
    c3 = payload.setdefault("criteria", {}).setdefault("criterion3_components", {})
    c3["per_rank_lr_scan"] = {
        "seeds_for_selection": [int(CONFIG["rank_sensitivity_seeds"][0])],
        "lr_candidates": block["lr_candidates"],
        "selected_lr_per_rank": block["selected_lr_per_rank"],
        "lr_scan_early_stopped_all": bool(all(r["early_stopped"] for r in block["lr_scan"])),
        "n_rank_seeds": len(block["seeds"]),
        "rank_runs_early_stopped_all": bool(
            all(v["early_stopped_all"] for v in block["rank_summary"].values())
        ),
    }
    # 合并数组: 丢掉旧 rank 扫描键, 保留其余, 避免 stale scores。
    merged = {key: np.asarray(arrays[key]) for key in arrays.files
              if not key.startswith("scores__rank")}
    merged.update(scores_out)
    np.savez_compressed(OUT_ARRAYS, **merged)
    OUT_JSON.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"秩敏感性(逐秩 lr) 写入 {OUT_JSON}", flush=True)
    print(f"selected_lr_per_rank={block['selected_lr_per_rank']}", flush=True)


# ---------------------------------------------------------------------------
# 三口径对照: 同一模型在 alpha / alpha/G / crc 下重定阈, 只改口径不改权重
# ---------------------------------------------------------------------------


def run_three_levels() -> None:
    payload, arrays = load_result_and_arrays()
    data = load_data()
    calib, test = data["calib"], data["test"]
    levels = ["alpha", "alpha/G", "crc"]

    def measure(scores: dict[str, np.ndarray], alpha: float) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for lv in levels:
            thr, ks = calibrate_stratified(
                scores["calib"], calib["labels"], calib["groups"], alpha, N_GROUPS, level=lv, delta=DELTA
            )
            rr = real_group_rates(scores["test"], test["labels"], test["groups"], thr, N_GROUPS)
            row[lv] = {
                "threshold": float(thr),
                "per_group_k": [int(k) for k in ks],
                "p": rr["worst_group_fpr"],
                "q": rr["worst_group_fnr"],
                "p_plus_q": rr["worst_group_fpr"] + rr["worst_group_fnr"],
            }
        return row

    out: dict[str, Any] = {
        "note": "同一模型权重固定, 只在 calib 上换三种阈值口径, test 报实测 p/q. "
                "S4 用当前口径 (crc) val 规则选出的 lambda/seed; 基线用带标量校准头的强基线 seed=20261125. "
                "alpha=0.5% 在 crc 下 k=1, 已退化为最保守分位.",
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "alpha_grid": [float(a) for a in ALPHA_GRID],
        "levels": levels,
        "s4": {},
        "baseline": {},
    }
    runs = payload["main_runs"]
    baseline_tag = f"{CONFIG['baseline_primary']}_seed20261125"
    baseline_scores = {split: np.asarray(arrays[f"scores__{baseline_tag}__{split}"]) for split in ("val", "calib", "test")}
    for alpha in ALPHA_GRID:
        key = f"alpha={alpha}"
        lam = payload["criteria"]["lambda_star_val"][key]["lambda"]
        seed = choose_seed_for_lambda(runs, lam, alpha)
        tag = f"lam{lam:g}_seed{seed}"
        scores = {split: np.asarray(arrays[f"scores__{tag}__{split}"]) for split in ("val", "calib", "test")}
        val_cross = val_crossfit_report(scores["val"], data["val"], [alpha])[key]
        out["s4"][str(alpha)] = {
            "lambda": float(lam), "seed": int(seed), "tag": tag,
            "val_p": val_cross["p"], "val_q": val_cross["q"],
            "levels": measure(scores, alpha),
        }
        out["baseline"][str(alpha)] = {"tag": baseline_tag, "levels": measure(baseline_scores, alpha)}
        row = out["s4"][str(alpha)]
        print(
            f"[three_levels] alpha={alpha} S4 lam={lam:g} seed={seed} "
            + " | ".join(
                f"{lv}: p={fmt_pct(row['levels'][lv]['p'])} q={fmt_pct(row['levels'][lv]['q'])} "
                f"sum={fmt_pct(row['levels'][lv]['p_plus_q'])} k={row['levels'][lv]['per_group_k'][0]}"
                for lv in levels
            ),
            flush=True,
        )
    suffix = LEVEL.replace("/", "")
    out_path = ROOT / "data" / "results" / f"s4_three_levels_{suffix}.json"
    out_path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"三口径对照写入 {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> None:
    total_start = time.time()
    data = load_data()
    print(f"device={DEVICE} config={CONFIG['output_json']}", flush=True)

    # 1) 强基线
    print("\n=== 1) 强基线 S2 低秩 ERM r8 ===", flush=True)
    baseline = run_baselines(data)

    # 2) lr / tau 选择 (两阶段; 只用 val)
    print("\n=== 2) lr 扫描 (pilot tau) ===", flush=True)
    pilot_tau = float(CONFIG["pilot_tau"])
    lr_info = lr_scan(data, pilot_tau)
    selected_lr = lr_info["selected_lr"]
    print(f"lr 选择: {selected_lr} (mean val loss {lr_info['mean_best_val_loss']})", flush=True)

    print("\n=== 3) tau 扫描 (val 两折交叉校准; 只用 val 选) ===", flush=True)
    tau_info = tau_scan(data, selected_lr)
    selected_tau = tau_info["selected_tau"]
    print(f"tau 选择: {selected_tau}", flush=True)

    if abs(selected_tau - pilot_tau) > 1e-12:
        print("\n=== 3b) tau 变了, 重扫 lr ===", flush=True)
        lr_info_2 = lr_scan(data, selected_tau)
        selected_lr = lr_info_2["selected_lr"]
        lr_info["refit_after_tau"] = lr_info_2
        print(f"重扫 lr 选择: {selected_lr}", flush=True)

    # 3) 主 lambda x seed
    print("\n=== 4) 主 lambda x seed 网格 ===", flush=True)
    main = run_main_grid(data, selected_lr, selected_tau)

    # 先落一份 partial 与数组, 防止后续诊断/判据出错时丢掉训练结果
    partial_arrays: dict[str, np.ndarray] = {}
    for tag, scores in main["scores"].items():
        for split, arr in scores.items():
            partial_arrays[f"scores__{tag}__{split}"] = np.asarray(arr, dtype=np.float32)
    for tag, delta in main["deltas"].items():
        partial_arrays[f"delta__{tag}"] = delta
    for tag, scores in baseline["scores"].items():
        for split, arr in scores.items():
            partial_arrays[f"scores__{tag}__{split}"] = np.asarray(arr, dtype=np.float32)
    for tag, delta in baseline["deltas"].items():
        partial_arrays[f"delta__{tag}"] = delta
    partial_arrays["cosine__val"] = np.asarray(cosine_scores(data["val"]), dtype=np.float32)
    partial_arrays["cosine__calib"] = np.asarray(cosine_scores(data["calib"]), dtype=np.float32)
    partial_arrays["cosine__test"] = np.asarray(cosine_scores(data["test"]), dtype=np.float32)
    np.savez_compressed(OUT_ARRAYS, **partial_arrays)
    partial_payload = {
        "config": CONFIG,
        "strategy_names": STRATEGY_NAMES,
        "split_overlap": data["split_overlap"],
        "split_sizes": data["split_sizes"],
        "calib_per_group_true": data["calib_per_group_true"],
        "alpha_lower_bound": data["alpha_lower_bound"],
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "device": str(DEVICE),
        "selection": {
            "pilot_tau": pilot_tau,
            "selected_lr": selected_lr,
            "selected_tau": selected_tau,
            "lr_scan": lr_info,
            "tau_scan": tau_info,
        },
        "baseline": {key: value for key, value in baseline.items() if key not in ("scores", "deltas")},
        "main_runs": main["runs"],
        "arrays_file": str(OUT_ARRAYS.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "checkpoint": "main grid done; criteria/sensitivity pending",
    }
    partial_path = OUT_JSON.with_name(OUT_JSON.stem + "_partial.json")
    partial_path.write_text(json.dumps(jsonable(partial_payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"partial 写入 {partial_path}", flush=True)

    criteria = summarize_criteria(data, main, lr_info, tau_info, baseline)
    # 秩敏感性固定 val 规则在 alpha=5% 选出的 lambda (不看 test), 再用最优 lr/tau 扫 4 秩 × 3 seeds。
    rank_lambda = float(criteria["lambda_star_val"]["alpha=0.05"]["lambda"])
    print(f"秩敏感性 lambda (val@5% 选出): {rank_lambda:g}", flush=True)

    # 4) 辅助敏感性
    print("\n=== 5) 辅助敏感性 (logistic / rank 4x3 / rho) ===", flush=True)
    sensitivity = run_small_sensitivity(data, selected_lr, selected_tau, rank_lambda)

    # 5) 保存结果 (数组在 partial 阶段已落盘, 这里补秩敏感性的分数)
    print("\n=== 6) 保存结果 ===", flush=True)
    extra_arrays = sensitivity.pop("scores", {})
    if extra_arrays:
        np.savez_compressed(OUT_ARRAYS, **partial_arrays, **extra_arrays)
        print(f"数组补充秩敏感性后重写 {OUT_ARRAYS}", flush=True)

    # 6) 汇总输出
    payload = {
        "config": CONFIG,
        "strategy_names": STRATEGY_NAMES,
        "split_overlap": data["split_overlap"],
        "split_sizes": data["split_sizes"],
        "calib_per_group_true": data["calib_per_group_true"],
        "alpha_lower_bound": data["alpha_lower_bound"],
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "device": str(DEVICE),
        "selection": {
            "pilot_tau": pilot_tau,
            "selected_lr": selected_lr,
            "selected_tau": selected_tau,
            "rank_sensitivity_lambda": rank_lambda,
            "lr_scan": lr_info,
            "tau_scan": tau_info,
            "note": "lr 先按 pilot tau 用 val 代理 J 的 3-seed 均值选; tau 再按 val 两折交叉校准规则选; 若 tau 变化则重扫 lr 一次; 秩敏感性 lambda 由 val 两折交叉校准在 alpha=5% 选出。",
        },
        "baseline": {key: value for key, value in baseline.items() if key not in ("scores", "deltas")},
        "main_runs": main["runs"],
        "criteria": criteria,
        "sensitivity": sensitivity,
        "arrays_file": str(OUT_ARRAYS.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "total_seconds": time.time() - total_start,
    }
    OUT_JSON.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果写入 {OUT_JSON} ({OUT_JSON.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"数组写入 {OUT_ARRAYS} ({OUT_ARRAYS.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"判据: 1={criteria['criterion1_separation']} 2={criteria['criterion2_adaptivity']} "
          f"3={criteria['criterion3_optimization_credibility']}", flush=True)
    print(f"裁决: {criteria['decision']}", flush=True)
    print(f"总耗时 {time.time() - total_start:.1f}s", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "main"
    if stage == "equal_p":
        run_equal_p()
    elif stage == "tau_robustness":
        run_tau_robustness()
    elif stage == "three_levels":
        run_three_levels()
    elif stage == "rank_sensitivity":
        run_rank_sensitivity()
    else:
        main()
