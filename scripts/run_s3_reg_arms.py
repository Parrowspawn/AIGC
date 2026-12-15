"""S3 条件实验: 跨 seed 汇总 + Group DRO + 矩阵 Frobenius / 核范数正则臂。

主口径 (12 月 11 日裁决): 95% 置信度保形风险控制 ``level="crc", delta=0.05``。
协议分离: 选模/早停 = val(select); 约束校准 = calib(从 train 分层留出, 复用 S2 掩码);
报数 = test。calib 与 train_proper 按连通分量切分, 配文/图像双零重叠 (加载即断言)。

修正"把随机种子当超参选优"的偏差:
* 每个 (method, rank, arm) 先用同一 lr 下全部 seed 的验证集指标均值选 best_lr;
* 选中 best_lr 后不挑单个最好 seed, 而是全部 seed 分别在 calib 校准、test 评估,
  报最坏组 FNR / FPR / p+q 的跨 seed 均值/标准差/逐 seed 列表;
* 每个 alpha 附 ``src.constrained.merged_cost(rank, alpha)`` 的训练+校准合并成本预算;
* 与 cosine_r0 的配对差值 bootstrap 用最接近均值的代表性 seed, 并注明是哪一个。

运行: .venv\\Scripts\\python.exe scripts/run_s3_reg_arms.py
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

from src import calibration as _calibration
from src.calibration import calibrate_stratified
from src.constrained import merged_cost
from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    stratified_calib_mask,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold
from src.lowrank_scorer import LowRankBilinearScorer
from src.stats import (
    bootstrap_accuracy,
    bootstrap_paired_worst_fnr_diff,
    bootstrap_worst_fnr,
    clustered_paired_accuracy_test,
    worst_group_fnr,
)
from src.training import score_clip, train_lowrank_bilinear, train_lowrank_group_dro

CONFIG = json.loads((ROOT / "configs" / "s3_reg_arms.json").read_text(encoding="utf-8"))
OUT = ROOT / CONFIG["output"]
OUT.parent.mkdir(parents=True, exist_ok=True)
N_GROUPS = CONFIG["n_groups"]
LEVEL = CONFIG["calibration_level"]
DELTA = float(CONFIG.get("calibration_delta", 0.05))
BOOT_ALPHA = CONFIG["bootstrap_alpha"]
# 选模指标方向: bce / worst_group_fnr 越小越好, accuracy / worst_group_auc 越大越好。
MINIMIZE_METRICS = frozenset({"bce", "worst_group_fnr"})
# 配对检验与代表性 seed 置信区间覆盖的关键 alpha (名义 2% / 5% / 10%)。
REPORT_ALPHAS = sorted({float(BOOT_ALPHA), 0.02, 0.10})

# CRC 的阶数 k 只取决于 (组内真配对数 n, alpha, delta/G), 与分数取值无关。
# 聚类 bootstrap 每次都重校准, 但重采样后的 n 高度重复, 缓存纯函数可显著降低开销。
_uncached_crc_index = _calibration._crc_index


@functools.lru_cache(maxsize=8192)
def _cached_crc_index(n, alpha, delta_g):
    return _uncached_crc_index(n, alpha, delta_g)


_calibration._crc_index = _cached_crc_index


def worst_group_fpr(scores, threshold, labels, groups, n_groups):
    """最坏组误伤率: 真配对 (labels=True) 被判假 (score <= threshold) 的最大比例。"""
    pred = scores > threshold
    labels = np.asarray(labels).astype(bool)
    fprs = []
    for gid in range(n_groups):
        mask = (groups == gid) & labels
        if mask.any():
            fprs.append(float((~pred[mask]).mean()))
    return max(fprs) if fprs else float("nan")


def constrained_points(calib_scores, calib, test_scores, test, alpha_grid):
    """在 calib 上按主口径 CRC 校准, 在 test 上评估每个 alpha 的 FNR/FPR/p+q。"""
    alphas = sorted(set(float(a) for a in alpha_grid) | {float(BOOT_ALPHA)})
    out = {}
    for alpha in alphas:
        thr, ks = calibrate_stratified(
            calib_scores, calib["labels"], calib["groups"], alpha, N_GROUPS,
            level=LEVEL, delta=DELTA,
        )
        fnr = float(worst_group_fnr(test_scores, thr, test["labels"], test["groups"], N_GROUPS))
        fpr = worst_group_fpr(test_scores, thr, test["labels"], test["groups"], N_GROUPS)
        out[f"alpha={alpha}"] = {
            "threshold": float(thr),
            "per_group_k": [int(k) for k in ks],
            "worst_group_fnr": fnr,
            "worst_group_fpr": fpr,
            "p_plus_q": float(fpr + fnr),
        }
    return out


def summarize_constrained(points_per_seed, alpha_grid, rank=None):
    """跨 seed 汇总: FNR/FPR/p+q 的均值±标准差、逐 seed 列表、合并成本预算。"""
    summary = {}
    for alpha in alpha_grid:
        key = f"alpha={alpha}"
        fnrs = np.array([float(p[key]["worst_group_fnr"]) for p in points_per_seed])
        fprs = np.array([float(p[key]["worst_group_fpr"]) for p in points_per_seed])
        sums = np.array([float(p[key]["p_plus_q"]) for p in points_per_seed])
        entry = {
            "calibration_level": LEVEL,
            "calibration_delta": DELTA,
            "worst_group_fnr_mean": float(fnrs.mean()),
            "worst_group_fnr_std": float(fnrs.std(ddof=1)) if len(fnrs) > 1 else 0.0,
            "worst_group_fnr_per_seed": fnrs.tolist(),
            "worst_group_fpr_mean": float(fprs.mean()),
            "worst_group_fpr_std": float(fprs.std(ddof=1)) if len(fprs) > 1 else 0.0,
            "worst_group_fpr_per_seed": fprs.tolist(),
            "p_plus_q_mean": float(sums.mean()),
            "p_plus_q_std": float(sums.std(ddof=1)) if len(sums) > 1 else 0.0,
            "p_plus_q_per_seed": sums.tolist(),
            # 非平凡判据: 跨 seed 平均 p+q < 1 才存在非平凡的 lambda 窗口。
            "nontrivial_p_plus_q_lt_1": bool(sums.mean() < 1.0),
        }
        if rank is not None:
            cost = merged_cost(rank, alpha, n_groups=N_GROUPS, delta=DELTA)
            entry["merged_cost"] = float(cost["total_cost"])
            entry["merged_cost_detail"] = cost
        summary[key] = entry
    return summary


def train_one(method, rank, arm, lr, seed, device, train_proper, val):
    kwargs = dict(
        batch_size=CONFIG["batch_size"],
        max_epochs=CONFIG["max_epochs"],
        patience=CONFIG["patience"],
        reg_type=arm["reg_type"],
        reg_weight=arm["reg_weight"],
        select_metric=CONFIG["select_metric"],
        use_logit_head=CONFIG["use_logit_head"],
        select_alpha=CONFIG["select_alpha"],
        n_groups=N_GROUPS,
        return_history=True,
    )
    if method == "group_dro":
        return train_lowrank_group_dro(
            train_proper, val, rank, lr, seed, device,
            dro_step_size=CONFIG["dro_step_size"], **kwargs,
        )
    return train_lowrank_bilinear(train_proper, val, rank, lr, seed, device, **kwargs)


def main():
    start = time.time()
    train = build_clip_split("train")
    val = build_clip_split("val")
    test = build_clip_split("test")
    mask_path = ROOT / "data" / "splits" / "s2_calib_mask.npy"
    if CONFIG.get("use_s2_mask") and mask_path.exists():
        calib_mask = np.load(mask_path)
    else:
        calib_mask = stratified_calib_mask(
            train, CONFIG["calib_fraction"], CONFIG["calib_seed"], N_GROUPS
        )
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    val_labels = val["labels"].astype(bool)
    test_labels = test["labels"].astype(bool)

    # 加载 S2 掩码后立刻核验零重叠, 任何配文/图像泄漏都直接断言失败。
    split_overlap = verify_disjoint_split(train_proper, calib)
    assert split_overlap["is_disjoint"], f"train_proper 与 calib 存在泄漏: {split_overlap}"
    print(
        f"零重叠核验: caption_overlap={split_overlap['caption_overlap']} "
        f"image_overlap={split_overlap['image_overlap']} is_disjoint={split_overlap['is_disjoint']}",
        flush=True,
    )
    print(
        f"train_proper={len(train_proper['labels'])} calib={len(calib['labels'])} "
        f"select(val)={len(val['labels'])} test={len(test['labels'])} "
        f"test唯一配文={len(np.unique(test['ids']))} level={LEVEL} delta={DELTA} "
        f"select_metric={CONFIG['select_metric']} alphas={CONFIG['alpha_grid']}",
        flush=True,
    )

    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    cosine = LowRankBilinearScorer(dim=train["image_features"].shape[1], rank=0).to(device)
    cos_val = score_clip(cosine, val, device)
    cos_calib = score_clip(cosine, calib, device)
    cos_test = score_clip(cosine, test, device)
    cos_thr, cos_acc = best_accuracy_threshold(cos_val, val_labels)
    reference = {
        "model": "cosine_r0",
        "accuracy": bootstrap_accuracy(cos_test, cos_thr, test_labels, test["ids"], CONFIG["n_boot_acc"]),
        "constrained": constrained_points(cos_calib, calib, cos_test, test, CONFIG["alpha_grid"]),
    }
    print(
        f"[cosine_r0] acc={reference['accuracy']['point']:.2%} "
        f"CI[{reference['accuracy']['ci95'][0]:.2%},{reference['accuracy']['ci95'][1]:.2%}]",
        flush=True,
    )

    results = []
    for method in CONFIG["methods"]:
        for rank in CONFIG["ranks"]:
            for arm in CONFIG["arms"]:
                tag = f"{method}_r{rank}_{arm['reg_type']}_{arm['reg_weight']}"
                runs_by_lr = {}
                for lr in CONFIG["learning_rates"]:
                    seed_runs = []
                    for seed in CONFIG["seeds"]:
                        scorer, best_val, history = train_one(
                            method, rank, arm, lr, seed, device, train_proper, val
                        )
                        seed_runs.append(
                            {
                                "seed": int(seed),
                                "val_metric": float(best_val),
                                "history": history,
                                "val_scores": score_clip(scorer, val, device),
                                "calib_scores": score_clip(scorer, calib, device),
                                "test_scores": score_clip(scorer, test, device),
                            }
                        )
                    runs_by_lr[lr] = seed_runs
                    mean_metric = float(np.mean([r["val_metric"] for r in seed_runs]))
                    print(f"  [{tag}] lr={lr} mean_val_{CONFIG['select_metric']}={mean_metric:.5f}", flush=True)

                # 1) 按 lr 的跨 seed 平均验证集指标选 best_lr (不选 best seed)。
                lr_mean = {lr: float(np.mean([r["val_metric"] for r in runs]) ) for lr, runs in runs_by_lr.items()}
                minimize = CONFIG["select_metric"] in MINIMIZE_METRICS
                best_lr = min(lr_mean, key=lr_mean.get) if minimize else max(lr_mean, key=lr_mean.get)
                best_runs = runs_by_lr[best_lr]
                print(
                    f"[{tag}] 选中 best_lr={best_lr} (跨 seed 均值 {lr_mean[best_lr]:.5f}); "
                    f"全部 seed 一起按 {LEVEL}/delta={DELTA} 校准报数",
                    flush=True,
                )

                # 2) best_lr 下全部 seed 各自校准 + 评估, 汇总跨 seed 指标与合并成本。
                points_per_seed = [
                    constrained_points(r["calib_scores"], calib, r["test_scores"], test, CONFIG["alpha_grid"])
                    for r in best_runs
                ]
                summary = summarize_constrained(points_per_seed, CONFIG["alpha_grid"], rank=rank)

                # 准确率参考: 每个 seed 用自己 val 上的最优准确率阈值, 报跨 seed 均值/标准差。
                accs = []
                for r in best_runs:
                    thr, acc = best_accuracy_threshold(r["val_scores"], val_labels)
                    r["accuracy_thr"] = thr
                    r["accuracy"] = acc
                    accs.append(float(acc))
                accuracy_mean = float(np.mean(accs))
                accuracy_std = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0

                # 3) 代表性 seed: 最接近 best_lr 下 alpha=bootstrap_alpha 平均 FNR 的那个。
                boot_key = f"alpha={BOOT_ALPHA}"
                boot_fnrs = [float(p[boot_key]["worst_group_fnr"]) for p in points_per_seed]
                boot_mean = float(np.mean(boot_fnrs))
                rep_idx = int(np.argmin([abs(v - boot_mean) for v in boot_fnrs]))
                rep = best_runs[rep_idx]

                # 4) 与 cosine_r0 的配文聚类配对差值 bootstrap (含 delta 透传)。
                paired_fnr = {}
                for alpha in REPORT_ALPHAS:
                    paired_fnr[f"alpha={alpha}"] = bootstrap_paired_worst_fnr_diff(
                        rep["calib_scores"], cos_calib, calib["labels"], calib["groups"], calib["ids"],
                        rep["test_scores"], cos_test, test["labels"], test["groups"], test["ids"],
                        alpha, N_GROUPS, level=LEVEL, delta=DELTA,
                        n_boot=CONFIG["n_boot_fnr"], seed=0,
                    )
                paired_acc = clustered_paired_accuracy_test(
                    rep["test_scores"], rep["accuracy_thr"], cos_test, cos_thr,
                    test_labels, test["ids"], n_boot=CONFIG["n_boot_acc"], seed=0,
                )

                # 5) 代表性 seed 最坏组 FNR 的 95% 置信区间 (delta 同样透传)。
                rep_fnr_ci = {
                    f"alpha={alpha}": bootstrap_worst_fnr(
                        rep["calib_scores"], calib["labels"], calib["groups"], calib["ids"],
                        rep["test_scores"], test["labels"], test["groups"], test["ids"],
                        alpha, N_GROUPS, level=LEVEL, delta=DELTA,
                        n_boot=CONFIG["n_boot_fnr"], seed=0,
                    )
                    for alpha in REPORT_ALPHAS
                }

                # 6) best_lr 下每个 seed 的简要训练曲线摘要。
                curves = []
                for r in best_runs:
                    history = r["history"]
                    last = history[-1] if history else {}
                    curves.append(
                        {
                            "seed": r["seed"],
                            "epochs_ran": int(len(history)),
                            "final_train_loss": float(last.get("train_loss", float("nan"))),
                            "best_val_metric": float(r["val_metric"]),
                            "final_delta_fro": float(last.get("delta_fro", float("nan"))),
                            "final_delta_nuc": float(last.get("delta_nuc", float("nan"))),
                        }
                    )

                result = {
                    "model": tag,
                    "method": method,
                    "rank": rank,
                    "reg_type": arm["reg_type"],
                    "reg_weight": arm["reg_weight"],
                    "select_metric": CONFIG["select_metric"],
                    "selected_lr": best_lr,
                    "lr_mean_val_metric": [
                        {"lr": lr, "mean_val_metric": lr_mean[lr]} for lr in CONFIG["learning_rates"]
                    ],
                    "best_lr_mean_val_metric": float(lr_mean[best_lr]),
                    "seed_count": len(best_runs),
                    "accuracy_mean": accuracy_mean,
                    "accuracy_std": accuracy_std,
                    "accuracy_per_seed": accs,
                    "calibration_level": LEVEL,
                    "calibration_delta": DELTA,
                    "constrained": summary,
                    "representative_seed": int(rep["seed"]),
                    "representative_seed_note": (
                        f"alpha={BOOT_ALPHA} 下最接近跨 seed 平均 worst_group_fnr={boot_mean:.6f} 的 seed"
                    ),
                    "representative_seed_worst_fnr_ci": rep_fnr_ci,
                    "paired_vs_cosine_r0": {
                        "worst_group_fnr_diff": paired_fnr,
                        "accuracy": paired_acc,
                    },
                    "training_curves": curves,
                }
                results.append(result)
                boot = result["constrained"][boot_key]
                pf = paired_fnr[boot_key]
                print(
                    f"  => FNR@{BOOT_ALPHA}: {boot['worst_group_fnr_mean']:.2%}±"
                    f"{boot['worst_group_fnr_std']:.2%} "
                    f"FPR: {boot['worst_group_fpr_mean']:.2%}±{boot['worst_group_fpr_std']:.2%} "
                    f"p+q: {boot['p_plus_q_mean']:.3f}±{boot['p_plus_q_std']:.3f} "
                    f"cost={boot['merged_cost']:.3f} "
                    f"acc={accuracy_mean:.2%}±{accuracy_std:.2%} "
                    f"ΔFNR vs cos={pf['diff_point']:+.2%} p={pf['p_value']:.3f} "
                    f"Δacc vs cos={paired_acc['diff_point']:+.2%} p={paired_acc['p_value']:.3f}",
                    flush=True,
                )

    payload = {
        "config": CONFIG,
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "n_groups": N_GROUPS,
        "strategy_names": STRATEGY_NAMES,
        "split_overlap": split_overlap,
        "split_sizes": {
            "train_proper": int(len(train_proper["labels"])),
            "calib": int(len(calib["labels"])),
            "select_val": int(len(val["labels"])),
            "test": int(len(test["labels"])),
            "test_unique_captions": int(len(np.unique(test["ids"]))),
        },
        "reference": reference,
        "arms": results,
        "total_seconds": time.time() - start,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n总耗时 {time.time() - start:.1f}s; 写入 {CONFIG['output']}", flush=True)


if __name__ == "__main__":
    main()
