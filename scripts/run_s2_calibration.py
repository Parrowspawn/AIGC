"""S2 约束做实: 三分数据 + 分层校准(四口径对照) + alpha 校准图。

划分: train_proper(训theta) | calib(只定阈值, 从train分层留出) | select=val(只早停) | test(只报数)。
calib 与 train_proper 按 (caption_id, image_id) 连通分量整块切分, 保证配文/图像双零重叠。
判据: 名义 alpha 时, 四组最大实测误伤率(test) 应不高于 alpha (主口径有限样本高概率保证)。

主口径 (12 月 11 日裁决): ``level="crc", delta=0.05`` —— 训练条件有效的保形风险控制
(conformal risk control), 给出有限样本联合保证 P(存在某组 FPR_g > alpha) <= delta。
四档口径并列对照:
  * ``stratified_crc``        主口径 (level="crc", delta=0.05);
  * ``stratified_alpha``      每组按 alpha 的 conformal 下分位 (边缘期望);
  * ``stratified_bonferroni`` 每组按 alpha/G 的保守分位 (联合界);
  * ``pooled``                不分层对照。
顶层 ``"stratified"`` 指向主口径 ``stratified_crc``, 并显式标注
``calibration_level="crc"``。每项均补充 ``p_plus_q = worst_group_fpr + worst_group_fnr``。

运行: .venv\\Scripts\\python.exe scripts/run_s2_calibration.py  (项目根目录)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.calibration import alpha_feasibility, calibrate_pooled, calibrate_stratified
from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    stratified_calib_mask,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import evaluate_at
from src.training import score_clip, train_lowrank_bilinear

CONFIG = json.loads((ROOT / "configs" / "s2_calibration.json").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "results" / "s2_calibration.json"
SPLIT_DIR = ROOT / "data" / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
MASK_PATH = SPLIT_DIR / "s2_calib_mask.npy"
N_GROUPS = CONFIG["n_groups"]
# 主口径: 训练条件有效的保形风险控制 (CRC), delta 为失败概率上界。
LEVEL = CONFIG.get("calibration_level", "crc")
DELTA = float(CONFIG.get("calibration_delta", 0.05))


def probe_features(clip):
    return np.concatenate(
        [clip["image_features"], clip["text_features"], clip["image_features"] * clip["text_features"]],
        axis=1,
    )


def cosine_scores(clip):
    return (clip["image_features"] * clip["text_features"]).sum(-1)


def _stratified_entry(ev, threshold, ks):
    p = ev["worst_group_fpr"]
    q = ev["worst_group_fnr"]
    return {
        "threshold": float(threshold),
        "per_group_k": [int(k) for k in ks],
        "worst_group_fpr": p,
        "worst_group_fnr": q,
        "p_plus_q": float(p + q),
        "overall_fpr": ev["overall"]["fpr"],
    }


def make_plot(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans SC", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    models = results["models"]
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharex=True, sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, (name, rows) in zip(axes, models.items()):
        nominal = [row["nominal_alpha"] for row in rows]
        crc = [row["stratified_crc"]["worst_group_fpr"] for row in rows]
        per_group = [row["stratified_alpha"]["worst_group_fpr"] for row in rows]
        pool = [row["pooled"]["worst_group_fpr"] for row in rows]
        ax.plot(
            nominal, crc, "o-", linewidth=2.5,
            label="分层保形风险控制（95% 置信）\nstratified CRC (95% conf)",
        )
        ax.plot(nominal, per_group, "^--", label="每组名义分位数 (per-group α)")
        ax.plot(nominal, pool, "s:", label="不分层对照 (pooled)")
        ax.plot(nominal, nominal, "k:", label="y=x (target)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name)
        ax.set_xlabel("nominal alpha")
        ax.set_ylabel("worst-group empirical FPR (test)")
        ax.legend(fontsize=7)
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "data" / "results" / "s2_alpha_calibration.png", dpi=150)
    plt.close(fig)


def main():
    import torch

    start = time.time()
    train = build_clip_split("train")
    val = build_clip_split("val")
    test = build_clip_split("test")
    # 直接加载已有的零泄漏连通分量掩码; 仅当文件不存在时才重新生成并落盘,
    # 以免覆盖并行任务正在使用的掩码。
    if MASK_PATH.exists():
        calib_mask = np.load(MASK_PATH)
        print(f"加载已有零泄漏掩码 {MASK_PATH} (calib={int(calib_mask.sum())})", flush=True)
    else:
        calib_mask = stratified_calib_mask(
            train, CONFIG["calib_fraction"], CONFIG["seed"], N_GROUPS
        )
        np.save(MASK_PATH, calib_mask)
        print(f"掩码不存在, 已重新生成并写入 {MASK_PATH}", flush=True)
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)

    # 三分自检: train_proper 与 calib 必须在配文与图像上都零重叠, 否则校准泄漏。
    overlap = verify_disjoint_split(train_proper, calib)
    assert overlap["is_disjoint"], f"train_proper 与 calib 存在泄漏: {overlap}"
    assert overlap["caption_overlap"] == 0 and overlap["image_overlap"] == 0
    print(
        f"零重叠核验: caption_overlap={overlap['caption_overlap']} "
        f"image_overlap={overlap['image_overlap']} is_disjoint={overlap['is_disjoint']}",
        flush=True,
    )

    feasibility = alpha_feasibility(calib["labels"], calib["groups"], N_GROUPS)
    feasibility_levels = {
        level: alpha_feasibility(
            calib["labels"], calib["groups"], N_GROUPS, level=level, delta=DELTA
        )
        for level in ("alpha", "alpha/G", "crc")
    }
    calib_per_group = {
        int(gid): {
            "total": int((calib["groups"] == gid).sum()),
            "true_pairs": int((calib["labels"] & (calib["groups"] == gid)).sum()),
            "false_pairs": int((~calib["labels"] & (calib["groups"] == gid)).sum()),
        }
        for gid in range(N_GROUPS)
    }
    print(
        f"train_proper={len(train_proper['labels'])} calib={len(calib['labels'])} "
        f"select(val)={len(val['labels'])} test={len(test['labels'])}",
        flush=True,
    )
    print(
        f"calib 每组样本数: {calib_per_group}",
        flush=True,
    )
    print(
        f"calib 每组真配对: {feasibility['per_group_true_sizes']}  alpha下限={feasibility['alpha_lower_bound']:.4%} "
        f"| 主口径 level={LEVEL} delta={DELTA}",
        flush=True,
    )

    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    models = {"r0_cosine": {"calib": cosine_scores(calib), "test": cosine_scores(test)}}
    scaler = StandardScaler().fit(probe_features(train_proper))
    probe = LogisticRegression(C=CONFIG["probe_C"], max_iter=2000).fit(
        scaler.transform(probe_features(train_proper)), train_proper["labels"]
    )
    models["linear_probe"] = {
        "calib": probe.decision_function(scaler.transform(probe_features(calib))),
        "test": probe.decision_function(scaler.transform(probe_features(test))),
    }
    scorer, val_loss = train_lowrank_bilinear(
        train_proper, val, CONFIG["lowrank_rank"], CONFIG["lowrank_lr"], CONFIG["seed"], device,
        max_epochs=CONFIG["max_epochs"], patience=CONFIG["patience"], use_logit_head=True,
    )
    models[f"lowrank_erm_r{CONFIG['lowrank_rank']}"] = {
        "calib": score_clip(scorer, calib, device),
        "test": score_clip(scorer, test, device),
    }

    results = {
        "config": CONFIG,
        "calibration_level": LEVEL,
        "calibration_delta": DELTA,
        "split_overlap": overlap,
        "feasibility": feasibility,
        "feasibility_levels": feasibility_levels,
        "split_sizes": {
            "train_proper": int(len(train_proper["labels"])),
            "calib": int(len(calib["labels"])),
            "select_val": int(len(val["labels"])),
            "test": int(len(test["labels"])),
            "calib_per_group": calib_per_group,
        },
        "lowrank_val_loss": val_loss,
        "models": {},
    }
    for name, scores in models.items():
        rows = []
        for alpha in CONFIG["alpha_grid"]:
            # 主口径: 训练条件有效的保形风险控制 (95% 置信)。
            t_crc, ks_crc = calibrate_stratified(
                scores["calib"], calib["labels"], calib["groups"], alpha, N_GROUPS,
                level=LEVEL, delta=DELTA,
            )
            # 对照 1: 每组按 alpha 的 conformal 分位。
            t_alpha, ks_alpha = calibrate_stratified(
                scores["calib"], calib["labels"], calib["groups"], alpha, N_GROUPS, level="alpha"
            )
            # 对照 2: 每组按 alpha/G 的保守 Bonferroni 分位。
            t_bonf, ks_bonf = calibrate_stratified(
                scores["calib"], calib["labels"], calib["groups"], alpha, N_GROUPS, level="alpha/G"
            )
            # 对照 3: 不分层 pooled。
            t_pool, _ = calibrate_pooled(scores["calib"], calib["labels"], alpha)

            ev_crc = evaluate_at(scores["test"], t_crc, test["labels"], test["groups"], STRATEGY_NAMES)
            ev_alpha = evaluate_at(scores["test"], t_alpha, test["labels"], test["groups"], STRATEGY_NAMES)
            ev_bonf = evaluate_at(scores["test"], t_bonf, test["labels"], test["groups"], STRATEGY_NAMES)
            ev_pool = evaluate_at(scores["test"], t_pool, test["labels"], test["groups"], STRATEGY_NAMES)

            entry_crc = {
                **_stratified_entry(ev_crc, t_crc, ks_crc),
                "level": LEVEL,
                "delta": DELTA,
            }
            rows.append(
                {
                    "nominal_alpha": alpha,
                    # 主口径 (12 月 11 日裁决): CRC, delta=0.05。
                    "stratified_crc": entry_crc,
                    # 顶层别名: 指向主口径, 并显式标注口径。
                    "stratified": {
                        **entry_crc,
                        "calibration_level": LEVEL,
                        "note": "主口径: 训练条件有效的保形风险控制 (CRC), delta=0.05",
                    },
                    # 对照: 每组按 alpha 的 conformal 下分位 (不是 Bonferroni)。
                    "stratified_alpha": _stratified_entry(ev_alpha, t_alpha, ks_alpha),
                    # 对照: 每组按 alpha/G 的保守联合界口径。
                    "stratified_bonferroni": _stratified_entry(ev_bonf, t_bonf, ks_bonf),
                    # 对照: 不分层 pooled (控整体误伤率, 最坏组会偏离名义)。
                    "pooled": {
                        "threshold": float(t_pool),
                        "worst_group_fpr": ev_pool["worst_group_fpr"],
                        "worst_group_fnr": ev_pool["worst_group_fnr"],
                        "p_plus_q": float(ev_pool["worst_group_fpr"] + ev_pool["worst_group_fnr"]),
                    },
                }
            )
        results["models"][name] = rows
        print(
            f"\n[{name}] 名义alpha -> 最坏组实测误伤率 "
            f"(crc主口径 / 每组alpha / alpha/G / pooled) 与漏放率/p+q",
            flush=True,
        )
        for row in rows:
            crc = row["stratified_crc"]
            print(
                f"  alpha={row['nominal_alpha']:.3%}"
                f"  FPR: CRC={crc['worst_group_fpr']:.3%}"
                f" 每组={row['stratified_alpha']['worst_group_fpr']:.3%}"
                f" alpha/G={row['stratified_bonferroni']['worst_group_fpr']:.3%}"
                f" pooled={row['pooled']['worst_group_fpr']:.3%}"
                f"  | FNR(CRC)={crc['worst_group_fnr']:.2%}"
                f"  p+q(CRC)={crc['p_plus_q']:.3f}",
                flush=True,
            )
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    make_plot(results)
    print(f"\n总耗时 {time.time() - start:.1f}s; 结果写入 {OUT}; 校准图 data/results/s2_alpha_calibration.png", flush=True)


if __name__ == "__main__":
    main()
