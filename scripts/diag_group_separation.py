"""分离度诊断: 不做任何训练, 只回答一个问题——

在"单阈值 + 最坏组误伤率 <= alpha"的约束下, 现有分数的漏放率(FNR)天花板在哪里。

为什么需要: 约束口径的 FNR 由 ROC 的低误伤率段决定, 光看准确率看不出这一步。
逐组报 AUC、同配文内的排序正确率、以及 FPR=alpha 时的 FNR; 后者是"哪怕阈值由上帝
按组挑", 也只能达到的位置, 因此是任何阈值策略的天花板。

用法: .venv\\Scripts\\python.exe scripts\\diag_group_separation.py [split]
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import roc_auc_score

from src.datasets import STRATEGY_NAMES, build_clip_split, load_annotations

ALPHAS = (0.01, 0.05, 0.10)


def cosine_scores(clip):
    return (clip["image_features"].astype(np.float64) * clip["text_features"].astype(np.float64)).sum(-1)


def conformal_threshold(scores, labels, alpha):
    """每组真配对的 conformal 下分位阈值 (与 calibration.calibrate_stratified 同口径)。"""
    true_scores = np.sort(scores[labels])
    n = len(true_scores)
    k = int(np.floor((n + 1) * alpha))
    if k < 1:
        return float("-inf")
    if k >= n:
        return float(true_scores[-1])
    return float(true_scores[k - 1])


def rates(scores, labels, threshold):
    pred = scores > threshold
    return float((~pred[labels]).mean()), float(pred[~labels].mean())


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    clip = build_clip_split(split)
    ann = load_annotations(split)
    scores = cosine_scores(clip)
    labels = clip["labels"].astype(bool)
    groups = clip["groups"]
    caps = np.array([a["id"] for a in ann])

    # 每条配文恰出现两次 (一真一假), 同配文比较才是"判别这对"的真实能力
    pair = defaultdict(dict)
    for i, cap in enumerate(caps):
        pair[cap][bool(labels[i])] = scores[i]
    paired = [(cap, v[True], v[False]) for cap, v in pair.items() if True in v and False in v]
    cap_group = {cap: int(groups[caps == cap][0]) for cap, _, _ in paired}

    print(f"[{split}] 样本 {len(scores)}  配文 {len(pair)}  可用配对 {len(paired)}")
    print()
    header = "组".ljust(28) + "n".rjust(6) + "AUC".rjust(8) + "同配文排序".rjust(12)
    for alpha in ALPHAS:
        header += f"FNR@{alpha:.0%}".rjust(10)
    print(header)
    for gid, name in STRATEGY_NAMES.items():
        mask = groups == gid
        auc = roc_auc_score(labels[mask], scores[mask])
        rows = [r for r in paired if cap_group[r[0]] == gid]
        rank_acc = float(np.mean([1.0 if t > f else 0.0 for _, t, f in rows]))
        line = f"{name:28s}{int(mask.sum()):6d}{auc:8.3f}{rank_acc:12.3f}"
        for alpha in ALPHAS:
            threshold = conformal_threshold(scores[mask], labels[mask], alpha)
            _, fnr = rates(scores[mask], labels[mask], threshold)
            line += f"{fnr:10.2%}"
        print(line)

    print()
    print("单阈值 (min 各组 alpha 分位) —— 现行口径下的最坏组:")
    for alpha in ALPHAS[:2]:
        single = min(
            conformal_threshold(scores[groups == gid], labels[groups == gid], alpha)
            for gid in STRATEGY_NAMES
        )
        worst_fpr = worst_fnr = -1.0
        for gid in STRATEGY_NAMES:
            mask = groups == gid
            fpr, fnr = rates(scores[mask], labels[mask], single)
            worst_fpr, worst_fnr = max(worst_fpr, fpr), max(worst_fnr, fnr)
        print(f"  alpha={alpha:.0%}  阈值={single:.4f}  最坏组 FPR={worst_fpr:.2%}  最坏组 FNR={worst_fnr:.2%}")

    print()
    print(f"整体 AUC={roc_auc_score(labels, scores):.3f}  "
          f"整体同配文排序={np.mean([1.0 if t > f else 0.0 for _, t, f in paired]):.3f}")


if __name__ == "__main__":
    main()
