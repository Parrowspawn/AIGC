import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "newsclippings" / "merged_balanced"
IMG = ROOT / "data" / "embeddings" / "clip_image_embeddings"
TXT = ROOT / "data" / "features" / "text"
OUT = ROOT / "data" / "results"
OUT.mkdir(parents=True, exist_ok=True)

STRATEGY_NAMES = {
    0: "semantics_clip_text_image",
    1: "semantics_clip_text_text",
    2: "scene_resnet_place",
    3: "person_sbert_text_text",
}


def load_split(split):
    ann = json.loads((ANN / f"{split}.json").read_text(encoding="utf-8"))["annotations"]
    with (IMG / f"clip_image_embeddings_{split}.pkl").open("rb") as handle:
        img = pickle.load(handle)
    with (TXT / f"clip_text_{split}.pkl").open("rb") as handle:
        txt = pickle.load(handle)
    scores = np.array(
        [float(np.dot(img[a["image_id"]], txt[a["id"]])) for a in ann],
        dtype=np.float64,
    )
    labels = np.array([not a["falsified"] for a in ann])
    groups = np.array([a["source_dataset"] for a in ann])
    return scores, labels, groups


def rates(pred, labels):
    true_mask = labels
    false_mask = ~labels
    fpr = float((~pred[true_mask]).mean())
    fnr = float(pred[false_mask].mean())
    acc = float((pred == labels).mean())
    return acc, fpr, fnr


val_scores, val_labels, _ = load_split("val")
test_scores, test_labels, test_groups = load_split("test")

thresholds = np.linspace(val_scores.min(), val_scores.max(), 2001)
val_accs = ((val_scores[None, :] > thresholds[:, None]) == val_labels[None, :]).mean(axis=1)
best_idx = int(np.argmax(val_accs))
threshold = float(thresholds[best_idx])
val_acc = float(val_accs[best_idx])

test_pred = test_scores > threshold
overall = rates(test_pred, test_labels)
per_group = {}
for gid, name in STRATEGY_NAMES.items():
    mask = test_groups == gid
    per_group[name] = rates(test_pred[mask], test_labels[mask])

result = {
    "model": "r=0 余弦基线 (官方图特征 x 自提文特征)",
    "threshold_selected_on": "val",
    "threshold": threshold,
    "val_accuracy": val_acc,
    "test_overall": {"accuracy": overall[0], "fpr": overall[1], "fnr": overall[2]},
    "test_per_group": {
        name: {"accuracy": v[0], "fpr": v[1], "fnr": v[2]} for name, v in per_group.items()
    },
    "score_stats": {
        "test_true_mean": float(test_scores[test_labels].mean()),
        "test_false_mean": float(test_scores[~test_labels].mean()),
    },
}
(OUT / "r0_baseline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"val 选阈值: {threshold:.4f} (val 准确率 {val_acc:.2%})")
print(f"test 总体准确率: {overall[0]:.2%}  误伤率 {overall[1]:.2%}  漏放率 {overall[2]:.2%}")
for name, v in per_group.items():
    print(f"  {name}: 准确率 {v[0]:.2%}  误伤 {v[1]:.2%}  漏放 {v[2]:.2%}")
print(f"真配对平均分 {result['score_stats']['test_true_mean']:.4f} / 假配对平均分 {result['score_stats']['test_false_mean']:.4f}")
print("结果已写入 data/results/r0_baseline.json")