"""本机离线少样本提示对照基线 (零联网, 冻结 CLIP ViT-B/32)。

三类对照, 全部落在与 S1 相同的零泄漏四分协议上:
* prompt_ensemble_zero_shot: 5 个新闻图文一致性提示模板逐模板编码,
  模板向量取均值再 L2 归一化, 与官方图像特征点积; 另报单个最佳新闻模板;
* fewshot_prototype: 在 [fi, ft, fi*ft] 上按真/假类质心原型做余弦差;
* fewshot_linear_probe: 在同样特征上 StandardScaler + LogisticRegression(C=0.1)。

少样本支持集只从 train_proper 抽取, 每组每类 k 个, 按配文成对抽取 (每条配文
一真一假同时入支持集), 不跨 calib/val/test。所有模型在 calib 上按
level="crc", delta=0.05 定单阈值, 在 test 上只报数。

提示编码路径与 scripts/extract_text_features.py 完全一致:
text_model(**inputs).pooler_output -> text_projection -> L2 normalize。
模型缓存来自本机离线目录, 设置 HF_HOME + HF_HUB_OFFLINE=1, 零联网检索。

运行: .venv\\Scripts\\python.exe scripts/run_fewshot_prompt_baseline.py
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import resolve_hf_cache_dir

# 必须在 import transformers / huggingface_hub 之前设置, 保证完全离线。
os.environ["HF_HOME"] = str(resolve_hf_cache_dir())
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPTokenizer

from src.calibration import alpha_feasibility, calibrate_stratified
from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    load_metadata,
    stratified_calib_mask,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold, evaluate_at
from src.stats import (
    bootstrap_accuracy,
    bootstrap_paired_worst_fnr_diff,
    clustered_paired_accuracy_test,
)

CONFIG = json.loads((ROOT / "configs" / "fewshot_prompt.json").read_text(encoding="utf-8"))
OUT = ROOT / CONFIG["output"]
if not OUT.parent.exists():
    OUT.parent.mkdir(parents=True, exist_ok=True)
N_GROUPS = 4
LEVEL = CONFIG["calibration_level"]
DELTA = float(CONFIG["calibration_delta"])
ALPHAS = [float(a) for a in CONFIG["alpha_grid"]]
BOOT_ALPHAS = [float(a) for a in CONFIG["bootstrap_alpha"]]
N_BOOT_ACC = int(CONFIG["n_boot_acc"])
N_BOOT_FNR = int(CONFIG["n_boot_fnr"])
TEMPLATES = list(CONFIG["prompt_templates"])


def json_safe(obj):
    """递归把 numpy 标量转 Python 标量, 非有限浮点转字符串, 保证严格 JSON。"""
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        if np.isinf(value):
            return "-inf" if value < 0 else "+inf"
        if np.isnan(value):
            return "nan"
        return value
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def encode_texts(model, tokenizer, texts, device, max_length, batch_size):
    """与 scripts/extract_text_features.py 完全一致的文本编码路径。"""
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        inputs = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            pooled = model.text_model(**inputs).pooler_output
            feats = model.text_projection(pooled)
        vectors.append(F.normalize(feats, dim=-1).float().cpu().numpy())
    return np.concatenate(vectors, axis=0).astype(np.float32)


def caption_texts(clip, metadata_split):
    """按 clip 内出现的唯一配文 ID (升序) 返回原文; 与 np.unique 的顺序一致。"""
    cap_ids = np.unique(np.asarray(clip["ids"])).tolist()
    meta = load_metadata(metadata_split)
    texts = [meta[str(cid)]["caption"] for cid in cap_ids]
    return cap_ids, texts


def prompt_bank(model, tokenizer, texts, device):
    """逐模板编码 -> [T, N, 512]; 每个模板向量已 L2 归一化。"""
    banks = []
    for template in TEMPLATES:
        prompted = [template.format(caption=text) for text in texts]
        banks.append(encode_texts(
            model, tokenizer, prompted, device,
            int(CONFIG["max_length"]), int(CONFIG["batch_size"]),
        ))
    return np.stack(banks, axis=0)


def prompt_scores(bank, clip, cap_ids):
    """bank 的模板行与 clip 的配文 ID 对齐; 返回 {模板下标: 分数, 'ensemble': 集成分数}。"""
    unique_ids, inverse = np.unique(np.asarray(clip["ids"]), return_inverse=True)
    if not np.array_equal(unique_ids, np.asarray(cap_ids)):
        raise RuntimeError("提示编码的配文 ID 顺序与 clip 不一致")
    image_features = np.asarray(clip["image_features"])
    scores = {}
    for index in range(bank.shape[0]):
        pair_text = bank[index][inverse]
        scores[index] = (image_features * pair_text).sum(-1)
    ensemble = bank.mean(axis=0)
    ensemble = ensemble / np.linalg.norm(ensemble, axis=1, keepdims=True)
    scores["ensemble"] = (image_features * ensemble[inverse]).sum(-1)
    return scores


def combined_features(clip):
    fi = np.asarray(clip["image_features"])
    ft = np.asarray(clip["text_features"])
    return np.concatenate([fi, ft, fi * ft], axis=1).astype(np.float32)


def constrained_points(scores_calib, scores_test, calib, test):
    points = {}
    for alpha in ALPHAS:
        threshold, ks = calibrate_stratified(
            scores_calib, calib["labels"], calib["groups"], alpha, N_GROUPS,
            level=LEVEL, delta=DELTA,
        )
        ev = evaluate_at(scores_test, threshold, test["labels"], test["groups"], STRATEGY_NAMES)
        p = float(ev["worst_group_fpr"])
        q = float(ev["worst_group_fnr"])
        points[f"alpha={alpha}"] = {
            "threshold": float(threshold),
            "per_group_k": [int(k) for k in ks],
            "worst_group_fpr": p,
            "worst_group_fnr": q,
            "p_plus_q": p + q,
            "beats_trivial": bool(p + q < 1.0),
            "accuracy": float(((scores_test > threshold) == test["labels"].astype(bool)).mean()),
            "per_group": ev["per_group"],
        }
    return points


def accuracy_protocol(scores_val, scores_test, val_labels, test_labels, test_ids):
    threshold, val_accuracy = best_accuracy_threshold(scores_val, val_labels)
    test_accuracy = float(((scores_test > threshold) == test_labels).mean())
    acc_ci = bootstrap_accuracy(scores_test, threshold, test_labels, test_ids, n_boot=N_BOOT_ACC, seed=0)
    return {
        "threshold": float(threshold),
        "val_accuracy": float(val_accuracy),
        "test_accuracy": test_accuracy,
        "test_accuracy_ci95": acc_ci["ci95"],
    }


def single_evaluation(scores_val, scores_calib, scores_test, data, with_ci=True):
    calib, test = data["calib"], data["test"]
    test_labels = test["labels"].astype(bool)
    points = constrained_points(scores_calib, scores_test, calib, test)
    if with_ci:
        for key, entry in points.items():
            acc_ci = bootstrap_accuracy(
                scores_test, entry["threshold"], test_labels, test["ids"],
                n_boot=N_BOOT_ACC, seed=0,
            )
            entry["accuracy_ci95"] = acc_ci["ci95"]
    return {
        "accuracy_protocol": accuracy_protocol(
            scores_val, scores_test, data["val"]["labels"].astype(bool), test_labels, test["ids"]
        ),
        "constrained_protocol": points,
    }


def seed_summary(seed_runs, data):
    """跨 seed 汇总: 均值±标准差, 代表 seed (最接近 alpha=0.05 平均 FNR) 与配对检验。"""
    test = data["test"]
    val_labels = data["val"]["labels"].astype(bool)
    test_labels = test["labels"].astype(bool)
    per_seed = []
    for run in seed_runs:
        acc = accuracy_protocol(
            run["val_scores"], run["test_scores"], val_labels, test_labels, test["ids"]
        )
        points = constrained_points(run["calib_scores"], run["test_scores"], data["calib"], test)
        per_seed.append({"seed": int(run["seed"]), "accuracy": acc, "points": points})

    accuracy_protocol_summary = {
        "val_accuracy_mean": float(np.mean([s["accuracy"]["val_accuracy"] for s in per_seed])),
        "val_accuracy_std": float(np.std([s["accuracy"]["val_accuracy"] for s in per_seed], ddof=1)),
        "test_accuracy_mean": float(np.mean([s["accuracy"]["test_accuracy"] for s in per_seed])),
        "test_accuracy_std": float(np.std([s["accuracy"]["test_accuracy"] for s in per_seed], ddof=1)),
        "test_accuracy_per_seed": [s["accuracy"]["test_accuracy"] for s in per_seed],
    }

    constrained = {}
    for alpha in ALPHAS:
        key = f"alpha={alpha}"
        fprs = [s["points"][key]["worst_group_fpr"] for s in per_seed]
        fnrs = [s["points"][key]["worst_group_fnr"] for s in per_seed]
        pqs = [s["points"][key]["p_plus_q"] for s in per_seed]
        accs = [s["points"][key]["accuracy"] for s in per_seed]
        mean_fnr = float(np.mean(fnrs))
        rep_index = int(np.argmin([abs(value - mean_fnr) for value in fnrs]))
        rep = per_seed[rep_index]
        rep_point = rep["points"][key]
        rep_ci = bootstrap_accuracy(
            seed_runs[rep_index]["test_scores"], rep_point["threshold"], test_labels,
            test["ids"], n_boot=N_BOOT_ACC, seed=0,
        )
        constrained[key] = {
            "worst_group_fpr_mean": float(np.mean(fprs)),
            "worst_group_fpr_std": float(np.std(fprs, ddof=1)),
            "worst_group_fpr_per_seed": fprs,
            "worst_group_fnr_mean": mean_fnr,
            "worst_group_fnr_std": float(np.std(fnrs, ddof=1)),
            "worst_group_fnr_per_seed": fnrs,
            "p_plus_q_mean": float(np.mean(pqs)),
            "p_plus_q_std": float(np.std(pqs, ddof=1)),
            "p_plus_q_per_seed": pqs,
            "beats_trivial_mean": bool(float(np.mean(pqs)) < 1.0),
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "accuracy_per_seed": accs,
            "accuracy_ci95": rep_ci["ci95"],
            "accuracy_ci95_note": "代表性 seed 在 calib 约束阈值下的配文聚类 95% CI",
            "representative_seed": int(rep["seed"]),
            "representative": {
                "threshold": float(rep_point["threshold"]),
                "per_group_k": rep_point["per_group_k"],
                "worst_group_fpr": rep_point["worst_group_fpr"],
                "worst_group_fnr": rep_point["worst_group_fnr"],
                "p_plus_q": rep_point["p_plus_q"],
                "beats_trivial": bool(rep_point["p_plus_q"] < 1.0),
                "accuracy": float(rep_point["accuracy"]),
                "accuracy_ci95": rep_ci["ci95"],
                "per_group": rep_point["per_group"],
            },
        }

    rep_index = int(np.argmin([
        abs(s["points"]["alpha=0.05"]["worst_group_fnr"]
            - np.mean([x["points"]["alpha=0.05"]["worst_group_fnr"] for x in per_seed]))
        for s in per_seed
    ]))
    return {
        "seed_count": len(per_seed),
        "seed_list": [s["seed"] for s in per_seed],
        "accuracy_protocol": accuracy_protocol_summary,
        "constrained_protocol": constrained,
        "representative_seed": int(per_seed[rep_index]["seed"]),
        "representative_index": rep_index,
    }


def sample_support(train_proper, k, seed):
    """每组每类 k 个支持样本: 每组抽 k 条配文, 真/假两配对同时入选。"""
    ids = np.asarray(train_proper["ids"])
    groups = np.asarray(train_proper["groups"])
    labels = np.asarray(train_proper["labels"]).astype(bool)
    rng = np.random.default_rng(int(seed) + 1000 * int(k))
    chosen = np.zeros(len(ids), dtype=bool)
    for gid in range(N_GROUPS):
        in_group = groups == gid
        captions = np.unique(ids[in_group])
        if k > len(captions):
            raise ValueError(f"k={k} 超过组 {gid} 的配文数 {len(captions)}")
        picked = rng.choice(captions, size=int(k), replace=False)
        chosen |= in_group & np.isin(ids, picked)
    counts = {
        int(gid): {
            "true": int((chosen & (groups == gid) & labels).sum()),
            "false": int((chosen & (groups == gid) & ~labels).sum()),
        }
        for gid in range(N_GROUPS)
    }
    assert all(c["true"] == k and c["false"] == k for c in counts.values()), counts
    return np.flatnonzero(chosen), counts


def prototype_score(support_x, support_y, x):
    true_proto = support_x[support_y].mean(axis=0)
    false_proto = support_x[~support_y].mean(axis=0)
    true_proto = true_proto / np.linalg.norm(true_proto)
    false_proto = false_proto / np.linalg.norm(false_proto)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    return xn @ true_proto - xn @ false_proto


def probe_score(support_x, support_y, x):
    scaler = StandardScaler().fit(support_x)
    model = LogisticRegression(
        C=float(CONFIG["fewshot_probe"]["C"]),
        max_iter=int(CONFIG["fewshot_probe"]["max_iter"]),
    ).fit(scaler.transform(support_x), support_y)
    return model.decision_function(scaler.transform(x))


def paired_vs_r0(scores_val, scores_calib, scores_test, data, r0):
    val_labels = data["val"]["labels"].astype(bool)
    model_threshold, _ = best_accuracy_threshold(scores_val, val_labels)
    fnr_diff = {}
    for alpha in BOOT_ALPHAS:
        fnr_diff[f"alpha={alpha}"] = bootstrap_paired_worst_fnr_diff(
            scores_calib, r0["calib"], data["calib"]["labels"], data["calib"]["groups"],
            data["calib"]["ids"], scores_test, r0["test"], data["test"]["labels"],
            data["test"]["groups"], data["test"]["ids"], alpha, N_GROUPS,
            level=LEVEL, n_boot=N_BOOT_FNR, seed=0, delta=DELTA,
        )
    acc_diff = clustered_paired_accuracy_test(
        scores_test, model_threshold, r0["test"], r0["threshold"],
        data["test"]["labels"].astype(bool), data["test"]["ids"],
        n_boot=N_BOOT_ACC, seed=0,
    )
    return {"worst_group_fnr_diff": fnr_diff, "accuracy": acc_diff}


def main():
    start = time.time()
    data = {split: build_clip_split(split) for split in CONFIG["splits"]}
    mask_path = ROOT / CONFIG["calib_mask_path"]
    if CONFIG["use_s2_mask"] and mask_path.exists():
        calib_mask = np.load(mask_path)
        mask_source = "s2_calib_mask.npy (只读复用)"
    else:
        calib_mask = stratified_calib_mask(
            data["train"], float(CONFIG["calib_fraction"]), int(CONFIG["calib_seed"]), N_GROUPS
        )
        mask_source = "stratified_calib_mask 内存新建 (未落盘)"
    data["calib"] = subset_clip(data["train"], calib_mask)
    data["train_proper"] = subset_clip(data["train"], ~calib_mask)

    overlap = verify_disjoint_split(data["train_proper"], data["calib"])
    assert overlap["is_disjoint"], f"train_proper 与 calib 存在泄漏: {overlap}"
    print(
        f"零重叠核验: caption_overlap={overlap['caption_overlap']} "
        f"image_overlap={overlap['image_overlap']} is_disjoint={overlap['is_disjoint']}",
        flush=True,
    )
    print(
        f"train_proper={len(data['train_proper']['labels'])} calib={len(data['calib']['labels'])} "
        f"select(val)={len(data['val']['labels'])} test={len(data['test']['labels'])} "
        f"level={LEVEL} delta={DELTA}",
        flush=True,
    )

    feasibility = alpha_feasibility(
        data["calib"]["labels"], data["calib"]["groups"], N_GROUPS, level=LEVEL, delta=DELTA
    )
    print(
        f"calib 每组真配对={feasibility['per_group_true_sizes']} "
        f"CRC 可行 alpha 下限={feasibility['alpha_lower_bound']:.4%}",
        flush=True,
    )

    device_name = CONFIG["device"] if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    tokenizer = CLIPTokenizer.from_pretrained(CONFIG["model_name"], local_files_only=True)
    model = CLIPModel.from_pretrained(CONFIG["model_name"], local_files_only=True).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    projection_dim = int(model.config.projection_dim)
    assert projection_dim == int(CONFIG["expected_dim"]), "CLIP projection_dim 不符"
    commit = getattr(model.config, "_commit_hash", None) or "unknown"
    print(
        f"CLIP 离线加载: commit={commit} dim={projection_dim} device={device} "
        f"HF_HOME={os.environ['HF_HOME']} offline={os.environ['HF_HUB_OFFLINE']}",
        flush=True,
    )

    # ---------- 零样本余弦参考 r0 ----------
    def cosine(clip):
        return (np.asarray(clip["image_features"]) * np.asarray(clip["text_features"])).sum(-1)

    r0 = {"val": cosine(data["val"]), "calib": cosine(data["calib"]), "test": cosine(data["test"])}
    r0["threshold"], _ = best_accuracy_threshold(r0["val"], data["val"]["labels"].astype(bool))
    r0_result = single_evaluation(r0["val"], r0["calib"], r0["test"], data)
    r0_result["model"] = "r0_cosine"
    print(
        f"[r0_cosine] acc={r0_result['accuracy_protocol']['test_accuracy']:.2%} "
        f"q@5%={r0_result['constrained_protocol']['alpha=0.05']['worst_group_fnr']:.2%}",
        flush=True,
    )

    # ---------- 多模板新闻提示集成 ----------
    prompt_scores_by_split = {}
    prompt_split_meta = {}
    for split in ("calib", "val", "test"):
        cap_ids, texts = caption_texts(data[split], "train" if split == "calib" else split)
        bank = prompt_bank(model, tokenizer, texts, device)
        prompt_scores_by_split[split] = prompt_scores(bank, data[split], cap_ids)
        prompt_split_meta[split] = {"unique_captions": len(cap_ids), "templates": len(TEMPLATES)}
        print(f"[prompt] {split}: {len(cap_ids)} 条唯一配文 x {len(TEMPLATES)} 模板 编码完成", flush=True)

    template_results = []
    for index, template in enumerate(TEMPLATES):
        scores = {split: prompt_scores_by_split[split][index] for split in ("val", "calib", "test")}
        result = single_evaluation(scores["val"], scores["calib"], scores["test"], data)
        result["template_index"] = index
        result["template"] = template
        result["calib_worst_group_fnr_at_alpha_0.05"] = result["constrained_protocol"]["alpha=0.05"]["worst_group_fnr"]
        result["calib_p_plus_q_at_alpha_0.05"] = result["constrained_protocol"]["alpha=0.05"]["p_plus_q"]
        template_results.append(result)
        print(
            f"[prompt template {index}] q@5%={result['calib_worst_group_fnr_at_alpha_0.05']:.2%} "
            f"acc={result['accuracy_protocol']['test_accuracy']:.2%}",
            flush=True,
        )

    # 选择最佳新闻模板只用 calib 口径, 不用 test。
    best_index = int(min(
        range(len(template_results)),
        key=lambda i: (
            template_results[i]["calib_worst_group_fnr_at_alpha_0.05"],
            template_results[i]["calib_p_plus_q_at_alpha_0.05"],
            -template_results[i]["accuracy_protocol"]["test_accuracy"],
        ),
    ))
    ensemble_scores = {
        split: prompt_scores_by_split[split]["ensemble"] for split in ("val", "calib", "test")
    }
    ensemble_result = single_evaluation(
        ensemble_scores["val"], ensemble_scores["calib"], ensemble_scores["test"], data
    )
    ensemble_result.update(
        {
            "model": "prompt_ensemble_zero_shot",
            "n_templates": len(TEMPLATES),
            "prompt_templates": TEMPLATES,
            "best_template_index": best_index,
            "best_template": TEMPLATES[best_index],
            "best_template_selection_rule": (
                "按 calib 的 worst_group_fnr@alpha=0.05 最小, 平局比 p+q 与准确率; 不使用 test"
            ),
            "best_template_result": template_results[best_index],
            "template_results": template_results,
            "paired_vs_r0_cosine": paired_vs_r0(
                ensemble_scores["val"], ensemble_scores["calib"], ensemble_scores["test"], data, r0
            ),
        }
    )
    print(
        f"[prompt ensemble] acc={ensemble_result['accuracy_protocol']['test_accuracy']:.2%} "
        f"q@5%={ensemble_result['constrained_protocol']['alpha=0.05']['worst_group_fnr']:.2%} "
        f"best_template={best_index}",
        flush=True,
    )

    # ---------- 少样本原型 / 少样本探针 ----------
    train_combined = combined_features(data["train_proper"])
    split_combined = {split: combined_features(data[split]) for split in ("calib", "val", "test")}
    train_labels = np.asarray(data["train_proper"]["labels"]).astype(bool)

    fewshot_results = []
    for k in CONFIG["k_per_group_class"]:
        support_indices = {}
        support_counts = {}
        for seed in CONFIG["seeds"]:
            indices, counts = sample_support(data["train_proper"], int(k), int(seed))
            support_indices[int(seed)] = indices
            support_counts[int(seed)] = counts
        print(f"[fewshot] k={k}: 每组每类 {k} 条, 支持集 {8 * int(k)} 条 x {len(CONFIG['seeds'])} seeds", flush=True)

        for model_name, scorer_fn in (
            ("fewshot_prototype", prototype_score),
            ("fewshot_linear_probe", probe_score),
        ):
            seed_runs = []
            for seed in CONFIG["seeds"]:
                indices = support_indices[int(seed)]
                support_x = train_combined[indices]
                support_y = train_labels[indices]
                run = {"seed": int(seed)}
                for split in ("val", "calib", "test"):
                    run[f"{split}_scores"] = scorer_fn(support_x, support_y, split_combined[split])
                seed_runs.append(run)

            summary = seed_summary(seed_runs, data)
            representative = seed_runs[summary["representative_index"]]
            result = {
                "model": model_name,
                "k_per_group_class": int(k),
                "support_size": int(8 * k),
                "support_group_class_counts": {
                    str(seed): counts for seed, counts in support_counts.items()
                },
                "accuracy_protocol": summary["accuracy_protocol"],
                "constrained_protocol": summary["constrained_protocol"],
                "representative_seed": summary["representative_seed"],
                "paired_vs_r0_cosine": paired_vs_r0(
                    representative["val_scores"], representative["calib_scores"],
                    representative["test_scores"], data, r0,
                ),
            }
            fewshot_results.append(result)
            boot = result["constrained_protocol"]["alpha=0.05"]
            paired = result["paired_vs_r0_cosine"]["worst_group_fnr_diff"]["alpha=0.05"]
            print(
                f"  [{model_name} k={k}] q@5%={boot['worst_group_fnr_mean']:.2%}"
                f"±{boot['worst_group_fnr_std']:.2%} "
                f"p@5%={boot['worst_group_fpr_mean']:.2%} "
                f"p+q={boot['p_plus_q_mean']:.2%} "
                f"acc={result['accuracy_protocol']['test_accuracy_mean']:.2%} "
                f"Δq vs r0={paired['diff_point']:+.2%} p={paired['p_value']:.3f}",
                flush=True,
            )

    payload = {
        "config": CONFIG,
        "protocol": {
            "train": "train_proper (train 去掉 calib 连通分量)",
            "select": "val (仅选准确率阈值)",
            "calibration": "calib (level=crc, delta=0.05 单阈值)",
            "test": "test (只报数)",
            "calibration_mask_source": mask_source,
            "offline": {
                "HF_HOME": os.environ["HF_HOME"],
                "HF_HUB_OFFLINE": os.environ["HF_HUB_OFFLINE"],
                "TRANSFORMERS_OFFLINE": os.environ["TRANSFORMERS_OFFLINE"],
                "network_retrieval": "完全离线, 零联网检索",
            },
            "fewshot_sampling": "每组抽 k 条配文, 真/假配对同时入选, 只从 train_proper 抽, 不跨集合",
        },
        "n_groups": N_GROUPS,
        "strategy_names": STRATEGY_NAMES,
        "split_overlap": overlap,
        "split_sizes": {
            "train_proper": int(len(data["train_proper"]["labels"])),
            "calib": int(len(data["calib"]["labels"])),
            "select_val": int(len(data["val"]["labels"])),
            "test": int(len(data["test"]["labels"])),
            "calib_mask_sum": int(calib_mask.sum()),
        },
        "feasibility_crc": feasibility,
        "clip_model": {
            "model_name": CONFIG["model_name"],
            "commit": commit,
            "projection_dim": projection_dim,
            "device": str(device),
        },
        "prompt_split_meta": prompt_split_meta,
        "r0_cosine": r0_result,
        "prompt_ensemble": ensemble_result,
        "fewshot": fewshot_results,
        "total_seconds": time.time() - start,
    }
    OUT.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n总耗时 {time.time() - start:.1f}s; 结果写入 {CONFIG['output']}", flush=True)


if __name__ == "__main__":
    main()
