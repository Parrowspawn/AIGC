"""S1 基线全家桶 (零泄漏四分协议 + CRC 95% 置信度风险控制)。

协议:
* train_proper: 训练 theta / 拟合 C 之外的参数;
* val(select)  : 仅用于选超参数 C、低秩早停与跨 seed 选 best_lr;
* calib        : 独立校准集, 只按 level="crc", delta=0.05 定单一阈值;
* test         : 只报数。
train_proper 与 calib 由 data/splits/s2_calib_mask.npy 切出 (S2 连通分量零泄漏掩码),
加载后立刻调用 verify_disjoint_split 断言之。

模型:
* r0_cosine (零样本余弦);
* 逻辑回归基线: pure_image / pure_text / linear_probe /
  shortcut_deployable / shortcut_oracle / shortcut_construction_leak;
* 低秩双线性 ERM (复用 src.training.train_lowrank_bilinear, use_logit_head=True,
  select_metric="worst_group_fnr", select_alpha=0.05), 按 lr 跨 seed 平均选 best_lr,
  报跨 seed 均值±标准差与代表性 seed;
* 两个平凡操作点: all_true (fpr=0, fnr=1, p+q=1) 与 all_false (fpr=1, fnr=0, p+q=1)。

每个模型、每个 alpha 记录: worst_group_fpr(实测 p), worst_group_fnr(实测 q),
p_plus_q = p + q, 以及配文聚类准确率 95% 置信区间。

运行: .venv\\Scripts\\python.exe scripts/run_s1_baselines.py  (项目根目录)
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.calibration import alpha_feasibility, calibrate_stratified
from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    build_shortcut_features,
    stratified_calib_mask,
    subset_clip,
    verify_disjoint_split,
)
from src.evaluation import best_accuracy_threshold, evaluate_at
from src.stats import bootstrap_accuracy
from src.training import score_clip, train_lowrank_bilinear

CONFIG = json.loads((ROOT / "configs" / "s1_baselines.json").read_text(encoding="utf-8"))
OUT = ROOT / CONFIG["output"]
if not OUT.parent.exists():
    OUT.parent.mkdir(parents=True, exist_ok=True)
N_GROUPS = CONFIG["n_groups"]
LEVEL = CONFIG["calibration_level"]
DELTA = float(CONFIG["calibration_delta"])
ALPHAS = [float(a) for a in CONFIG["alpha_grid"]]
N_BOOT_ACC = int(CONFIG["n_boot_acc"])
BOOT_ALPHA = float(CONFIG["bootstrap_alpha"])


def threshold_json(value):
    """JSON 安全的阈值: 非有限值写成字符串, 避免 NaN/Infinity 破坏标准 JSON。"""
    value = float(value)
    if np.isinf(value):
        return "-inf" if value < 0 else "+inf"
    if np.isnan(value):
        return "nan"
    return value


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


def constrained_record(scores_calib, scores_test, calib, test, n_boot_acc=0):
    """CRC 分层校准 -> test 评估; n_boot_acc>0 时附加配文聚类准确率 95% CI。"""
    record = {}
    for alpha in ALPHAS:
        threshold, ks = calibrate_stratified(
            scores_calib, calib["labels"], calib["groups"], alpha, N_GROUPS,
            level=LEVEL, delta=DELTA,
        )
        ev = evaluate_at(scores_test, threshold, test["labels"], test["groups"], STRATEGY_NAMES)
        p = float(ev["worst_group_fpr"])
        q = float(ev["worst_group_fnr"])
        entry = {
            "threshold": threshold_json(threshold),
            "per_group_k": [int(k) for k in ks],
            "worst_group_fpr": p,
            "worst_group_fnr": q,
            "p_plus_q": p + q,
            "beats_trivial": bool(p + q < 1.0),
            "accuracy": float(ev["overall"]["accuracy"]),
            "per_group": ev["per_group"],
        }
        if n_boot_acc > 0:
            acc_ci = bootstrap_accuracy(
                scores_test, threshold, test["labels"], test["ids"], n_boot=n_boot_acc, seed=0
            )
            entry["accuracy_ci95"] = acc_ci["ci95"]
        record[f"alpha={alpha}"] = entry
    return record


def standard_evaluation(scores_val, scores_calib, scores_test, data, extra=None):
    """普通基线: val 选准确率阈值 + calib 做 CRC 约束校准, test 报数。"""
    val_labels = data["val"]["labels"].astype(bool)
    test_labels = data["test"]["labels"].astype(bool)
    acc_threshold, val_accuracy = best_accuracy_threshold(scores_val, val_labels)
    test_ev = evaluate_at(
        scores_test, acc_threshold, test_labels, data["test"]["groups"], STRATEGY_NAMES
    )
    acc_ci = bootstrap_accuracy(
        scores_test, acc_threshold, test_labels, data["test"]["ids"], n_boot=N_BOOT_ACC, seed=0
    )
    result = {
        "accuracy_protocol": {
            "threshold": threshold_json(acc_threshold),
            "val_accuracy": float(val_accuracy),
            "test": test_ev,
            "test_accuracy_ci95": acc_ci["ci95"],
        },
        "constrained_protocol": constrained_record(
            scores_calib, scores_test, data["calib"], data["test"], n_boot_acc=N_BOOT_ACC
        ),
    }
    if extra:
        result.update(extra)
    return result


def onehot(categories, values):
    index = {category: i for i, category in enumerate(categories)}
    matrix = np.zeros((len(values), len(categories)), dtype=np.float32)
    for i, value in enumerate(values):
        if value in index:
            matrix[i, index[value]] = 1.0
    return matrix


def assemble_features(clip, shortcut, kind, source_categories, topic_categories):
    if kind == "pure_image":
        return clip["image_features"]
    if kind == "pure_text":
        return clip["text_features"]
    if kind == "linear_probe":
        return np.concatenate(
            [
                clip["image_features"],
                clip["text_features"],
                clip["image_features"] * clip["text_features"],
            ],
            axis=1,
        )
    if kind in ("shortcut_deployable", "shortcut_oracle", "shortcut_construction_leak"):
        numeric_names = list(CONFIG["shortcut_deployable_numeric"])
        if kind == "shortcut_construction_leak":
            numeric_names += CONFIG["shortcut_leak_extra_numeric"]
        numeric = np.stack([shortcut[name] for name in numeric_names], axis=1).astype(np.float32)
        parts = [numeric]
        for name in CONFIG["shortcut_deployable_categorical"]:
            categories = source_categories if name == "source" else topic_categories
            parts.append(onehot(categories, shortcut[name]))
        if kind == "shortcut_oracle":
            parts.append(onehot(list(range(N_GROUPS)), clip["groups"]))
        return np.concatenate(parts, axis=1)
    raise ValueError(kind)


def fit_logistic(train_x, train_y, val_x, val_y):
    """在 train_proper 上拟合, 只按 val 准确率选 C。"""
    scaler = StandardScaler().fit(train_x)
    train_xs = scaler.transform(train_x)
    val_xs = scaler.transform(val_x)
    best = None
    for strength in CONFIG["logistic"]["C_grid"]:
        model = LogisticRegression(C=strength, max_iter=CONFIG["logistic"]["max_iter"])
        model.fit(train_xs, train_y)
        val_acc = float((model.predict(val_xs) == val_y).mean())
        if best is None or val_acc > best["val_accuracy"]:
            best = {"model": model, "scaler": scaler, "C": strength, "val_accuracy": val_acc}
    return best


def run_logistic_baselines(data, shortcut):
    # 类别词表只从 train_proper 取, 不把 calib/val/test 的类别信息带进编码。
    source_categories = sorted(set(shortcut["train_proper"]["source"]))
    topic_categories = sorted(set(shortcut["train_proper"]["topic"]))
    kinds = [
        "pure_image",
        "pure_text",
        "linear_probe",
        "shortcut_deployable",
        "shortcut_oracle",
        "shortcut_construction_leak",
    ]
    results = []
    for kind in kinds:
        train_x = assemble_features(
            data["train_proper"], shortcut["train_proper"], kind, source_categories, topic_categories
        )
        val_x = assemble_features(data["val"], shortcut["val"], kind, source_categories, topic_categories)
        calib_x = assemble_features(
            data["calib"], shortcut["calib"], kind, source_categories, topic_categories
        )
        test_x = assemble_features(
            data["test"], shortcut["test"], kind, source_categories, topic_categories
        )
        best = fit_logistic(train_x, data["train_proper"]["labels"], val_x, data["val"]["labels"])
        val_scores = best["model"].decision_function(best["scaler"].transform(val_x))
        calib_scores = best["model"].decision_function(best["scaler"].transform(calib_x))
        test_scores = best["model"].decision_function(best["scaler"].transform(test_x))
        result = standard_evaluation(
            val_scores, calib_scores, test_scores, data,
            extra={
                "model": kind,
                "feature_dim": int(train_x.shape[1]),
                "best_C": best["C"],
                "val_selection_accuracy": float(best["val_accuracy"]),
            },
        )
        results.append(result)
        acc = result["accuracy_protocol"]["test"]["overall"]["accuracy"]
        print(
            f"[logistic] {kind}: dim={train_x.shape[1]} C={best['C']} test_acc={acc:.2%}",
            flush=True,
        )
    return results


def run_cosine(data):
    def cosine(clip):
        return (clip["image_features"] * clip["text_features"]).sum(-1)

    result = standard_evaluation(
        cosine(data["val"]), cosine(data["calib"]), cosine(data["test"]), data,
        extra={"model": "r0_cosine", "feature_dim": int(data["test"]["image_features"].shape[1]),
               "trainable_params": 0},
    )
    results = [result]
    print(
        f"[r0] cosine test_acc={result['accuracy_protocol']['test']['overall']['accuracy']:.2%}",
        flush=True,
    )
    return results


def run_trivial(data):
    """两个平凡操作点: 全判真 / 全判假; 约束口径下 p+q=1。"""
    test = data["test"]
    n_test = len(test["labels"])
    zeros = np.zeros(n_test, dtype=np.float64)
    specs = [
        ("trivial_all_true", -np.inf, "pred_all_true"),
        ("trivial_all_false", np.inf, "pred_all_false"),
    ]
    results = []
    for name, threshold, rule in specs:
        ev = evaluate_at(zeros, threshold, test["labels"], test["groups"], STRATEGY_NAMES)
        acc_ci = bootstrap_accuracy(
            zeros, threshold, test["labels"], test["ids"], n_boot=N_BOOT_ACC, seed=0
        )
        p = float(ev["worst_group_fpr"])
        q = float(ev["worst_group_fnr"])
        template = {
            "threshold": threshold_json(threshold),
            "prediction_rule": rule,
            "per_group_k": [],
            "worst_group_fpr": p,
            "worst_group_fnr": q,
            "p_plus_q": p + q,
            "beats_trivial": bool(p + q < 1.0),
            "accuracy": float(ev["overall"]["accuracy"]),
            "accuracy_ci95": acc_ci["ci95"],
            "per_group": ev["per_group"],
        }
        result = {
            "model": name,
            "trivial_operating_point": True,
            "accuracy_protocol": {
                "threshold": threshold_json(threshold),
                "prediction_rule": rule,
                "test": ev,
                "test_accuracy_ci95": acc_ci["ci95"],
            },
            "constrained_protocol": {f"alpha={alpha}": copy.deepcopy(template) for alpha in ALPHAS},
        }
        results.append(result)
        print(f"[trivial] {name}: p={p:.2%} q={q:.2%} p+q={p + q:.2%}", flush=True)
    return results


def summarize_lowrank_runs(runs, data, rank, tag, selected_lr, lr_mean, val_metric):
    """同一 best_lr 下全部 seed 分别校准/评估, 汇总跨 seed 均值±标准差与代表 seed。"""
    val_labels = data["val"]["labels"].astype(bool)
    test_labels = data["test"]["labels"].astype(bool)

    per_seed = []
    for run in runs:
        acc_threshold, val_accuracy = best_accuracy_threshold(run["val_scores"], val_labels)
        test_accuracy = float(((run["test_scores"] > acc_threshold) == test_labels).mean())
        points = {}
        for alpha in ALPHAS:
            threshold, ks = calibrate_stratified(
                run["calib_scores"], data["calib"]["labels"], data["calib"]["groups"],
                alpha, N_GROUPS, level=LEVEL, delta=DELTA,
            )
            ev = evaluate_at(
                run["test_scores"], threshold, test_labels, data["test"]["groups"], STRATEGY_NAMES
            )
            p = float(ev["worst_group_fpr"])
            q = float(ev["worst_group_fnr"])
            points[f"alpha={alpha}"] = {
                "threshold": threshold,
                "per_group_k": [int(k) for k in ks],
                "worst_group_fpr": p,
                "worst_group_fnr": q,
                "p_plus_q": p + q,
                "accuracy": float(((run["test_scores"] > threshold) == test_labels).mean()),
                "per_group": ev["per_group"],
            }
        per_seed.append(
            {
                "seed": int(run["seed"]),
                "val_metric": float(run["val_metric"]),
                "val_accuracy": float(val_accuracy),
                "test_accuracy": test_accuracy,
                "points": points,
            }
        )

    accuracy_protocol = {
        "val_accuracy_mean": float(np.mean([s["val_accuracy"] for s in per_seed])),
        "val_accuracy_std": float(np.std([s["val_accuracy"] for s in per_seed], ddof=1)),
        "test_accuracy_mean": float(np.mean([s["test_accuracy"] for s in per_seed])),
        "test_accuracy_std": float(np.std([s["test_accuracy"] for s in per_seed], ddof=1)),
        "test_accuracy_per_seed": [s["test_accuracy"] for s in per_seed],
    }

    constrained = {}
    for alpha in ALPHAS:
        key = f"alpha={alpha}"
        fprs = [s["points"][key]["worst_group_fpr"] for s in per_seed]
        fnrs = [s["points"][key]["worst_group_fnr"] for s in per_seed]
        pqs = [s["points"][key]["p_plus_q"] for s in per_seed]
        accs = [s["points"][key]["accuracy"] for s in per_seed]
        mean_fnr = float(np.mean(fnrs))
        rep_idx = int(np.argmin([abs(v - mean_fnr) for v in fnrs]))
        rep = per_seed[rep_idx]
        rep_point = rep["points"][key]
        rep_ci = bootstrap_accuracy(
            runs[rep_idx]["test_scores"], rep_point["threshold"], test_labels,
            data["test"]["ids"], n_boot=N_BOOT_ACC, seed=0,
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
                "threshold": threshold_json(rep_point["threshold"]),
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

    return {
        "model": tag,
        "rank": int(rank),
        "trainable_params": int(2 * data["train_proper"]["image_features"].shape[1] * rank),
        "selected_lr": float(selected_lr),
        "select_metric": CONFIG["lowrank_erm"]["select_metric"],
        "select_alpha": float(CONFIG["lowrank_erm"]["select_alpha"]),
        "lr_mean_val_metric": [
            {"lr": float(lr), "mean_val_metric": float(value)} for lr, value in lr_mean.items()
        ],
        "best_lr_mean_val_metric": float(val_metric),
        "seed_count": len(per_seed),
        "seed_list": [int(run["seed"]) for run in runs],
        "accuracy_protocol": accuracy_protocol,
        "constrained_protocol": constrained,
        "representative_seed": int(
            min(
                per_seed,
                key=lambda s: abs(
                    s["points"][f"alpha={BOOT_ALPHA}"]["worst_group_fnr"]
                    - np.mean([x["points"][f"alpha={BOOT_ALPHA}"]["worst_group_fnr"] for x in per_seed])
                ),
            )["seed"]
        ),
    }


def run_lowrank(data):
    import torch

    cfg = CONFIG["lowrank_erm"]
    device_name = cfg["device"]
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    print(f"[lowrank] device={device} ranks={cfg['ranks']} lrs={cfg['learning_rates']}", flush=True)

    rank_payloads = {}
    for rank in cfg["ranks"]:
        lr_runs = {}
        for lr in cfg["learning_rates"]:
            seed_runs = []
            for seed in cfg["seeds"]:
                start = time.time()
                scorer, val_metric = train_lowrank_bilinear(
                    data["train_proper"], data["val"], int(rank), float(lr), int(seed), device,
                    batch_size=int(cfg["batch_size"]),
                    max_epochs=int(cfg["max_epochs"]),
                    patience=int(cfg["patience"]),
                    use_logit_head=bool(cfg["use_logit_head"]),
                    select_metric=cfg["select_metric"],
                    select_alpha=float(cfg["select_alpha"]),
                    n_groups=N_GROUPS,
                )
                seed_runs.append(
                    {
                        "seed": int(seed),
                        "val_metric": float(val_metric),
                        "val_scores": score_clip(scorer, data["val"], device),
                        "calib_scores": score_clip(scorer, data["calib"], device),
                        "test_scores": score_clip(scorer, data["test"], device),
                        "seconds": float(time.time() - start),
                    }
                )
            lr_runs[float(lr)] = seed_runs
            mean_metric = float(np.mean([r["val_metric"] for r in seed_runs]))
            print(
                f"[lowrank r{rank}] lr={lr} mean_val_{cfg['select_metric']}={mean_metric:.5f}",
                flush=True,
            )
        lr_mean = {lr: float(np.mean([r["val_metric"] for r in runs])) for lr, runs in lr_runs.items()}
        best_lr = min(lr_mean, key=lr_mean.get)
        best_runs = lr_runs[best_lr]
        payload = summarize_lowrank_runs(
            best_runs, data, int(rank), f"lowrank_erm_r{rank}", best_lr, lr_mean, lr_mean[best_lr]
        )
        rank_payloads[int(rank)] = payload
        boot = payload["constrained_protocol"][f"alpha={BOOT_ALPHA}"]
        print(
            f"[lowrank r{rank}] best_lr={best_lr} "
            f"FNR@{BOOT_ALPHA}={boot['worst_group_fnr_mean']:.2%}±{boot['worst_group_fnr_std']:.2%} "
            f"FPR@{BOOT_ALPHA}={boot['worst_group_fpr_mean']:.2%} "
            f"acc={payload['accuracy_protocol']['test_accuracy_mean']:.2%}",
            flush=True,
        )

    results = [rank_payloads[int(rank)] for rank in cfg["ranks"]]
    best_rank = min(rank_payloads, key=lambda rank: rank_payloads[rank]["best_lr_mean_val_metric"])
    best_payload = copy.deepcopy(rank_payloads[best_rank])
    best_payload["model"] = "lowrank_erm_best"
    best_payload["selected_rank"] = int(best_rank)
    results.append(best_payload)
    print(f"[lowrank] 跨 rank 选中 best_rank={best_rank}", flush=True)
    return results


def print_summary(results):
    print("\n=== 汇总 (test: 准确率 / 每组 alpha 校准下 p=FPR, q=FNR, p+q) ===", flush=True)
    for result in results:
        name = result["model"]
        if "constrained_protocol" not in result:
            continue
        for alpha in ALPHAS:
            key = f"alpha={alpha}"
            entry = result["constrained_protocol"][key]
            if "representative" in entry:
                fpr = entry["worst_group_fpr_mean"]
                fnr = entry["worst_group_fnr_mean"]
                pq = entry["p_plus_q_mean"]
                acc = entry["accuracy_mean"]
            else:
                fpr = entry["worst_group_fpr"]
                fnr = entry["worst_group_fnr"]
                pq = entry["p_plus_q"]
                acc = entry["accuracy"]
            print(
                f"{name:30s} alpha={alpha:<5.3f} p={fpr:6.2%} q={fnr:6.2%} "
                f"p+q={pq:6.2%} acc={acc:6.2%}",
                flush=True,
            )


def main():
    start = time.time()
    data = {split: build_clip_split(split) for split in CONFIG["splits"]}
    shortcut = {split: build_shortcut_features(split) for split in CONFIG["splits"]}

    mask_path = ROOT / CONFIG["calib_mask_path"]
    if CONFIG["use_s2_mask"] and mask_path.exists():
        calib_mask = np.load(mask_path)
        mask_source = "s2_calib_mask.npy (只读复用)"
    else:
        calib_mask = stratified_calib_mask(
            data["train"], float(CONFIG["calib_fraction"]), int(CONFIG["calib_seed"]), N_GROUPS
        )
        try:
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(mask_path, calib_mask)
            mask_source = "stratified_calib_mask 新建"
        except PermissionError as exc:
            mask_source = f"内存新建 (工作树无写权限, 未落盘: {exc})"
            print(f"警告: 无法写入 {mask_path}, 掩码仅保留在内存; {exc}", flush=True)

    data["calib"] = subset_clip(data["train"], calib_mask)
    data["train_proper"] = subset_clip(data["train"], ~calib_mask)
    shortcut["calib"] = subset_clip(shortcut["train"], calib_mask)
    shortcut["train_proper"] = subset_clip(shortcut["train"], ~calib_mask)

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

    results = []
    results += run_cosine(data)
    results += run_trivial(data)
    results += run_logistic_baselines(data, shortcut)
    results += run_lowrank(data)

    payload = {
        "config": CONFIG,
        "protocol": {
            "train": "train_proper (train 去掉 calib 连通分量)",
            "select": "val (仅选超参/早停/best_lr)",
            "calibration": "calib (只定单阈值, level=crc, delta=0.05)",
            "test": "test (只报数)",
            "primary_metric": "worst_group_fnr @ worst_group_fpr <= alpha",
            "calibration_mask_source": mask_source,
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
        "baselines": results,
        "total_seconds": time.time() - start,
    }
    OUT.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print_summary(results)
    print(f"\n总耗时 {time.time() - start:.1f}s; 结果写入 {CONFIG['output']}", flush=True)


if __name__ == "__main__":
    main()
