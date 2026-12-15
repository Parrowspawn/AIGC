"""实验任务 3: 人工智能改写配文对照与小型中文验证集实验。

数据构造 (严格协议):
* 从官方 test 集按 source_dataset ∈ {0,1,2,3} 分层随机不放回抽取 200 条唯一配文
  (每策略 50 条, 固定随机种子 20261215, ``np.random.default_rng(seed + gid)``),
  每条配文对应 1 条真配对 + 1 条假配对, 共 400 条真假配对的同源子集。
* 200 条英文改写 (news-style paraphrase, 保留全部实体/数字/事实主张) 与 200 条
  中文翻译改写均由 DeepSeek-LLM 逐条生成并持久化:
    data/aigc_rewrite/en_rewrite_200.json
    data/aigc_rewrite/zh_val_200.json
  脚本默认只加载并校验这两份数据集, 不在运行时调用任何外部接口或规则改写器。
* 英文改写内容保持校验: 以 visualnews_metadata 的 ``caption_entities_spacy``
  + 原文数字词为实体项, 计算实体保留率 (内容词全保留或实体字母数字串出现),
  并计算词级 Jaccard 重叠; 要求整体平均实体保留率 >= 0.85、逐条非空且非照抄、
  Jaccard 位于 [0.25, 0.85]。校验失败直接断言报错 (开发阶段已逐条迭代至全部达标)。
* 文本编码严格复用 scripts/extract_text_features.py 的离线路径:
  HF_HOME = str(resolve_hf_cache_dir()), HF_HUB_OFFLINE = "1",
  model = openai/clip-vit-base-patch32, max_length = 77,
  text_model(**inputs).pooler_output -> text_projection -> L2 归一化; 并自检
  同句不同批最大偏差 < 1e-4, 且与既有 data/features/text/clip_text_test.pkl 对齐。
* 评测协议: 所有模型只在原始英文零泄漏 train_proper / val / calib 上训练与选模,
  阈值只在原始英文 calib 上按 CRC (level="crc", delta=0.05) 一次性确定,
  不看改写集与中文集; 随后在三套同源 400 对子集 (原始英文 / AI 改写英文 / 中文)
  上分别评估, 并计算 "改写-原始" 与 "中文-原始" 的配文聚类配对差值 95% 置信区间。
* 预留 --api-base / --api-model (以及 --api-generate) 以便日后通过 OpenAI 兼容
  接口扩展生成更大样本; 默认流程完全离线, 只读取持久化数据集。

运行:
  .venv\\Scripts\\python.exe scripts\\run_aigc_rewrite_zh.py
  .venv\\Scripts\\python.exe scripts\\run_aigc_rewrite_zh.py --sample-only --sample-out <tmp.json>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import (
    STRATEGY_NAMES,
    build_clip_split,
    load_annotations,
    load_metadata,
    resolve_hf_cache_dir,
    stratified_calib_mask,
    subset_clip,
    verify_disjoint_split,
)

# 必须在导入 transformers 之前设置, 与 scripts/extract_text_features.py 完全一致。
os.environ["HF_HOME"] = str(resolve_hf_cache_dir())
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPTokenizer
from transformers.utils import logging as hf_logging

# 抑制加载进度条与超长序列提示; 截断比例仍由 token_length_stats 显式统计并写入结果。
hf_logging.set_verbosity_error()

from src.calibration import calibrate_stratified
from src.evaluation import best_accuracy_threshold
from src.lowrank_scorer import LowRankBilinearScorer
from src.stats import cluster_index, worst_group_fnr, worst_group_fpr
from src.training import score_clip, train_lowrank_bilinear

CONFIG_PATH = ROOT / "configs" / "exp_aigc_rewrite_zh.json"
IMG_DIR = ROOT / "data" / "embeddings" / "clip_image_embeddings"
TXT_DIR = ROOT / "data" / "features" / "text"
SET_NAMES = ("original_en", "rewrite_en", "zh_val")
SET_LABELS = {
    "original_en": "原始人写英文",
    "rewrite_en": "AI 改写英文",
    "zh_val": "中文验证集",
}

# ---------------------------------------------------------------------------
# 内容保持校验 (实体保留率 / 词级 Jaccard)
# ---------------------------------------------------------------------------

STOPWORDS = frozenset(
    """
a an the and or but if then else of to in on at by for with from as into over under about
after before during between through against among near off out up down
is are was were be been being am do does did doing have has had having
this that these those it its he him his she her they them their we us our you your i me my
not no nor so than too very can will just should now
s t re ve ll d m nt
""".split()
)
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _camel_split(text: str) -> str:
    return _CAMEL_RE.sub(" ", str(text))


def tokenize(text: str) -> list[str]:
    """小写 + 驼峰拆词 + 字母数字切分 (兼容元数据中缺空格/连写的实体)。"""
    return _TOKEN_RE.findall(_camel_split(text).lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def normalize_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _camel_split(text).lower())


def entity_retention(original: str, rewrite: str, entities: list) -> tuple[float, dict]:
    """实体保留率: spacy 实体 + 原文数字词在改写中的保留比例。

    每个 spacy 实体视为一项: 其内容词全部出现在改写词集合中, 或实体的字母数字
    拼接串 (长度 >= 4) 出现在改写的字母数字拼接串中 (容忍连写/缺空格), 记为保留。
    原文每个独立数字词各视为一项 (允许 4,000 与 4000 等拼接形式等价)。
    若既无实体也无数字, 回退到核心实词保留率。
    """
    rw_tokens = set(tokenize(rewrite))
    rw_norm = normalize_alnum(rewrite)
    total = 0
    matched = 0
    missed = []
    for entity in entities or []:
        name = entity[0] if isinstance(entity, (list, tuple)) else str(entity)
        total += 1
        ct = content_tokens(name) or tokenize(name)
        token_ok = bool(ct) and all(t in rw_tokens for t in ct)
        norm = normalize_alnum(name)
        norm_ok = len(norm) >= 4 and norm in rw_norm
        ok = token_ok or norm_ok
        matched += int(ok)
        if not ok:
            missed.append(name)
    numbers = [t for t in tokenize(original) if t.isdigit()]
    for num in numbers:
        total += 1
        ok = num in rw_tokens or (len(num) >= 3 and num in rw_norm)
        matched += int(ok)
        if not ok:
            missed.append(f"#{num}")
    if total == 0:
        orig_ct = set(content_tokens(original))
        if not orig_ct:
            return 1.0, {"total": 0, "matched": 0, "missed": [], "fallback": True}
        hit = len(orig_ct & rw_tokens)
        return hit / len(orig_ct), {
            "total": len(orig_ct),
            "matched": hit,
            "missed": sorted(orig_ct - rw_tokens),
            "fallback": True,
        }
    return matched / total, {
        "total": total,
        "matched": matched,
        "missed": missed,
        "fallback": False,
    }


def token_jaccard(original: str, rewrite: str) -> float:
    a = set(tokenize(original))
    b = set(tokenize(rewrite))
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def alpha_key(alpha: float) -> str:
    alpha = float(alpha)
    return f"alpha={alpha:.2f}" if alpha >= 0.01 else f"alpha={alpha:.3f}"


def threshold_json(value: float):
    value = float(value)
    if np.isinf(value):
        return "-inf" if value < 0 else "+inf"
    if np.isnan(value):
        return "nan"
    return value


def json_safe(obj):
    """递归转为严格 JSON 可序列化对象 (非有限浮点转字符串)。"""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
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


def summarize(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "per_seed": [float(v) for v in arr],
    }


# ---------------------------------------------------------------------------
# 确定性分层抽样
# ---------------------------------------------------------------------------


def deterministic_sample(annotations: list[dict], seed: int, n_per_group: int, n_groups: int):
    """按 source_dataset 分层, 每组抽取 n_per_group 条唯一 caption_id。

    每条配文在 annotations 中恰好出现两次 (一真一假) 且 source_dataset 相同;
    组内候选按 caption_id 升序排列后, 用 np.random.default_rng(seed + gid) 作
    不放回抽取, 选中集合再升序排列。返回 [(group, caption_id), ...]。
    """
    by_caption: dict[int, list[dict]] = defaultdict(list)
    for row in annotations:
        by_caption[int(row["id"])].append(row)
    for cid, rows in by_caption.items():
        if len(rows) != 2:
            raise AssertionError(f"caption {cid} 出现 {len(rows)} 次, 期望 1 真 + 1 假")
        if len({int(r["source_dataset"]) for r in rows}) != 1:
            raise AssertionError(f"caption {cid} 跨组出现")
        if sorted(bool(r["falsified"]) for r in rows) != [False, True]:
            raise AssertionError(f"caption {cid} 不是一真一假配对")
    groups: dict[int, list[int]] = defaultdict(list)
    for cid, rows in by_caption.items():
        groups[int(rows[0]["source_dataset"])].append(cid)
    picked: list[tuple[int, int]] = []
    for gid in range(n_groups):
        ids = sorted(groups.get(gid, []))
        if len(ids) < n_per_group:
            raise AssertionError(f"组 {gid} 仅有 {len(ids)} 条唯一配文, 不足 {n_per_group}")
        rng = np.random.default_rng(int(seed) + gid)
        choice = rng.choice(np.asarray(ids, dtype=np.int64), size=int(n_per_group), replace=False)
        picked.extend((gid, int(cid)) for cid in sorted(int(x) for x in choice))
    return picked


def collect_sample_records(cfg: dict) -> list[dict]:
    ann = load_annotations("test")
    meta = load_metadata("test")
    picked = deterministic_sample(ann, cfg["seed"], cfg["n_per_group"], cfg["n_groups"])
    records = []
    for gid, cid in picked:
        entry = meta[str(cid)]
        entities = entry.get("caption_entities_spacy") or []
        norm_entities = []
        for item in entities:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                norm_entities.append([str(item[0]), str(item[1])])
            elif isinstance(item, (list, tuple)) and len(item) == 1:
                norm_entities.append([str(item[0]), ""])
            else:
                norm_entities.append([str(item), ""])
        records.append(
            {
                "caption_id": cid,
                "group": gid,
                "original_caption": str(entry["caption"]),
                "entities": norm_entities,
                "source": entry.get("source"),
                "topic": entry.get("topic"),
            }
        )
    return records


def export_sampling(cfg: dict, out_path: Path):
    records = collect_sample_records(cfg)
    payload = {
        "seed": cfg["seed"],
        "n_per_group": cfg["n_per_group"],
        "n_groups": cfg["n_groups"],
        "sampling_method": (
            "group-wise np.random.default_rng(seed + gid).choice(sorted_unique_caption_ids, "
            "size=n_per_group, replace=False); selected ids sorted ascending per group"
        ),
        "items": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已导出 {len(records)} 条抽样原配文到 {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 数据集加载与内容保持校验
# ---------------------------------------------------------------------------


def load_and_validate_datasets(cfg: dict, sampled: list[dict]):
    en_path = ROOT / cfg["en_rewrite_path"]
    zh_path = ROOT / cfg["zh_val_path"]
    if not en_path.exists() or not zh_path.exists():
        raise FileNotFoundError(
            f"缺少改写/中文数据集: {en_path} / {zh_path}; 请先运行 --sample-only 导出原配文并生成数据集"
        )
    en_data = json.loads(en_path.read_text(encoding="utf-8"))
    zh_data = json.loads(zh_path.read_text(encoding="utf-8"))

    problems = []
    for label, data in (("en_rewrite_200", en_data), ("zh_val_200", zh_data)):
        if data.get("generator") != cfg["generator"]:
            problems.append(f"{label}: generator={data.get('generator')!r} != {cfg['generator']!r}")
        if int(data.get("seed", -1)) != int(cfg["seed"]):
            problems.append(f"{label}: seed={data.get('seed')!r} != {cfg['seed']}")
        if len(data.get("items", [])) != len(sampled):
            problems.append(f"{label}: items={len(data.get('items', []))} != {len(sampled)}")

    en_items = en_data.get("items", [])
    zh_items = zh_data.get("items", [])
    if problems:
        raise AssertionError("数据集结构校验失败:\n" + "\n".join(problems))

    q = cfg["quality"]
    en_rets = []
    en_jacs = []
    n_empty = n_copy = n_entity_low = n_jaccard_out = 0
    for i, (sample, en_item, zh_item) in enumerate(zip(sampled, en_items, zh_items)):
        for label, item in (("en", en_item), ("zh", zh_item)):
            if int(item.get("caption_id", -1)) != int(sample["caption_id"]):
                problems.append(
                    f"{label} item {i}: caption_id={item.get('caption_id')} != {sample['caption_id']}"
                )
            if int(item.get("group", -1)) != int(sample["group"]):
                problems.append(f"{label} item {i}: group={item.get('group')} != {sample['group']}")
            if str(item.get("original_caption", "")) != sample["original_caption"]:
                problems.append(f"{label} item {i}: original_caption 与 metadata 不一致")
        en = str(en_item.get("rewritten_caption", ""))
        zh = str(zh_item.get("zh_caption", ""))
        if not en.strip():
            n_empty += 1
            problems.append(f"en item {i}: rewritten_caption 为空")
        if not zh.strip():
            n_empty += 1
            problems.append(f"zh item {i}: zh_caption 为空")
        if not re.search(r"[\u4e00-\u9fff]", zh):
            problems.append(f"zh item {i}: zh_caption 不含中文字符")
        if en.strip().lower() == sample["original_caption"].strip().lower():
            n_copy += 1
            problems.append(f"en item {i}: rewritten_caption 照抄原文")
        ret, detail = entity_retention(sample["original_caption"], en, sample["entities"])
        jac = token_jaccard(sample["original_caption"], en)
        en_rets.append(ret)
        en_jacs.append(jac)
        if abs(float(en_item.get("entity_retention", -1.0)) - ret) > 1e-9:
            problems.append(
                f"en item {i}: 持久化 entity_retention={en_item.get('entity_retention')} != 重算 {ret}"
            )
        if abs(float(en_item.get("token_jaccard", -1.0)) - jac) > 1e-9:
            problems.append(
                f"en item {i}: 持久化 token_jaccard={en_item.get('token_jaccard')} != 重算 {jac}"
            )
        if ret < float(q["min_item_entity_retention"]) - 1e-12:
            n_entity_low += 1
            problems.append(
                f"en item {i}: entity_retention={ret:.4f} < {q['min_item_entity_retention']} (缺失={detail['missed']})"
            )
        if not (float(q["jaccard_min"]) <= jac <= float(q["jaccard_max"])):
            n_jaccard_out += 1
            problems.append(
                f"en item {i}: token_jaccard={jac:.4f} 不在 [{q['jaccard_min']}, {q['jaccard_max']}]"
            )

    mean_ret = float(np.mean(en_rets))
    mean_jac = float(np.mean(en_jacs))
    if mean_ret < float(q["min_mean_entity_retention"]):
        problems.append(
            f"平均实体保留率 {mean_ret:.4f} < {q['min_mean_entity_retention']}"
        )
    if problems:
        raise AssertionError("数据集内容/结构校验失败:\n" + "\n".join(problems[:30]))

    group_counts = Counter(int(s["group"]) for s in sampled)
    quality = {
        "en": {
            "n_items": len(en_rets),
            "mean_entity_retention": mean_ret,
            "min_entity_retention": float(np.min(en_rets)),
            "max_entity_retention": float(np.max(en_rets)),
            "mean_token_jaccard": mean_jac,
            "min_token_jaccard": float(np.min(en_jacs)),
            "max_token_jaccard": float(np.max(en_jacs)),
            "jaccard_median": float(np.median(en_jacs)),
            "n_empty": int(n_empty),
            "n_copy_of_original": int(n_copy),
            "n_entity_below_item_floor": int(n_entity_low),
            "n_jaccard_outside_range": int(n_jaccard_out),
            "all_items_pass": bool(n_empty == 0 and n_copy == 0 and n_entity_low == 0 and n_jaccard_out == 0),
            "entity_retention_definition": (
                "visualnews caption_entities_spacy 实体项 + 原文数字词在改写中的保留比例; "
                "实体内容词全部出现或其字母数字拼接串出现(容忍缺空格/连写)记保留; "
                "驼峰拆词后小写字母数字分词"
            ),
            "token_jaccard_definition": "原配文与改写的词集合 Jaccard (小写+驼峰拆词+字母数字切分)",
        },
        "zh": {
            "n_items": len(zh_items),
            "n_empty": int(sum(1 for it in zh_items if not str(it.get("zh_caption", "")).strip())),
            "all_contain_chinese": True,
            "literal_definition": "同一批 200 条配文的地道中文新闻配文翻译改写, 保留实体与事实主张, 继承原真假标签",
        },
    }
    return en_data, zh_data, quality, dict(group_counts)


# ---------------------------------------------------------------------------
# CLIP 离线文本编码 (与 scripts/extract_text_features.py 完全一致)
# ---------------------------------------------------------------------------


def encode_batch(model, tokenizer, texts, device, max_length):
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        pooled = model.text_model(**inputs).pooler_output
        feats = model.text_projection(pooled)
    return F.normalize(feats, dim=-1).cpu().numpy().astype(np.float32)


def encode_texts(model, tokenizer, texts, device, max_length, batch_size):
    chunks = []
    for begin in range(0, len(texts), batch_size):
        chunk = texts[begin : begin + batch_size]
        chunks.append(encode_batch(model, tokenizer, chunk, device, max_length))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def token_length_stats(tokenizer, texts, max_length):
    lengths = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
    arr = np.asarray(lengths, dtype=np.int64)
    overflow = arr > int(max_length)
    return {
        "n_texts": int(len(texts)),
        "max_length": int(max_length),
        "overflow_count": int(overflow.sum()),
        "overflow_ratio": float(overflow.mean()) if len(texts) else 0.0,
        "token_length_mean": float(arr.mean()),
        "token_length_p50": float(np.percentile(arr, 50)),
        "token_length_p95": float(np.percentile(arr, 95)),
        "token_length_max": int(arr.max()),
    }


def cosine_summary(a: np.ndarray, b: np.ndarray) -> dict:
    sims = (a * b).sum(axis=1).astype(np.float64)
    return {
        "mean": float(sims.mean()),
        "median": float(np.median(sims)),
        "std": float(sims.std(ddof=1)) if len(sims) > 1 else 0.0,
        "p05": float(np.percentile(sims, 5)),
        "min": float(sims.min()),
        "max": float(sims.max()),
        "n": int(len(sims)),
    }


# ---------------------------------------------------------------------------
# 评估子集与指标
# ---------------------------------------------------------------------------


def build_subset_clip(ann_rows, image_pkl, text_map):
    image_features = np.stack([image_pkl[a["image_id"]] for a in ann_rows]).astype(np.float32)
    text_features = np.stack([text_map[int(a["id"])] for a in ann_rows]).astype(np.float32)
    labels = np.array([not a["falsified"] for a in ann_rows], dtype=bool)
    groups = np.array([a["source_dataset"] for a in ann_rows], dtype=np.int64)
    ids = np.array([a["id"] for a in ann_rows], dtype=np.int64)
    image_ids = np.array([a["image_id"] for a in ann_rows], dtype=np.int64)
    return {
        "image_features": image_features,
        "text_features": text_features,
        "labels": labels,
        "groups": groups,
        "ids": ids,
        "image_ids": image_ids,
    }


def per_group_rates(scores, threshold, labels, groups, n_groups):
    pred = np.asarray(scores) > threshold
    labels = np.asarray(labels).astype(bool)
    out = {}
    for gid in range(n_groups):
        mask = groups == gid
        true_mask = mask & labels
        false_mask = mask & (~labels)
        out[str(gid)] = {
            "name": STRATEGY_NAMES.get(gid, str(gid)),
            "fnr": float(pred[false_mask].mean()) if false_mask.any() else float("nan"),
            "fpr": float((~pred[true_mask]).mean()) if true_mask.any() else float("nan"),
            "accuracy": float((pred[mask] == labels[mask]).mean()) if mask.any() else float("nan"),
        }
    return out


def metrics_for_scores(scores, clip, thresholds, acc_thr, n_groups, alphas):
    labels = np.asarray(clip["labels"]).astype(bool)
    groups = np.asarray(clip["groups"])
    out = {
        "accuracy": float(((scores > acc_thr) == labels).mean()),
        "auc": float(roc_auc_score(labels, scores)),
        "constrained": {},
    }
    for alpha in alphas:
        key = alpha_key(alpha)
        thr = thresholds[key]
        fnr = float(worst_group_fnr(scores, thr, labels, groups, n_groups))
        fpr = float(worst_group_fpr(scores, thr, labels, groups, n_groups))
        out["constrained"][key] = {
            "threshold": threshold_json(thr),
            "worst_group_fnr": fnr,
            "worst_group_fpr": fpr,
            "p_plus_q": fnr + fpr,
            "accuracy_at_threshold": float(((scores > thr) == labels).mean()),
            "per_group": per_group_rates(scores, thr, labels, groups, n_groups),
        }
    return out


def evaluate_run(run, val, calib, sets, cfg, alphas):
    n_groups = int(cfg["n_groups"])
    level = cfg["calibration_level"]
    delta = float(cfg["calibration_delta"])
    val_labels = np.asarray(val["labels"]).astype(bool)
    acc_thr, val_acc = best_accuracy_threshold(run["val_scores"], val_labels)
    thresholds_full = {}
    thresholds = {}
    for alpha in alphas:
        key = alpha_key(alpha)
        thr, ks = calibrate_stratified(
            run["calib_scores"], calib["labels"], calib["groups"], float(alpha), n_groups,
            level=level, delta=delta,
        )
        thresholds_full[key] = {"threshold": threshold_json(thr), "per_group_k": [int(k) for k in ks]}
        thresholds[key] = float(thr)
    set_metrics = {
        name: metrics_for_scores(run["set_scores"][name], sets[name], thresholds, acc_thr, n_groups, alphas)
        for name in SET_NAMES
    }
    return {
        "seed": run["seed"],
        "val_accuracy": float(val_acc),
        "accuracy_threshold": float(acc_thr),
        "thresholds": thresholds_full,
        "threshold_values": thresholds,
        "set_scores": run["set_scores"],
        "set_metrics": set_metrics,
    }


def _diff_summary(point_alt, point_orig, samples):
    arr = np.asarray(samples, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            "point_alt": float(point_alt),
            "point_orig": float(point_orig),
            "diff_point": float(point_alt - point_orig),
            "ci95": [float("nan"), float("nan")],
            "se_boot": float("nan"),
            "p_value": float("nan"),
            "n_boot_finite": 0,
        }
    p_value = 2.0 * min(float(np.mean(finite <= 0.0)), float(np.mean(finite >= 0.0)))
    p_value = float(min(max(p_value, 0.0), 1.0))
    lo, hi = np.percentile(finite, [2.5, 97.5])
    se_boot = float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
    return {
        "point_alt": float(point_alt),
        "point_orig": float(point_orig),
        "diff_point": float(point_alt - point_orig),
        "ci95": [float(lo), float(hi)],
        "se_boot": se_boot,
        "p_value": p_value,
        "n_boot_finite": int(finite.size),
    }


def paired_cluster_bootstrap(
    scores_alt, scores_orig, thresholds, acc_thr, labels, groups, ids,
    n_groups, alphas, n_boot, seed,
):
    """配文聚类配对 bootstrap: diff = metric(alt) - metric(original)。

    阈值全部由原始英文 calib 预先定好并固定, 重采样只针对 400 对同源测试子集的
    200 个配文簇 (每条配文含 1 真 + 1 假), 两套文本共享同一次簇抽样。
    """
    labels = np.asarray(labels).astype(bool)
    groups = np.asarray(groups)
    _, clusters = cluster_index(ids)
    n_clusters = len(clusters)

    def metric_pack(scores):
        pack = {
            "accuracy": float(((scores > acc_thr) == labels).mean()),
            "auc": float(roc_auc_score(labels, scores)),
        }
        for alpha in alphas:
            key = alpha_key(alpha)
            thr = thresholds[key]
            pack[key] = {
                "worst_group_fnr": float(worst_group_fnr(scores, thr, labels, groups, n_groups)),
                "worst_group_fpr": float(worst_group_fpr(scores, thr, labels, groups, n_groups)),
            }
        return pack

    point_alt = metric_pack(scores_alt)
    point_orig = metric_pack(scores_orig)
    diffs = {"accuracy": [], "auc": []}
    for alpha in alphas:
        key = alpha_key(alpha)
        diffs[key] = {"worst_group_fnr": [], "worst_group_fpr": []}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([clusters[i] for i in pick])
        lab = labels[idx]
        grp = groups[idx]
        sa = scores_alt[idx]
        so = scores_orig[idx]
        diffs["accuracy"].append(
            float(((sa > acc_thr) == lab).mean()) - float(((so > acc_thr) == lab).mean())
        )
        diffs["auc"].append(
            float(roc_auc_score(lab, sa)) - float(roc_auc_score(lab, so))
        )
        for alpha in alphas:
            key = alpha_key(alpha)
            thr = thresholds[key]
            diffs[key]["worst_group_fnr"].append(
                float(worst_group_fnr(sa, thr, lab, grp, n_groups))
                - float(worst_group_fnr(so, thr, lab, grp, n_groups))
            )
            diffs[key]["worst_group_fpr"].append(
                float(worst_group_fpr(sa, thr, lab, grp, n_groups))
                - float(worst_group_fpr(so, thr, lab, grp, n_groups))
            )
    out = {
        "accuracy": _diff_summary(point_alt["accuracy"], point_orig["accuracy"], diffs["accuracy"]),
        "auc": _diff_summary(point_alt["auc"], point_orig["auc"], diffs["auc"]),
    }
    for alpha in alphas:
        key = alpha_key(alpha)
        out[key] = {}
        for metric in ("worst_group_fnr", "worst_group_fpr"):
            out[key][metric] = _diff_summary(
                point_alt[key][metric], point_orig[key][metric], diffs[key][metric]
            )
    return out


def aggregate_comparisons(comp_per_run, seeds, rep_index):
    """跨 seed 汇总配对差值: mean/std + 代表 seed 的 bootstrap CI + 逐 seed 记录。"""

    def is_leaf(d):
        return isinstance(d, dict) and "diff_point" in d and "ci95" in d

    def rec(items):
        first = items[0][1]
        if is_leaf(first):
            diffs = [float(d["diff_point"]) for _, d in items]
            rep_seed, rep = items[rep_index]
            return {
                "mean_diff": float(np.mean(diffs)),
                "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                "per_seed_diff": diffs,
                "representative_seed": rep_seed,
                "point_alt": rep["point_alt"],
                "point_orig": rep["point_orig"],
                "diff_point": rep["diff_point"],
                "ci95": rep["ci95"],
                "se_boot": rep["se_boot"],
                "p_value": rep["p_value"],
                "per_seed": [
                    {
                        "seed": seed,
                        "diff_point": d["diff_point"],
                        "ci95": d["ci95"],
                        "p_value": d["p_value"],
                    }
                    for seed, d in items
                ],
            }
        return {key: rec([(seed, d[key]) for seed, d in items]) for key in first}

    return rec(list(zip(seeds, comp_per_run)))


def summarize_set_metrics(evaluated_runs, alphas):
    out = {}
    for name in SET_NAMES:
        accs = [r["set_metrics"][name]["accuracy"] for r in evaluated_runs]
        aucs = [r["set_metrics"][name]["auc"] for r in evaluated_runs]
        entry = {"accuracy": summarize(accs), "auc": summarize(aucs), "constrained": {}}
        for alpha in alphas:
            key = alpha_key(alpha)
            fnrs = [r["set_metrics"][name]["constrained"][key]["worst_group_fnr"] for r in evaluated_runs]
            fprs = [r["set_metrics"][name]["constrained"][key]["worst_group_fpr"] for r in evaluated_runs]
            pqs = [r["set_metrics"][name]["constrained"][key]["p_plus_q"] for r in evaluated_runs]
            acc_thr = [
                r["set_metrics"][name]["constrained"][key]["accuracy_at_threshold"]
                for r in evaluated_runs
            ]
            entry["constrained"][key] = {
                "worst_group_fnr": summarize(fnrs),
                "worst_group_fpr": summarize(fprs),
                "p_plus_q": summarize(pqs),
                "accuracy_at_threshold": summarize(acc_thr),
                "threshold_per_seed": [r["thresholds"][key]["threshold"] for r in evaluated_runs],
                "per_group_k_per_seed": [r["thresholds"][key]["per_group_k"] for r in evaluated_runs],
            }
        out[name] = entry
    return out


# ---------------------------------------------------------------------------
# 模型训练与打分 (全部在原始英文 train_proper / val / calib 上)
# ---------------------------------------------------------------------------


def cosine_scores(clip):
    return (clip["image_features"] * clip["text_features"]).sum(-1).astype(np.float64)


def linear_features(clip):
    img = clip["image_features"]
    txt = clip["text_features"]
    return np.concatenate([img, txt, img * txt], axis=1).astype(np.float32)


def run_cosine_model(cfg, val, calib, sets):
    return [
        {
            "seed": None,
            "val_scores": cosine_scores(val),
            "calib_scores": cosine_scores(calib),
            "set_scores": {name: cosine_scores(sets[name]) for name in SET_NAMES},
        }
    ]


def run_linear_probe(cfg, train_proper, val, calib, sets):
    lp = cfg["linear_probe"]
    x_train = linear_features(train_proper)
    x_val = linear_features(val)
    x_calib = linear_features(calib)
    if x_train.shape[1] != 1536:
        raise AssertionError(f"linear_probe 维度应为 1536, 实际 {x_train.shape[1]}")
    scaler = StandardScaler().fit(x_train)
    xs_train = scaler.transform(x_train)
    xs_val = scaler.transform(x_val)
    val_labels = np.asarray(val["labels"]).astype(bool)
    best = None
    for strength in lp["C_grid"]:
        model = LogisticRegression(C=float(strength), max_iter=int(lp["max_iter"]))
        model.fit(xs_train, np.asarray(train_proper["labels"]).astype(bool))
        val_acc = float((model.predict(xs_val) == val_labels).mean())
        print(f"  [linear_probe] C={strength} val_acc={val_acc:.5f}", flush=True)
        if best is None or val_acc > best["val_accuracy"]:
            best = {"model": model, "C": float(strength), "val_accuracy": val_acc}
    model = best["model"]

    def score(clip):
        return model.decision_function(scaler.transform(linear_features(clip))).astype(np.float64)

    run = {
        "seed": None,
        "val_scores": score(val),
        "calib_scores": score(calib),
        "set_scores": {name: score(sets[name]) for name in SET_NAMES},
    }
    selection = {
        "best_C": best["C"],
        "C_grid": [float(c) for c in lp["C_grid"]],
        "val_selection_accuracy": float(best["val_accuracy"]),
        "feature_dim": 1536,
        "feature_description": "concat(image_512, text_512, image*text_512) + StandardScaler",
    }
    return [run], selection


def run_lowrank_model(cfg, arm_cfg, train_proper, val, calib, sets, device):
    lr_cfg = cfg["lowrank"]
    n_groups = int(cfg["n_groups"])
    rank = int(arm_cfg["rank"])
    lr_runs = {}
    lr_mean = {}
    for lr in lr_cfg["learning_rates"]:
        seed_runs = []
        for seed in lr_cfg["seeds"]:
            t0 = time.time()
            scorer, best_val = train_lowrank_bilinear(
                train_proper, val, rank, float(lr), int(seed), device,
                batch_size=int(lr_cfg["batch_size"]),
                max_epochs=int(lr_cfg["max_epochs"]),
                patience=int(lr_cfg["patience"]),
                reg_type=arm_cfg["reg_type"],
                reg_weight=float(arm_cfg["reg_weight"]),
                select_metric=lr_cfg["select_metric"],
                select_alpha=float(lr_cfg["select_alpha"]),
                use_logit_head=bool(lr_cfg["use_logit_head"]),
                n_groups=n_groups,
            )
            seed_runs.append(
                {
                    "seed": int(seed),
                    "val_metric": float(best_val),
                    "val_scores": score_clip(scorer, val, device).astype(np.float64),
                    "calib_scores": score_clip(scorer, calib, device).astype(np.float64),
                    "set_scores": {
                        name: score_clip(scorer, sets[name], device).astype(np.float64)
                        for name in SET_NAMES
                    },
                    "seconds": round(time.time() - t0, 2),
                }
            )
            print(
                f"  [{arm_cfg['name']}] lr={lr} seed={seed} "
                f"val_{lr_cfg['select_metric']}={best_val:.5f} ({time.time() - t0:.1f}s)",
                flush=True,
            )
        lr_runs[float(lr)] = seed_runs
        lr_mean[float(lr)] = float(np.mean([r["val_metric"] for r in seed_runs]))
        print(
            f"  [{arm_cfg['name']}] lr={lr} mean_val_{lr_cfg['select_metric']}={lr_mean[float(lr)]:.5f}",
            flush=True,
        )
    best_lr = min(lr_mean, key=lr_mean.get)
    runs = lr_runs[best_lr]
    selection = {
        "selected_lr": float(best_lr),
        "learning_rates": [float(lr) for lr in lr_cfg["learning_rates"]],
        "lr_mean_val_metric": [
            {"lr": float(lr), "mean_val_metric": float(lr_mean[float(lr)])}
            for lr in lr_cfg["learning_rates"]
        ],
        "select_metric": lr_cfg["select_metric"],
        "select_alpha": float(lr_cfg["select_alpha"]),
        "use_logit_head": bool(lr_cfg["use_logit_head"]),
        "trainable_params": int(2 * 512 * rank + 2),
    }
    print(f"[{arm_cfg['name']}] 选中 best_lr={best_lr}", flush=True)
    return runs, selection


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------


def make_plot(payload: dict, plot_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    model_names = [m["name"] for m in payload["config"]["models"]]
    short_names = {
        "r0_cosine": "r0_cosine",
        "linear_probe": "linear_probe",
        "lowrank_erm_r8_none": "lowrank_r8_none",
        "lowrank_erm_r32_nuclear_1e-4": "lowrank_r32_nuclear",
    }
    colors = {"original_en": "#4C78A8", "rewrite_en": "#F58518", "zh_val": "#54A24B"}
    width = 0.25
    x = np.arange(len(model_names))
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.6))
    fig.suptitle("实验任务 3: 原始英文 vs AI 改写英文 vs 中文验证集 (同源 400 对子集, 阈值仅由原始英文 calib 确定)",
                 fontsize=14, fontweight="bold")

    def bar_panel(ax, title, getter, ylabel, target=None):
        for j, set_name in enumerate(SET_NAMES):
            means = []
            stds = []
            per_seed = []
            for m in model_names:
                rec = getter(payload["models"][m], set_name)
                means.append(rec["mean"])
                stds.append(rec["std"])
                per_seed.append(rec["per_seed"])
            offset = (j - 1) * width
            ax.bar(
                x + offset, means, width, yerr=stds, capsize=3,
                color=colors[set_name], alpha=0.88, label=SET_LABELS[set_name],
                edgecolor="white", linewidth=0.5,
            )
            for xi, vals in zip(x + offset, per_seed):
                if len(vals) > 1:
                    ax.scatter([xi] * len(vals), vals, s=12, color="black", alpha=0.55, zorder=3)
        if target is not None:
            ax.axhline(target, color="#c0392b", linestyle="--", linewidth=1.1, label=f"目标 {target:.2f}")
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([short_names.get(m, m) for m in model_names], rotation=18, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)

    alpha_key_05 = alpha_key(0.05)
    bar_panel(
        axes[0, 0], "(a) 最坏组漏放率 FNR @ α=0.05",
        lambda model, s: model["sets"][s]["constrained"][alpha_key_05]["worst_group_fnr"],
        "worst-group FNR",
    )
    bar_panel(
        axes[0, 1], "(b) 最坏组实测误伤率 FPR @ α=0.05",
        lambda model, s: model["sets"][s]["constrained"][alpha_key_05]["worst_group_fpr"],
        "worst-group FPR", target=0.05,
    )
    bar_panel(
        axes[0, 2], "(c) 整体排序曲线下面积 ROC-AUC",
        lambda model, s: model["sets"][s]["auc"],
        "ROC-AUC",
    )
    bar_panel(
        axes[1, 0], "(d) 常规准确率 (val 选最佳准确率阈值)",
        lambda model, s: model["sets"][s]["accuracy"],
        "accuracy",
    )

    # (e) 三套文本的 77 token 截断率与平均 token 长度
    ax = axes[1, 1]
    sets_stats = payload["text_encoding"]["sets"]
    overflow = [sets_stats[s]["overflow_ratio"] for s in SET_NAMES]
    mean_len = [sets_stats[s]["token_length_mean"] for s in SET_NAMES]
    bars = ax.bar(
        np.arange(3), overflow, color=[colors[s] for s in SET_NAMES], alpha=0.88,
        width=0.55, edgecolor="white",
    )
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([SET_LABELS[s] for s in SET_NAMES])
    ax.set_ylabel("超过 77 token 的比例")
    ax.set_ylim(0, 1.05)
    ax.axhline(0.0, color="black", linewidth=0.6)
    for bar, ratio, ml in zip(bars, overflow, mean_len):
        ax.text(bar.get_x() + bar.get_width() / 2, min(ratio + 0.03, 1.0),
                f"{ratio:.1%}\n(均长 {ml:.1f})", ha="center", va="bottom", fontsize=9)
    ax.set_title("(e) CLIP 分词器 77 token 截断比例", fontsize=12)
    ax.grid(axis="y", alpha=0.25)

    # (f) 文本特征余弦相似度: 改写 vs 原始 / 中文 vs 原始
    ax = axes[1, 2]
    sim = payload["text_encoding"]["cosine_original_vs_rewrite"]["mean"]
    sim_zh = payload["text_encoding"]["cosine_original_vs_zh"]["mean"]
    bars = ax.bar(
        [0, 1], [sim, sim_zh], color=["#F58518", "#54A24B"], alpha=0.88,
        width=0.5, edgecolor="white",
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["原始英文 vs AI 改写英文", "原始英文 vs 中文"])
    ax.set_ylabel("特征向量平均余弦相似度")
    lo = max(0.0, min(sim, sim_zh) - 0.15)
    ax.set_ylim(lo, 1.02)
    for bar, val in zip(bars, [sim, sim_zh]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.4f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_title("(f) 文本特征平均余弦相似度 (L2 归一化 CLIP)", fontsize=12)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"对比图已写入 {plot_path}", flush=True)


# ---------------------------------------------------------------------------
# 预留: 通过外部 OpenAI 兼容接口扩展生成数据集 (默认离线流程不调用)
# ---------------------------------------------------------------------------


def _chat_completion(api_base: str, api_model: str, system: str, user: str, timeout: int = 120) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": api_model,
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


def build_datasets_via_api(cfg, api_base: str, api_model: str, batch_size: int = 10):
    """预留的外部接口扩展入口: 调用 OpenAI 兼容 /chat/completions 生成两份数据集。"""
    from src.datasets import load_metadata

    meta_test = load_metadata("test")
    sampled = collect_sample_records(cfg)
    en_items, zh_items = [], []
    system = (
        "You are a meticulous multilingual news editor. Preserve every person, place, "
        "organisation, date, number and factual claim exactly. Return strict JSON only."
    )
    for begin in range(0, len(sampled), batch_size):
        batch = sampled[begin : begin + batch_size]
        lines = [f"{i}: {s['original_caption']}" for i, s in enumerate(batch)]
        user = (
            "For each numbered English news caption below, produce two outputs:\n"
            "1) rewritten_en: a fresh news-style English paraphrase with different syntax/wording, "
            "keeping ALL entities, numbers, dates and facts, similar length (< 77 tokens);\n"
            "2) zh_caption: an idiomatic Chinese news caption preserving ALL entities and facts.\n"
            "Return a JSON array of objects {\"i\": int, \"rewritten_en\": str, \"zh_caption\": str}.\n\n"
            + "\n".join(lines)
        )
        content = _chat_completion(api_base, api_model, system, user)
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        generated = json.loads(content)
        for local_i, sample in enumerate(batch):
            row = next(r for r in generated if int(r["i"]) == local_i)
            rewritten = str(row["rewritten_en"]).strip()
            zh = str(row["zh_caption"]).strip()
            ret, _ = entity_retention(sample["original_caption"], rewritten, sample["entities"])
            en_items.append(
                {
                    "caption_id": sample["caption_id"],
                    "group": sample["group"],
                    "original_caption": sample["original_caption"],
                    "rewritten_caption": rewritten,
                    "entity_retention": float(ret),
                    "token_jaccard": float(token_jaccard(sample["original_caption"], rewritten)),
                }
            )
            zh_items.append(
                {
                    "caption_id": sample["caption_id"],
                    "group": sample["group"],
                    "original_caption": sample["original_caption"],
                    "zh_caption": zh,
                }
            )
        print(f"[api] {min(begin + batch_size, len(sampled))}/{len(sampled)}", flush=True)
    en_out = ROOT / cfg["en_rewrite_path"]
    zh_out = ROOT / cfg["zh_val_path"]
    en_out.parent.mkdir(parents=True, exist_ok=True)
    en_out.write_text(
        json.dumps(
            {"generator": api_model, "seed": cfg["seed"], "n_items": len(en_items),
             "n_pairs": 2 * len(en_items), "items": en_items},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    zh_out.write_text(
        json.dumps(
            {"generator": api_model, "seed": cfg["seed"], "n_items": len(zh_items),
             "n_pairs": 2 * len(zh_items), "items": zh_items},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[api] 已写入 {en_out} 与 {zh_out}", flush=True)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="实验任务 3: AI 改写配文对照与小型中文验证集")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--sample-only", action="store_true", help="只导出确定性抽样的 200 条原配文")
    parser.add_argument("--sample-out", default=None, help="--sample-only 的输出路径")
    parser.add_argument("--api-base", default=None, help="预留: OpenAI 兼容接口 base URL (如 https://api.example.com/v1)")
    parser.add_argument("--api-model", default=None, help="预留: 外部接口模型名")
    parser.add_argument("--api-generate", action="store_true", help="预留: 调用外部接口生成/重生成两份数据集")
    args = parser.parse_args()

    # 控制台可能为 GBK/CP936, 遇到无法编码的字符时替换而不是崩溃 (文件输出仍为 UTF-8)。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.sample_only:
        if not args.sample_out:
            raise SystemExit("--sample-only 需要 --sample-out 指定输出文件")
        export_sampling(cfg, Path(args.sample_out))
        return
    if args.api_generate:
        if not (args.api_base and args.api_model):
            raise SystemExit("--api-generate 需要同时提供 --api-base 和 --api-model")
        build_datasets_via_api(cfg, args.api_base, args.api_model)
        return

    start = time.time()
    alphas = sorted({float(a) for a in cfg["alpha_grid"]} | {float(a) for a in cfg["report_alphas"]})
    report_alphas = [float(a) for a in cfg["report_alphas"]]
    n_groups = int(cfg["n_groups"])
    boot_alpha = float(cfg["bootstrap_alpha"])
    n_boot = int(cfg["n_boot"])

    print("=" * 88, flush=True)
    print("实验任务 3: AI 改写配文对照与小型中文验证集", flush=True)
    print(f"api_reserved: --api-base={args.api_base!r} --api-model={args.api_model!r} "
          f"(默认离线读取持久化数据集)", flush=True)

    # 1) 确定性抽样 200 条唯一配文
    sampled = collect_sample_records(cfg)
    cids = [int(s["caption_id"]) for s in sampled]
    selected_set = set(cids)
    print(
        f"分层抽样: {len(sampled)} 条唯一配文 ({dict(Counter(s['group'] for s in sampled))}), "
        f"配对=400 (200 真 + 200 假), seed={cfg['seed']}",
        flush=True,
    )
    print("抽样前 5 条 caption_id:", cids[:5], flush=True)

    # 2) 加载并校验两份数据集
    en_data, zh_data, quality, group_counts = load_and_validate_datasets(cfg, sampled)
    en_items = en_data["items"]
    zh_items = zh_data["items"]
    print(
        f"内容保持校验通过: mean_entity_retention={quality['en']['mean_entity_retention']:.4f} "
        f"(min={quality['en']['min_entity_retention']:.4f}), "
        f"mean_token_jaccard={quality['en']['mean_token_jaccard']:.4f} "
        f"[{quality['en']['min_token_jaccard']:.3f}, {quality['en']['max_token_jaccard']:.3f}], "
        f"empty={quality['en']['n_empty']} copy={quality['en']['n_copy_of_original']}",
        flush=True,
    )

    # 3) 离线 CLIP 编码三套文本
    clip_cfg = cfg["clip"]
    requested_device = clip_cfg["device"]
    device = torch.device(requested_device if (requested_device == "cpu" or torch.cuda.is_available()) else "cpu")
    if str(device) != str(requested_device):
        print(f"警告: 请求 {requested_device} 不可用, 回退 {device}", flush=True)
    tokenizer = CLIPTokenizer.from_pretrained(clip_cfg["model_name"])
    clip_model = CLIPModel.from_pretrained(clip_cfg["model_name"]).to(device).eval()
    for param in clip_model.parameters():
        param.requires_grad_(False)
    projection_dim = int(clip_model.config.projection_dim)
    assert projection_dim == int(clip_cfg["expected_dim"]), "CLIP 投影维度与配置不符"
    commit = getattr(clip_model.config, "_commit_hash", None) or "unknown"
    if commit == "unknown":
        snaps = list((ROOT / "data" / "hf_cache" / "hub" / "models--openai--clip-vit-base-patch32" / "snapshots").glob("*"))
        if not snaps:
            snaps = list((resolve_hf_cache_dir() / "hub" / "models--openai--clip-vit-base-patch32" / "snapshots").glob("*"))
        if snaps:
            commit = snaps[0].name
    # 与 extract_text_features.py 相同的同句不同批一致性自检
    probe = "a photo of a person speaking at a podium"
    solo = encode_batch(clip_model, tokenizer, [probe], device, int(clip_cfg["max_length"]))[0]
    mixed = encode_batch(
        clip_model, tokenizer, [probe, "an empty street at night"], device, int(clip_cfg["max_length"])
    )[0]
    drift = float(np.max(np.abs(solo - mixed)))
    assert drift < 1e-4, f"编码管线一致性自检失败: drift={drift}"
    print(
        f"CLIP 编码: model={clip_cfg['model_name']} commit={commit} dim={projection_dim} "
        f"max_length={clip_cfg['max_length']} device={device} HF_HOME={os.environ['HF_HOME']} "
        f"HF_HUB_OFFLINE={os.environ['HF_HUB_OFFLINE']} selftest_drift={drift:.2e}",
        flush=True,
    )

    text_sets = {
        "original_en": [str(it["original_caption"]) for it in en_items],
        "rewrite_en": [str(it["rewritten_caption"]) for it in en_items],
        "zh_val": [str(it["zh_caption"]) for it in zh_items],
    }
    features = {}
    token_stats = {}
    for name in SET_NAMES:
        t0 = time.time()
        features[name] = encode_texts(
            clip_model, tokenizer, text_sets[name], device,
            int(clip_cfg["max_length"]), int(clip_cfg["batch_size"]),
        )
        token_stats[name] = token_length_stats(tokenizer, text_sets[name], int(clip_cfg["max_length"]))
        print(
            f"[encode] {name}: n={len(text_sets[name])} dim={features[name].shape[1]} "
            f"overflow(>77)={token_stats[name]['overflow_count']}/{len(text_sets[name])} "
            f"({token_stats[name]['overflow_ratio']:.1%}) "
            f"mean_tokens={token_stats[name]['token_length_mean']:.1f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    # 与既有 extract_text_features.py 产物对齐 (同一编码路径)
    saved_path = TXT_DIR / "clip_text_test.pkl"
    consistency_max_abs = None
    if saved_path.exists():
        with saved_path.open("rb") as handle:
            saved_feats = pickle.load(handle)
        diffs = [
            float(np.max(np.abs(saved_feats[cid] - features["original_en"][i])))
            for i, cid in enumerate(cids)
            if cid in saved_feats
        ]
        if diffs:
            consistency_max_abs = max(diffs)
            assert consistency_max_abs < 1e-4, f"与既有 clip_text_test.pkl 不一致: {consistency_max_abs}"
            print(f"原始英文编码与既有 clip_text_test.pkl 最大绝对偏差: {consistency_max_abs:.2e}", flush=True)

    cos_orig_rw = cosine_summary(features["original_en"], features["rewrite_en"])
    cos_orig_zh = cosine_summary(features["original_en"], features["zh_val"])
    print(
        f"文本特征余弦相似度: 原始 vs 改写 mean={cos_orig_rw['mean']:.4f} "
        f"(min={cos_orig_rw['min']:.4f}), 原始 vs 中文 mean={cos_orig_zh['mean']:.4f}",
        flush=True,
    )
    del clip_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4) 构建同源 400 对评估子集
    ann_test = load_annotations("test")
    with (IMG_DIR / "clip_image_embeddings_test.pkl").open("rb") as handle:
        test_image = pickle.load(handle)
    rows = [a for a in ann_test if int(a["id"]) in selected_set]
    assert len(rows) == 400, f"测试子集配对数为 {len(rows)}, 期望 400"
    assert len({int(a["id"]) for a in rows}) == 200, "测试子集唯一配文数不为 200"
    assert sum(1 for a in rows if not a["falsified"]) == 200, "真配对数不为 200"
    assert sum(1 for a in rows if a["falsified"]) == 200, "假配对数不为 200"
    sets = {}
    for name in SET_NAMES:
        text_map = {cid: features[name][i] for i, cid in enumerate(cids)}
        sets[name] = build_subset_clip(rows, test_image, text_map)
    base = sets["original_en"]
    for name in SET_NAMES[1:]:
        assert np.array_equal(sets[name]["ids"], base["ids"])
        assert np.array_equal(sets[name]["labels"], base["labels"])
        assert np.array_equal(sets[name]["groups"], base["groups"])
        assert np.array_equal(sets[name]["image_features"], base["image_features"])
    subset_group_counts = {}
    for gid in range(n_groups):
        mask = base["groups"] == gid
        subset_group_counts[str(gid)] = {
            "name": STRATEGY_NAMES[gid],
            "pairs": int(mask.sum()),
            "true_pairs": int((mask & base["labels"]).sum()),
            "false_pairs": int((mask & (~base["labels"])).sum()),
        }

    # 5) 零泄漏 train_proper / calib / val
    train = build_clip_split("train")
    val = build_clip_split("val")
    mask_path = ROOT / cfg["calib_mask_path"]
    if cfg.get("use_s2_mask") and mask_path.exists():
        calib_mask = np.load(mask_path)
        mask_source = cfg["calib_mask_path"]
    else:
        calib_mask = stratified_calib_mask(
            train, float(cfg["calib_fraction"]), int(cfg["calib_seed"]), n_groups
        )
        mask_source = "stratified_calib_mask (内存新建)"
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    overlap = verify_disjoint_split(train_proper, calib)
    assert overlap["is_disjoint"], f"train_proper 与 calib 存在泄漏: {overlap}"
    train_ids = set(int(x) for x in train["ids"].tolist())
    val_ids = set(int(x) for x in val["ids"].tolist())
    assert not (selected_set & train_ids), "测试配文与 train 重叠"
    assert not (selected_set & val_ids), "测试配文与 val 重叠"
    print(
        f"零重叠核验: caption_overlap={overlap['caption_overlap']} image_overlap={overlap['image_overlap']} "
        f"is_disjoint={overlap['is_disjoint']} | train_proper={len(train_proper['labels'])} "
        f"calib={len(calib['labels'])} val={len(val['labels'])} test_subset={len(base['labels'])}",
        flush=True,
    )

    # 6) 训练/拟合并评估四个模型
    models_payload = {}
    for model_cfg in cfg["models"]:
        name = model_cfg["name"]
        kind = model_cfg["kind"]
        t_model = time.time()
        print(f"\n--- 模型 {name} ({kind}) ---", flush=True)
        if kind == "cosine":
            runs = run_cosine_model(cfg, val, calib, sets)
            selection = {
                "zero_training": True,
                "description": "r=0 余弦相似度 (图特征 · 文特征)",
                "trainable_params": 0,
            }
        elif kind == "logistic":
            runs, selection = run_linear_probe(cfg, train_proper, val, calib, sets)
        elif kind == "lowrank":
            runs, selection = run_lowrank_model(cfg, model_cfg, train_proper, val, calib, sets, device)
        else:
            raise ValueError(f"未知模型类型: {kind}")

        evaluated = [evaluate_run(run, val, calib, sets, cfg, alphas) for run in runs]
        seeds = [r["seed"] for r in evaluated]
        if len(evaluated) == 1:
            rep_index = 0
        else:
            fnrs = [
                r["set_metrics"]["original_en"]["constrained"][alpha_key(boot_alpha)]["worst_group_fnr"]
                for r in evaluated
            ]
            mean_fnr = float(np.mean(fnrs))
            rep_index = int(np.argmin([abs(v - mean_fnr) for v in fnrs]))
        rep_seed = seeds[rep_index]

        comparisons = {}
        for alt, comp_name in (("rewrite_en", "rewrite_minus_original"), ("zh_val", "zh_minus_original")):
            comp_per_run = []
            for run in evaluated:
                comp = paired_cluster_bootstrap(
                    run["set_scores"][alt], run["set_scores"]["original_en"],
                    run["threshold_values"], run["accuracy_threshold"],
                    base["labels"], base["groups"], base["ids"],
                    n_groups, report_alphas, n_boot, cfg["bootstrap_seed"],
                )
                comp_per_run.append(comp)
            comparisons[comp_name] = aggregate_comparisons(comp_per_run, seeds, rep_index)

        sets_summary = summarize_set_metrics(evaluated, alphas)
        model_payload = {
            "name": name,
            "kind": kind,
            "rank": int(model_cfg["rank"]) if kind == "lowrank" else (0 if kind == "cosine" else None),
            "reg_type": model_cfg.get("reg_type"),
            "reg_weight": model_cfg.get("reg_weight"),
            "seed_count": len(evaluated),
            "seeds": seeds,
            "representative_seed": rep_seed,
            "representative_seed_note": (
                "原始英文子集 alpha=0.05 最坏组 FNR 最接近跨 seed 均值的 seed"
                if len(evaluated) > 1 else "单次确定性训练/拟合"
            ),
            "selection": selection,
            "per_run": [
                {
                    "seed": r["seed"],
                    "val_accuracy": r["val_accuracy"],
                    "accuracy_threshold": threshold_json(r["accuracy_threshold"]),
                    "thresholds": r["thresholds"],
                }
                for r in evaluated
            ],
            "sets": sets_summary,
            "comparisons": comparisons,
        }
        models_payload[name] = model_payload

        key05 = alpha_key(0.05)
        orig05 = sets_summary["original_en"]["constrained"][key05]
        rw05 = comparisons["rewrite_minus_original"][key05]
        zh05 = comparisons["zh_minus_original"][key05]
        print(
            f"[{name}] 原始英文 FNR={orig05['worst_group_fnr']['mean']:.2%} "
            f"FPR={orig05['worst_group_fpr']['mean']:.2%} "
            f"acc={sets_summary['original_en']['accuracy']['mean']:.2%} "
            f"AUC={sets_summary['original_en']['auc']['mean']:.4f} | "
            f"改写 FNR={sets_summary['rewrite_en']['constrained'][key05]['worst_group_fnr']['mean']:.2%} "
            f"(Δ={rw05['worst_group_fnr']['mean_diff']:+.2%}, 95%CI[{rw05['worst_group_fnr']['ci95'][0]:+.2%},"
            f"{rw05['worst_group_fnr']['ci95'][1]:+.2%}]) | "
            f"中文 FNR={sets_summary['zh_val']['constrained'][key05]['worst_group_fnr']['mean']:.2%} "
            f"(Δ={zh05['worst_group_fnr']['mean_diff']:+.2%}, 95%CI[{zh05['worst_group_fnr']['ci95'][0]:+.2%},"
            f"{zh05['worst_group_fnr']['ci95'][1]:+.2%}]) | "
            f"中文 AUC={sets_summary['zh_val']['auc']['mean']:.4f} "
            f"acc={sets_summary['zh_val']['accuracy']['mean']:.2%} "
            f"({time.time() - t_model:.1f}s)",
            flush=True,
        )

    # 7) 核心结论文本 (纯文本数学)
    findings = []
    findings.append(
        f"内容保持校验: 200 条英文改写平均实体保留率 {quality['en']['mean_entity_retention']:.4f} "
        f"(最低 {quality['en']['min_entity_retention']:.4f}), 平均词级 Jaccard "
        f"{quality['en']['mean_token_jaccard']:.4f} (区间 {quality['en']['min_token_jaccard']:.3f}–"
        f"{quality['en']['max_token_jaccard']:.3f}), 全部非空、非照抄且落在合理改写区间。"
    )
    findings.append(
        f"CLIP 文本编码 77 token 截断率: 原始英文 {token_stats['original_en']['overflow_ratio']:.1%}, "
        f"AI 改写英文 {token_stats['rewrite_en']['overflow_ratio']:.1%}, 中文 {token_stats['zh_val']['overflow_ratio']:.1%}; "
        f"原文与改写文特征平均余弦相似度 {cos_orig_rw['mean']:.4f}, 原文与中文 {cos_orig_zh['mean']:.4f}。"
    )
    key05 = alpha_key(0.05)
    key10 = alpha_key(0.10)
    for model_cfg in cfg["models"]:
        name = model_cfg["name"]
        mp = models_payload[name]
        s = mp["sets"]
        c_rw = mp["comparisons"]["rewrite_minus_original"]
        c_zh = mp["comparisons"]["zh_minus_original"]
        findings.append(
            f"{name}: α=0.05 最坏组 FNR 原始={s['original_en']['constrained'][key05]['worst_group_fnr']['mean']:.2%} → "
            f"改写={s['rewrite_en']['constrained'][key05]['worst_group_fnr']['mean']:.2%} "
            f"(Δ={c_rw[key05]['worst_group_fnr']['mean_diff']:+.2%}, 95%CI "
            f"[{c_rw[key05]['worst_group_fnr']['ci95'][0]:+.2%},{c_rw[key05]['worst_group_fnr']['ci95'][1]:+.2%}]) → "
            f"中文={s['zh_val']['constrained'][key05]['worst_group_fnr']['mean']:.2%} "
            f"(Δ={c_zh[key05]['worst_group_fnr']['mean_diff']:+.2%}, 95%CI "
            f"[{c_zh[key05]['worst_group_fnr']['ci95'][0]:+.2%},{c_zh[key05]['worst_group_fnr']['ci95'][1]:+.2%}]); "
            f"α=0.10 最坏组 FNR 原始={s['original_en']['constrained'][key10]['worst_group_fnr']['mean']:.2%} → "
            f"改写={s['rewrite_en']['constrained'][key10]['worst_group_fnr']['mean']:.2%} → "
            f"中文={s['zh_val']['constrained'][key10]['worst_group_fnr']['mean']:.2%}; "
            f"准确率 原始/改写/中文={s['original_en']['accuracy']['mean']:.2%}/"
            f"{s['rewrite_en']['accuracy']['mean']:.2%}/{s['zh_val']['accuracy']['mean']:.2%}; "
            f"AUC 原始/改写/中文={s['original_en']['auc']['mean']:.4f}/"
            f"{s['rewrite_en']['auc']['mean']:.4f}/{s['zh_val']['auc']['mean']:.4f}."
        )

    payload = {
        "experiment": "实验任务 3: 人工智能改写配文对照与小型中文验证集实验",
        "config": cfg,
        "api_reserved": {
            "api_base": args.api_base,
            "api_model": args.api_model,
            "mode": "offline_persisted_datasets",
            "note": "预留 --api-base/--api-model/--api-generate 供日后接入外部接口扩展样本量",
        },
        "dataset_summary": {
            "generator": en_data["generator"],
            "seed": cfg["seed"],
            "n_unique_captions": len(sampled),
            "n_pairs": len(base["labels"]),
            "n_true_pairs": int(base["labels"].sum()),
            "n_false_pairs": int((~base["labels"]).sum()),
            "per_group_captions": {str(g): int(c) for g, c in sorted(group_counts.items())},
            "per_group_pairs": subset_group_counts,
            "sampling": {
                "method": (
                    "按 source_dataset 分层; 组内唯一 caption_id 升序后 "
                    "np.random.default_rng(seed+gid).choice(size=50, replace=False); 选中后组内升序"
                ),
                "seed": cfg["seed"],
                "selected_caption_ids": cids,
            },
            "quality": quality,
        },
        "text_encoding": {
            "model_name": clip_cfg["model_name"],
            "commit": commit,
            "projection_dim": projection_dim,
            "max_length": int(clip_cfg["max_length"]),
            "device": str(device),
            "hf_home": os.environ["HF_HOME"],
            "hf_hub_offline": os.environ["HF_HUB_OFFLINE"],
            "normalized": True,
            "dtype": "float32",
            "selftest_max_drift": drift,
            "consistency_with_saved_test_features_max_abs": consistency_max_abs,
            "pipeline": (
                "CLIPTokenizer(padding=True, truncation=True, max_length=77) -> "
                "CLIPTextModel.pooler_output -> text_projection -> F.normalize(dim=-1)"
            ),
            "sets": token_stats,
            "cosine_original_vs_rewrite": cos_orig_rw,
            "cosine_original_vs_zh": cos_orig_zh,
        },
        "protocol": {
            "train": "原英文 test 之外的 train_proper (train 去掉 calib 连通分量)",
            "select": "原英文 val (仅用于低秩早停/选模、逻辑回归选 C、常规准确率阈值)",
            "calibration": "原英文 calib 上按 CRC level='crc', delta=0.05 一次性定单阈值; 不看改写集与中文集",
            "test": "同一批 200 条配文的 400 对子集, 三套同源文本分别评估",
            "calib_mask_source": mask_source,
            "split_overlap": overlap,
            "test_overlap_with_train": 0,
            "test_overlap_with_val": 0,
            "split_sizes": {
                "train_proper": int(len(train_proper["labels"])),
                "calib": int(len(calib["labels"])),
                "val": int(len(val["labels"])),
                "test_subset": int(len(base["labels"])),
                "test_subset_unique_captions": 200,
            },
            "calibration_level": cfg["calibration_level"],
            "calibration_delta": float(cfg["calibration_delta"]),
            "alpha_grid": alphas,
            "report_alphas": report_alphas,
            "n_boot": n_boot,
            "bootstrap_seed": int(cfg["bootstrap_seed"]),
            "paired_bootstrap_note": (
                "配文聚类配对 bootstrap: 每次有放回重采样 200 个配文簇 (每簇含 1 真 + 1 假共 2 行), "
                "差值 = alt - original, 阈值在原始英文 calib 上预先固定, 重采样不重新校准"
            ),
        },
        "models": models_payload,
        "core_findings": findings,
        "total_seconds": time.time() - start,
    }

    out_path = ROOT / cfg["output"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n结果已写入 {out_path}", flush=True)
    make_plot(payload, ROOT / cfg["plot"])
    print(f"\n总耗时 {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
