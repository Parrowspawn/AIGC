"""数据加载与特征构建 (S1 基线及后续阶段共用)。

标签: not falsified (True=真配对/一致, False=假配对/不一致)。
分组: source_dataset (0-3 四策略)。
特征: 官方图特征 dict[image_id], 自提文特征 dict[caption_id], 均已 L2 归一化, 512 维。
警示: similarity_score 是标签代理, 严禁作为特征。
"""

import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "newsclippings" / "merged_balanced"
IMG_DIR = ROOT / "data" / "embeddings" / "clip_image_embeddings"
TXT_DIR = ROOT / "data" / "features" / "text"
SUPPORTED_BACKBONES = ("vit_b32", "vit_l14")


def _resolve_main_repo_root():
    """主仓库根目录: 工作树 ``.git`` 文件里的 gitdir 指针, 或桌面主目录兜底。

    Orca 工作树的 ``.git`` 是文本文件 ``gitdir: <主仓>/.git/worktrees/<name>``,
    因此 ``.git`` 目录的上一级就是主仓库根目录。普通 clone 的 ``.git`` 是目录,
    主仓库即当前 ROOT。
    """
    git_path = ROOT / ".git"
    try:
        if git_path.is_file():
            text = git_path.read_text(encoding="utf-8").strip()
            if text.lower().startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                for parent in gitdir.parents:
                    if parent.name == ".git":
                        return parent.parent
        elif git_path.is_dir():
            return ROOT
    except OSError:
        pass
    fallback = Path(r"C:\Users\XLW\Desktop\AIGC")
    return fallback if fallback.is_dir() else None


_MAIN_REPO_ROOT = _resolve_main_repo_root()
_DEFAULT_META_DIR = ROOT / "data" / "visualnews_metadata"
# 优先当前工作树; 缺失时零拷贝回退到主仓库的元数据 (捷径基线/提示编码直接可读)。
if _DEFAULT_META_DIR.is_dir() or _MAIN_REPO_ROOT is None:
    META_DIR = _DEFAULT_META_DIR
else:
    _main_meta_dir = _MAIN_REPO_ROOT / "data" / "visualnews_metadata"
    META_DIR = _main_meta_dir if _main_meta_dir.is_dir() else _DEFAULT_META_DIR


def resolve_hf_cache_dir():
    """HF 模型缓存目录: 优先当前工作树, 缺失时回退主仓库 ``data/hf_cache``。"""
    local = ROOT / "data" / "hf_cache"
    if local.is_dir():
        return local
    if _MAIN_REPO_ROOT is not None:
        candidate = _MAIN_REPO_ROOT / "data" / "hf_cache"
        if candidate.is_dir():
            return candidate
    return local


def resolve_vit_l14_dir():
    """CLIP ViT-L/14 (768 维) 特征目录: 优先当前工作树, 缺失时回退主仓库。"""
    local = ROOT / "data" / "features" / "vit_l14"
    if local.is_dir():
        return local
    if _MAIN_REPO_ROOT is not None:
        candidate = _MAIN_REPO_ROOT / "data" / "features" / "vit_l14"
        if candidate.is_dir():
            return candidate
    return local


VIT_L14_DIR = resolve_vit_l14_dir()


STRATEGY_NAMES = {
    0: "semantics_clip_text_image",
    1: "semantics_clip_text_text",
    2: "scene_resnet_place",
    3: "person_sbert_text_text",
}


def load_annotations(split):
    return json.loads((ANN_DIR / f"{split}.json").read_text(encoding="utf-8"))["annotations"]


def load_metadata(split):
    return json.loads((META_DIR / f"{split}.json").read_text(encoding="utf-8"))


def build_clip_split(split):
    ann = load_annotations(split)
    with (IMG_DIR / f"clip_image_embeddings_{split}.pkl").open("rb") as handle:
        img = pickle.load(handle)
    with (TXT_DIR / f"clip_text_{split}.pkl").open("rb") as handle:
        txt = pickle.load(handle)
    image_features = np.stack([img[a["image_id"]] for a in ann]).astype(np.float32)
    text_features = np.stack([txt[a["id"]] for a in ann]).astype(np.float32)
    labels = np.array([not a["falsified"] for a in ann])
    groups = np.array([a["source_dataset"] for a in ann], dtype=np.int64)
    ids = np.array([a["id"] for a in ann])
    image_ids = np.array([a["image_id"] for a in ann])
    return {
        "image_features": image_features,
        "text_features": text_features,
        "labels": labels,
        "groups": groups,
        "ids": ids,
        "image_ids": image_ids,
    }


def build_backbone_split(split, backbone="vit_b32"):
    """按指定视觉语言骨干加载对齐的图文特征字典 (支持 vit_b32=512 维 / vit_l14=768 维)。

    样本顺序严格按官方标注文件 ``merged_balanced/{split}.json`` 对齐，因此同一划分下
    不同骨干的 labels / groups / ids / image_ids 逐行完全一致，可直接做配对统计检验
    并共享同一零泄漏校准掩码 ``s2_calib_mask.npy``。
    """
    if backbone == "vit_b32":
        return build_clip_split(split)
    if backbone != "vit_l14":
        raise ValueError(f"不支持的 backbone: {backbone!r}，可选 {SUPPORTED_BACKBONES}")
    feat_dir = resolve_vit_l14_dir()
    ann = load_annotations(split)
    with (feat_dir / f"clip_l14_image_{split}.pkl").open("rb") as handle:
        img = pickle.load(handle)
    with (feat_dir / f"clip_l14_text_{split}.pkl").open("rb") as handle:
        txt = pickle.load(handle)
    image_features = np.stack([img[a["image_id"]] for a in ann]).astype(np.float32)
    text_features = np.stack([txt[a["id"]] for a in ann]).astype(np.float32)
    labels = np.array([not a["falsified"] for a in ann])
    groups = np.array([a["source_dataset"] for a in ann], dtype=np.int64)
    ids = np.array([a["id"] for a in ann])
    image_ids = np.array([a["image_id"] for a in ann])
    return {
        "image_features": image_features,
        "text_features": text_features,
        "labels": labels,
        "groups": groups,
        "ids": ids,
        "image_ids": image_ids,
    }


def subset_clip(clip, mask):
    return {key: value[mask] for key, value in clip.items()}


def verify_disjoint_split(train_clip, calib_clip):
    """校验 train_proper 与 calib 的配文/图像是否完全不相交。

    返回 {"caption_overlap": int, "image_overlap": int, "is_disjoint": bool}。
    两侧都带 image_ids 时才检查图像; 只有配文 ID 时 image_overlap 记为 0。
    """
    train_ids = set(np.asarray(train_clip["ids"]).tolist())
    calib_ids = set(np.asarray(calib_clip["ids"]).tolist())
    caption_overlap = len(train_ids & calib_ids)

    image_overlap = 0
    if "image_ids" in train_clip and "image_ids" in calib_clip:
        train_images = set(np.asarray(train_clip["image_ids"]).tolist())
        calib_images = set(np.asarray(calib_clip["image_ids"]).tolist())
        image_overlap = len(train_images & calib_images)

    return {
        "caption_overlap": int(caption_overlap),
        "image_overlap": int(image_overlap),
        "is_disjoint": bool(caption_overlap == 0 and image_overlap == 0),
    }


def _paired_components(clip):
    """按 (caption_id, image_id) 的无向图求连通分量 (Union-Find)。

    同一配文或同一图像的所有配对必然落在同一组件内, 因此组件是切分时不可
    再分的最小单元。返回样本下标数组组成的列表。
    """
    ids = np.asarray(clip["ids"])
    image_ids = clip.get("image_ids")
    if image_ids is not None:
        image_ids = np.asarray(image_ids)
    n = len(ids)
    parent = np.arange(n)

    def find(node):
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    first_seen = {}
    for keys, prefix in ((ids, "caption"), (image_ids, "image")):
        if keys is None:
            continue
        for index, key in enumerate(keys.tolist()):
            marker = (prefix, key)
            if marker in first_seen:
                union(index, first_seen[marker])
            else:
                first_seen[marker] = index

    components = {}
    for index in range(n):
        components.setdefault(find(index), []).append(index)
    return [np.asarray(indices) for indices in components.values()]


def stratified_calib_mask(clip, fraction, seed, n_groups):
    """分层抽取 calib 掩码, 保证 train_proper 与 calib 的配文/图像零重叠。

    组内以 (caption_id, image_id) 连通分量为最小不可分单元, 用
    ``np.random.default_rng(seed + gid)`` 打乱后贪心累加, 使每组 calib 样本数
    最接近 ``round(group_size * fraction)``。若输入无 ``image_ids``, 退化为仅按
    配文 ID 聚类 (向后兼容)。跨组共享时按全局连通分量整体选入 (不会拆散配对)。
    """
    labels = np.asarray(clip["labels"])
    groups = np.asarray(clip["groups"])
    n_samples = len(labels)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction 必须在 [0, 1]: {fraction}")

    components = _paired_components(clip)
    # 组件归属组: 常规数据每个组件只含一组; 跨组共享时整体归入样本最多的组,
    # 选入时整块置 True, 保证任何配对/图像都不会被拆到两侧。
    component_groups = []
    for component in components:
        counts = np.bincount(groups[component], minlength=n_groups)
        component_groups.append(int(np.argmax(counts)))

    mask = np.zeros(n_samples, dtype=bool)
    for gid in range(n_groups):
        group_size = int((groups == gid).sum())
        target = int(round(group_size * fraction))
        candidates = [component for component, owner in zip(components, component_groups) if owner == gid]
        rng = np.random.default_rng(seed + gid)
        order = rng.permutation(len(candidates))

        selected = 0
        remaining = []
        for position in order:
            component = candidates[int(position)]
            if selected + len(component) <= target:
                mask[component] = True
                selected += len(component)
            else:
                remaining.append(component)

        # 贪心只做到 "不超过目标"; 再补一个让总数最接近目标的组件。
        if remaining and target - selected > 0:
            best_component = None
            best_gap = abs(selected - target)
            for component in remaining:
                gap = abs(selected + len(component) - target)
                if gap < best_gap:
                    best_gap = gap
                    best_component = component
            if best_component is not None:
                mask[best_component] = True

    # 切分后自检: 有 image_ids 时必须 caption / image 双零重叠。
    report = verify_disjoint_split(subset_clip(clip, ~mask), subset_clip(clip, mask))
    if clip.get("image_ids") is not None:
        if report["caption_overlap"] != 0 or report["image_overlap"] != 0:
            raise RuntimeError(
                "stratified_calib_mask 切分泄漏: "
                f"caption_overlap={report['caption_overlap']}, image_overlap={report['image_overlap']}"
            )
    elif report["caption_overlap"] != 0:
        raise RuntimeError(f"stratified_calib_mask 配文泄漏: caption_overlap={report['caption_overlap']}")
    return mask


def _parse_timestamp(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _entity_set(entry):
    items = entry.get("caption_entities_spacy") or []
    result = set()
    for item in items:
        text = item[0] if isinstance(item, (list, tuple)) else item
        if text:
            result.add(str(text).lower().strip())
    return result


def build_shortcut_features(split):
    ann = load_annotations(split)
    meta = load_metadata(split)
    caption_length = np.zeros(len(ann), dtype=np.float64)
    date_diff_days = np.zeros(len(ann), dtype=np.float64)
    entity_overlap = np.zeros(len(ann), dtype=np.float64)
    image_has_person = np.zeros(len(ann), dtype=np.float64)
    source = np.empty(len(ann), dtype=object)
    topic = np.empty(len(ann), dtype=object)
    for i, ann_item in enumerate(ann):
        cap = meta[str(ann_item["id"])]
        img = meta[str(ann_item["image_id"])]
        caption_length[i] = len(str(cap.get("caption", "")).split())
        tc = _parse_timestamp(cap.get("timestamp"))
        ti = _parse_timestamp(img.get("timestamp"))
        date_diff_days[i] = abs((tc - ti).total_seconds()) / 86400.0 if (tc and ti) else 0.0
        ec = _entity_set(cap)
        ei = _entity_set(img)
        union = ec | ei
        entity_overlap[i] = len(ec & ei) / len(union) if union else 0.0
        image_has_person[i] = float(bool(img.get("image_has_person", False)))
        source[i] = cap.get("source", "unknown")
        topic[i] = cap.get("topic", "unknown")
    return {
        "caption_length": caption_length,
        "date_diff_days": date_diff_days,
        "entity_overlap": entity_overlap,
        "image_has_person": image_has_person,
        "source": source,
        "topic": topic,
    }
