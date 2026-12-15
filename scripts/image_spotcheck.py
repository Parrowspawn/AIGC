import json
import os
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor

MERGED = ROOT / "data" / "newsclippings" / "merged_balanced"
META = ROOT / "data" / "visualnews_metadata"
IMG = ROOT / "data" / "embeddings" / "clip_image_embeddings"
SAMPLE = ROOT / "data" / "images_sample"
OUT = ROOT / "data" / "results"

path_to_id = {}
for split in ["train", "val", "test"]:
    meta = json.loads((META / f"{split}.json").read_text(encoding="utf-8"))
    for key, val in meta.items():
        rel = val["image_path"].replace("visual_news/", "", 1)
        path_to_id[rel] = int(key)

merged_ids = {}
for split in ["train", "val", "test"]:
    ann = json.loads((MERGED / f"{split}.json").read_text(encoding="utf-8"))["annotations"]
    for a in ann:
        merged_ids[a["image_id"]] = split

candidates = []
for path in sorted(SAMPLE.rglob("*.jpg")):
    rel = str(path.relative_to(SAMPLE)).replace("\\", "/")
    img_id = path_to_id.get(rel)
    if img_id is not None and img_id in merged_ids:
        candidates.append((img_id, path))
candidates = candidates[:500]
print(f"匹配到数据集内的图片: {len(candidates)} 张")

official = {}
for split in ["train", "val", "test"]:
    with (IMG / f"clip_image_embeddings_{split}.pkl").open("rb") as handle:
        official[split] = pickle.load(handle)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
for param in model.parameters():
    param.requires_grad_(False)
processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
print(f"projection_dim={model.config.projection_dim} device={device}")

cosines = []
records = []
batch_size = 32
for begin in range(0, len(candidates), batch_size):
    chunk = candidates[begin : begin + batch_size]
    images = [Image.open(path).convert("RGB") for _, path in chunk]
    pixel = processor(images=images, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        pooled = model.vision_model(pixel_values=pixel).pooler_output
        feats = model.visual_projection(pooled)
    feats = F.normalize(feats, dim=-1).cpu().numpy()
    for (img_id, path), vec in zip(chunk, feats):
        split = merged_ids[img_id]
        ref = official[split][img_id]
        cos = float(np.dot(vec, ref))
        cosines.append(cos)
        records.append({"image_id": img_id, "split": split, "cosine": cos})
    print(f"  {begin + len(chunk)}/{len(candidates)}")

arr = np.array(cosines)
report = {
    "num_checked": len(arr),
    "cosine_min": float(arr.min()),
    "cosine_p5": float(np.percentile(arr, 5)),
    "cosine_median": float(np.median(arr)),
    "cosine_p95": float(np.percentile(arr, 95)),
    "cosine_max": float(arr.max()),
    "frac_above_0.99": float((arr > 0.99).mean()),
    "frac_above_0.999": float((arr > 0.999).mean()),
    "records": records,
}
(OUT / "image_spotcheck.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"余弦相似度: 最小 {arr.min():.4f} / 中位 {np.median(arr):.4f} / 最大 {arr.max():.4f}")
print(f">0.99 比例: {(arr > 0.99).mean():.1%}  >0.999 比例: {(arr > 0.999).mean():.1%}")
print("结果已写入 data/results/image_spotcheck.json")