import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer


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


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/text_features.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    requested = cfg["device"]
    device = requested if (requested == "cpu" or torch.cuda.is_available()) else "cpu"
    if device != requested:
        print(f"警告: 请求 {requested} 不可用, 回退 cpu")

    tokenizer = CLIPTokenizer.from_pretrained(cfg["model_name"])
    model = CLIPModel.from_pretrained(cfg["model_name"]).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    projection_dim = int(model.config.projection_dim)
    commit = getattr(model.config, "_commit_hash", None) or "unknown"
    if commit == "unknown":
        snaps = list((ROOT / "data" / "hf_cache" / "hub" / "models--openai--clip-vit-base-patch32" / "snapshots").glob("*"))
        if snaps:
            commit = snaps[0].name
    print(f"projection_dim={projection_dim} device={device} commit={commit}")
    assert projection_dim == cfg["expected_dim"], "维度与配置不符"

    probe = "a photo of a person speaking at a podium"
    solo = encode_batch(model, tokenizer, [probe], device, cfg["max_length"])[0]
    mixed = encode_batch(
        model, tokenizer, [probe, "an empty street at night"], device, cfg["max_length"]
    )[0]
    drift = float(np.max(np.abs(solo - mixed)))
    print(f"管线一致性自检最大偏差: {drift:.2e}")
    assert drift < 1e-4, "同句不同批结果不一致"

    manifest = {
        "model_name": cfg["model_name"],
        "commit": commit,
        "projection_dim": projection_dim,
        "max_length": cfg["max_length"],
        "device": device,
        "dtype": "float32",
        "normalized": True,
        "selftest_max_drift": drift,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "splits": {},
    }

    for split in cfg["splits"]:
        meta = json.loads(
            Path(cfg["metadata_dir"], f"{split}.json").read_text(encoding="utf-8")
        )
        ann = json.loads(
            Path(cfg["annotation_dir"], f"{split}.json").read_text(encoding="utf-8")
        )["annotations"]
        cap_ids = sorted({int(a["id"]) for a in ann})
        texts = [meta[str(cid)]["caption"] for cid in cap_ids]

        full_lens = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
        overflow = sum(length > cfg["max_length"] for length in full_lens)

        feats = {}
        batch_size = cfg["batch_size"]
        start = time.time()
        for begin in range(0, len(texts), batch_size):
            chunk = texts[begin : begin + batch_size]
            vectors = encode_batch(model, tokenizer, chunk, device, cfg["max_length"])
            for cid, vec in zip(cap_ids[begin : begin + batch_size], vectors):
                feats[cid] = vec
            if (begin // batch_size) % 20 == 0:
                print(f"[{split}] {begin + len(chunk)}/{len(texts)}")

        out_path = Path(cfg["output_dir"], f"clip_text_{split}.pkl")
        import pickle

        with out_path.open("wb") as handle:
            pickle.dump(feats, handle)

        lengths = np.array(full_lens)
        stats = {
            "num_captions": len(cap_ids),
            "overflow_count": int(overflow),
            "overflow_ratio": float(overflow / len(cap_ids)),
            "length_p50": float(np.percentile(lengths, 50)),
            "length_p95": float(np.percentile(lengths, 95)),
            "length_max": int(lengths.max()),
            "seconds": round(time.time() - start, 1),
        }
        manifest["splits"][split] = stats
        print(f"[{split}] 完成: {stats}")

    manifest_path = Path(cfg["output_dir"], "manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单已写入 {manifest_path}")


if __name__ == "__main__":
    main()