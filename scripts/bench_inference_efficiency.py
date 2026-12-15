"""推理效率与显存基准: 特征空间打分阶段的延迟/吞吐/峰值显存, 以及离线 CLIP 端到端参考。

测量对象 (固定 batch_sizes=[1,256], 每个配置预热 20 次后计时 200 次):
* r0_cosine                          (0 可训练参数)
* linear_probe                       (1536 维线性头)
* lowrank_unmerged_r{4,8,16,32}      (在线分解 (fi@U)*(ft@V))
* lowrank_merged_r{4,8,16,32}        (离线 M=I+U V^T, 在线 (fi@M * ft).sum(-1))

merged 与 unmerged 在同一组 U,V 上做数值断言 max|unmerged-merged| < 1e-5。
另测一条 openai/clip-vit-base-patch32 双编码器特征提取的端到端单批参考,
模型完全来自本机离线缓存, 零联网检索。

注意: 打分头的低秩 U,V 用固定种子随机初始化。延迟只由张量形状与设备决定,
与权重具体数值无关; 合并前后使用同一组 U,V 以核验数学等价性。

运行: .venv\\Scripts\\python.exe scripts/bench_inference_efficiency.py
"""

import ctypes
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import build_clip_split, resolve_hf_cache_dir

os.environ["HF_HOME"] = str(resolve_hf_cache_dir())
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch

CONFIG = {
    "batch_sizes": [1, 256],
    "warmup": 20,
    "iterations": 200,
    "ranks": [4, 8, 16, 32],
    "dim": 512,
    "clip_model_name": "openai/clip-vit-base-patch32",
    "clip_encode_batch_sizes": [1, 32, 256],
    "clip_warmup": 3,
    "clip_iterations": 10,
    "output": "data/results/inference_efficiency.json",
}
OUT = ROOT / CONFIG["output"]
if not OUT.parent.exists():
    OUT.parent.mkdir(parents=True, exist_ok=True)


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory_snapshot():
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        if not ok:
            return {}
        return {
            "working_set_mb": float(counters.WorkingSetSize / 1024**2),
            "peak_working_set_mb": float(counters.PeakWorkingSetSize / 1024**2),
        }
    except Exception as exc:  # pragma: no cover - 平台差异兜底
        return {"error": str(exc)}


def json_safe(obj):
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


def make_lowrank_factors(dim, rank, seed, device):
    generator = torch.Generator().manual_seed(int(seed))
    u = (torch.randn(dim, rank, generator=generator) * 0.02).to(device)
    v = (torch.randn(dim, rank, generator=generator) * 0.02).to(device)
    return u, v


def score_unmerged(fi, ft, u, v):
    base = (fi * ft).sum(-1)
    delta = ((fi @ u) * (ft @ v)).sum(-1)
    return base + delta


def score_merged(fi, ft, merged):
    return (fi @ merged * ft).sum(-1)


def benchmark(fn, inputs, device, warmup, iterations):
    for _ in range(warmup):
        fn(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(iterations):
        fn(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak_mb = float(torch.cuda.max_memory_allocated(device) / 1024**2)
        memory = {"peak_memory_mb": peak_mb, "memory_metric": "torch.cuda.max_memory_allocated"}
    else:
        elapsed = time.perf_counter() - start
        snapshot = process_memory_snapshot()
        memory = {
            "peak_memory_mb": None,
            "memory_metric": "CPU 不统计显存; 见 process_memory",
            "process_memory": snapshot,
        }
    batch_size = inputs[0].shape[0]
    return {
        "latency_ms_per_batch": float(elapsed * 1000.0 / iterations),
        "latency_ms_per_sample": float(elapsed * 1000.0 / iterations / batch_size),
        "throughput_samples_per_sec": float(batch_size * iterations / elapsed),
        **memory,
        "warmup": int(warmup),
        "iterations": int(iterations),
    }


def build_score_stage(fi, ft, device):
    """返回 (record 模板, 可调用 fn, 输入张量) 列表与 merged/unmerged 最大偏差。"""
    dim = fi.shape[1]
    image = torch.from_numpy(fi).to(device)
    text = torch.from_numpy(ft).to(device)

    stages = []
    stages.append(
        (
            {"model": "r0_cosine", "mode": "cosine", "rank": 0,
             "trainable_params": 0, "deployed_matrix_params": 0},
            lambda a, b: (a * b).sum(-1),
            (image, text),
        )
    )

    weight = (torch.randn(dim * 3, generator=torch.Generator().manual_seed(7)) * 0.01).to(device)
    bias = torch.zeros(1, device=device)

    def linear_probe(a, b):
        return torch.cat([a, b, a * b], dim=-1) @ weight + bias

    stages.append(
        (
            {"model": "linear_probe", "mode": "linear_head", "rank": 0,
             "trainable_params": int(dim * 3 + 1), "deployed_matrix_params": 0,
             "feature_dim": int(dim * 3)},
            linear_probe,
            (image, text),
        )
    )

    equivalence = {}
    for rank in CONFIG["ranks"]:
        u, v = make_lowrank_factors(dim, rank, seed=1000 + rank, device=device)
        merged = torch.eye(dim, device=device) + u @ v.transpose(-1, -2)
        with torch.no_grad():
            unmerged_scores = score_unmerged(image[:256], text[:256], u, v)
            merged_scores = score_merged(image[:256], text[:256], merged)
            max_abs = float((unmerged_scores - merged_scores).abs().max().item())
        assert max_abs < 1e-5, f"rank={rank} 合并前后数值不等价: max_abs={max_abs}"
        equivalence[int(rank)] = max_abs

        stages.append(
            (
                {"model": f"lowrank_unmerged_r{rank}", "mode": "unmerged",
                 "rank": int(rank), "trainable_params": int(2 * dim * rank),
                 "deployed_matrix_params": 0,
                 "score_equivalence_max_abs_diff": max_abs},
                lambda a, b, u=u, v=v: score_unmerged(a, b, u, v),
                (image, text),
            )
        )
        stages.append(
            (
                {"model": f"lowrank_merged_r{rank}", "mode": "merged",
                 "rank": int(rank), "trainable_params": int(2 * dim * rank),
                 "deployed_matrix_params": int(dim * dim),
                 "score_equivalence_max_abs_diff": max_abs},
                lambda a, b, m=merged: score_merged(a, b, m),
                (image, text),
            )
        )
    return stages, equivalence


def run_score_stage(data, devices):
    fi = np.asarray(data["test"]["image_features"], dtype=np.float32)
    ft = np.asarray(data["test"]["text_features"], dtype=np.float32)
    max_batch = max(CONFIG["batch_sizes"])
    # 只把最大 batch 的行搬到设备, 峰值显存不被整份 test 特征 (~30MB) 主导。
    fi = fi[:max_batch]
    ft = ft[:max_batch]
    records = []
    equivalence_all = {}
    for device in devices:
        stages, equivalence = build_score_stage(fi, ft, device)
        equivalence_all[str(device)] = equivalence
        for batch_size in CONFIG["batch_sizes"]:
            for meta, fn, full_inputs in stages:
                inputs = tuple(tensor[:batch_size].contiguous() for tensor in full_inputs)
                timing = benchmark(fn, inputs, device, CONFIG["warmup"], CONFIG["iterations"])
                record = {
                    **meta,
                    "batch_size": int(batch_size),
                    "device": str(device),
                    **timing,
                }
                records.append(record)
                print(
                    f"[score] {meta['model']:24s} bs={batch_size:<3d} {device!s:4s} "
                    f"{timing['latency_ms_per_batch']:8.4f} ms/batch "
                    f"{timing['throughput_samples_per_sec']:12.1f} samples/s "
                    f"peak={timing['peak_memory_mb']}",
                    flush=True,
                )
    return records, equivalence_all


def run_clip_encoder_reference():
    from transformers import CLIPModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(
        CONFIG["clip_model_name"], local_files_only=True
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    vocab_size = int(model.config.text_config.vocab_size)
    commit = getattr(model.config, "_commit_hash", None) or "unknown"
    records = []
    batch_sizes = list(CONFIG["clip_encode_batch_sizes"])
    if device.type == "cpu":
        batch_sizes = [1]
    for batch_size in batch_sizes:
        pixel_values = torch.randn(batch_size, 3, 224, 224, device=device)
        input_ids = torch.randint(0, vocab_size, (batch_size, 77), device=device)
        attention_mask = torch.ones_like(input_ids)

        def encode(pixel_values, input_ids, attention_mask):
            with torch.no_grad():
                image_features = model.get_image_features(pixel_values=pixel_values)
                text_features = model.get_text_features(
                    input_ids=input_ids, attention_mask=attention_mask
                )
            return image_features, text_features

        warmup = CONFIG["clip_warmup"]
        iterations = CONFIG["clip_iterations"]
        if device.type == "cpu":
            warmup, iterations = 1, 3
        timing = benchmark(encode, (pixel_values, input_ids, attention_mask), device, warmup, iterations)
        record = {
            "model": "clip_vit_base_patch32_dual_encoder",
            "device": str(device),
            "batch_size": int(batch_size),
            "image_resolution": 224,
            "text_max_length": 77,
            "fully_offline": True,
            "network_retrieval": "无 (零联网检索)",
            "commit": commit,
            **timing,
        }
        records.append(record)
        print(
            f"[clip] bs={batch_size:<3d} {device!s:4s} "
            f"{timing['latency_ms_per_batch']:9.2f} ms/batch "
            f"peak={timing['peak_memory_mb']}",
            flush=True,
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records


def main():
    start = time.time()
    if torch.cuda.is_available():
        devices = [torch.device("cuda"), torch.device("cpu")]
    else:
        devices = [torch.device("cpu")]

    hardware = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_total_mb": (
            float(torch.cuda.get_device_properties(0).total_memory / 1024**2)
            if torch.cuda.is_available() else None
        ),
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "process_memory": process_memory_snapshot(),
    }
    print(f"硬件: {json.dumps(json_safe(hardware), ensure_ascii=False)}", flush=True)

    data = {"test": build_clip_split("test")}
    print(f"test 特征: {data['test']['image_features'].shape}", flush=True)

    records, equivalence = run_score_stage(data, devices)
    clip_records = run_clip_encoder_reference()

    payload = {
        "config": CONFIG,
        "hardware": hardware,
        "notes": {
            "score_stage": (
                "仅测特征空间打分阶段; 图像/文本编码器不计入, 特征已 L2 归一化。"
                "低秩 U,V 用固定种子随机初始化, 延迟只由形状/设备决定, 与训练后权重数值无关。"
            ),
            "merged": "M = I + U V^T 离线合并成单个 512x512 矩阵; 在线只算 (fi@M * ft).sum(-1)。",
            "unmerged": "在线分解为 (fi@U) 与 (ft@V), 秩 r 决定投影宽度。",
            "equivalence": f"所有 rank 的 max|unmerged-merged| 均 < 1e-5: {equivalence}",
            "peak_memory": "CUDA 用 torch.cuda.max_memory_allocated 记录; CPU 不统计显存。输入只搬最大 batch 的行, 不含整份 test 特征。",
        },
        "score_stage_records": records,
        "merged_unmerged_equivalence": equivalence,
        "clip_encoder_reference": clip_records,
        "total_seconds": time.time() - start,
    }
    OUT.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n总耗时 {time.time() - start:.1f}s; 结果写入 {CONFIG['output']}", flush=True)


if __name__ == "__main__":
    main()
