"""大尺寸视觉语言骨干 (CLIP ViT-L/14, 768 维) 文本特征提取 + origin.tar 断点续传流式图像特征提取脚本。

设计特点:
1. 纯离线加载本机缓存的 openai/clip-vit-large-patch14 (HF_HUB_OFFLINE=1), 仅对 origin.tar 发起网络请求;
2. 自动先提取全部 42,680 条唯一配文的 768 维文本特征 (显卡约 1 分钟, 已存在则自动跳过);
3. 对 91 GB 未压缩 POSIX tar (origin.tar) 做逐 512 字节块流式解析, 实时按需过滤出数据集所需的
   71,966 张唯一图像, 直接在内存中送入显卡按批提取 768 维 L2 归一化特征并丢弃非目标图片,
   硬盘全程仅占约 220 MB (不再占用 91 GB 压缩包空间);
4. 字节级精准断点续传: 每次保存检查点时记录下一条 tar 头的精确 512 字节对齐偏移量 (next_offset),
   断网、卡死或手动 Ctrl+C 后换完代理重新运行同一条命令, 自动通过 HTTP Range 从断点无缝续传,
   绝不重复下载已扫过的字节;
5. 可选 --save-images 参数同步保存命中的 71,966 张原图 (约 5-6 GB), 供后续端到端或多模态对照使用。

PowerShell 运行示例 (请把代理端口换成您实际可用的代理地址):
    cd C:\\Users\\XLW\\orca\\workspaces\\AIGC\\AIGC
    C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts\\extract_vit_l14_features.py --proxy http://127.0.0.1:10808

若不需要代理 (直连更快时):
    C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts\\extract_vit_l14_features.py --no-proxy
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import ANN_DIR, META_DIR, resolve_hf_cache_dir

# 必须在导入 transformers 前设置离线与缓存路径
os.environ.setdefault("HF_HOME", str(resolve_hf_cache_dir()))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

ImageFile.LOAD_TRUNCATED_IMAGES = True

MODEL_ID = "openai/clip-vit-large-patch14"
ORIGIN_TAR_URL = "https://www.cs.rice.edu/~vo9/visualnews/origin.tar"
ORIGIN_TAR_SIZE = 97_916_641_280  # 约 91.2 GB
SPLITS = ("train", "val", "test")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_pickle(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def normalize_rel_path(path_str: str) -> str:
    p = path_str.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    if p.startswith("visual_news/"):
        p = p[len("visual_news/"):]
    return p


def load_targets() -> tuple[dict[str, list[tuple[str, int]]], dict[str, set[int]], dict[str, dict[int, str]]]:
    """收集 train/val/test 所需的全部唯一图像路径与配文文本。

    返回:
    - path_to_targets: rel_path -> [(split, image_id), ...]
    - split_image_ids: split -> set[image_id]
    - split_captions : split -> {caption_id: caption_text}
    """
    path_to_targets: dict[str, list[tuple[str, int]]] = {}
    split_image_ids: dict[str, set[int]] = {}
    split_captions: dict[str, dict[int, str]] = {}

    for split in SPLITS:
        ann = json.loads((ANN_DIR / f"{split}.json").read_text(encoding="utf-8"))["annotations"]
        meta = json.loads((META_DIR / f"{split}.json").read_text(encoding="utf-8"))

        img_ids = sorted({int(a["image_id"]) for a in ann})
        cap_ids = sorted({int(a["id"]) for a in ann})
        split_image_ids[split] = set(img_ids)
        split_captions[split] = {cid: str(meta[str(cid)]["caption"]) for cid in cap_ids}

        for img_id in img_ids:
            rel = normalize_rel_path(str(meta[str(img_id)]["image_path"]))
            path_to_targets.setdefault(rel, []).append((split, img_id))

    return path_to_targets, split_image_ids, split_captions


def load_offline_vit_l14(device: torch.device):
    t0 = time.time()
    model = CLIPModel.from_pretrained(MODEL_ID, local_files_only=True, use_safetensors=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = CLIPTokenizerFast.from_pretrained(MODEL_ID, local_files_only=True)
    img_processor = CLIPImageProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    dim = int(model.config.projection_dim)
    assert dim == 768, f"预期 768 维投影, 实际 {dim}"
    print(f"[模型就绪] {MODEL_ID} 离线加载完成 ({time.time() - t0:.1f}s) | device={device} | dim={dim}", flush=True)
    return model, tokenizer, img_processor


def extract_text_features(
    model: CLIPModel,
    tokenizer: CLIPTokenizerFast,
    split_captions: dict[str, dict[int, str]],
    out_dir: Path,
    device: torch.device,
    batch_size: int = 128,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        out_path = out_dir / f"clip_l14_text_{split}.pkl"
        if out_path.is_file():
            with out_path.open("rb") as h:
                existing = pickle.load(h)
            if len(existing) == len(split_captions[split]):
                print(f"[文本特征] {split} 已存在且完整 ({len(existing)} 条), 跳过", flush=True)
                continue

        t0 = time.time()
        cap_ids = sorted(split_captions[split].keys())
        texts = [split_captions[split][cid] for cid in cap_ids]
        feats_dict: dict[int, np.ndarray] = {}
        for start in range(0, len(texts), batch_size):
            batch_ids = cap_ids[start:start + batch_size]
            batch_txt = texts[start:start + batch_size]
            enc = tokenizer(batch_txt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            with torch.no_grad():
                pooled = model.text_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).pooler_output
                proj = model.text_projection(pooled)
                proj = F.normalize(proj, dim=-1).cpu().numpy().astype(np.float32)
            for cid, vec in zip(batch_ids, proj):
                feats_dict[int(cid)] = vec
        _atomic_write_pickle(out_path, feats_dict)
        print(f"[文本特征] {split} 完成: {len(feats_dict)} 条 x 768 维 ({time.time() - t0:.1f}s) -> {out_path.name}", flush=True)


# ---------------------------------------------------------------------------
# 精确 512 字节对齐 POSIX/USTAR tar 流式解析器 (支持任意 512 字节偏移断点续传)
# ---------------------------------------------------------------------------
def _read_exact(stream, n: int) -> bytes:
    """从流中准确读取 n 字节; 正常 EOF 返回空字节串, 截断抛出 EOFError。"""
    if n == 0:
        return b""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            if not chunks:
                return b""
            raise EOFError(f"流中途断开: 期望剩余 {remaining} 字节但遇到 EOF")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _skip_exact(stream, n: int) -> None:
    if n <= 0:
        return
    if hasattr(stream, "seekable") and stream.seekable():
        stream.seek(n, io.SEEK_CUR)
        return
    remaining = n
    while remaining > 0:
        chunk = stream.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise EOFError(f"跳过数据时流中途断开: 剩余 {remaining} 字节")
        remaining -= len(chunk)


def _parse_octal_or_base256(field: bytes) -> int:
    if not field:
        return 0
    if field[0] & 0x80:
        val = field[0] & 0x7F
        for b in field[1:]:
            val = (val << 8) | b
        return val
    s = field.split(b"\x00", 1)[0].strip()
    return int(s, 8) if s else 0


def _verify_tar_header_checksum(hdr: bytes) -> bool:
    stored = _parse_octal_or_base256(hdr[148:156])
    unsigned = sum(hdr[:148]) + 8 * 32 + sum(hdr[156:])
    return stored == unsigned


def _parse_pax_records(data: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    pos = 0
    total = len(data)
    while pos < total:
        sp = data.find(b" ", pos)
        if sp < 0:
            break
        rec_len = int(data[pos:sp])
        rec = data[sp + 1:pos + rec_len].rstrip(b"\n")
        eq = rec.find(b"=")
        if eq > 0:
            k = rec[:eq].decode("utf-8", errors="replace")
            v = rec[eq + 1:].decode("utf-8", errors="replace")
            out[k] = v
        pos += rec_len
    return out


class ImageBatchEncoder:
    """累积命中的图像字节流并按批次送入 GPU 编码 768 维 L2 归一化特征。"""

    def __init__(
        self,
        model: CLIPModel,
        processor: CLIPImageProcessor,
        device: torch.device,
        image_feats: dict[int, np.ndarray],
        failed_ids: dict[int, str],
        batch_size: int = 64,
    ):
        self.model = model
        self.processor = processor
        self.device = device
        self.image_feats = image_feats
        self.failed_ids = failed_ids
        self.batch_size = int(batch_size)
        self._pending_ids: list[list[int]] = []
        self._pending_imgs: list[Image.Image] = []
        self.encoded_this_session = 0

    def add(self, img_ids: list[int], raw_bytes: bytes) -> None:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                rgb = im.convert("RGB")
                rgb.load()
        except Exception as exc:
            for iid in img_ids:
                self.failed_ids[int(iid)] = f"decode_error: {exc}"
            return
        self._pending_ids.append(img_ids)
        self._pending_imgs.append(rgb)
        if len(self._pending_imgs) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self._pending_imgs:
            return
        pixel = self.processor(images=self._pending_imgs, return_tensors="pt").pixel_values.to(self.device, non_blocking=True)
        with torch.inference_mode():
            pooled = self.model.vision_model(pixel_values=pixel).pooler_output
            proj = self.model.visual_projection(pooled)
            proj = F.normalize(proj, dim=-1).cpu().numpy().astype(np.float32)
        for id_list, vec in zip(self._pending_ids, proj):
            for iid in id_list:
                self.image_feats[int(iid)] = vec
            self.encoded_this_session += 1
        self._pending_ids.clear()
        self._pending_imgs.clear()


def _open_stream(url: str, start_offset: int, proxy: str | None, local_tar: Path | None, speed_limit: int, speed_time: int):
    if local_tar is not None:
        fh = local_tar.open("rb")
        if start_offset > 0:
            fh.seek(start_offset)
        return fh, None

    cmd = [
        "curl.exe", "-sS", "-f", "-L", "--http1.1",
        "--connect-timeout", "30",
        "--speed-limit", str(speed_limit),
        "--speed-time", str(speed_time),
    ]
    if start_offset > 0:
        cmd += ["-r", f"{start_offset}-"]
    if proxy:
        cmd += ["-x", proxy]
    cmd.append(url)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=4 * 1024 * 1024)
    return proc.stdout, proc


def stream_extract_images(
    model: CLIPModel,
    processor: CLIPImageProcessor,
    path_to_targets: dict[str, list[tuple[str, int]]],
    split_image_ids: dict[str, set[int]],
    out_dir: Path,
    device: torch.device,
    proxy: str | None,
    local_tar: Path | None = None,
    batch_size: int = 64,
    save_images: bool = False,
    save_every_matches: int = 500,
    max_retries: int = 100,
    speed_limit: int = 10240,
    speed_time: int = 45,
    stop_after_bytes: int | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "stream_state.json"
    ckpt_path = out_dir / "image_checkpoint.pkl"
    img_save_root = out_dir / "saved_images"

    total_unique_ids = len({iid for s in split_image_ids.values() for iid in s})

    image_feats: dict[int, np.ndarray] = {}
    if ckpt_path.is_file():
        with ckpt_path.open("rb") as h:
            image_feats = pickle.load(h)

    state: dict[str, Any] = {
        "next_offset": 0,
        "members_scanned": 0,
        "failed_ids": {},
        "completed": False,
    }
    if state_path.is_file():
        state.update(json.loads(state_path.read_text(encoding="utf-8")))

    next_offset = int(state["next_offset"])
    members_scanned = int(state["members_scanned"])
    failed_ids: dict[int, str] = {int(k): str(v) for k, v in state.get("failed_ids", {}).items()}

    if state.get("completed") and len(image_feats) > 0 and len(image_feats) + len(failed_ids) >= total_unique_ids:
        print(f"[图像特征] 已完成全部抽取 ({len(image_feats)}/{total_unique_ids} 张), 直接导出分片文件", flush=True)
        _finalize_split_pickles(image_feats, split_image_ids, failed_ids, out_dir)
        return

    encoder = ImageBatchEncoder(model, processor, device, image_feats, failed_ids, batch_size=batch_size)
    stop_requested = False

    def _handle_sigint(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\n[收到中断信号] 正在保存当前检查点以便下次无缝续传，请稍候...", flush=True)

    prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)

    def save_checkpoint(completed: bool = False) -> None:
        encoder.flush()
        _atomic_write_pickle(ckpt_path, image_feats)
        _atomic_write_json(state_path, {
            "next_offset": int(next_offset),
            "members_scanned": int(members_scanned),
            "extracted_unique_images": int(len(image_feats)),
            "total_target_images": int(total_unique_ids),
            "failed_ids": {str(k): v for k, v in failed_ids.items()},
            "completed": bool(completed),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    total_tar_bytes = local_tar.stat().st_size if local_tar is not None else ORIGIN_TAR_SIZE
    session_start_offset = next_offset
    session_start_time = time.time()
    last_log_time = session_start_time
    matches_since_save = 0
    retry = 0

    print(
        f"[开始流式抽图] 起始偏移={next_offset / 1e9:.3f} GB / {total_tar_bytes / 1e9:.2f} GB | "
        f"已提特征={len(image_feats)}/{total_unique_ids} | 代理={proxy or '直连'}",
        flush=True,
    )

    try:
        while not stop_requested:
            if len(image_feats) + len(failed_ids) >= total_unique_ids:
                print(f"[全部命中] 已收集满全部 {total_unique_ids} 张目标图像，提前结束流式读取!", flush=True)
                save_checkpoint(completed=True)
                _finalize_split_pickles(image_feats, split_image_ids, failed_ids, out_dir)
                return

            stream, proc = _open_stream(ORIGIN_TAR_URL, next_offset, proxy, local_tar, speed_limit, speed_time)
            pax_override_name: str | None = None
            pax_override_size: int | None = None
            gnu_long_name: str | None = None
            zero_blocks = 0
            stream_done = False

            try:
                while not stop_requested:
                    if stop_after_bytes is not None and (next_offset - session_start_offset) >= stop_after_bytes:
                        print(f"[达到测试字节上限] 已读取 {(next_offset - session_start_offset) / 1e6:.2f} MB, 保存断点退出", flush=True)
                        save_checkpoint(completed=False)
                        return

                    hdr = _read_exact(stream, 512)
                    if not hdr:
                        # 只有本地文件或 curl 正常退出且偏移量确实抵达 97.92 GB 末尾附近才算正常结束
                        if proc is not None:
                            rc = proc.wait(timeout=10)
                            err_txt = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
                            if rc != 0 or next_offset < total_tar_bytes - 1024 * 1024:
                                raise RuntimeError(
                                    f"下载流提前终止 (curl 退出码={rc}, 已读={next_offset / 1e9:.3f} GB): {err_txt or '代理未连通或连接被重置'}"
                                )
                        stream_done = True
                        break

                    if hdr == b"\x00" * 512:
                        next_offset += 512
                        zero_blocks += 1
                        if zero_blocks >= 2:
                            stream_done = True
                            break
                        continue
                    zero_blocks = 0

                    if not _verify_tar_header_checksum(hdr):
                        raise RuntimeError(
                            f"tar 头校验失败 (offset={next_offset}); 可能代理返回了错误页面或流错位"
                        )

                    raw_name = hdr[0:100].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                    prefix = hdr[345:500].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                    name = f"{prefix}/{raw_name}" if prefix else raw_name
                    size = _parse_octal_or_base256(hdr[124:136])
                    typeflag = hdr[156:157]
                    padded_size = ((size + 511) // 512) * 512

                    # 处理 PAX / GNU 长文件名扩展头
                    if typeflag == b"x":
                        pax_data = _read_exact(stream, size)
                        if padded_size > size:
                            _skip_exact(stream, padded_size - size)
                        pax = _parse_pax_records(pax_data)
                        if "path" in pax:
                            pax_override_name = pax["path"]
                        if "size" in pax:
                            pax_override_size = int(pax["size"])
                        next_offset += 512 + padded_size
                        continue
                    if typeflag == b"L":
                        lname = _read_exact(stream, size).rstrip(b"\x00").decode("utf-8", errors="replace")
                        if padded_size > size:
                            _skip_exact(stream, padded_size - size)
                        gnu_long_name = lname
                        next_offset += 512 + padded_size
                        continue

                    if pax_override_name is not None:
                        name = pax_override_name
                        pax_override_name = None
                    if gnu_long_name is not None:
                        name = gnu_long_name
                        gnu_long_name = None
                    if pax_override_size is not None:
                        size = pax_override_size
                        padded_size = ((size + 511) // 512) * 512
                        pax_override_size = None

                    rel = normalize_rel_path(name)
                    targets = path_to_targets.get(rel) if typeflag in (b"0", b"\x00") else None
                    need_ids = [iid for _, iid in targets if iid not in image_feats and iid not in failed_ids] if targets else []

                    if need_ids and size > 0:
                        payload = _read_exact(stream, size)
                        if padded_size > size:
                            _skip_exact(stream, padded_size - size)
                        if save_images:
                            dst_img = img_save_root / rel
                            dst_img.parent.mkdir(parents=True, exist_ok=True)
                            dst_img.write_bytes(payload)
                        encoder.add(need_ids, payload)
                        matches_since_save += 1
                    else:
                        if padded_size > 0:
                            _skip_exact(stream, padded_size)

                    next_offset += 512 + padded_size
                    members_scanned += 1
                    retry = 0  # 成功推进, 重置重试计数

                    if matches_since_save >= save_every_matches:
                        save_checkpoint(completed=False)
                        matches_since_save = 0

                    now = time.time()
                    if now - last_log_time >= 15.0:
                        elapsed = max(now - session_start_time, 1e-6)
                        delta_bytes = next_offset - session_start_offset
                        speed_mbs = delta_bytes / 1048576.0 / elapsed
                        pct = 100.0 * next_offset / max(total_tar_bytes, 1)
                        rem_gb = max(total_tar_bytes - next_offset, 0) / 1e9
                        eta_h = (max(total_tar_bytes - next_offset, 0) / 1048576.0 / max(speed_mbs, 1e-6)) / 3600.0 if speed_mbs > 0.01 else float("inf")
                        print(
                            f"  [进度] {pct:5.2f}% ({next_offset / 1e9:5.2f}/{total_tar_bytes / 1e9:.1f} GB) | "
                            f"速度={speed_mbs:.2f} MB/s | 预计剩余={eta_h:.1f}h (余 {rem_gb:.1f} GB) | "
                            f"已提特征={len(image_feats)}/{total_unique_ids} | 扫描={members_scanned}",
                            flush=True,
                        )
                        last_log_time = now
            except (EOFError, RuntimeError, OSError) as exc:
                save_checkpoint(completed=False)
                if local_tar is not None:
                    print(f"[本地 tar 到达截断尾] {exc} | 已保存 {len(image_feats)} 张特征到检查点", flush=True)
                    return
                retry += 1
                err_msg = ""
                if proc is not None and proc.stderr is not None:
                    try:
                        err_msg = proc.stderr.read().decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                print(
                    f"[连接中断, 自动续传 {retry}/{max_retries}] offset={next_offset} ({next_offset / 1e9:.3f} GB) | "
                    f"原因={exc} {err_msg}",
                    flush=True,
                )
                if retry > max_retries:
                    print("[超出最大重试次数] 检查点已安全保存, 更换代理后重新运行即可无缝续传。", flush=True)
                    return
                time.sleep(min(5 * retry, 30))
            finally:
                if proc is not None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3)
                    except Exception:
                        proc.kill()
                else:
                    stream.close()

            if stream_done:
                print(f"[流式扫描完成] 已读至压缩包末尾 (offset={next_offset / 1e9:.3f} GB)", flush=True)
                save_checkpoint(completed=True)
                _finalize_split_pickles(image_feats, split_image_ids, failed_ids, out_dir)
                return

        # 收到 Ctrl+C 退出循环
        save_checkpoint(completed=False)
        print(
            f"[已安全暂停] 当前进度 {next_offset / 1e9:.3f} GB | 已提特征 {len(image_feats)}/{total_unique_ids} | "
            "下次重新运行将从该精确字节位置自动续传。",
            flush=True,
        )
    finally:
        signal.signal(signal.SIGINT, prev_sigint)


def _finalize_split_pickles(
    image_feats: dict[int, np.ndarray],
    split_image_ids: dict[str, set[int]],
    failed_ids: dict[int, str],
    out_dir: Path,
) -> None:
    summary: dict[str, Any] = {"model_id": MODEL_ID, "projection_dim": 768, "splits": {}, "failed_count": len(failed_ids)}
    for split in SPLITS:
        req = split_image_ids[split]
        sub = {int(iid): image_feats[iid] for iid in sorted(req) if iid in image_feats}
        out_path = out_dir / f"clip_l14_image_{split}.pkl"
        _atomic_write_pickle(out_path, sub)
        missing = len(req) - len(sub)
        summary["splits"][split] = {"required": len(req), "extracted": len(sub), "missing": missing}
        print(f"[导出图像特征] {split}: {len(sub)}/{len(req)} 张 (缺失 {missing}) -> {out_path.name}", flush=True)
    _atomic_write_json(out_dir / "manifest.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="离线提取 CLIP ViT-L/14 文本特征并流式断点续传提取 VisualNews 图像特征")
    parser.add_argument("--proxy", type=str, default="http://127.0.0.1:10808", help="HTTP/SOCKS 代理地址 (例: http://127.0.0.1:7890)")
    parser.add_argument("--no-proxy", action="store_true", help="直连不使用代理")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "features" / "vit_l14"), help="768 维特征输出目录")
    parser.add_argument("--text-batch-size", type=int, default=128)
    parser.add_argument("--image-batch-size", type=int, default=64)
    parser.add_argument("--skip-text", action="store_true", help="跳过文本特征提取")
    parser.add_argument("--text-only", action="store_true", help="仅提取离线文本特征, 不启动图像流式下载")
    parser.add_argument("--save-images", action="store_true", help="除特征外同时保留命中的 71,966 张原图 (约 5-6 GB)")
    parser.add_argument("--local-tar", type=str, default=None, help="本地测试模式: 读取本地 tar 文件而非联网下载")
    parser.add_argument("--save-every-matches", type=int, default=None, help="每命中多少张图像保存一次断点 (流式默认 500, 本地 tar 默认 5000)")
    parser.add_argument("--stop-after-mb", type=float, default=None, help="测试用: 读取指定 MB 后保存断点退出")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proxy = None if args.no_proxy else args.proxy
    local_tar = Path(args.local_tar) if args.local_tar else None

    print(f"输出目录: {out_dir}", flush=True)
    path_to_targets, split_image_ids, split_captions = load_targets()
    total_imgs = len({iid for s in split_image_ids.values() for iid in s})
    total_caps = sum(len(v) for v in split_captions.values())
    print(f"目标清点: 唯一图像 {total_imgs} 张 | 唯一配文 {total_caps} 条", flush=True)

    model, tokenizer, img_processor = load_offline_vit_l14(device)

    if not args.skip_text:
        extract_text_features(model, tokenizer, split_captions, out_dir, device, batch_size=args.text_batch_size)

    if args.text_only:
        print("[完成] --text-only 模式结束。", flush=True)
        return

    stop_bytes = int(args.stop_after_mb * 1024 * 1024) if args.stop_after_mb else None
    save_every = args.save_every_matches if args.save_every_matches is not None else (5000 if local_tar is not None else 500)
    stream_extract_images(
        model,
        img_processor,
        path_to_targets,
        split_image_ids,
        out_dir,
        device,
        proxy=proxy,
        local_tar=local_tar,
        batch_size=args.image_batch_size,
        save_images=bool(args.save_images),
        save_every_matches=int(save_every),
        stop_after_bytes=stop_bytes,
    )


if __name__ == "__main__":
    main()
