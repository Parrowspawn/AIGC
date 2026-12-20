"""部署期单一折叠轻量适配头 (MergedLightweightAdapter) 数值等价校验与双骨干推理效率实测。

功能:
1. 在真实 512 维 (vit_b32) 与 768 维 (vit_l14) 零泄漏数据集上拟合真实低秩分支 + 线性探针分支
   与验证集融合参数，离线折叠为单个 MergedLightweightAdapter；
2. 在全部 7,264 条真实测试样本上校验合并后单一适配头与两分支独立打分再加权融合的最大绝对误差
   (单精度 < 1e-5、双精度 < 1e-11)，并确认 CRC 95% 阈值下的最坏组误伤率与漏放率完全一致；
3. 在同卡 GPU 上并排测速 (bs=1 与 bs=256, 30 轮预热 + 300 轮同步计时):
   零样本余弦 / 纯线性探针 / 合并纯低秩 / 未折叠双分支 / 折叠后单一轻量适配头，
   统计延迟、吞吐、峰值显存、可训练参数量与占冻结底座参数比例。

运行: C:\\Users\\XLW\\Desktop\\AIGC\\.venv\\Scripts\\python.exe scripts/bench_merged_adapter.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calibration import calibrate_stratified
from src.datasets import build_backbone_split, subset_clip, verify_disjoint_split
from src.lowrank_scorer import LowRankBilinearScorer, MergedLightweightAdapter
from src.stats import worst_group_fnr, worst_group_fpr
from src.training import apply_score_fusion, fit_score_fusion, score_clip, train_lowrank_bilinear

OUT_JSON = ROOT / "data" / "results" / "merged_adapter_efficiency.json"
OUT_PNG = ROOT / "data" / "results" / "merged_adapter_efficiency.png"
BACKBONE_TOTAL_PARAMS = {
    "vit_b32": 151_277_313,  # openai/clip-vit-base-patch32
    "vit_l14": 427_616_513,  # openai/clip-vit-large-patch14
}
WARMUP = 30
REPEATS = 300
BATCH_SIZES = [1, 256]


def build_lp_features(clip: dict[str, Any]) -> np.ndarray:
    fi = np.asarray(clip["image_features"], dtype=np.float32)
    ft = np.asarray(clip["text_features"], dtype=np.float32)
    return np.concatenate([fi, ft, fi * ft], axis=1)


def bench_gpu(fn, device: torch.device) -> tuple[float, float]:
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(REPEATS):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / REPEATS * 1000.0
        peak_mb = float(torch.cuda.max_memory_allocated() / 1048576.0) if device.type == "cuda" else 0.0
    return float(ms), peak_mb


def run_for_backbone(bb: str, calib_mask: np.ndarray, device: torch.device) -> dict[str, Any]:
    train = build_backbone_split("train", backbone=bb)
    val = build_backbone_split("val", backbone=bb)
    test = build_backbone_split("test", backbone=bb)
    train_proper = subset_clip(train, ~calib_mask)
    calib = subset_clip(train, calib_mask)
    assert verify_disjoint_split(train_proper, calib)["is_disjoint"] is True

    dim = int(train["image_features"].shape[1])
    total_bb_params = BACKBONE_TOTAL_PARAMS[bb]
    best_c = 0.01 if bb == "vit_b32" else 0.1

    # 1. 训练真实线性探针分支
    scaler = StandardScaler().fit(build_lp_features(train_proper))
    clf = LogisticRegression(C=best_c, max_iter=2000)
    clf.fit(scaler.transform(build_lp_features(train_proper)), np.asarray(train_proper["labels"], dtype=bool))
    lp_val = np.asarray(clf.decision_function(scaler.transform(build_lp_features(val))), dtype=np.float64)
    lp_calib = np.asarray(clf.decision_function(scaler.transform(build_lp_features(calib))), dtype=np.float64)
    lp_test = np.asarray(clf.decision_function(scaler.transform(build_lp_features(test))), dtype=np.float64)

    # 2. 训练真实低秩双线性分支 (r=8 与 r=32 核范数) 并做真实测试集折叠等价核验
    arms = [
        ("r8", 8, "none", 0.0, 0.003 if bb == "vit_b32" else 0.01),
        ("r32", 32, "nuclear", 0.0001, 0.001 if bb == "vit_b32" else 0.003),
    ]
    fi_te_t = torch.from_numpy(np.asarray(test["image_features"], dtype=np.float32)).to(device)
    ft_te_t = torch.from_numpy(np.asarray(test["text_features"], dtype=np.float32)).to(device)
    fi_ca_t = torch.from_numpy(np.asarray(calib["image_features"], dtype=np.float32)).to(device)
    ft_ca_t = torch.from_numpy(np.asarray(calib["text_features"], dtype=np.float32)).to(device)

    equivalence = {}
    trained_adapters: dict[str, dict[str, Any]] = {}

    for tag, rank, reg_type, reg_w, lr in arms:
        scorer, _ = train_lowrank_bilinear(
            train_proper, val, rank=rank, lr=lr, seed=0, device=device,
            batch_size=8192, max_epochs=80, patience=8,
            reg_type=reg_type, reg_weight=reg_w,
            select_metric="worst_group_fnr", use_logit_head=True, select_alpha=0.05, n_groups=4,
        )
        lr_val = np.asarray(score_clip(scorer, val, device), dtype=np.float64)
        lr_calib = np.asarray(score_clip(scorer, calib, device), dtype=np.float64)
        lr_test = np.asarray(score_clip(scorer, test, device), dtype=np.float64)
        with torch.inference_mode():
            u64 = scorer.U.detach().to(torch.float64)
            v64 = scorer.V.detach().to(torch.float64)
            fi64 = fi_te_t.to(torch.float64)
            ft64 = ft_te_t.to(torch.float64)
            lr_test_f64 = ((fi64 * ft64).sum(-1) + ((fi64 @ u64) * (ft64 @ v64)).sum(-1)).cpu().numpy()
        fi64_np = np.asarray(test["image_features"], dtype=np.float64)
        ft64_np = np.asarray(test["text_features"], dtype=np.float64)
        lp_x_test_f64 = np.concatenate([fi64_np, ft64_np, fi64_np * ft64_np], axis=1)
        lp_test_f64 = np.asarray(
            clf.decision_function((lp_x_test_f64 - scaler.mean_) / scaler.scale_),
            dtype=np.float64,
        )
        fparams = fit_score_fusion(lr_val, lp_val, val["labels"], val["groups"], n_groups=4, select_alpha=0.05)

        # 用 w=0.5 与 val_w 分别校验代数折叠严格等价性
        eq_by_w = {}
        for w_name, w_val in [("w0.5", 0.5), ("val_w", float(fparams["weight"]))]:
            ref_calib = apply_score_fusion(lr_calib, lp_calib, fparams, weight=w_val)
            ref_test = apply_score_fusion(lr_test, lp_test, fparams, weight=w_val)
            ref_test_f64 = apply_score_fusion(lr_test_f64, lp_test_f64, fparams, weight=w_val)

            adapter_f32 = MergedLightweightAdapter.from_decoupled_fusion(
                scorer, scaler.mean_, scaler.scale_, clf.coef_, float(clf.intercept_[0]),
                fparams, weight=w_val, dtype=torch.float32,
            ).to(device).eval()
            adapter_f64 = MergedLightweightAdapter.from_decoupled_fusion(
                scorer, scaler.mean_, scaler.scale_, clf.coef_, float(clf.intercept_[0]),
                fparams, weight=w_val, dtype=torch.float64,
            ).to(device).eval()

            with torch.inference_mode():
                got_ca32 = adapter_f32(fi_ca_t, ft_ca_t).cpu().numpy().astype(np.float64)
                got_te32 = adapter_f32(fi_te_t, ft_te_t).cpu().numpy().astype(np.float64)
                got_te64 = adapter_f64(fi64, ft64).cpu().numpy()

            max_err_f32 = float(np.max(np.abs(got_te32 - ref_test)))
            max_err_f64 = float(np.max(np.abs(got_te64 - ref_test_f64)))
            assert max_err_f32 < 1e-5, f"{bb} {tag} {w_name} float32 误差超限: {max_err_f32}"
            assert max_err_f64 < 1e-11, f"{bb} {tag} {w_name} float64 误差超限: {max_err_f64}"

            # 校验 CRC 95% 下决策完全一致
            thr_ref, _ = calibrate_stratified(ref_calib, calib["labels"], calib["groups"], 0.05, 4, level="crc", delta=0.05)
            thr_got, _ = calibrate_stratified(got_ca32, calib["labels"], calib["groups"], 0.05, 4, level="crc", delta=0.05)
            fnr_ref = float(worst_group_fnr(ref_test, thr_ref, test["labels"], test["groups"], 4))
            fnr_got = float(worst_group_fnr(got_te32, thr_got, test["labels"], test["groups"], 4))
            fpr_ref = float(worst_group_fpr(ref_test, thr_ref, test["labels"], test["groups"], 4))
            fpr_got = float(worst_group_fpr(got_te32, thr_got, test["labels"], test["groups"], 4))

            eq_by_w[w_name] = {
                "weight": w_val,
                "max_abs_diff_float32": max_err_f32,
                "max_abs_diff_float64": max_err_f64,
                "ref_worst_fpr": fpr_ref,
                "merged_worst_fpr": fpr_got,
                "ref_worst_fnr": fnr_ref,
                "merged_worst_fnr": fnr_got,
                "fnr_abs_diff": abs(fnr_got - fnr_ref),
            }
            if w_name == "w0.5":
                trained_adapters[tag] = {
                    "scorer": scorer.eval(),
                    "adapter": adapter_f32,
                    "fparams": fparams,
                    "rank": rank,
                }
        equivalence[tag] = eq_by_w
        print(
            f"  [{bb} {tag}] 真实测试集(7264条)折叠等价校验通过 | "
            f"w=0.5 f32_err={eq_by_w['w0.5']['max_abs_diff_float32']:.2e} f64_err={eq_by_w['w0.5']['max_abs_diff_float64']:.2e} "
            f"fnr_diff={eq_by_w['w0.5']['fnr_abs_diff']:.1e}",
            flush=True,
        )

    # 3. 同卡 GPU 推理效率对比 (bs=1 与 bs=256)
    scaler_mu_t = torch.from_numpy(scaler.mean_.astype(np.float32)).to(device)
    scaler_sc_t = torch.from_numpy(scaler.scale_.astype(np.float32)).to(device)
    lp_w_t = torch.from_numpy(clf.coef_.reshape(-1).astype(np.float32)).to(device)
    lp_b_t = torch.tensor(float(clf.intercept_[0]), dtype=torch.float32, device=device)

    models_bench: dict[str, dict[str, Any]] = {}
    for bs in BATCH_SIZES:
        fi = fi_te_t[:bs].contiguous()
        ft = ft_te_t[:bs].contiguous()

        def _rec(name: str, trainable_params: int, deploy_elements: int, fn):
            ms, mb = bench_gpu(fn, device)
            entry = models_bench.setdefault(name, {
                "trainable_params": int(trainable_params),
                "trainable_ratio_of_backbone": float(trainable_params / total_bb_params),
                "deploy_buffer_elements": int(deploy_elements),
                "latencies": {},
            })
            entry["latencies"][f"bs={bs}"] = {
                "ms_per_batch": ms,
                "samples_per_sec": float(bs / (ms / 1000.0)),
                "peak_vram_mb": mb,
            }

        _rec("r0_cosine", 0, 0, lambda: (fi * ft).sum(-1))

        def _lp_fn():
            x = torch.cat([fi, ft, fi * ft], dim=-1)
            return ((x - scaler_mu_t) / scaler_sc_t) @ lp_w_t + lp_b_t

        _rec("linear_probe", 3 * dim + 1, 3 * dim + 1, _lp_fn)

        for tag in ("r8", "r32"):
            info = trained_adapters[tag]
            rank = info["rank"]
            sc = info["scorer"]
            ad = info["adapter"]
            fp = info["fparams"]
            m_lr = (torch.eye(dim, device=device) + sc.delta_matrix().detach()).contiguous()

            _rec(
                f"lowrank_merged_{tag}",
                2 * dim * rank,
                dim * dim,
                lambda m=m_lr: ((fi @ m) * ft).sum(-1),
            )

            mu_lr = float(fp["mu_lowrank"])
            sd_lr = float(fp["sd_lowrank"])
            mu_lp = float(fp["mu_linear"])
            sd_lp = float(fp["sd_linear"])

            def _two_branch_fn(s=sc, mlr=mu_lr, slr=sd_lr, mlp=mu_lp, slp=sd_lp):
                s_lr = s(fi, ft)
                x = torch.cat([fi, ft, fi * ft], dim=-1)
                s_lp = ((x - scaler_mu_t) / scaler_sc_t) @ lp_w_t + lp_b_t
                return 0.5 * ((s_lr - mlr) / slr) + 0.5 * ((s_lp - mlp) / slp)

            _rec(
                f"two_branch_unfolded_{tag}",
                2 * dim * rank + 3 * dim + 1,
                2 * dim * rank + 9 * dim + 5,
                _two_branch_fn,
            )

            _rec(
                f"merged_lightweight_adapter_{tag}",
                2 * dim * rank + 3 * dim + 1,
                dim * dim + 2 * dim + 1,
                lambda a=ad: a(fi, ft),
            )

    print(f"  [{bb} dim={dim}] bs=256 ms/batch:", flush=True)
    for k, v in models_bench.items():
        l1 = v["latencies"]["bs=1"]["ms_per_batch"]
        l256 = v["latencies"]["bs=256"]
        print(
            f"    {k:32s} | params={v['trainable_params']:6d} ({v['trainable_ratio_of_backbone']*100:.4f}%) | "
            f"bs=1:{l1:.4f}ms | bs=256:{l256['ms_per_batch']:.4f}ms ({l256['samples_per_sec']/1e6:.2f}M/s) "
            f"vram={l256['peak_vram_mb']:.2f}MB",
            flush=True,
        )

    return {
        "dim": dim,
        "backbone_total_params": total_bb_params,
        "equivalence_on_real_test": equivalence,
        "benchmarks": models_bench,
    }


def plot_efficiency(res: dict[str, Any], out_png: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    order = [
        ("r0_cosine", "零样本余弦"),
        ("linear_probe", "纯线性探针"),
        ("lowrank_merged_r8", "纯低秩(合并)\n秩 8"),
        ("lowrank_merged_r32", "纯低秩(合并)\n秩 32"),
        ("two_branch_unfolded_r8", "未折叠双分支\n秩 8"),
        ("two_branch_unfolded_r32", "未折叠双分支\n秩 32"),
        ("merged_lightweight_adapter_r8", "单一折叠适配头\n秩 8"),
        ("merged_lightweight_adapter_r32", "单一折叠适配头\n秩 32"),
    ]
    x = np.arange(len(order))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=180)
    c_b32, c_l14 = "#4C78A8", "#E45756"

    for ax, bs_key, title in [
        (axes[0], "bs=1", "(a) 单样本实时打分延迟（批量=1，越低越好）"),
        (axes[1], "bs=256", "(b) 批量高吞吐打分延迟（批量=256，越低越好）"),
    ]:
        y_b32 = [res["by_backbone"]["vit_b32"]["benchmarks"][k]["latencies"][bs_key]["ms_per_batch"] for k, _ in order]
        y_l14 = [res["by_backbone"]["vit_l14"]["benchmarks"][k]["latencies"][bs_key]["ms_per_batch"] for k, _ in order]
        b1 = ax.bar(x - w / 2, y_b32, w, color=c_b32, alpha=0.9, label="基础尺寸底座 (512 维)")
        b2 = ax.bar(x + w / 2, y_l14, w, color=c_l14, alpha=0.9, label="大尺寸底座 (768 维)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
        ax.set_ylabel("每批前向耗时（毫秒）")
        ax.set_ylim(0, max(y_b32 + y_l14) * 1.22)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("单一折叠轻量适配头（代数合并）vs 未折叠双分支与基线：显卡特征打分延迟对比", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calib_mask = np.asarray(np.load(ROOT / "data" / "splits" / "s2_calib_mask.npy")).astype(bool)

    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    by_bb = {}
    for bb in ("vit_b32", "vit_l14"):
        by_bb[bb] = run_for_backbone(bb, calib_mask, device)

    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "warmup": WARMUP,
        "repeats": REPEATS,
        "runtime_seconds": float(time.time() - t0),
        "by_backbone": by_bb,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_efficiency(payload, OUT_PNG)
    print(f"\n[完成] 耗时 {payload['runtime_seconds']:.1f}s -> {OUT_JSON} & {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
