"""冻结 CLIP 特征之上的双线性低秩打分器 (U1 定案: 硬秩约束 + 核范数正则)。

score = f_图^T (I + U V^T) f_文 = 余弦 + (f_图 U) · (f_文 V)

约定:
- 输入特征必须已 L2 归一化 (提特征管线保证), 否则 r=0 起点不是余弦。
- U 初始化为 0, 训练起点恰好等于零样本余弦基线。
- 秩由分解结构性保证: rank(U V^T) <= r。
- 核范数用 QR 降到 r x r 小矩阵计算; 在秩亏点 (含 U=0 起点) 取最小范数次梯度
  (零奇异值方向贡献为 0), 避免 QR 反向传播在退化点产生 NaN。

S3 增量 (不改变上面任何核心契约):
- ``frobenius_norm_sq``: 真正的矩阵 L2 惩罚 ||U V^T||_F^2 = Tr((U^T U)(V^T V)),
  在 r x r 的 Gram 矩阵上算, 不构造 512x512 矩阵。
- ``LogitCalibrationHead``: 两个标量的正单调仿射校准 (缩放 + 偏置), 只用于训练损失,
  吸收初始余弦均值偏置, 不计入矩阵正则项; 不改变排序/ROC/阈值校准/矩阵秩。
"""

import math

import numpy as np
import torch
from torch import nn


class _NuclearNormUV(torch.autograd.Function):
    """‖U V^T‖_* 的前向值与次梯度; 反向直接对 U, V 求导, 绕过 QR 的反向传播。"""

    @staticmethod
    def forward(ctx, factor_u, factor_v):
        orth_u, tri_u = torch.linalg.qr(factor_u)
        orth_v, tri_v = torch.linalg.qr(factor_v)
        core = tri_u @ tri_v.transpose(-1, -2)
        left, singular_values, right_h = torch.linalg.svd(core)
        ctx.save_for_backward(orth_u, orth_v, tri_u, tri_v, left, singular_values, right_h)
        return singular_values.sum()

    @staticmethod
    def backward(ctx, grad_output):
        orth_u, orth_v, tri_u, tri_v, left, singular_values, right_h = ctx.saved_tensors
        tolerance = singular_values.max() * torch.finfo(singular_values.dtype).eps * singular_values.numel()
        keep = singular_values > tolerance
        left_kept = left[:, keep]
        right_kept = right_h[keep, :]
        grad_u = orth_u @ (left_kept @ (right_kept @ tri_v))
        grad_v = orth_v @ (right_kept.transpose(-1, -2) @ (left_kept.transpose(-1, -2) @ tri_u))
        return grad_output * grad_u, grad_output * grad_v


class LowRankBilinearScorer(nn.Module):
    """score = 余弦 + (f_图 U) · (f_文 V); 唯一可训练参数是 U, V, 共 2*d*r 个。"""

    def __init__(self, dim: int = 512, rank: int = 8, init_std: float = 0.01):
        super().__init__()
        if dim < 1:
            raise ValueError("dim 必须 >= 1")
        if rank < 0 or rank > dim:
            raise ValueError("rank 必须满足 0 <= rank <= dim")
        self.dim = dim
        self.rank = rank
        self.U = nn.Parameter(torch.zeros(dim, rank))
        self.V = nn.Parameter(torch.randn(dim, rank) * init_std)

    def forward(self, image_features, text_features):
        base = (image_features * text_features).sum(-1)
        if self.rank == 0:
            return base
        delta = ((image_features @ self.U) * (text_features @ self.V)).sum(-1)
        return base + delta

    def delta_matrix(self):
        return self.U @ self.V.transpose(-1, -2)

    def nuclear_norm(self):
        if self.rank == 0:
            return (self.U.sum() + self.V.sum()) * 0.0
        return _NuclearNormUV.apply(self.U, self.V)

    def frobenius_norm_sq(self):
        """||U V^T||_F^2 = Tr((U^T U)(V^T V)); 在 r x r Gram 矩阵上算, O(d r^2 + r^2)。"""
        if self.rank == 0:
            return (self.U.sum() + self.V.sum()) * 0.0
        gram_u = self.U.transpose(-1, -2) @ self.U
        gram_v = self.V.transpose(-1, -2) @ self.V
        return (gram_u * gram_v).sum()


class LogitCalibrationHead(nn.Module):
    """标量仿射校准 head: logits = exp(log_scale) * (score - bias)。

    初始 scale=10.0、bias=0.30: 把余弦均值约 +0.30 的偏移与 logits 量纲一次吸收,
    让 U V^T 不必消耗秩/正则预算去拟合常数偏移 (否则一加正则就被压回 0)。
    正单调仿射不改变样本排序、ROC、单阈值校准与 rank(U V^T), 且只有 2 个标量参数,
    绝不进入矩阵正则项。
    """

    def __init__(self, init_scale: float = 10.0, init_bias: float = 0.30):
        super().__init__()
        if init_scale <= 0.0:
            raise ValueError("init_scale 必须 > 0")
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))

    def forward(self, scores):
        return torch.exp(self.log_scale) * (scores - self.bias)


class LowRankLinearHybridScorer(LowRankBilinearScorer):
    """低秩双线性 + 极小残差线性分支打分器 (共 2*d*r + 3*d 个可训练参数)。

    score = f_图^T (I + U V^T) f_文 + w_图 · f_图 + w_文 · f_文 + w_乘 · (f_图 * f_文)

    约定:
    - U 及三个线性向量 (w_img, w_txt, w_prod) 全部初始化为 0，训练起点仍严格等于零样本余弦；
    - 推理期 w_prod 可直接并入双线性矩阵对角线 M_merged = I + diag(w_prod) + U V^T，
      仅额外增加两次 d 维向量内积 (w_img · f_图 + w_文 · f_文)。
    """

    def __init__(self, dim: int = 512, rank: int = 8, init_std: float = 0.01):
        super().__init__(dim=dim, rank=rank, init_std=init_std)
        self.w_img = nn.Parameter(torch.zeros(dim))
        self.w_txt = nn.Parameter(torch.zeros(dim))
        self.w_prod = nn.Parameter(torch.zeros(dim))

    def forward(self, image_features, text_features):
        bilinear = super().forward(image_features, text_features)
        linear = (
            (image_features * self.w_img).sum(-1)
            + (text_features * self.w_txt).sum(-1)
            + ((image_features * text_features) * self.w_prod).sum(-1)
        )
        return bilinear + linear

    def linear_l2_sq(self):
        """残差线性分支的 L2 平方正则: ||w_img||_2^2 + ||w_txt||_2^2 + ||w_prod||_2^2。"""
        return (self.w_img ** 2).sum() + (self.w_txt ** 2).sum() + (self.w_prod ** 2).sum()

    def merged_parameters(self):
        """返回推理期合并后的 (M_merged, w_img, w_txt)，满足
        f_图^T M_merged f_文 + w_img · f_图 + w_txt · f_文 == forward(f_图, f_文)。
        """
        eye = torch.eye(self.dim, dtype=self.w_prod.dtype, device=self.w_prod.device)
        m_merged = eye + torch.diag(self.w_prod)
        if self.rank > 0:
            m_merged = m_merged + self.delta_matrix()
        return m_merged, self.w_img, self.w_txt


class MergedLightweightAdapter(nn.Module):
    """部署期单一折叠轻量适配头（解耦融合与混合残差分支的统一推理形式）。

    将独立训练的低秩双线性分支、线性探针分支（含特征标准化）与验证集融合权重
    离线做精确代数折叠，部署时仅保留单一打分公式:

        score(f_图, f_文) = f_图^T M_merged f_文 + f_图 · w_img + f_文 · w_txt + bias

    其中:
        M_merged = alpha_lr * (I + U V^T) + diag(alpha_lp * w_prod_raw)
        w_img    = alpha_lp * w_img_raw
        w_txt    = alpha_lp * w_txt_raw
        bias     = alpha_lp * b_raw - w * mu_lr / sd_lr - (1 - w) * mu_lp / sd_lp

    推理期无需保存两套模型或单独标准化模块，最大数值误差在单精度下 < 1e-5、双精度下 < 1e-12。
    """

    def __init__(
        self,
        m_merged: torch.Tensor,
        w_img: torch.Tensor,
        w_txt: torch.Tensor,
        bias: float | torch.Tensor,
        rank: int = 0,
        fusion_weight: float | None = None,
        trainable_param_count: int | None = None,
    ):
        super().__init__()
        if m_merged.ndim != 2 or m_merged.shape[0] != m_merged.shape[1]:
            raise ValueError(f"m_merged 必须为方阵 (d, d)，收到 {tuple(m_merged.shape)}")
        dim = int(m_merged.shape[0])
        if w_img.shape != (dim,) or w_txt.shape != (dim,):
            raise ValueError(f"w_img/w_txt 形状必须为 ({dim},)，收到 {tuple(w_img.shape)} / {tuple(w_txt.shape)}")
        self.dim = dim
        self.rank = int(rank)
        self.fusion_weight = None if fusion_weight is None else float(fusion_weight)
        self.trainable_param_count = (
            int(trainable_param_count) if trainable_param_count is not None else int(2 * dim * self.rank + 3 * dim + 1)
        )
        self.register_buffer("M_merged", m_merged.detach().clone())
        self.register_buffer("w_img", w_img.detach().clone())
        self.register_buffer("w_txt", w_txt.detach().clone())
        bias_tensor = (
            bias.detach().clone().to(dtype=m_merged.dtype, device=m_merged.device).reshape(())
            if isinstance(bias, torch.Tensor)
            else torch.tensor(float(bias), dtype=m_merged.dtype, device=m_merged.device)
        )
        self.register_buffer("bias", bias_tensor)

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        bilinear = ((image_features @ self.M_merged) * text_features).sum(-1)
        linear = (image_features @ self.w_img) + (text_features @ self.w_txt) + self.bias
        return bilinear + linear

    @classmethod
    def from_decoupled_fusion(
        cls,
        lowrank_scorer: LowRankBilinearScorer,
        scaler_mean,
        scaler_scale,
        linear_coef,
        linear_intercept: float,
        fusion_params: dict,
        weight: float | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> "MergedLightweightAdapter":
        """将解耦训练的低秩双线性打分器、3d 线性探针及验证集融合参数离线折叠为单一适配头。"""
        d = int(lowrank_scorer.dim)
        w = float(fusion_params["weight"] if weight is None else weight)
        if not (0.0 <= w <= 1.0):
            raise ValueError(f"融合权重必须在 [0, 1] 内，收到 {w}")

        mu = np.asarray(scaler_mean, dtype=np.float64).reshape(-1)
        sc = np.asarray(scaler_scale, dtype=np.float64).reshape(-1)
        coef = np.asarray(linear_coef, dtype=np.float64).reshape(-1)
        if mu.shape != (3 * d,) or sc.shape != (3 * d,) or coef.shape != (3 * d,):
            raise ValueError(
                f"线性探针参数长度必须为 3*d={3 * d}，收到 mean={mu.shape}, scale={sc.shape}, coef={coef.shape}"
            )
        if np.any(sc == 0.0):
            raise ValueError("scaler_scale 包含 0，无法折叠标准化参数")

        w_raw = coef / sc
        b_raw = float(linear_intercept) - float(np.dot(w_raw, mu))
        w_img_raw = w_raw[:d]
        w_txt_raw = w_raw[d : 2 * d]
        w_prod_raw = w_raw[2 * d : 3 * d]

        mu_lr = float(fusion_params["mu_lowrank"])
        sd_lr = float(fusion_params["sd_lowrank"])
        mu_lp = float(fusion_params["mu_linear"])
        sd_lp = float(fusion_params["sd_linear"])
        if sd_lr <= 0.0 or sd_lp <= 0.0:
            raise ValueError(f"融合标准差必须 > 0，收到 sd_lr={sd_lr}, sd_lp={sd_lp}")

        alpha_lr = w / sd_lr
        alpha_lp = (1.0 - w) / sd_lp

        with torch.no_grad():
            eye = np.eye(d, dtype=np.float64)
            if lowrank_scorer.rank > 0:
                u_np = lowrank_scorer.U.detach().cpu().to(torch.float64).numpy()
                v_np = lowrank_scorer.V.detach().cpu().to(torch.float64).numpy()
                delta = u_np @ v_np.T
            else:
                delta = np.zeros((d, d), dtype=np.float64)

        m_np = alpha_lr * (eye + delta) + np.diag(alpha_lp * w_prod_raw)
        w_img_np = alpha_lp * w_img_raw
        w_txt_np = alpha_lp * w_txt_raw
        bias_val = alpha_lp * b_raw - w * (mu_lr / sd_lr) - (1.0 - w) * (mu_lp / sd_lp)

        device = lowrank_scorer.U.device
        m_t = torch.from_numpy(m_np).to(device=device, dtype=dtype)
        wi_t = torch.from_numpy(w_img_np).to(device=device, dtype=dtype)
        wt_t = torch.from_numpy(w_txt_np).to(device=device, dtype=dtype)
        param_count = 2 * d * int(lowrank_scorer.rank) + 3 * d + 1
        return cls(
            m_merged=m_t,
            w_img=wi_t,
            w_txt=wt_t,
            bias=bias_val,
            rank=int(lowrank_scorer.rank),
            fusion_weight=w,
            trainable_param_count=param_count,
        )

    @classmethod
    def from_hybrid_scorer(
        cls,
        hybrid_scorer: LowRankLinearHybridScorer,
        dtype: torch.dtype = torch.float32,
    ) -> "MergedLightweightAdapter":
        """将联合训练的 LowRankLinearHybridScorer 折叠为统一的单一推理适配头。"""
        d = int(hybrid_scorer.dim)
        with torch.no_grad():
            eye = torch.eye(d, dtype=torch.float64, device=hybrid_scorer.U.device)
            w_prod = hybrid_scorer.w_prod.detach().to(torch.float64)
            m = eye + torch.diag(w_prod)
            if hybrid_scorer.rank > 0:
                m = m + hybrid_scorer.U.detach().to(torch.float64) @ hybrid_scorer.V.detach().to(torch.float64).T
            wi = hybrid_scorer.w_img.detach().to(torch.float64)
            wt = hybrid_scorer.w_txt.detach().to(torch.float64)
        return cls(
            m_merged=m.to(dtype=dtype),
            w_img=wi.to(dtype=dtype),
            w_txt=wt.to(dtype=dtype),
            bias=0.0,
            rank=int(hybrid_scorer.rank),
            fusion_weight=None,
            trainable_param_count=2 * d * int(hybrid_scorer.rank) + 3 * d,
        )
