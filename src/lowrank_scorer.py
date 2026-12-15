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
