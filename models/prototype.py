import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn import functional as F

# ==============
# 0) 小工具函数
# ==============

def l2n(x, dim=-1, eps=1e-6):
    """对指定维度做 L2 归一化（保持与 CLIP 余弦几何一致）"""
    return F.normalize(x, dim=dim, eps=eps)

def binary_ce_from_logits_normal_is_1(logits, y):
    """
    二分类 BCE：目标是 “正常=1，异常=0”
    logits 越大 => 越“正常”。
    y: [B]，0/1
    """
    targets = 1 - y.float()  # 如果你的标签是(正常=0,异常=1)，这行改成 targets = 1 - y.float()
    # 上面这一行按你的标签定义调整：这里假定 y=1 表示异常，则目标=0；y=0 表示正常，则目标=1
    return F.binary_cross_entropy_with_logits(logits, targets)

def orthogonal_regularizer(W, coeff=1e-3):
    """
    正交正则：约束 W^T W ≈ I，保护几何不过度拉伸/扭曲。
    对 Linear.weight 使用。
    """
    # W: [out_dim, in_dim]
    I = torch.eye(W.shape[0], device=W.device, dtype=W.dtype)
    return coeff * ((W @ W.t() - I).pow(2).mean())

def slot_diversity(slots, coeff=1e-3):
    """
    槽多样性：鼓励不同槽（原型）彼此正交/远离，避免塌缩到相同方向。
    slots: [B, K, C]
    """
    S = l2n(slots, dim=-1)                  # 单位球面
    G = torch.matmul(S, S.transpose(1, 2))  # 每图的 Gram 矩阵 [B,K,K]
    I = torch.eye(G.size(-1), device=G.device, dtype=G.dtype)
    return coeff * ((G - I).pow(2).mean())

def entropy_regularizer(assign, coeff=1e-3):
    """
    分配熵：鼓励 token→槽 的分配具有更高的熵，避免所有 token 都去同一个槽。
    assign: [B, N, K]，每个 token 的 K 槽分布
    """
    p = assign.clamp_min(1e-8)
    ent = -(p * p.log()).sum(dim=2).mean()  # 对每个 token 的熵取平均
    # 惩罚负熵（让熵更高）
    return coeff * (-ent)


# =================================
# 1) 跨视角融合（可替换为你的实现）
# =================================

class CrossViewFuse(nn.Module):
    """
    输入 [B, V, 577, C]，丢弃 cls token，仅保留 patch tokens（576），
    合并视角与patch维度 => [B, N=V*576, C]，做一层 Transformer 融合。
    """
    def __init__(self, C=768, n_heads=4, dropout=0.05):
        super().__init__()
        # 使用官方 TransformerEncoderLayer（batch_first=True 方便 [B,N,C]）
        self.layer = nn.TransformerEncoderLayer(
            d_model=C, nhead=n_heads, dim_feedforward=4*C,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        # 残差门控：控制这层对 CLIP 几何的扰动强度
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, v_tokens):
        """
        v_tokens: [B, V, 577, C]，第 2 维 0 是 class token，1..576 是 patch tokens
        """
        B, V, L, C = v_tokens.shape            # L=577
        # 只取 patch tokens：丢掉每视角的 [cls]（索引 0）
        patches = v_tokens[:, :, :, :]        # [B, V, 577, C]
        # 合并视角与 patch => 一个长序列
        x = patches.reshape(B, V*577, C)       # [B, N=V*576, C]
        # 一层 Transformer 融合（不动 CLIP 主干，仅在 token 级别建模跨视角/邻域关系）
        y = self.layer(x)                      # [B, N, C]
        # 残差 + L2Norm：确保停留在余弦几何附近
        out = l2n(x + self.alpha.tanh() * y, dim=-1)
        return out, patches.shape  # 返回 shape 方便后续可视化回投


# ==========================================
# 2) 动态原型（槽）：余弦版 Slot Attention 核心
# ==========================================

class SlotProto(nn.Module):
    """
    每张图/每个 batch 样本，根据其 tokens 自适应生成 K 个槽（原型）。
    - 槽有一个全局可学习的初始化（参数），每图会被 tokens 多轮迭代更新。
    - 全链路采用余弦注意力 + 残差门控 + 近似恒等输出投影，稳定不破坏 CLIP 几何。
    """
    def __init__(self, C=768, K=6, iters=3, mlp_ratio=2.0):
        super().__init__()
        self.K = K
        self.iters = iters

        # 全局槽初始化（learnable），作为每图的起点
        self.slots = nn.Parameter(torch.randn(K, C))
        nn.init.normal_(self.slots, std=0.02)

        # Q/K/V 和输出投影
        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, C, bias=False)
        self.v = nn.Linear(C, C, bias=False)
        self.o = nn.Linear(C, C, bias=False)
        nn.init.eye_(self.o.weight)  # 近似恒等，便于残差稳定

        # 槽内 MLP（非线性更新）
        hidden = int(mlp_ratio * C)
        self.mlp = nn.Sequential(nn.Linear(C, hidden), nn.GELU(), nn.Linear(hidden, C))

        # 残差门 & 注意力温度
        self.alpha = nn.Parameter(torch.zeros(1))
        self.tau = nn.Parameter(torch.tensor(0.07))

    def forward(self, tokens):
        """
        tokens: [B, N, C]，来自 CrossViewFuse 的 patch token 融合结果
        返回:
          slots:  [B, K, C]  动态原型
          assign: [B, N, K]  token 到槽的软分配（注意力权重）
        """
        B, N, C = tokens.shape
        x = l2n(tokens, dim=-1)                     # 单位球面

        # 每图的槽初始化：复制全局 learnable 槽作为每图起点
        slots = self.slots[None].expand(B, self.K, C)   # [B,K,C]
        slots = l2n(slots, dim=-1)

        for _ in range(self.iters):
            # 计算余弦注意力 scores：tokens -> slots
            q = l2n(self.q(x), dim=-1)                 # [B,N,C]
            k = l2n(self.k(slots), dim=-1)             # [B,K,C]
            v = self.v(x)                               # [B,N,C]（值不做归一化，保留线性组合自由度）

            sim = torch.matmul(q, k.transpose(1, 2))    # [B,N,K]
            attn = (sim / self.tau.clamp_min(1e-4)).softmax(dim=2)  # 对 K 做 softmax，得到分配

            # 聚合更新：每个槽从 tokens 聚合“证据”
            upd = torch.matmul(attn.transpose(1, 2), v) # [B,K,C]
            upd = self.o(upd)                           # 输出投影：近似旋转/通道重混
            upd = self.mlp(upd)                         # 非线性更新

            # 残差门控 + 归一化，限制扰动幅度，保持几何
            slots = l2n(slots + self.alpha.tanh() * upd, dim=-1)

        return slots, attn


# ==========================================
# 3) （可选）文本对槽的轻量调制（零样本友好）
# ==========================================

class TextGatedSlotRefine(nn.Module):
    """
    用文本 token 轻量调制 slots（余弦 cross-attn），
    适合你有两个文本向量 [正常, 异常] 的设定。
    """
    def __init__(self, C=768):
        super().__init__()
        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, C, bias=False)
        self.v = nn.Linear(C, C, bias=False)
        self.o = nn.Linear(C, C, bias=False)
        nn.init.eye_(self.o.weight)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.tau = nn.Parameter(torch.tensor(0.07))

    def forward(self, slots, t_tok):
        """
        slots: [B, K, C]
        t_tok: [1, 2, C] （正常/异常两条文本）
        返回: refined slots [B, K, C]
        """
        # 文本向量广播到 batch
        t = t_tok.expand(slots.size(0), -1, -1)        # [B, 2, C]

        # 余弦 cross-attn：slot 作为 Query，文本作为 Key/Value
        q = l2n(self.q(slots), dim=-1)                 # [B,K,C]
        k = l2n(self.k(t), dim=-1)                     # [B,2,C]
        v = self.v(t)                                  # [B,2,C]

        attn = torch.matmul(q, k.transpose(1, 2))      # [B,K,2]
        attn = (attn / self.tau.clamp_min(1e-4)).softmax(dim=-1)

        y = torch.matmul(attn, v)                      # [B,K,C] 文本调制的增量
        y = self.o(y)
        out = l2n(slots + self.alpha.tanh() * y, dim=-1)
        return out


# =====================================
# 4) 打分头：图像级“正常度”+ token 热力图
# =====================================

class ProtoScorer(nn.Module):
    """
    用 slots（原型）去“解释” tokens：
    - 对每个 token，取与所有槽的最大余弦相似度，作为该 token 被解释程度。
    - 聚合所有 token 得到图像级分数（max 或 mean）。
    - logits 越大 => 越“正常”（更容易被槽解释）。
    """
    def __init__(self, reduce='mean', tau_logit=0.07):
        super().__init__()
        assert reduce in ['max', 'mean']
        self.reduce = reduce
        # 最终 logits 的温度（标定用），可学习更好
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))

    def forward(self, tokens, slots):
        """
        tokens: [B, N, C]
        slots:  [B, K, C]
        返回:
          logits:      [B]   图像级“正常度”（越大越正常）
          token_score: [B,N] 每个 token 的“被解释程度”热力图（最大槽相似度）
          sim:         [B,N,K] 全部相似度，便于可视化/诊断
        """
        x = l2n(tokens, dim=-1)                        # [B,N,C]
        p = l2n(slots,  dim=-1)                        # [B,K,C]
        sim = torch.matmul(x, p.transpose(1, 2))       # [B,N,K] 余弦相似

        token_score, _ = sim.max(dim=2)                # [B,N] 每 token 被“最佳槽”解释的程度

        if self.reduce == 'max':
            img_score = token_score.max(dim=1).values  # [B] 取所有 token 中“最容易被解释”的一个
        else:
            img_score = token_score.mean(dim=1)        # [B] 所有 token 平均被解释程度

        logits = img_score / self.tau_logit.clamp_min(1e-4)  # 标定/缩放
        return logits, token_score, sim


# ================================
# 5) 顶层模型：可直接训练/推理
# ================================

class DynProtoAD(nn.Module):
    """
    端到端头部（CLIP 编码器外接）：
      v_tokens: [B, V, 577, C]  冻结 CLIP 视觉输出
      t_tok:    [1, 2, C]       两段文本（正常/异常），可选
      y:        [B]             0/1 标签（假设 1=异常；如相反，改上面的 BCE 映射）
    """
    def __init__(self,args, C=768, K=8, slot_iters=3, use_text_refine=False,
                 n_heads=4, scorer_reduce='max'):
        super().__init__()
        # self.fuse = CrossViewFuse(C=C, n_heads=n_heads, dropout=0.05)
        self.args = args
        self.slot = SlotProto(C=C, K=K, iters=slot_iters, mlp_ratio=2.0)
        self.use_text_refine = use_text_refine
        if use_text_refine:
            self.txt_refine = TextGatedSlotRefine(C=C)
        self.scorer = ProtoScorer(reduce=scorer_reduce, tau_logit=0.07)

    def forward(self, v_tokens, t_tok=None, y=None):
        """
        训练期：
          out = model(v_tokens, t_tok, y)
        推理期（零样本）：
          out = model(v_tokens, new_t_tok)  # 新类文本，权重不变
          anomaly_score = -out['logits']    # 取负当异常分数（或做阈值/分位数校准）
        """
        # 1) 跨视角融合（丢弃 cls，仅用 patch tokens）
        # tokens, shape_info = self.fuse(v_tokens)        # tokens: [B, N=V*577, C]

        # 2) 动态生成 K 个槽（原型）
        slots, assign = self.slot(v_tokens)               # slots:[B,K,C], assign:[B,N,K]

        # 3) 可选：用文本对槽做轻量调制（零样本友好）
        if self.use_text_refine and t_tok is not None:
            slots = self.txt_refine(slots, t_tok)       # [B,K,C]

        # 4) 打分：图像级“正常度” + token 热力图
        logits, token_score, sim = self.scorer(v_tokens, slots) # [B],[B,N],[B.N.K]

        # === 将 token_score: [B, N] 还原为 [B, V, 577] 并做 [-1,1] -> [0,1] 规范化 ===
        # B = v_tokens.size(0)
        # N = shape_info[1]   # 来自 CrossViewFuse 返回的 (B, V, 577, C)
        # C = shape_info[2]   # 577

        # 1) 还原到 [B, V, 577]
        # score_b_v_p = token_score.reshape(B, V, P)             # [B, 289]
        H = int(np.sqrt(v_tokens.size(1)));
        W = int(np.sqrt(v_tokens.size(1)));




        # 2) 余弦分数规范化到 [0,1] ：先夹到 [-1,1]，再做 (x+1)/2
        token_score = (token_score.clamp(-1.0, 1.0) + 1.0) * 0.5  # [B,289] ∈ [0,1]
        normal_map = F.interpolate(token_score.view(v_tokens.size(0), 1, H, W), size=self.args.img_size,mode="bilinear", align_corners=True).squeeze(1);  # [B,240,240]

        # 3) 异常分数 = 1 - 正常分数
        anomaly_map = 1.0 - normal_map                        # [B,240,240] ∈ [0,1]

        # 4) 拼接出 [B, V, 576, 2]（[..., 0]=正常, [..., 1]=异常）
        map = torch.stack([normal_map, anomaly_map], dim=-1)  # [B, 240,240, 2]
        token_score = torch.stack([token_score,1- token_score], dim=-1) # [B, 289, 2]

        # 5) 展平视角维得到 [B*V, 577, 2]
        # bv_flat_p_2 = bv_p_2.reshape(B * V, P, 2)

        out = {
            'logits': logits,            # [B] 越大越正常
            'token_score': token_score,  # [B,N] 可回投到 [B,V,24,24] 网格可视化（假设 ViT/32）
            'assign': assign,            # [B,N,K] token→槽分配（可看槽语义）
            'slots': slots,              # [B,K,C] 槽向量
            # 'shape_info': shape_info     # (B,V,576,C) 的信息，方便可视化回投
        }


        return token_score, map # [B,289,2] [B,240,240, 2]
