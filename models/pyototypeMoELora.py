# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

# ============== #
# 0) 工具与正则  #
# ============== #

def l2n(x, dim=-1, eps=1e-6):
    """L2 归一化：将特征投到单位球面，保持余弦几何。"""
    return F.normalize(x, dim=dim, eps=eps)

def binary_ce_from_logits_normal_is_1(logits, y):
    """
    BCE with logits，语义：logits 越大 => 越“正常”。
    约定标签：y=1 表示“异常”，y=0 表示“正常”。
    因此目标(正常=1, 异常=0) = 1 - y。
    如你的标签语义不同，请自行调整下面一行。
    """
    targets = 1 - y.float()  # 正常->1，异常->0
    return F.binary_cross_entropy_with_logits(logits, targets)

def orthogonal_regularizer(W, coeff=1e-3):
    """正交正则：约束 W^T W ≈ I，保护几何不过度扭曲。"""
    I = torch.eye(W.shape[0], device=W.device, dtype=W.dtype)
    return coeff * ((W @ W.t() - I).pow(2).mean())

def slot_diversity(slots, coeff=1e-3):
    """槽多样性：鼓励不同槽（原型）彼此正交/远离，避免塌缩到同一方向。"""
    S = l2n(slots, dim=-1)                  # [B,K,C]
    G = torch.matmul(S, S.transpose(1, 2))  # [B,K,K]
    I = torch.eye(G.size(-1), device=G.device, dtype=G.dtype)
    return coeff * ((G - I).pow(2).mean())

def entropy_regularizer(assign, coeff=1e-3):
    """
    分配熵：鼓励 token→槽 的分配具有更高熵，避免所有 token 都去同一个槽。
    assign: [B, N, K]
    """
    p = assign.clamp_min(1e-8)
    ent = -(p * p.log()).sum(dim=2).mean()
    return coeff * (-ent)  # 惩罚负熵 => 提高熵


# ========================================== #
# 1) 动态原型（槽）：带“可疑 token 屏蔽”的版本 #
# ========================================== #

class SlotProto(nn.Module):
    """
    输入 tokens: [B, N, C]；为每张图自适应生成 K 个槽（原型）。
    关键：更新槽时仅使用“较可解释”的 token（keep_ratio 控制保留比例），
    以符合“小面积异常”的医学场景假设。
    """
    def __init__(self, C=768, K=6, iters=3, mlp_ratio=2.0,
                 keep_ratio=0.8,                      # 仅保留前 80% “更像正常”的 token 更新槽
                 update_slots_on_abnormal=True):      # 是否允许异常样本反向更新槽参数
        super().__init__()
        assert 0.0 < keep_ratio <= 1.0
        self.K = K
        self.iters = iters
        self.keep_ratio = keep_ratio
        self.update_slots_on_abnormal = update_slots_on_abnormal

        # 全局槽初始化（learnable）
        self.slots = nn.Parameter(torch.randn(K, C))
        nn.init.normal_(self.slots, std=0.02)

        # 线性投影（Q/K/V/O）
        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, C, bias=False)
        self.v = nn.Linear(C, C, bias=False)
        self.o = nn.Linear(C, C, bias=False)
        nn.init.eye_(self.o.weight)  # 近似恒等，稳定残差

        # 槽内 MLP
        hidden = int(mlp_ratio * C)
        self.mlp = nn.Sequential(
            nn.Linear(C, hidden), nn.GELU(), nn.Linear(hidden, C)
        )

        # 残差门 & 注意力温度
        self.alpha = nn.Parameter(torch.zeros(1))
        self.tau = nn.Parameter(torch.tensor(0.07))

    def forward(self, tokens, y=None):
        """
        tokens: [B, N, C]
        y: [B] (0=正常, 1=异常)，若不为 None 且 update_slots_on_abnormal=False，
           将阻断异常样本对槽参数的反向更新（更像“正常字典”）。
        返回:
          slots:  [B, K, C]
          assign: [B, N, K] （未经过可疑屏蔽的原始分配，便于可视化/诊断）
        """
        B, N, C = tokens.shape
        x = l2n(tokens, dim=-1)                     # [B,N,C]

        # 每图的槽初始化
        slots = self.slots[None].expand(B, self.K, C)  # [B,K,C]
        slots = l2n(slots, dim=-1)

        for _ in range(self.iters):
            # 计算余弦注意力 scores：tokens -> slots
            q = l2n(self.q(x), dim=-1)                 # [B,N,C]
            k = l2n(self.k(slots), dim=-1)             # [B,K,C]
            v = self.v(x)                              # [B,N,C]

            sim = torch.matmul(q, k.transpose(1, 2))   # [B,N,K]
            attn = (sim / self.tau.clamp_min(1e-4)).softmax(dim=2)  # 原始分配（保留返回）

            # -------- 可疑 token 屏蔽（仅用于“更新槽”的路径）--------
            # 定义“每个 token 的最佳槽相似度”作为可解释性指标
            with torch.no_grad():
                max_sim, _ = sim.max(dim=2)           # [B,N]
                # 基于 keep_ratio 求每张图的阈值（分位/Top-k）
                k_keep = max(1, int(math.ceil(self.keep_ratio * N)))
                # 取前 k_keep 的阈值（第 k_keep 大的分数作为门槛）
                topk_vals, _ = torch.topk(max_sim, k=k_keep, largest=True, dim=1)
                thr = topk_vals.min(dim=1, keepdim=True).values  # [B,1]
                mask = (max_sim >= thr).float().unsqueeze(-1)    # [B,N,1] 1=保留, 0=屏蔽

            # 只在槽更新时使用屏蔽后的注意力；assign 仍返回原始 attn 以便诊断
            gated_attn = attn * mask

            # 归一化（防止被屏蔽后总和<1 导致缩放偏差）
            denom = gated_attn.sum(dim=1, keepdim=True).clamp_min(1e-8)  # [B,1,K]
            gated_attn_norm = gated_attn / denom

            # 聚合更新槽
            upd = torch.matmul(gated_attn_norm.transpose(1, 2), v)  # [B,K,C]
            upd = self.o(upd)
            upd = self.mlp(upd)

            # 如果不希望异常样本更新槽（使槽更像“正常解释器”）
            if (y is not None) and (not self.update_slots_on_abnormal):
                # 对异常样本的更新增量做 stop_grad
                upd = torch.where(
                    (y.view(B, 1, 1) == 1).expand_as(upd),
                    upd.detach(),   # 异常：不反向
                    upd             # 正常：正常反向
                )

            # 残差门控 + 归一化
            slots = l2n(slots + self.alpha.tanh() * upd, dim=-1)

        return slots, attn


# ========================================== #
# 2) （可选）文本对槽的轻量调制（零样本友好） #
# ========================================== #

class TextGatedSlotRefine(nn.Module):
    """
    文本引导的槽细化（稳健版）
    - mode:
        'normal_only' : 只用“正常”文本细化槽（推荐，最稳）
        'signed'      : 正常增益 - gamma * 异常抑制（有符号推拉，更明确）
        'mix'         : 原始做法，对[正常, 异常]做softmax混合（最自由）
    - skip_on_abnormal: 若提供了 y（0=正常,1=异常），在异常样本上跳过细化
    - normal_idx / abnormal_idx: 在 t_tok 的类别顺序
    """
    def __init__(self, C=768, mode='normal_only', skip_on_abnormal=True,
                 normal_idx=0, abnormal_idx=1, gamma=1.0):
        super().__init__()
        assert mode in ['normal_only', 'signed', 'mix']
        self.mode = mode
        self.skip_on_abnormal = skip_on_abnormal
        self.normal_idx = normal_idx
        self.abnormal_idx = abnormal_idx
        self.gamma = gamma

        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, C, bias=False)
        self.v = nn.Linear(C, C, bias=False)
        self.o = nn.Linear(C, C, bias=False)
        nn.init.eye_(self.o.weight)
        self.alpha = nn.Parameter(torch.zeros(1))           # 残差门控，初始=0，防早期破坏
        self.tau = nn.Parameter(torch.tensor(0.07))

    def _cross_attn(self, slots, t):
        """
        对给定文本集合 t 计算 cross-attn 更新量。
        slots: [B,K,C], t: [B,M,C]
        return: y: [B,K,C]
        """
        q = l2n(self.q(slots), dim=-1)              # [B,K,C]
        k = l2n(self.k(t), dim=-1)                  # [B,M,C]
        v = self.v(t)                               # [B,M,C]
        attn = torch.matmul(q, k.transpose(1, 2))   # [B,K,M]
        attn = (attn / self.tau.clamp_min(1e-4)).softmax(dim=-1)
        y = torch.matmul(attn, v)                   # [B,K,C]
        y = self.o(y)
        return y

    def forward(self, slots, t_tok, y=None):
        """
        slots: [B, K, C]
        t_tok: [1, M, C]（例如 M=2: [正常, 异常]）
        y    : [B]，0=正常, 1=异常（可选；用于 skip_on_abnormal）
        """
        B, K, C = slots.shape
        t = t_tok.expand(B, -1, -1)  # [B,M,C]

        if self.mode == 'normal_only':
            # 只保留“正常”文本
            t_norm = t[:, 0, :].unsqueeze(1)   # [B,1,C]
            y_delta = self._cross_attn(slots, t_norm)             # [B,K,C]

        elif self.mode == 'signed':
            # 正常增益 - gamma * 异常抑制
            t_norm = t[:, self.normal_idx:self.normal_idx+1, :]
            t_abn  = t[:, self.abnormal_idx:self.abnormal_idx+1, :]
            y_norm = self._cross_attn(slots, t_norm)
            y_abn  = self._cross_attn(slots, t_abn)
            y_delta = y_norm - self.gamma * y_abn                  # [B,K,C]

        else:  # 'mix'：原始做法，对 [正常, 异常] 混合
            y_delta = self._cross_attn(slots, t)

        refined = l2n(slots + self.alpha.tanh() * y_delta, dim=-1)

        # 仅在正常样本上应用细化（可选，更稳）
        if (y is not None) and self.skip_on_abnormal:
            mask_abn = (y.view(B, 1, 1) == 1)  # True 表示异常样本
            # 异常样本直接返回原 slots；正常样本用 refined
            out = torch.where(mask_abn, slots, refined)
        else:
            out = refined

        return out


# ===================================== #
# 3) 打分头：Top-p/分位数 聚合的正常度 #
# ===================================== #

class ProtoScorer(nn.Module):
    """
    用 slots（原型）去解释 tokens：
    - 对每个 token，取与所有槽的最大余弦相似度 => token_score:[B,N]
    - 图像级分数使用 'max'/'mean'/'quantile'/'topk' 聚合（推荐 'quantile' 或 'topk'）
    - logits 越大 => 越“正常”
    """
    def __init__(self, reduce='quantile', q=0.8, tau_logit=0.07):
        super().__init__()
        assert reduce in ['max', 'mean', 'quantile', 'topk']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))

    def forward(self, tokens, slots):
        """
        tokens: [B, N, C]
        slots:  [B, K, C]
        返回:
          logits:      [B]
          token_score: [B, N]
          sim:         [B, N, K]
        """
        x = l2n(tokens, dim=-1)                        # [B,N,C]
        p = l2n(slots,  dim=-1)                        # [B,K,C]
        sim = torch.matmul(x, p.transpose(1, 2))       # [B,N,K] 余弦相似

        token_score, _ = sim.max(dim=2)                # [B,N]

        if self.reduce == 'max':
            img_score = token_score.max(dim=1).values
        elif self.reduce == 'mean':
            img_score = token_score.mean(dim=1)
        else:
            # 'quantile' 或 'topk'：对高分 token 做鲁棒聚合
            B, N = token_score.shape
            k = max(1, int(math.ceil(self.q * N)))
            topk, _ = torch.topk(token_score, k, dim=1)
            img_score = topk.mean(dim=1)

        logits = img_score / self.tau_logit.clamp_min(1e-4)
        return logits, token_score, sim


class ProtoScorerMoE(nn.Module):
    """
    MoE 版原型打分（替代 “取max原型相似度”）
    - 每个原型视为一个专家： expert_k(sim_k) = a_k * sim_k + b_k
    - 门控权重来自 sim（或可改成 token->Linear->K），支持 Top-k 稀疏 gating
    - 图像级聚合仍支持 'max' / 'mean' / 'quantile' / 'topk'
    """
    def __init__(self,
                 reduce='topk', q=0.8,              # 图像级聚合 topk max mean
                 tau_logit=0.07,                    # 图像级标定
                 tau_gate=0.2,                      # 门控温度（越小越“尖锐”）
                 topk_gate=None,                    # 每个 token 只保留前 k 个原型（int 或 None）,None默认保留所有原型
                 use_affine_expert=True,            # 是否用 per-prototype 仿射
                 lb_coeff=0.0,                      # load-balancing loss 系数（0 代表关闭）
                 ent_coeff=0.0,                     # 门控熵正则系数（>0 鼓励高熵，<0 鼓励稀疏）
                 topk_moe=None,                     # 专家个数, 当专家个数等于原型个数K就退化为所有专家加和
                 ):
        super().__init__()
        assert reduce in ['max', 'mean', 'topk', 'quantile']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))
        self.tau_gate = tau_gate
        self.topk_gate = topk_gate
        self.use_affine_expert = use_affine_expert
        self.lb_coeff = lb_coeff
        self.ent_coeff = ent_coeff
        self.topk_moe = topk_moe

        # 仿射专家参数在 forward 里按 K 的大小动态初始化（lazy）
        self._affine_inited = False
        self.a = None
        self.b = None

    def _init_affine_if_needed(self, K, device, dtype):
        if self._affine_inited:
            return
        if self.use_affine_expert:
            self.a = nn.Parameter(torch.ones(K, device=device, dtype=dtype))
            self.b = nn.Parameter(torch.zeros(K, device=device, dtype=dtype))
        self._affine_inited = True

    def forward(self, tokens, slots):
        """
        tokens: [B, N, C]
        slots : [B, K, C]
        返回:
          logits:      [B]
          token_score: [B, N]   （MoE 混合后的正常度）
          sim:         [B, N, K]（原始余弦相似度，便于可视化）
          aux:         dict，包含可选正则项（lb_loss / gate_entropy）
        """
        B, N, C = tokens.shape
        K = slots.shape[1]
        x = l2n(tokens, dim=-1)                  # [B,N,C]
        p = l2n(slots,  dim=-1)                  # [B,K,C]
        sim = torch.matmul(x, p.transpose(1, 2)) # [B,N,K] 余弦相似

        # ---- MoE 门控（以 sim 作为 gating logits 更直观）----
        gate_logits = sim / max(self.tau_gate, 1e-4)

        if self.topk_gate is not None and self.topk_gate < K:
            k_keep = max(1, int(self.topk_gate))
            topk_vals, topk_idx = torch.topk(gate_logits, k=k_keep, dim=2)
            mask = torch.full_like(gate_logits, fill_value=float('-inf'))
            gate_logits = mask.scatter(2, topk_idx, topk_vals)  # 仅保留 top-k，其余 -inf
        gate = F.softmax(gate_logits, dim=2)     # [B,N,K]

        # ---- 每个原型的“专家输出” ----
        self._init_affine_if_needed(K, sim.device, sim.dtype)
        if self.use_affine_expert:
            # 仿射：a_k * sim_k + b_k
            expert_out = sim * self.a.view(1,1,K) + self.b.view(1,1,K)  # [B,N,K]
        else:
            # 直接用相似度作为专家输出
            expert_out = sim

        # ---- MoE 混合 ----
        token_score = (gate * expert_out).sum(dim=2)   # [B,N]

        # ---- MoE 混合：只用 gate 最高的 Top-K 专家 ----
        # K = expert_out.size(-1)
        #
        # if self.topk_moe is not None and self.topk_moe < K: #当专家个数等于原型个数K， 就退化为所有专家加和
        #     k_keep = max(1, int(self.topk_moe))
        #     # 按 gate 选 Top-K 专家
        #     gate_topk, idx_topk = torch.topk(gate, k_keep, dim=2)  # [B,N,k_keep]
        #     expert_topk = torch.gather(expert_out, 2, idx_topk)  # [B,N,k_keep]
        #     token_score = (gate_topk * expert_topk).sum(dim=2)  # [B,N]
        # else:
        #     # 不设 Top-K，就退化为对所有专家加权求和
        #     token_score = (gate * expert_out).sum(dim=2)  # [B,N]

        # ---- 图像级聚合（与原实现一致）----
        if self.reduce == 'max':
            img_score = token_score.max(dim=1).values
        elif self.reduce == 'mean':
            img_score = token_score.mean(dim=1)
        else:
            k_tokens = max(1, int(math.ceil(self.q * N)))
            topk, _ = torch.topk(token_score, k_tokens, dim=1)
            img_score = topk.mean(dim=1)

        logits = img_score / self.tau_logit.clamp_min(1e-4)

        # ---- 可选正则：负载均衡 + 门控熵 ----
        aux = {'lb_loss':0.0, 'gate_entropy':0.0}
        if self.lb_coeff != 0.0:
            # Switch Transformer 风格的负载均衡：鼓励各专家使用率接近均匀
            # mean over (B*N) 的 gate 分布
            gate_mean = gate.mean(dim=(0,1))                    # [K]
            # 与均匀分布 KL；也可用 (gate_mean - 1/K)^2
            uniform = torch.full_like(gate_mean, 1.0 / K)
            lb_loss = F.kl_div(gate_mean.log(), uniform, reduction='batchmean')
            aux['lb_loss'] = self.lb_coeff * lb_loss
        if self.ent_coeff != 0.0:
            # 每个 token 的门控熵（越大越平滑；若想鼓励稀疏可取系数为负）
            gate_entropy = -(gate.clamp_min(1e-8) * gate.clamp_min(1e-8).log()).sum(dim=2).mean()
            aux['gate_entropy'] = self.ent_coeff * (-gate_entropy)  # 惩罚负熵=提高熵

        return logits, token_score, sim, aux


class ProtoScorerMoE_TokenOnly(nn.Module):
    """
    MoE 原型打分（Router 只依赖 token）
      - Expert:  余弦相似度 sim(tokens, slots)，可选 per-prototype 仿射
      - Router:  token -> Linear(C,K) -> softmax(topk_gate)
      - token_score: 每个 token 的加权正常度
      - 图像级仍用 max / mean / quantile / topk 聚合
    """
    def __init__(self,
                 C, K,                            # 通道数 & 原型数（用于构造 router）
                 reduce='quantile', q=0.8,        # 图像级聚合方式
                 tau_logit=0.07,                  # 图像级标定温度
                 tau_gate=0.2,                    # Router 温度（越小越“尖锐”）
                 topk_gate=None,                  # Router Top-K 稀疏（按 gate_logits 选）
                 use_affine_expert=True,          # 是否使用 per-prototype 仿射 (a_k, b_k)
                 lb_coeff=0.0,                    # 负载均衡正则系数
                 ent_coeff=0.0):                  # 门控熵正则系数
        super().__init__()
        assert reduce in ['max', 'mean', 'quantile', 'topk']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))
        self.tau_gate = tau_gate
        self.topk_gate = topk_gate
        self.use_affine_expert = use_affine_expert
        self.lb_coeff = lb_coeff
        self.ent_coeff = ent_coeff
        self.K = K

        # Router: 只看 token
        self.router = nn.Linear(C, K, bias=True)

        # Expert 仿射参数
        if use_affine_expert:
            self.a = nn.Parameter(torch.ones(K))
            self.b = nn.Parameter(torch.zeros(K))
        else:
            self.a = None
            self.b = None

    def forward(self, tokens, slots):
        """
        tokens: [B, N, C]
        slots : [B, K, C]
        返回:
          logits:      [B]
          token_score: [B, N]
          sim:         [B, N, K]
          aux:         {'lb_loss':..., 'gate_entropy':...}（选用）
        """
        B, N, C = tokens.shape
        K = slots.size(1)
        assert K == self.K, "K 与初始化不一致"

        # ----- Expert 信号：余弦相似度 -----
        x = l2n(tokens, dim=-1)                  # [B,N,C]
        p = l2n(slots,  dim=-1)                  # [B,K,C]
        sim = torch.matmul(x, p.transpose(1, 2)) # [B,N,K]

        # ----- Router：只依赖 token -----
        gate_logits = self.router(tokens) / max(self.tau_gate, 1e-4)  # [B,N,K]

        if self.topk_gate is not None and self.topk_gate < K:
            k_keep = max(1, int(self.topk_gate))
            topk_vals, topk_idx = torch.topk(gate_logits, k=k_keep, dim=2)
            mask = torch.full_like(gate_logits, float('-inf'))
            gate_logits = mask.scatter(2, topk_idx, topk_vals)
        gate = F.softmax(gate_logits, dim=2)                           # [B,N,K]

        # ----- Expert 输出 -----
        if self.use_affine_expert:
            expert_out = sim * self.a.view(1, 1, K) + self.b.view(1, 1, K)  # [B,N,K]
        else:
            expert_out = sim

        # ----- MoE 混合 -----
        token_score = (gate * expert_out).sum(dim=2)   # [B,N]
        return token_score

        # # ----- 图像级聚合 -----
        # if self.reduce == 'max':
        #     img_score = token_score.max(dim=1).values
        # elif self.reduce == 'mean':
        #     img_score = token_score.mean(dim=1)
        # else:
        #     k_tokens = max(1, int(math.ceil(self.q * N)))
        #     topk, _ = torch.topk(token_score, k_tokens, dim=1)
        #     img_score = topk.mean(dim=1)

        # logits = img_score / self.tau_logit.clamp_min(1e-4)

        # # ----- 可选正则 -----
        # aux = {'lb_loss':0.0, 'gate_entropy':0.0}
        # if self.lb_coeff != 0.0:
        #     gate_mean = gate.mean(dim=(0, 1))                     # [K]
        #     uniform = torch.full_like(gate_mean, 1.0 / K)
        #     lb_loss = F.kl_div(gate_mean.log(), uniform, reduction='batchmean')
        #     aux['lb_loss'] = self.lb_coeff * lb_loss
        #
        # if self.ent_coeff != 0.0:
        #     gate_entropy = -(gate.clamp_min(1e-8) *
        #                      gate.clamp_min(1e-8).log()).sum(dim=2).mean()
        #     aux['gate_entropy'] = self.ent_coeff * (-gate_entropy)

        # return logits, token_score, sim, aux

'''先把visual tokens上面加上了Lora旁支，然后再和原型计算相似度作为专家
“在计算相似度之前，为每个 expert 先把 token 表征投到一个专属子空间（LoRA残差）”，然后再用这个专属表征去和原型算余弦相似度。'''
class ProtoScorerMoE_TokenOnly_ExpertLoRA(nn.Module):
    """
            x: tokens: [B, N, C]
            slots : [B, K, C]
            return:
              token_score: [B, N]
    """

    """
    在 MoE 基础上，为每个 expert 增加一个 LoRA adapter，
    让不同 expert 在不同子空间里计算 sim，从而形成真正的“专家差异性”。

    - LoRA: Δx_k = (x @ V_k) @ U_k,  V_k: [C,r], U_k: [r,C], Δx_k:[B, N, C]
    - x_k = norm(x + alpha * Δx_k)
    - sim_k = <x_k, p_k>
    - 其余 gate/affine/mix 与原版一致
    """
    def __init__(self,
                 C, K,
                 reduce='quantile', q=0.8,
                 tau_logit=0.07,
                 tau_gate=0.2,
                 topk_gate=None,
                 use_affine_expert=True,
                 lb_coeff=0.0,
                 ent_coeff=0.0,


                 rank=8,                 # LoRA rank
                 lora_scale=1.0,          # Δx 的缩放
                 lora_alpha_init=0.0      # 残差门控初值：0 => 初始完全等价原模型
                 ):
        super().__init__()
        assert reduce in ['max', 'mean', 'quantile', 'topk']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))
        self.tau_gate = tau_gate
        self.topk_gate = topk_gate
        self.use_affine_expert = use_affine_expert
        self.lb_coeff = lb_coeff
        self.ent_coeff = ent_coeff
        self.K = K
        self.C = C


        self.rank = rank
        self.lora_scale = lora_scale

        # Router: 只看 token
        self.router = nn.Linear(C, K, bias=True)

        # Expert 仿射参数
        if use_affine_expert:
            self.a = nn.Parameter(torch.ones(K))
            self.b = nn.Parameter(torch.zeros(K))
        else:
            self.a = None
            self.b = None

        # # ---------- per-expert LoRA params ----------
        # # V: [K, C, r], U: [K, r, C]
        # self.V = nn.Parameter(torch.zeros(K, C, rank))
        # self.U = nn.Parameter(torch.zeros(K, rank, C))
        #
        # # 残差门控（可学习）：初始 0 => 不影响原模型
        # self.lora_alpha = nn.Parameter(torch.tensor(float(lora_alpha_init)))
        #
        # # 可选：如果你希望训练初期更稳定，也可以把 V 用极小常数初始化，但 U 仍为 0
        # # nn.init.normal_(self.V, std=1e-4)  # 注意：会消耗 RNG，不想影响就不要用
        # # self.U 维持 0 初始化即可保证 Δx=0

        # ---------------- per-expert LoRA params ----------------
        # V: [K, C, r], U: [K, r, C]
        self.V = nn.Parameter(torch.empty(K, C, rank))
        self.U = nn.Parameter(torch.empty(K, rank, C))

        # ===== 随机初始化（关键修改点）=====
        # V：标准线性层初始化
        nn.init.kaiming_uniform_(self.V, a=math.sqrt(5))

        # U：较小随机值，避免初期 Δx 过大
        nn.init.normal_(self.U, mean=0.0, std=1e-3)

        # ---------------- residual gate ----------------
        # 初始为 0：forward 完全不变，但 backward 可训练 LoRA
        self.lora_alpha = nn.Parameter(torch.tensor(float(lora_alpha_init)))

    def forward(self, tokens, slots):
        """
        tokens: [B, N, C]
        slots : [B, K, C]
        return:
          token_score: [B, N]
        """
        B, N, C = tokens.shape
        K = slots.size(1)
        assert K == self.K and C == self.C, "K/C 与初始化不一致"

        # ----- normalize prototypes -----
        p = l2n(slots, dim=-1)  # [B,K,C]

        # ----- per-expert adapted token similarity -----
        # x: [B,N,C]
        x = l2n(tokens, dim=-1)

        # 计算每个 expert 的 x_k
        # Δx_k = (x @ V_k) @ U_k
        # x @ V_k: [B,N,r]  (对每个 k)
        # 为了高效，用 einsum：
        # h[b,n,k,r] = sum_c x[b,n,c] * V[k,c,r]
        h = torch.einsum('bnc,kcr->bnkr', x, self.V)          # [B,N,K,r]
        dx = torch.einsum('bnkr,krc->bnkc', h, self.U)        # [B,N,K,C]

        # 残差加回去，alpha 初始为 0 => 不改变 x
        xk = l2n(x.unsqueeze(2) + (self.lora_alpha * self.lora_scale) * dx, dim=-1)  # [B,N,K,C]

        # sim[b,n,k] = <xk[b,n,k,:], p[b,k,:]>
        sim = torch.einsum('bnkc,bkc->bnk', xk, p)            # [B,N,K]

        # ----- Router：只依赖 token -----
        gate_logits = self.router(tokens) / max(self.tau_gate, 1e-4)  # [B,N,K]

        if self.topk_gate is not None and self.topk_gate < K:
            k_keep = max(1, int(self.topk_gate))
            topk_vals, topk_idx = torch.topk(gate_logits, k=k_keep, dim=2)
            mask = torch.full_like(gate_logits, float('-inf'))
            gate_logits = mask.scatter(2, topk_idx, topk_vals)
        gate = F.softmax(gate_logits, dim=2)  # [B,N,K]

        # ----- Expert 输出（仿射）-----
        if self.use_affine_expert:
            expert_out = sim * self.a.view(1, 1, K) + self.b.view(1, 1, K)
        else:
            expert_out = sim

        # ----- MoE 混合 -----
        token_score = (gate * expert_out).sum(dim=2)  # [B,N]
        return token_score


class ProtoScorerMoE_TokenOnly_TextFuse(nn.Module):
    """
    方案2：Proto score + Text score 融合
    - token_score_proto: 原 MoE 原型正常性
    - token_score_text : token 与 normal text 的相似度（或其校准后的概率）
    - token_score = token_score_proto + lambda * text_term
    - lambda 初始=0 => 初始严格等价原模型，训练中再逐渐学会利用文本约束
    """
    def __init__(self,
                 C, K,
                 reduce='quantile', q=0.8,
                 tau_logit=0.07,
                 tau_gate=0.2,
                 topk_gate=None,
                 use_affine_expert=True,
                 lb_coeff=0.0,
                 ent_coeff=0.0,
                 # --- text fuse params ---
                 tau_text=0.1,          # 文本相似度温度
                 mu_text=0.0,           # sigmoid 中心
                 use_text_sigmoid=True, # True: 用 sigmoid 校准为(0,1)更像正常概率；False: 直接用 cos
                 lambda_init=0.0        # 融合权重初值：0 => 初始不影响原模型
                 ):
        super().__init__()
        assert reduce in ['max', 'mean', 'quantile', 'topk']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))
        self.tau_gate = tau_gate
        self.topk_gate = topk_gate
        self.use_affine_expert = use_affine_expert
        self.lb_coeff = lb_coeff
        self.ent_coeff = ent_coeff
        self.K = K

        self.router = nn.Linear(C, K, bias=True)

        if use_affine_expert:
            self.a = nn.Parameter(torch.ones(K))
            self.b = nn.Parameter(torch.zeros(K))
        else:
            self.a = None
            self.b = None

        # text fuse
        self.tau_text = tau_text
        self.mu_text = mu_text
        self.use_text_sigmoid = use_text_sigmoid

        # 可学习融合权重：初始 0 => 不改变原模型
        self.lambda_text = nn.Parameter(torch.tensor(float(lambda_init)))

    def forward(self, tokens, slots, t_norm):
        """
        tokens: [B, N, C]
        slots : [B, K, C]
        t_norm: [C] or [1,C] or [B,C]
        return:
          token_score: [B, N]
          aux: dict
        """
        B, N, C = tokens.shape
        K = slots.size(1)
        assert K == self.K, "K 与初始化不一致"

        # --- normalize ---
        x = l2n(tokens, dim=-1)   # [B,N,C]
        p = l2n(slots,  dim=-1)   # [B,K,C]

        # --- proto sim & MoE ---
        sim = torch.matmul(x, p.transpose(1, 2))  # [B,N,K]

        gate_logits = self.router(tokens) / max(self.tau_gate, 1e-4)  # [B,N,K]
        if self.topk_gate is not None and self.topk_gate < K:
            k_keep = max(1, int(self.topk_gate))
            topk_vals, topk_idx = torch.topk(gate_logits, k=k_keep, dim=2)
            mask = torch.full_like(gate_logits, float('-inf'))
            gate_logits = mask.scatter(2, topk_idx, topk_vals)
        gate = F.softmax(gate_logits, dim=2)  # [B,N,K]

        if self.use_affine_expert:
            expert_out = sim * self.a.view(1, 1, K) + self.b.view(1, 1, K)
        else:
            expert_out = sim

        token_score_proto = (gate * expert_out).sum(dim=2)  # [B,N]

        # --- text term ---
        if t_norm.dim() == 1:
            t = t_norm.view(1, 1, C).expand(B, N, C)
        elif t_norm.dim() == 2:
            if t_norm.size(0) == 1:
                t = t_norm.view(1, 1, C).expand(B, N, C)
            else:
                t = t_norm.view(B, 1, C).expand(B, N, C)
        else:
            raise ValueError("t_norm should be [C] or [1,C] or [B,C]")

        t = l2n(t, dim=-1)
        cos_t = (x * t).sum(dim=-1)  # [B,N] in [-1,1]

        if self.use_text_sigmoid:
            token_score_text = torch.sigmoid((cos_t - self.mu_text) / max(self.tau_text, 1e-4))  # (0,1)
        else:
            token_score_text = cos_t  # [-1,1]

        # --- fuse (lambda init = 0 => 初始不影响) ---
        token_score = token_score_proto + self.lambda_text * token_score_text

        aux = {}
        if self.lb_coeff != 0.0:
            gate_mean = gate.mean(dim=(0, 1))  # [K]
            uniform = torch.full_like(gate_mean, 1.0 / K)
            lb_loss = F.kl_div(gate_mean.log(), uniform, reduction='batchmean')
            aux['lb_loss'] = self.lb_coeff * lb_loss
        if self.ent_coeff != 0.0:
            ent = -(gate.clamp_min(1e-8) * gate.clamp_min(1e-8).log()).sum(dim=2).mean()
            aux['gate_entropy'] = self.ent_coeff * (-ent)

        # 方便你监控融合强度
        aux['lambda_text'] = self.lambda_text.detach()

        return token_score, aux

class ProtoScorerMoE_TokenOnly_TextAnchoredGate(nn.Module):
    """
    方案1：Normal-anchored gating
    - 在原 MoE 基础上引入 normal text embedding 作为“正常锚点”
    - 计算 token 与 normal text 的余弦相似度 -> 经过 sigmoid 校准得到 w_{b,n}
    - 用 w_{b,n} 缩放 gate_logits：异常 token 路由更软，降低对专家学习的污染风险
    """
    def __init__(self,
                 C, K,
                 reduce='quantile', q=0.8,
                 tau_logit=0.07,
                 tau_gate=0.2,
                 topk_gate=None,
                 use_affine_expert=True,
                 lb_coeff=0.0,
                 ent_coeff=0.0,
                 # --- text anchor params ---
                 tau_text=0.1,          # 文本相似度温度（越小越尖锐）
                 mu_text=0.0,           # sigmoid 中心，0 对应 cos=0
                 w_floor=0.15,          # 防止 w 太小导致 gate 全失效（建议 0.1~0.3）
                 ):
        super().__init__()
        assert reduce in ['max', 'mean', 'quantile', 'topk']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))
        self.tau_gate = tau_gate
        self.topk_gate = topk_gate
        self.use_affine_expert = use_affine_expert
        self.lb_coeff = lb_coeff
        self.ent_coeff = ent_coeff
        self.K = K

        # Router: 只看 token
        self.router = nn.Linear(C, K, bias=True)

        # Expert 仿射参数
        if use_affine_expert:
            self.a = nn.Parameter(torch.ones(K))
            self.b = nn.Parameter(torch.zeros(K))
        else:
            self.a = None
            self.b = None

        # text anchor
        self.tau_text = tau_text
        self.mu_text = mu_text
        self.w_floor = w_floor

    def forward(self, tokens, slots, t_norm):
        """
        tokens: [B, N, C]
        slots : [B, K, C]
        t_norm: [C] or [1, C] or [B, C]  (正常文本 embedding)
        return:
          token_score: [B, N]
          (可选) aux: dict
        """
        B, N, C = tokens.shape
        K = slots.size(1)
        assert K == self.K, "K 与初始化不一致"

        # --- normalize ---
        x = l2n(tokens, dim=-1)   # [B,N,C]
        p = l2n(slots,  dim=-1)   # [B,K,C]

        # --- sim(tokens, prototypes) ---
        sim = torch.matmul(x, p.transpose(1, 2))  # [B,N,K]

        # --- normal text similarity -> w_{b,n} ---
        # if t_norm.dim() == 1:
        #     t = t_norm.view(1, 1, C).expand(B, N, C)
        # elif t_norm.dim() == 2:
        #     if t_norm.size(0) == 1:
        #         t = t_norm.view(1, 1, C).expand(B, N, C)
        #     else:
        #         t = t_norm.view(B, 1, C).expand(B, N, C)
        # else:
        #     raise ValueError("t_norm should be [C] or [1,C] or [B,C]")
        t=t_norm.expand(B, N, C)

        t = l2n(t, dim=-1)
        cos_t = (x * t).sum(dim=-1)  # [B,N] in [-1,1]

        # w = sigmoid((cos_t - mu)/tau)
        w = torch.sigmoid((cos_t - self.mu_text) / max(self.tau_text, 1e-4))  # [B,N]
        # 避免 w 太小导致 gate 几乎失效
        w = w.clamp_min(self.w_floor)  # [B,N]

        # --- Router (token only) ---
        gate_logits = self.router(tokens) / max(self.tau_gate, 1e-4)  # [B,N,K]

        # 用 w 缩放 gate_logits：异常 token 更“软”
        gate_logits = gate_logits * w.unsqueeze(-1)  # [B,N,K]

        if self.topk_gate is not None and self.topk_gate < K:
            k_keep = max(1, int(self.topk_gate))
            topk_vals, topk_idx = torch.topk(gate_logits, k=k_keep, dim=2)
            mask = torch.full_like(gate_logits, float('-inf'))
            gate_logits = mask.scatter(2, topk_idx, topk_vals)

        gate = F.softmax(gate_logits, dim=2)  # [B,N,K]

        # --- Expert output ---
        if self.use_affine_expert:
            expert_out = sim * self.a.view(1, 1, K) + self.b.view(1, 1, K)
        else:
            expert_out = sim  # [B,N,K]

        token_score = (gate * expert_out).sum(dim=2)  ## [B,N,K]*# [B,N,K],平均-> [B,N]

        # 可选正则（如果你训练时需要）
        aux = {}
        if self.lb_coeff != 0.0:
            gate_mean = gate.mean(dim=(0, 1))  # [K]
            uniform = torch.full_like(gate_mean, 1.0 / K)
            lb_loss = F.kl_div(gate_mean.log()
                               , uniform, reduction='batchmean')
            aux['lb_loss'] = self.lb_coeff * lb_loss
        if self.ent_coeff != 0.0:
            ent = -(gate.clamp_min(1e-8) * gate.clamp_min(1e-8).log()).sum(dim=2).mean()
            aux['gate_entropy'] = self.ent_coeff * (-ent)

        return token_score


class ProtoScorerMoE_TokenOnly_TextAnchoredGate_residual(nn.Module):
    """
    方案1：Normal-anchored gating
    - 在原 MoE 基础上引入 normal text embedding 作为“正常锚点”
    - 计算 token 与 normal text 的余弦相似度 -> 经过 sigmoid 校准得到 w_{b,n}
    - 用 w_{b,n} 缩放 gate_logits：异常 token 路由更软，降低对专家学习的污染风险
    """
    def __init__(self,
                 C, K,
                 reduce='quantile', q=0.8,
                 tau_logit=0.07,
                 tau_gate=0.2,
                 topk_gate=None,
                 use_affine_expert=True,
                 lb_coeff=0.0,
                 ent_coeff=0.0,
                 # --- text anchor params ---
                 tau_text=0.1,          # 文本相似度温度（越小越尖锐）
                 mu_text=0.0,           # sigmoid 中心，0 对应 cos=0
                 w_floor=0.15,          # 防止 w 太小导致 gate 全失效（建议 0.1~0.3）
                 ):
        super().__init__()
        assert reduce in ['max', 'mean', 'quantile', 'topk']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))
        self.tau_gate = tau_gate
        self.topk_gate = topk_gate
        self.use_affine_expert = use_affine_expert
        self.lb_coeff = lb_coeff
        self.ent_coeff = ent_coeff
        self.K = K

        # Router: 只看 token
        self.router = nn.Linear(C, K, bias=True)

        # Expert 仿射参数
        if use_affine_expert:
            self.a = nn.Parameter(torch.ones(K))
            self.b = nn.Parameter(torch.zeros(K))
        else:
            self.a = None
            self.b = None

        # text anchor
        self.tau_text = tau_text
        self.mu_text = mu_text
        self.w_floor = w_floor

    def forward(self, tokens, slots, t_norm):
        """
        tokens: [B, N, C]
        slots : [B, K, C]
        t_norm: [B,1,C]  (正常文本 embedding)
        return:
          token_score: [B, N]
          (可选) aux: dict
        """
        B, N, C = tokens.shape
        K = slots.size(1)
        assert K == self.K, "K 与初始化不一致"

        # --- normalize ---
        x = l2n(tokens, dim=-1)   # [B,N,C]
        p = l2n(slots,  dim=-1)   # [B,K,C]

        # --- sim(tokens, prototypes) ---
        sim = torch.matmul(x, p.transpose(1, 2))  # [B,N,K]

        t=t_norm.expand(B, N, C)

        t = l2n(t, dim=-1)
        cos_t = (x * t).sum(dim=-1)  # [B,N] in [-1,1]

        # w = sigmoid((cos_t - mu)/tau)
        w = torch.sigmoid((cos_t - self.mu_text) / max(self.tau_text, 1e-4))  # [B,N]
        # 避免 w 太小导致 gate 几乎失效
        w = w.clamp_min(self.w_floor)  # [B,N]

        # --- Router (token only) ---
        gate_logits = self.router(tokens) / max(self.tau_gate, 1e-4)  # [B,N,K]

        # 用 w 缩放 gate_logits：异常 token 更“软”
        gate_logits = gate_logits*1.0 + gate_logits * w.unsqueeze(-1)*0.1  # [B,N,K]

        if self.topk_gate is not None and self.topk_gate < K:
            k_keep = max(1, int(self.topk_gate))
            topk_vals, topk_idx = torch.topk(gate_logits, k=k_keep, dim=2)
            mask = torch.full_like(gate_logits, float('-inf'))
            gate_logits = mask.scatter(2, topk_idx, topk_vals)

        gate = F.softmax(gate_logits, dim=2)  # [B,N,K]

        # --- Expert output ---
        if self.use_affine_expert:
            expert_out = sim * self.a.view(1, 1, K) + self.b.view(1, 1, K)
        else:
            expert_out = sim  # [B,N,K]

        token_score = (gate * expert_out).sum(dim=2)  ## [B,N,K]*# [B,N,K],平均-> [B,N]

        # 可选正则（如果你训练时需要）
        aux = {}
        if self.lb_coeff != 0.0:
            gate_mean = gate.mean(dim=(0, 1))  # [K]
            uniform = torch.full_like(gate_mean, 1.0 / K)
            lb_loss = F.kl_div(gate_mean.log()
                               , uniform, reduction='batchmean')
            aux['lb_loss'] = self.lb_coeff * lb_loss
        if self.ent_coeff != 0.0:
            ent = -(gate.clamp_min(1e-8) * gate.clamp_min(1e-8).log()).sum(dim=2).mean()
            aux['gate_entropy'] = self.ent_coeff * (-ent)

        return token_score


class ProtoScorerMoE_TokenOnly_TextAnchoredGate_add(nn.Module):
    """
    方案1：Normal-anchored gating
    - 在原 MoE 基础上引入 normal text embedding 作为“正常锚点”
    - 计算 token 与 normal text 的余弦相似度 -> 经过 sigmoid 校准得到 w_{b,n}
    - 用 w_{b,n} 缩放 gate_logits：异常 token 路由更软，降低对专家学习的污染风险
    """
    def __init__(self,
                 C, K,
                 reduce='quantile', q=0.8,
                 tau_logit=0.07,
                 tau_gate=0.2,
                 topk_gate=None,
                 use_affine_expert=True,
                 lb_coeff=0.0,
                 ent_coeff=0.0,
                 # --- text anchor params ---
                 tau_text=0.1,          # 文本相似度温度（越小越尖锐）
                 mu_text=0.0,           # sigmoid 中心，0 对应 cos=0
                 w_floor=0.15,          # 防止 w 太小导致 gate 全失效（建议 0.1~0.3）
                 ):
        super().__init__()
        assert reduce in ['max', 'mean', 'quantile', 'topk']
        self.reduce = reduce
        self.q = q
        self.tau_logit = nn.Parameter(torch.tensor(tau_logit))
        self.tau_gate = tau_gate
        self.topk_gate = topk_gate
        self.use_affine_expert = use_affine_expert
        self.lb_coeff = lb_coeff
        self.ent_coeff = ent_coeff
        self.K = K

        # Router: 只看 token
        self.router = nn.Linear(C, K, bias=True)

        # Expert 仿射参数
        if use_affine_expert:
            self.a = nn.Parameter(torch.ones(K))
            self.b = nn.Parameter(torch.zeros(K))
        else:
            self.a = None
            self.b = None

        # text anchor
        self.tau_text = tau_text
        self.mu_text = mu_text
        self.w_floor = w_floor

    def forward(self, tokens, slots, t_norm):
        """
        tokens: [B, N, C]
        slots : [B, K, C]
        t_norm: [B,1,C]  (正常文本 embedding)
        return:
          token_score: [B, N]
          (可选) aux: dict
        """
        B, N, C = tokens.shape
        K = slots.size(1)
        assert K == self.K, "K 与初始化不一致"

        # --- normalize ---
        x = l2n(tokens, dim=-1)   # [B,N,C]
        p = l2n(slots,  dim=-1)   # [B,K,C]

        # --- sim(tokens, prototypes) ---
        sim = torch.matmul(x, p.transpose(1, 2))  # [B,N,K]

        t=t_norm.expand(B, N, C)

        t = l2n(t, dim=-1)
        cos_t = (x * t).sum(dim=-1)  # [B,N] in [-1,1]

        # w = sigmoid((cos_t - mu)/tau)
        w = torch.sigmoid((cos_t - self.mu_text) / max(self.tau_text, 1e-4))  # [B,N]
        # 避免 w 太小导致 gate 几乎失效
        w = w.clamp_min(self.w_floor)  # [B,N]

        # --- Router (token only) ---
        gate_logits = self.router(tokens) / max(self.tau_gate, 1e-4)  # [B,N,K]

        # 用 w 缩放 gate_logits：异常 token 更“软”
        gate_logits = gate_logits*1.0 + w.unsqueeze(-1)*0.1  # [B,N,K]

        if self.topk_gate is not None and self.topk_gate < K:
            k_keep = max(1, int(self.topk_gate))
            topk_vals, topk_idx = torch.topk(gate_logits, k=k_keep, dim=2)
            mask = torch.full_like(gate_logits, float('-inf'))
            gate_logits = mask.scatter(2, topk_idx, topk_vals)

        gate = F.softmax(gate_logits, dim=2)  # [B,N,K]

        # --- Expert output ---
        if self.use_affine_expert:
            expert_out = sim * self.a.view(1, 1, K) + self.b.view(1, 1, K)
        else:
            expert_out = sim  # [B,N,K]

        token_score = (gate * expert_out).sum(dim=2)  ## [B,N,K]*# [B,N,K],平均-> [B,N]

        # 可选正则（如果你训练时需要）
        aux = {}
        if self.lb_coeff != 0.0:
            gate_mean = gate.mean(dim=(0, 1))  # [K]
            uniform = torch.full_like(gate_mean, 1.0 / K)
            lb_loss = F.kl_div(gate_mean.log()
                               , uniform, reduction='batchmean')
            aux['lb_loss'] = self.lb_coeff * lb_loss
        if self.ent_coeff != 0.0:
            ent = -(gate.clamp_min(1e-8) * gate.clamp_min(1e-8).log()).sum(dim=2).mean()
            aux['gate_entropy'] = self.ent_coeff * (-ent)

        return token_score

# ================================ #
# 4) 顶层：直接接收 [B, N, C] 输入 #
# ================================ #

class DynProtoAD(nn.Module):
    """
    端到端头部（CLIP/ViT 视觉编码器外接）：
      v_tokens: [B, N, C]       冻结视觉输出（可包含或不包含 CLS）
      t_tok:    [1, M, C]       文本 token（如 M=2: 正常/异常），可选
      y:        [B]             0/1 标签（0=正常，1=异常），可选

    关键特性：
      - 槽更新仅使用“可解释 token”（keep_ratio）以增强小面积异常敏感性
      - 图像级分数用 Top-p/分位数聚合（默认 q=0.8）
      - 返回 logits、token 级热力图等训练与可视化所需内容
    """
    def __init__(self,args, C=768, K=8, slot_iters=3,
                 keep_ratio=0.8, update_slots_on_abnormal=True,
                 use_text_refine=True,
                 scorer_reduce='topk', scorer_q=0.8):
        super().__init__()
        self.args = args
        self.slot = SlotProto(
            C=C, K=K, iters=slot_iters, mlp_ratio=2.0,
            keep_ratio=keep_ratio,
            update_slots_on_abnormal=update_slots_on_abnormal
        )
        self.use_text_refine = use_text_refine
        if use_text_refine:
            self.txt_refine = TextGatedSlotRefine(C=C)

        # self.scorer = ProtoScorer(reduce=scorer_reduce, q=scorer_q, tau_logit=0.07)

        # self.scorer = ProtoScorerMoE(
        #     reduce=scorer_reduce,
        #     q=scorer_q,
        #     tau_logit=0.07,  # 图像级温度标定
        #     tau_gate=0.2,  # 门控温度（可按需调参）
        #     topk_gate=5,  # 若要稀疏门控，可设为 1/2/3
        #     use_affine_expert=True,
        #     lb_coeff=0,  # 如需负载均衡正则，再设>0
        #     ent_coeff=0,  # 如需门控熵正则，再     设≠0
        #     # topk_moe=K   # 当专家个数等于原型个数K， 就退化为所有专家加和
        # )

        # self.scorer = ProtoScorerMoE_TokenOnly(
        #     C=C,
        #     K=K,
        #     reduce=scorer_reduce,
        #     q=scorer_q,
        #     tau_logit=0.07,  # 图像级温度标定
        #     tau_gate=0.2,  # 门控温度（可按需调参）
        #     topk_gate=8,  # 若要稀疏门控，可设为 1/2/3
        #     use_affine_expert=True,
        #     lb_coeff=0,  # 如需负载均衡正则，再设>0
        #     ent_coeff=0,  # 如需门控熵正则，再设≠0
        #     # topk_moe=K   # 当专家个数等于原型个数K， 就退化为所有专家加和
        # )


        # self.scorer = ProtoScorerMoE_TokenOnly_ExpertLoRA(
        #     C=C,
        #     K=K,
        #     reduce=scorer_reduce,
        #     q=scorer_q,
        #     tau_logit=0.07,  # 图像级温度标定
        #     tau_gate=0.2,  # 门控温度（可按需调参）
        #     topk_gate=6,  # 若要稀疏门控，可设为 1/2/3
        #     use_affine_expert=True,
        #     lb_coeff=0,  # 如需负载均衡正则，再设>0
        #     ent_coeff=0,  # 如需门控熵正则，再设≠0
        #     lora_scale=1.0,
        #     # topk_moe=K   # 当专家个数等于原型个数K， 就退化为所有专家加和
        # )

        self.scorer = ProtoScorerMoE_TokenOnly_TextAnchoredGate(
            C=C,
            K=K,
            reduce=scorer_reduce,
            q=scorer_q,
            tau_logit=0.07,  # 图像级温度标定
            tau_gate=0.2,  # 门控温度（可按需调参）
            topk_gate=8,  # 若要稀疏门控，可设为 1/2/3
            use_affine_expert=True,
            lb_coeff=0,  # 如需负载均衡正则，再设>0
            ent_coeff=0,  # 如需门控熵正则，再设≠0
            # topk_moe=K   # 当专家个数等于原型个数K， 就退化为所有专家加和
        )

        # self.scorer = ProtoScorerMoE_TokenOnly_TextAnchoredGate_residual(
        #     C=C,
        #     K=K,
        #     reduce=scorer_reduce,
        #     q=scorer_q,
        #     tau_logit=0.07,  # 图像级温度标定
        #     tau_gate=0.2,  # 门控温度（可按需调参）
        #     topk_gate=8,  # 若要稀疏门控，可设为 1/2/3
        #     use_affine_expert=True,
        #     lb_coeff=0,  # 如需负载均衡正则，再设>0
        #     ent_coeff=0,  # 如需门控熵正则，再设≠0
        #     # topk_moe=K   # 当专家个数等于原型个数K， 就退化为所有专家加和
        # )

        # self.scorer = ProtoScorerMoE_TokenOnly_TextAnchoredGate_add(
        #     C=C,
        #     K=K,
        #     reduce=scorer_reduce,
        #     q=scorer_q,
        #     tau_logit=0.07,  # 图像级温度标定
        #     tau_gate=0.2,  # 门控温度（可按需调参）
        #     topk_gate=4,  # 若要稀疏门控，可设为 1/2/3
        #     use_affine_expert=True,
        #     lb_coeff=0,  # 如需负载均衡正则，再设>0
        #     ent_coeff=0,  # 如需门控熵正则，再设≠0
        #     # topk_moe=K   # 当专家个数等于原型个数K， 就退化为所有专家加和
        # )


    @staticmethod
    def _token_heatmap_from_score(token_score):
        """
        将余弦分数 [-1,1] 规范到 [0,1] 作为“正常分数”，并构建 [正常, 异常] 双通道。
        输入: token_score [B,N]
        输出: heatmap [B,N,2]，[...,0]=正常, [...,1]=异常
        """
        norm = (token_score.clamp(-1.0, 1.0) + 1.0) * 0.5  # [0,1]
        anomaly = 1.0 - norm
        return torch.stack([norm, anomaly], dim=-1)        # [B,N,2]

    def forward(self, v_tokens, t_tok=None, y=None, drop_cls=False):
        """
        训练期：
          out = model(v_tokens, t_tok, y)
        推理期：
          out = model(v_tokens, t_tok)；异常分数可取 -out['logits'] 或使用阈值校准。

        参数:
          v_tokens: [B,N,C]
          t_tok:    [1,M,C]（可选）
          y:        [B]（可选；若 provided 且 update_slots_on_abnormal=False，则阻断异常样本对槽的更新）
          drop_cls: 是否丢弃首个 token 作为 cls（根据你的编码器决定）
        """
        if drop_cls:
            v_tokens = v_tokens[:, 1:, :]  # 丢 CLS

        # 1) 动态生成 K 个槽（原型）
        slots, assign = self.slot(v_tokens, y=y)  # slots:[B,K,C], assign:[B,N,K]

        # 2) 可选：文本调制
        if self.use_text_refine and (t_tok is not None):
            slots = self.txt_refine(slots, t_tok)  # [B,K,C]

        # 3) 打分
        t_normal = t_tok[:,0,:].unsqueeze(1)  # [B,1,C]
        token_score= self.scorer(v_tokens, slots,t_normal)
        heatmap = self._token_heatmap_from_score(token_score)    # [B,N,2]

        H = int(np.sqrt(v_tokens.size(1)));
        W = int(np.sqrt(v_tokens.size(1)));
        map = F.interpolate(heatmap.view(heatmap.size(0), 2, H, W), size=self.args.img_size,mode="bilinear", align_corners=True).squeeze(1); # [B,2,240,240]

        # return heatmap, map, loss["lb_loss"]+loss["gate_entropy"]  #yuanlai TopK  heatmap[B,N,2], map[B,2,240,240], loss{"lb_loss":数值, "gate_entropy":数值}
        return heatmap, map, 0


