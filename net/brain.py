# -*- coding: utf-8 -*-
"""blm BrainNet：把功能模块串成一条可端到端训练的链。"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..vocab import U
from .modules import (
    Block,
    ConfidenceHead,
    CopyHead,
    IntentHead,
    Memory,
    Perception,
    PolicyHead,
    Reference,
    State,
)


def copy_allowed(idx: torch.Tensor) -> torch.Tensor:
    """可复制位置：最后一个 `<u>`（当前用户问题）**之前**的 token。

    当前问题本身不可被抄 —— 否则检索无命中时模型会去抄问题，退化成
    "今天今天今天…"式复读。序列里没有 `<u>`（如冒烟用的合成样本）时
    不过滤，保持旧行为。返回 (B,T) bool。
    """
    b, t = idx.shape
    is_u = idx == U
    rev = is_u.flip(-1).float().argmax(-1)
    last_u = torch.where(is_u.any(-1), t - 1 - rev, torch.zeros_like(rev))
    pos = torch.arange(t, device=idx.device).unsqueeze(0)
    allowed = pos < last_u.unsqueeze(1)
    return torch.where(is_u.any(-1, keepdim=True), allowed,
                       torch.ones_like(allowed))


@dataclass
class Config:
    vocab_size: int = 6000
    d: int = 256
    n_layer: int = 4
    n_head: int = 4
    ctx: int = 192
    n_slots: int = 64
    n_intent: int = 6
    n_role: int = 3
    dropout: float = 0.1
    # 记忆交错：每 mix_every 层用当前层隐状态读一次记忆并做 FiLM 调制；
    # 0 = 旧行为（所有 block 跑完后再统一读一次）。
    mix_every: int = 0
    # 多层共享同一次记忆读出（只读一次，后续混合点复用结果）
    mix_share: bool = False
    # 位置编码：True=RoPE（旋转 q/k，位置由相对距离决定，无参数、可外推，默认）；
    # False=学习式绝对位置（P[pos]，ctx 硬上限，仅用于兼容 §29.5 之前的旧 ckpt）。
    # 两者参数不通用：绝对位置 ckpt 带 perception.pos，只能按它自己的 cfg 续训。
    rope: bool = True
    # 复制护栏：只允许抄"当前问题之前"的内容，且无历史可抄时强制关复制
    copy_guard: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """从 ckpt 的 cfg 还原。§29 之前的 ckpt 没有 `rope` 字段，按绝对位置解释。"""
        return cls(**{"rope": False, **d})


class BrainNet(nn.Module):
    """x → 感知 → 主干 → 指代 → 状态 → 记忆 → 表达 / 各功能头。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.perception = Perception(cfg.vocab_size, cfg.d, cfg.ctx, cfg.dropout,
                                     rope=cfg.rope)
        self.blocks = nn.ModuleList(
            [Block(cfg.d, cfg.n_head, cfg.dropout, rope=cfg.rope)
             for _ in range(cfg.n_layer)])
        self.reference = Reference(cfg.d)
        self.state = State(cfg.d)
        self.memory = Memory(cfg.d, cfg.n_slots)
        self.copy_head = CopyHead(cfg.d)
        self.film_s = nn.Linear(cfg.d, cfg.d)
        self.film_m = nn.Linear(cfg.d, cfg.d)
        nn.init.zeros_(self.film_s.weight)
        nn.init.zeros_(self.film_s.bias)
        nn.init.zeros_(self.film_m.weight)
        nn.init.zeros_(self.film_m.bias)
        self.intent = IntentHead(cfg.d, cfg.n_intent)
        self.policy = PolicyHead(cfg.d, cfg.n_role)
        self.conf = ConfidenceHead(cfg.d)
        self.lm = nn.Linear(cfg.d, cfg.vocab_size, bias=False)
        self.lm.weight = self.perception.tok.weight      # 表达与感知共享词嵌入

    def forward(self, idx: torch.Tensor) -> dict:
        h = self.perception(idx)
        ab = getattr(self, "ablate", ())
        last_m = None
        beta = None
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if self.cfg.mix_every and (i + 1) % self.cfg.mix_every == 0:
                # 多层共享：只读一次，后续混合点复用同一份读出
                if not (self.cfg.mix_share and last_m is not None):
                    last_m, beta = self.memory(h)  # 用当前层隐状态读记忆
                if "memory" not in ab:
                    h = h + self.film_m(last_m)    # 状态留到全局算，这里只交错记忆
        r = self.reference(h)
        if "reference" in ab:
            r = torch.zeros_like(r)
        s = self.state(h, r)
        if "state" in ab:
            s = torch.zeros_like(s)
        if last_m is None:                         # 旧行为：一次性读记忆
            last_m, beta = self.memory(s)
            h = h + self.film_s(s)
            if "memory" not in ab:
                h = h + self.film_m(last_m)
        else:                                      # 交错模式：状态全局调制一次
            h = h + self.film_s(s)
        h_ctx = h                             # 输入侧隐状态，供指针复制
        src = copy_allowed(idx) if self.cfg.copy_guard else None
        copy_attn, gate = self.copy_head(h, h_ctx, src)
        if src is not None:
            # 没有可抄的历史（如检索未命中）→ 关掉复制，逼模型自己生成
            usable = src.sum(-1) > 1
            gate = gate * usable.unsqueeze(1).to(gate.dtype)
        if "copy" in ab:
            gate = torch.zeros_like(gate)      # 关掉复制：只剩纯生成
        return {
            "logits": self.lm(h),
            "role": self.policy(h),
            "conf": self.conf(h),
            "intent": self.intent(h),
            "mem": last_m,
            "mem_beta": beta,
            "copy_attn": copy_attn,
            "gate": gate,
        }


def lm_loss(out: dict, y: torch.Tensor, mask: torch.Tensor,
            x: torch.Tensor | None = None, align: torch.Tensor | None = None,
            gt_gate: torch.Tensor | None = None, w_align: float = 0.5,
            w_gate: float = 0.2, w_ent: float = 0.02,
            token_w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """表达损失：生成头 + 复制指针的门控混合。

    p(y_t) = g_t·p_copy(y_t) + (1-g_t)·p_vocab(y_t)；
    训练只算目标 token 的混合概率（不展开 V 维复制分布），推理才展开。

    重构监督（`align`/`gt_gate` 非空时）：
    - `align[t]` = 目标字 t 在上下文里的真实源位置（LCS 块内），只监督这些位置的
      指针，逼"该抄的片段抄准"，其余位置不给指针监督；
    - `gt_gate[t]` = 1 该逐字落地 / 0 该改写，门控用 BCE 学选择性，避免整句常开；
    - 对齐位置的指针熵惩罚，让注意力峰值化，不把质量摊到高频字上。

    事实加权（`token_w` 非空时）：`token_w` 是长度为 V 的每 token 权重，
    低频 token（专名/数字/事实词）权重高，把梯度从"常见句式"挪到"这条答案的内容"。
    返回的 CE 仍按 token 平均（不做加权），便于跨配置对比。
    """
    logits = out["logits"]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                         y.reshape(-1), reduction="none").view_as(y)
    extra = torch.zeros((), device=logits.device)
    if x is not None and "copy_attn" in out:
        attn = out["copy_attn"]
        logp_gen = F.log_softmax(logits, dim=-1).gather(
            -1, y.unsqueeze(-1)).squeeze(-1)
        hit = ((x.unsqueeze(1) == y.unsqueeze(-1)).float()
               * attn).sum(-1).clamp_min(1e-8)
        g = out["gate"].clamp(1e-4, 1 - 1e-4)
        ce = -torch.logaddexp(torch.log(g) + torch.log(hit),
                              torch.log1p(-g) + logp_gen)
        if align is not None:
            m = align >= 0
            if m.any():
                idx = align.clamp(min=0).unsqueeze(-1)
                a_sel = attn.gather(-1, idx).squeeze(-1).clamp_min(1e-8)
                # 已对齐位置的指针 CE：直接指向真实对应字符
                ce = ce - (w_align * torch.log(a_sel) * m.float())
                ent = -(attn.clamp_min(1e-8).log() * attn).sum(-1)
                ce = ce + w_ent * ent * m.float()
        if gt_gate is not None:
            gm = gt_gate >= 0
            if gm.any():
                bce = F.binary_cross_entropy(g, gt_gate.clamp(0, 1),
                                             reduction="none")
                extra = extra + w_gate * (bce * gm.float()).sum() / gm.sum()
    w = torch.ones_like(mask) if token_w is None else token_w[y.long()]
    wm = mask * w
    return (ce * wm).sum() / wm.sum().clamp(min=1.0) + extra, ce


def load_state_compat(model: nn.Module, state: dict) -> list[str]:
    """加载旧 ckpt：新增的 copy_head / 意图头参数保留初始化值，其余必须严格匹配。"""
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing
           if not k.startswith(("copy_head.", "intent."))]
    if bad or unexpected:
        raise RuntimeError(f"ckpt 与模型不匹配: missing={bad} "
                           f"unexpected={unexpected}")
    return missing


def role_loss(out: dict, role: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """轮次角色 CE + 真实类别指标（0=用户, 1=助手, 2=收尾）。

    返回 loss 与 {role_acc, role_f1(宏平均), role_r0/r1/r2(各类召回)}；
    无有效标签（如语料批）时返回空统计，避免把无标签批混进指标。
    """
    valid = role >= 0
    if not valid.any():
        return torch.zeros((), device=role.device), {}
    logits = out["role"]
    n_cls = logits.size(-1)
    tgt = role.clamp(min=0)
    ce = F.cross_entropy(logits.reshape(-1, n_cls), tgt.reshape(-1),
                         reduction="none").view_as(role)
    loss = (ce * valid).sum() / valid.sum()
    pred = logits.argmax(-1)
    correct = (pred == tgt) & valid
    stats = {"role_acc": float(correct.sum().float() / valid.sum())}
    f1s = []
    for c in range(n_cls):
        m = valid & (tgt == c)
        n_c = int(m.sum())
        if n_c == 0:
            stats[f"role_r{c}"] = 0.0
            continue
        recall = float((correct & m).sum()) / n_c
        prec_mask = (pred == c) & valid
        denom = int(prec_mask.sum())
        prec = float((correct & prec_mask).sum()) / denom if denom else 0.0
        f1 = 0.0 if prec + recall == 0 else 2 * prec * recall / (prec + recall)
        stats[f"role_r{c}"] = recall
        f1s.append(f1)
    stats["role_f1"] = float(sum(f1s) / len(f1s)) if f1s else 0.0
    return loss, stats


def conf_loss(out: dict, y: torch.Tensor, mask: torch.Tensor,
              x: torch.Tensor | None = None) -> tuple:
    """置信/元认知：学"最终输出（生成 ⊕ 复制）这一步对不对"，并按 ECE 报告校准。

    target = 1[生成头 top-1 == y] 或 1[gate·hit > 0.5]（复制路径主导且指向 y）。
    早期实现只看生成头：在"抄得准"的位置（gate≈0.97）生成头 top-1 只有 25%，
    于是 conf 被训练成"抄的时候要心虚"，与真实正确率背离（实测 hit>0.5 区域
    conf=0.31 < hit<0.5 区域 conf=0.49）。这里把复制路径并入目标。
    返回 loss 与 {conf_ece, conf_brier, conf_acc, conf_mean}。
    """
    with torch.no_grad():
        correct = (out["logits"].argmax(-1) == y).float()
        if x is not None and "copy_attn" in out and "gate" in out:
            attn = out["copy_attn"]
            hit = ((x.unsqueeze(1) == y.unsqueeze(-1)).float() * attn).sum(-1)
            # 复制路径给正确 token 的概率质量 >0.5 ⇒ 这一步实际答对了
            correct = torch.clamp(
                correct + (out["gate"] * hit > 0.5).float(), max=1.0)
    conf = out["conf"]
    bce = F.binary_cross_entropy(conf.clamp(1e-4, 1 - 1e-4), correct,
                                 reduction="none")
    loss = (bce * mask).sum() / mask.sum().clamp(min=1.0)

    valid = mask > 0
    c = conf[valid]
    ok = correct[valid]
    n = c.numel()
    if n == 0:
        return loss, {"conf_ece": 0.0, "conf_brier": 0.0,
                      "conf_acc": 0.0, "conf_mean": 0.0}
    bins = torch.clamp((c * 10).long(), 0, 9)          # 10 个等宽置信桶
    cd, okd = c.detach(), ok.detach()
    ece = 0.0
    for b in range(10):
        mb = bins == b
        cnt = int(mb.sum())
        if cnt:
            ece += (cnt / n) * abs(float(cd[mb].mean()) - float(okd[mb].mean()))
    return loss, {
        "conf_ece": float(ece),
        "conf_brier": float(((c - ok) ** 2).mean()),
        "conf_acc": float(ok.mean()),
        "conf_mean": float(c.mean()),
    }


def intent_loss(out: dict, labels: torch.Tensor,
                pos: torch.Tensor | None = None) -> tuple[torch.Tensor, float]:
    """意图 CE。`pos` 给每行"问题最后一个 token"的下标（批内右填充时必须给）。"""
    logits = out["intent"]
    if pos is None:
        logits = logits[:, -1]
    else:
        logits = logits[torch.arange(logits.size(0), device=logits.device), pos]
    l = F.cross_entropy(logits, labels)
    acc = float((logits.argmax(-1) == labels).float().mean())
    return l, acc


def rank_loss(out: dict, y: torch.Tensor, mask: torch.Tensor) -> tuple:
    """答案级排序：s(Q,A)=答案 token 的平均对数似然，正例应高于同题负例。

    批次约定：前一半是正例、后一半是负例（`train._rank_batch` 按对拼行）。
    与逐 token CE 的分工：CE 只要求"正确字概率高"，对"同样通顺但事实错的整句"
    没有约束；这一项把 s(Q,A+) − s(Q,A-) 拉开，逼模型从问题里取信息（问的是
    哪个实体/哪种意图），而不是只按语言先验续写。
    """
    logp = F.log_softmax(out["logits"], dim=-1).gather(
        -1, y.unsqueeze(-1)).squeeze(-1)
    s = (logp * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
    n = s.numel() // 2
    sp, sn = s[:n], s[n:]
    loss = -F.logsigmoid(sp - sn).mean()
    return loss, {"rank_win": float((sp > sn).float().mean()),
                  "rank_margin": float((sp - sn).mean())}
