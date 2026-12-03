# -*- coding: utf-8 -*-
"""blm 两段训练：语料预热 → 对话联合。"""
from __future__ import annotations

import bisect
import collections
import itertools
import json
import math
import os
import random
import time

import numpy as np
import torch

from .. import corpus as C
from ..vocab import UNK, U, Vocab
from .brain import (BrainNet, Config, conf_loss, intent_loss, lm_loss,
                    load_state_compat, rank_loss, role_loss)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = (os.environ.get("BLM_ARTIFACTS") or os.environ.get("E7_ARTIFACTS")
       or os.path.join(HERE, "artifacts"))
SMALL = {"d": 96, "n_layer": 2, "n_head": 2, "ctx": 64}
BIG = {"d": 384, "n_layer": 6, "n_head": 6, "ctx": 192}


def _paths() -> dict:
    return {
        "vocab": os.path.join(ART, "vocab.json"),
        "corpus": os.path.join(ART, "corpus.npy"),
        "dialogues": os.path.join(ART, "dialogues.pt"),
        "dialogues_mem": os.path.join(ART, "dialogues_mem.pt"),
        "dialogues_rec": os.path.join(ART, "dialogues_rec.pt"),
        "ckpt": os.path.join(ART, "ckpt.pt"),
        "metrics": os.path.join(ART, "metrics.jsonl"),
    }


def _shard_dir(path: str) -> str:
    return os.path.splitext(path)[0] + "_shards"


class ShardStore:
    """分片对话缓存：按需 torch.load，常驻分片数由 cache 控制。

    全量 sft_t2t 的样本列表有几十 GB，不能像小数据那样整份加载；这里保持与
    list 相同的 len/[] 接口，`_dialogue_batch` 的随机采样和 `_EpochSampler`
    的下标取样都不用改。
    """

    def __init__(self, files: list[str], sizes: list[int], cache: int = 6):
        self.files = files
        self.cum = list(itertools.accumulate(sizes))
        self.n = self.cum[-1] if self.cum else 0
        self.cache = cache
        self.max_len = 0
        self._loaded: collections.OrderedDict = collections.OrderedDict()

    def __len__(self) -> int:
        return self.n

    def _shard(self, k: int) -> list:
        if k in self._loaded:
            self._loaded.move_to_end(k)
            return self._loaded[k]
        d = torch.load(self.files[k], map_location="cpu", weights_only=False)
        self._loaded[k] = d
        while len(self._loaded) > self.cache:
            self._loaded.popitem(last=False)
        return d

    def __getitem__(self, i: int) -> dict:
        if i < 0:
            i += self.n
        k = bisect.bisect_right(self.cum, i)
        off = i - (self.cum[k - 1] if k else 0)
        return self._shard(k)[off]


def _load_dialogues(path: str):
    """优先读分片目录（全量数据），回退到单个 dialogues.pt（旧产物）。"""
    sd = _shard_dir(path)
    mp = os.path.join(sd, "meta.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f)
        files = [os.path.join(sd, f) for f in sorted(os.listdir(sd))
                 if f.endswith(".pt")]
        files = files[:len(meta.get("sizes", []))]   # 忽略中途中断留下的多余分片
        store = ShardStore(files, meta.get("sizes", []))
        store.max_len = int(meta.get("max_len", 0))
        return store
    return torch.load(path, weights_only=False)


def _save_samples(samples, path: str, vocab, ctx: int) -> None:
    """存样本并写词表指纹：换词表却没重建缓存时，训练侧能立刻发现。

    `samples` 是 dict（分片 meta）时只补写 vocab/kind，分片本身已落盘。
    """
    meta = {"vocab": len(vocab), "kind": getattr(vocab, "kind", "char"),
            "ctx": ctx, "n": len(samples)}
    if isinstance(samples, dict):
        mp = os.path.join(_shard_dir(path), "meta.json")
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        m["vocab"], m["kind"] = meta["vocab"], meta["kind"]
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(m, f)
        return
    torch.save(samples, path)
    with open(path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)


def _check_samples(path: str, vocab) -> None:
    sd_meta = os.path.join(_shard_dir(path), "meta.json")
    mp = sd_meta if os.path.exists(sd_meta) else path + ".meta.json"
    if not os.path.exists(mp):
        return
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    now = (len(vocab), getattr(vocab, "kind", "char"))
    if (meta.get("vocab"), meta.get("kind")) != now:
        raise ValueError(
            f"{os.path.basename(path)} 是 vocab={meta.get('vocab')}/"
            f"{meta.get('kind')} 建的，当前词表是 {now[0]}/{now[1]}："
            f"token id 与词表错位，请先 --dialogues-only 重建对话缓存")


def _build_dialogues(vocab, ctx: int, path: str, max_dialogues: int,
                     extra) -> dict:
    """建对话缓存：一律分片落盘（全量 SFT 的样本列表放不进内存）。"""
    meta = C.build_dialogues(vocab, ctx=ctx, max_dialogues=max_dialogues,
                             extra=extra, shard_dir=_shard_dir(path))
    _save_samples(meta, path, vocab, ctx)
    return meta


def _fact_weights(samples, vocab_size: int, alpha: float) -> torch.Tensor:
    """按训练缓存里目标 token 的频率给每 token 一个事实权重。

    w(t) = 1 + alpha · clip(log(p_med / p_t), 0, 2)
    —— 常见字（的/是/我）权重 1，低频事实字最高 1+2α。只在对话批上用，
    语料批保持原样，避免把语言建模目标也一起改掉。
    """
    cnt = np.zeros(vocab_size, dtype=np.float64)
    for s in samples:
        cnt += np.bincount(np.asarray(s["y"], dtype=np.int64),
                           minlength=vocab_size).astype(np.float64)
    obs = cnt[cnt > 0]
    if not len(obs):
        return torch.ones(vocab_size)
    p = (cnt + 1.0) / (cnt.sum() + vocab_size)
    p_med = float(np.median(obs / (cnt.sum() + vocab_size)))
    w = 1.0 + alpha * np.clip(np.log(p_med / p), 0.0, 2.0)
    return torch.tensor(w, dtype=torch.float32)


def prep(max_chars: int = 2_000_000, min_freq: int = 2,
         dialogues_only: bool = False, corpus_only: bool = False,
         memory: bool = False, reconstruct: bool = False,
         bpe: int = 0, ctx: int = 192, max_dialogues: int = C.MYQA_MAX,
         bpe_chars: int = 50_000_000, skip_corpus: bool = False,
         extra=None) -> None:
    os.makedirs(ART, exist_ok=True)
    p = _paths()
    if dialogues_only:
        vocab = Vocab.load(p["vocab"])
        if reconstruct:
            samples = C.build_reconstruct_dialogues(
                vocab, ctx=ctx, max_dialogues=max_dialogues)
            _save_samples(samples, p["dialogues_rec"], vocab, ctx)
            n_span = sum(int((s["gt_gate"] > 0).sum()) for s in samples)
            n_lm = sum(int(s["lm"].sum()) for s in samples)
            print(f"[prep] reconstruct dialogues={len(samples)} "
                  f"span_ratio={n_span / max(n_lm, 1):.3f} "
                  f"(vocab kept {len(vocab)}, ctx={ctx})")
            return
        if memory:
            samples = C.build_memory_dialogues(
                vocab, ctx=ctx, max_dialogues=max_dialogues)
            _save_samples(samples, p["dialogues_mem"], vocab, ctx)
            print(f"[prep] memory dialogues={len(samples)} "
                  f"(vocab kept {len(vocab)}, ctx={ctx})")
            return
        meta = _build_dialogues(vocab, ctx, p["dialogues"], max_dialogues,
                                extra)
        print(f"[prep] dialogues={meta['n']} 分片={len(meta['sizes'])} "
              f"max_len={meta['max_len']} "
              f"(vocab kept {len(vocab)}, ctx={ctx})")
        return
    if corpus_only:
        if bpe:
            print(f"[prep] 训练 BPE 词表 vocab={bpe} "
                  f"(采样 {bpe_chars / 1e6:.0f}M 字)", flush=True)
            vocab = C.train_bpe(vocab_size=bpe, out=ART, max_chars=bpe_chars)
            print(f"[prep] BPE vocab={len(vocab)}")
            return
        vocab = Vocab.load(p["vocab"])
        n = C.build_corpus(vocab, max_chars=max_chars, out=p["corpus"])
        print(f"[prep] corpus={n} tokens (vocab kept {len(vocab)})")
        return
    if bpe:
        print(f"[prep] 训练 BPE 词表 vocab={bpe} "
              f"(采样 {bpe_chars / 1e6:.0f}M 字)", flush=True)
        vocab = C.train_bpe(vocab_size=bpe, out=ART, max_chars=bpe_chars)
        print(f"[prep] BPE vocab={len(vocab)}", flush=True)
    else:
        texts: list[str] = []
        seen = 0
        mark = 50_000_000
        print(f"[prep] 读语料 {C.CORPUS_SRC}", flush=True)
        for t in C.iter_corpus(max_chars):
            texts.append(t)
            seen += len(t)
            if seen >= mark:
                print(f"[prep] 已读 {seen / 1e6:.0f}M chars", flush=True)
                mark += 50_000_000
            if seen >= max_chars:
                break
        print(f"[prep] 读对话 {C.MYQA_SRC}", flush=True)
        convs = C.load_conversations()
        extras = C.load_extra_dialogues(extra)
        if extras:
            convs = convs + extras
        texts.extend(content for turns in convs for _, content in turns)
        print(f"[prep] 建词表（{len(texts)} 段，{seen} chars）", flush=True)
        vocab = Vocab.build(texts, min_freq=min_freq)
        vocab.save(p["vocab"])
        del texts
    if not skip_corpus:
        print(f"[prep] 编码语料 -> corpus.npy", flush=True)

    if skip_corpus:                       # 训练走 --stream，不需要离线 token 流
        arr = "跳过（训练用 --stream 读原始 jsonl）"
    else:
        arr = C.build_corpus(vocab, max_chars=max_chars, out=p["corpus"])
    meta = _build_dialogues(vocab, ctx, p["dialogues"], max_dialogues,
                            extra)
    corp = arr if isinstance(arr, str) else f"{arr} tokens"
    print(f"[prep] vocab={len(vocab)} corpus={corp} "
          f"dialogues={meta['n']} 分片={len(meta['sizes'])} ctx<={ctx}")


def _cfg(vocab: Vocab, small: bool, n_intent: int, big: bool = False,
         shape: dict | None = None) -> Config:
    cfg = Config(vocab_size=len(vocab), n_intent=max(6, n_intent))
    preset = SMALL if small else (BIG if big else None)
    if preset:
        for k, v in preset.items():
            setattr(cfg, k, v)
    for k, v in (shape or {}).items():
        setattr(cfg, k, v)
    if cfg.d % cfg.n_head:
        raise ValueError(f"d={cfg.d} 不能被 n_head={cfg.n_head} 整除")
    return cfg


def _corpus_batch(arr: np.ndarray, ctx: int, bs: int):
    hi = len(arr) - ctx - 1
    starts = np.random.randint(0, hi, size=bs)
    x = np.stack([arr[s:s + ctx] for s in starts]).astype(np.int64)
    y = np.stack([arr[s + 1:s + ctx + 1] for s in starts]).astype(np.int64)
    return (torch.from_numpy(x), torch.from_numpy(y),
            torch.ones_like(torch.from_numpy(y), dtype=torch.float32),
            torch.full_like(torch.from_numpy(y), -100))


class _EpochSampler:
    """无放回按轮取样本下标：一轮内每条样本恰好出现一次，取完重洗。

    与 `random.choices`（有放回、每步独立）的区别：这里保证覆盖。
    均匀抽样下 1 轮只覆盖 63%、3 轮覆盖 95%，要全量学一遍必须无放回。
    """

    def __init__(self, n: int):
        self.n = n
        self.perm: list[int] = []
        self.pos = 0

    def next(self, k: int) -> list[int]:
        out: list[int] = []
        while len(out) < k:
            if self.pos >= len(self.perm):
                self.perm = list(range(self.n))
                random.shuffle(self.perm)
                self.pos = 0
            take = self.perm[self.pos:self.pos + (k - len(out))]
            self.pos += len(take)
            out.extend(take)
        return out


def _dialogue_batch(samples: list[dict], ctx: int, bs: int,
                    align: bool = False, pick: list[int] | None = None,
                    drop: float = 0.0):
    if pick is None:
        pick = random.choices(samples, k=bs)
    else:
        pick = [samples[j] for j in pick]
    T = min(ctx, max(len(s["x"]) for s in pick))
    x = np.zeros((bs, T), dtype=np.int64)
    y = np.zeros((bs, T), dtype=np.int64)
    m = np.zeros((bs, T), dtype=np.float32)
    r = np.full((bs, T), -100, dtype=np.int64)
    al = np.full((bs, T), -100, dtype=np.int64)
    gg = np.full((bs, T), -100.0, dtype=np.float32)
    for i, s in enumerate(pick):
        k = min(T, len(s["x"]))
        x[i, :k] = s["x"][:k]
        y[i, :k] = s["y"][:k]
        m[i, :k] = s["lm"][:k]
        r[i, :k] = s["role"][:k]
        if align:
            al[i, :k] = s["align"][:k]
            gg[i, :k] = s["gt_gate"][:k]
    if drop > 0:
        # 答案区「打洞」：只挖 lm=1（目标是助手 token）且非特殊符号的位置。
        # 目的是让局部前缀不可靠——此时降低损失的唯一路径是回看问题，
        # 从而强制问题信息作用到答案的每个位置，而不是只在开头用一次。
        hole = (m > 0) & (x >= 6) & (np.random.rand(*x.shape) < drop)
        x[hole] = UNK
    out = (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m),
           torch.from_numpy(r))
    if align:
        return (*out, torch.from_numpy(al), torch.from_numpy(gg))
    return out


def _intent_batch(rows: list[dict], ctx: int, bs: int):
    """右填充成批；`pos` 是每行问题末位的下标（意图头只读那一列）。

    不能直接用 h[:, -1]：短问题右填充后末位是 `<pad>`，读到的不是问题末尾。
    """
    pick = random.choices(rows, k=bs)
    T = min(ctx, max(len(r["ids"]) for r in pick))
    x = np.zeros((len(pick), T), dtype=np.int64)
    pos = np.zeros(len(pick), dtype=np.int64)
    for i, r in enumerate(pick):
        ids = r["ids"][:T]
        x[i, :len(ids)] = ids
        pos[i] = len(ids) - 1
    y = torch.tensor([r["label"] for r in pick], dtype=torch.long)
    return torch.from_numpy(x), y, torch.from_numpy(pos)


def _rank_batch(pairs: list[tuple[dict, dict]], ctx: int, bs: int):
    """取样 bs 组 (正, 负)，拼成 2bs 行：前一半正例、后一半负例。"""
    pick = random.sample(range(len(pairs)), k=min(bs, len(pairs)))
    rows = [r for j in pick for r in pairs[j]]
    T = min(ctx, max(len(r["x"]) for r in rows))
    x = np.zeros((len(rows), T), dtype=np.int64)
    y = np.zeros((len(rows), T), dtype=np.int64)
    m = np.zeros((len(rows), T), dtype=np.float32)
    for i, r in enumerate(rows):
        k = min(T, len(r["x"]))
        x[i, :k], y[i, :k], m[i, :k] = r["x"][:k], r["y"][:k], r["lm"][:k]
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def _step_loss(model: BrainNet, x, y, lm, role,
               intents=None, w_role=0.3, w_conf=0.1, w_intent=0.3,
               w_mem=0.1, align=None, gt_gate=None,
               token_w=None) -> tuple:
    dev = next(model.parameters()).device
    x, y, lm, role = x.to(dev), y.to(dev), lm.to(dev), role.to(dev)
    if align is not None:
        align = align.to(dev)
    if gt_gate is not None:
        gt_gate = gt_gate.to(dev)
    out = model(x)
    l_lm, _ = lm_loss(out, y, lm, x, align=align, gt_gate=gt_gate,
                      token_w=token_w)
    l_role, role_stats = role_loss(out, role)
    l_conf, conf_stats = conf_loss(out, y, lm, x)
    # 记忆辅助目标：让"记忆读出"本身可解码为下一个字，逼语义记忆真正承载信息
    # （外部事实由 retrieval 提供，这里训的是学习型语义记忆）
    l_mem, _ = lm_loss({"logits": model.lm(out["mem"])}, y, lm)
    total = l_lm + w_role * l_role + w_conf * l_conf + w_mem * l_mem
    stats = {"lm": float(l_lm), "conf": float(l_conf), "mem": float(l_mem),
             "gate": float(out["gate"].mean()),
             **conf_stats, **role_stats}
    if gt_gate is not None:
        gt = gt_gate.to(dev)
        sp, fr = gt > 0.5, gt == 0
        if sp.any():
            stats["gate_span"] = float(out["gate"][sp].mean())
        if fr.any():
            stats["gate_free"] = float(out["gate"][fr].mean())
    if intents is not None and len(intents[0]) > 0:
        xi, yi = intents
        oi = model(xi.to(dev))
        l_i, acc_i = intent_loss(oi, yi.to(dev))
        total = total + w_intent * l_i
        stats.update({"intent": float(l_i), "intent_acc": acc_i})
    return total, stats


def _save(model: BrainNet, opt, cfg: Config, step: int, path: str,
          stage: str = "", quiet: bool = False) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    # 先写临时文件再原子替换：中途被打断时旧 ckpt 仍然是完整的，
    # 否则直接写目标文件会留下半个 zip（torch.load 报 failed finding central directory）
    tmp = path + ".tmp"
    torch.save({"cfg": cfg.to_dict(), "state": state,
                "opt": opt.state_dict(), "step": step, "stage": stage}, tmp)
    os.replace(tmp, path)
    if not quiet:
        print(f"[save] {path} step={step}")


def train(stage: str = "lm", steps: int = 300, bs: int = 16, lr: float = 3e-4,
          small: bool = False, resume: bool = False, seed: int = 0,
          save_every: int = 200, big: bool = False,
          memory: bool = False, reconstruct: bool = False,
          shape: dict | None = None, corpus_ratio: float = 0.5,
          epochs: float = 0.0, stream: str | None = None,
          prefix_drop: float = 0.0, fact_weight: float = 0.0,
          rank_weight: float = 0.0, rank_pairs: int = 40000,
          intent_weight: float = 0.3) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    p = _paths()
    vocab = Vocab.load(p["vocab"])
    if stream == "auto":                       # 默认：直接读原始 jsonl
        stream = C.CORPUS_SRC
    if stream and not os.path.exists(stream):
        if os.path.exists(p["corpus"]):
            print(f"[stream] {stream} 不存在，回退离线 corpus.npy", flush=True)
            stream = None
        else:
            raise FileNotFoundError(f"在线语料不存在：{stream}")
    arr = None if stream else np.load(p["corpus"])
    key = "dialogues_rec" if reconstruct else \
        ("dialogues_mem" if memory else "dialogues")
    need_dlg = stage != "lm"                 # lm 段只用语料，不要求对话产物
    samples = _load_dialogues(p[key]) if need_dlg else []
    if need_dlg:
        _check_samples(p[key], vocab)
    # 重构训练时混入普通对话：否则模型只见过「检索轮 + 问答轮」，
    # 不带检索的 chat 变成分布外，会胡言乱语。
    # 检索记忆训练必须同时保留普通对话批：记忆样本里答案总在上下文，
    # 只喂它会饿死"自己生成"那条分支（库外退化成语料叙事体）。
    plain = _load_dialogues(p["dialogues"]) \
        if (need_dlg and (reconstruct or memory)) else []
    if len(plain):
        _check_samples(p["dialogues"], vocab)
    intents, labels = C.load_intents(vocab)
    if not intents and intent_weight > 0:
        intents, labels = C.build_intent_rows(vocab)
        if intents:
            hist = collections.Counter(r["label"] for r in intents)
            print(f"[intent] 规则标注 {len(intents)} 条 / {len(labels)} 类 "
                  + " ".join(f"{labels[k]}={v}" for k, v in sorted(hist.items())),
                  flush=True)
    ranks: list[tuple[dict, dict]] = []
    tw = None
    if fact_weight > 0 and need_dlg:
        tw = _fact_weights(samples, len(vocab), fact_weight)
        print(f"[fact] 事实字加权 α={fact_weight:g} "
              f"权重均值={float(tw.mean()):.2f} 最大={float(tw.max()):.2f}",
              flush=True)

    cfg = _cfg(vocab, small, len(labels), big, shape)
    if rank_weight > 0 and stage == "joint":
        ranks = C.build_rank_samples(vocab, ctx=cfg.ctx,
                                     max_pairs=rank_pairs)
        print(f"[rank] 真实负例 {len(ranks)} 组（同模板不同实体，λ={rank_weight:g}）",
              flush=True)
        if len(ranks) < bs:
            print("[rank] 可用负例不足一个批，本次不启用排序损失", flush=True)
            rank_weight = 0.0
    if memory and cfg.ctx < 192:
        raise ValueError("检索记忆样本按 ctx=192 构建，--memory 不能配 --small")
    if reconstruct and cfg.ctx < 192:
        raise ValueError("重构样本按 ctx=192 构建，--reconstruct 不能配 --small")
    max_len = getattr(samples, "max_len", 0) or \
        max((len(s["x"]) for s in samples), default=0)
    if max_len > cfg.ctx:
        print(f"[warn] 样本最长 {max_len} token > ctx={cfg.ctx}，训练会被截断；"
              f"请加 --ctx {max_len} 并与 prep --ctx 保持一致")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = None
    if resume and os.path.exists(p["ckpt"]):
        ck = torch.load(p["ckpt"], map_location="cpu", weights_only=False)
        # 位置编码是硬约束：绝对位置 ckpt 带 perception.pos，RoPE 没有，两者不能混用
        old_rope = bool(ck.get("cfg", {}).get("rope", False))
        if old_rope != cfg.rope:
            print(f"[resume] ckpt 位置编码={('rope' if old_rope else 'abs')}，"
                  f"按 ckpt 继续（忽略本次 --no-rope/默认值）")
            cfg.rope = old_rope
    model = BrainNet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    start = 0
    if ck is not None:
        # 只有意图头允许尺寸变化（类别数随数据变，6→7 类），其余参数必须严格匹配：
        # 静默重初始化会把"忘了 --big"变成"从头训一个残模型"。
        st = ck["state"]
        now = model.state_dict()
        diff = [k for k, v in st.items() if k in now and now[k].shape != v.shape]
        hard = [k for k in diff if not k.startswith("intent.")]
        if hard:
            raise RuntimeError(
                f"ckpt 与当前结构不匹配（{len(hard)} 个参数尺寸不同，如 {hard[0]} "
                f"{tuple(st[hard[0]].shape)} → {tuple(now[hard[0]].shape)}）："
                f"检查 --big / --d / --n-layer / --n-head")
        for k in diff:
            print(f"[resume] 意图头尺寸变化，重新初始化 {k} "
                  f"{tuple(st[k].shape)} → {tuple(now[k].shape)}")
            st.pop(k)
        missing = load_state_compat(model, st)
        if missing:
            print(f"[resume] 新参数按初始化值加载: {missing}")
        if "opt" in ck:
            try:
                og = ck["opt"]
                if diff:               # 尺寸变了的参数：优化器状态也作废，其余照常续
                    idx = {id(p): i for i, p in enumerate(model.parameters())}
                    gone = {idx[id(param)] for param in
                            (model.get_parameter(k) for k in diff)}
                    og["state"] = {k2: v2 for k2, v2 in og["state"].items()
                                   if k2 not in gone}
                opt.load_state_dict(og)
                for stt in opt.state.values():
                    for k2, v2 in stt.items():
                        if torch.is_tensor(v2):
                            stt[k2] = v2.to(device)
            except (ValueError, RuntimeError) as e:
                # 新增参数（如 copy_head）后参数组对不上：只能重新累积动量
                print(f"[resume] 优化器状态不兼容，重新开始累积: {e}")
        # ckpt 里存着旧的 lr，续训时以命令行为准（否则 --lr 形同虚设）
        for g in opt.param_groups:
            g["lr"] = lr
        start = ck.get("step", 0)
        print(f"[resume] step={start}")

    n_params = sum(q.numel() for q in model.parameters())
    print(f"[train] stage={stage} steps={steps} bs={bs} lr={lr} "
          f"d={cfg.d} L={cfg.n_layer} ctx={cfg.ctx} params={n_params/1e6:.2f}M "
          f"位置={'rope' if cfg.rope else 'abs'} "
          f"事实加权={fact_weight:g} 排序={rank_weight:g} 意图={intent_weight:g} "
          f"device={device.type}")

    model.train()
    t0 = time.time()
    running = None
    n_corpus = max(1, min(bs - 1, int(round(bs * corpus_ratio))))
    dlg_per_step = bs - n_corpus
    sampler = sampler_plain = None
    if epochs:
        if stage != "joint":
            print("[epoch] 只对 joint 阶段生效，lm 阶段按 --steps 跑")
        else:
            steps = max(1, int(math.ceil(len(samples) * epochs / dlg_per_step)))
            sampler = _EpochSampler(len(samples))
            if plain:
                sampler_plain = _EpochSampler(len(plain))
            print(f"[epoch] 样本 {len(samples)} × {epochs:g} 轮，每步取 "
                  f"{dlg_per_step} 条 → {steps} 步（无放回打乱，每轮全覆盖）")

    scorp = C.StreamCorpus(stream, vocab, cfg.ctx) if stream else None
    if scorp:
        print(f"[stream] 在线语料 {stream}：{len(scorp.anchors)} 个锚点，"
              f"不读 corpus.npy（每步现取现编）", flush=True)

    def _corp(k: int):
        return scorp.batch(k) if scorp else _corpus_batch(arr, cfg.ctx, k)

    def _dlg(lst, sampler, k, align=False):
        return _dialogue_batch(lst, cfg.ctx, k, align=align, drop=prefix_drop,
                               pick=sampler.next(k) if sampler else None)

    for i in range(1, steps + 1):
        if stage == "lm":
            x, y, m, r = _corp(bs)
            total, stats = _step_loss(model, x, y, m, r)
            stats["bpc"] = stats["lm"] / 0.6931
        else:
            half = bs - n_corpus               # 对话批条数
            if reconstruct:
                n_plain = max(1, half // 2)
                xd, yd, md, rd, ad, gd = _dlg(
                    samples, sampler, max(1, half - n_plain), align=True)
                td, sd = _step_loss(model, xd, yd, md, rd,
                                    align=ad, gt_gate=gd, token_w=tw)
                xp, yp, mp, rp = _dlg(plain, sampler_plain, n_plain)
                tp, sp = _step_loss(model, xp, yp, mp, rp, token_w=tw)
                td = td + tp
                sd["lm_plain"] = sp["lm"]
            else:
                if plain:                      # 记忆批 + 普通对话批混训
                    n_plain = max(1, half // 2)
                    xd, yd, md, rd = _dlg(
                        samples, sampler, max(1, half - n_plain))
                    td, sd = _step_loss(model, xd, yd, md, rd, token_w=tw)
                    xp, yp, mp, rp = _dlg(plain, sampler_plain, n_plain)
                    tp, sp = _step_loss(model, xp, yp, mp, rp, token_w=tw)
                    td = td + tp
                    sd["lm_plain"] = sp["lm"]
                else:
                    xd, yd, md, rd = _dlg(samples, sampler, half)
                    td, sd = _step_loss(model, xd, yd, md, rd, token_w=tw)
            xc, yc, mc, rc = _corp(bs - half)
            tc, sc = _step_loss(model, xc, yc, mc, rc)
            total = td + tc
            # 角色/置信只取对话批：语料批没有角色标签、置信口径也不同，
            # 之前把两批平均会把 role_acc 稀释一半。
            stats = dict(sd)
            lm_parts = [sd["lm"], sc["lm"]]
            if "lm_plain" in sd:
                lm_parts.append(sd["lm_plain"])
            stats["lm"] = sum(lm_parts) / len(lm_parts)
            stats["lm_dlg"] = sd["lm"]
            stats["lm_corpus"] = sc["lm"]
            stats["bpc"] = stats["lm"] / 0.6931
            if rank_weight > 0 and ranks:
                xr, yr, mr = _rank_batch(ranks, cfg.ctx, max(2, bs // 2))
                l_rank, rs = rank_loss(model(xr.to(device)), yr.to(device),
                                       mr.to(device))
                total = total + rank_weight * l_rank
                stats.update({"rank": float(l_rank), **rs})
            if intents:
                xi, yi, pi = _intent_batch(intents, cfg.ctx, max(4, bs // 4))
                li, ai = intent_loss(model(xi.to(device)), yi.to(device),
                                     pi.to(device))
                total = total + intent_weight * li
                stats.update({"intent": float(li), "intent_acc": ai})

        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running = stats if running is None else \
            {k: running[k] * 0.9 + stats.get(k, 0.0) * 0.1 for k in running}
        if i % 10 == 0 or i == steps:
            msg = " ".join(f"{k}={v:.3f}" for k, v in running.items())
            print(f"[{i:04d}/{steps}] {msg} ({time.time() - t0:.0f}s)")
            with open(p["metrics"], "a", encoding="utf-8") as f:
                f.write(json.dumps({"stage": stage, "step": start + i,
                                    "d": cfg.d, "L": cfg.n_layer,
                                    **{k: round(float(v), 4) for k, v in running.items()}},
                                   ensure_ascii=False) + "\n")
        if i % save_every == 0 or i == steps:
            _save(model, opt, cfg, start + i, p["ckpt"], stage=stage,
                  quiet=(i != steps))
