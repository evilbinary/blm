# -*- coding: utf-8 -*-
"""blm 评估：未见问法采样，看是真接话还是背原句。

`--memory` 时先检索外部库，把 top1 答案拼成前一轮再生成，并分两组报告：
库内问题（验证"检索→落地"机制）与库外问题（看是否诚实失败）。
"""
from __future__ import annotations

import os
import random
from difflib import SequenceMatcher

import torch

from .. import corpus as C
from ..vocab import A, BOS, U
from .sample import (build_retrieval, ckpt_path, load_memory_pairs, load_model, reply,
                     retrieval_prefix)

PROMPTS = [
    "你是谁",
    "今天心情不好",
    "讲个笑话",
    "明天会下雨吗",
    "帮我写一首诗",
    "人生的意义是什么",
    "张伟住在哪",
    "谢谢你",
]


def run(max_new: int = 60, temp: float = 0.8, ckpt: str | None = None,
        memory: bool = False, n_mem: int = 6) -> None:
    model, vocab = load_model(ckpt)
    path = ckpt_path(ckpt)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    print(f"[eval] ckpt={path} step={ck.get('step')} stage={ck.get('stage') or '未知'} "
          f"mode={'memory' if memory else 'plain'}")
    if ck.get("stage") not in ("joint",):
        print("[warn] 该 ckpt 没经过 joint 对话训练，下面只是语料续写，不代表对话能力")

    if memory:
        pairs = load_memory_pairs()
        mem = build_retrieval(pairs)
        lib = random.Random(0).sample(pairs, min(n_mem, len(pairs)))
        print("== 库内问题（验证外部事实记忆→落地） ==")
        exact = 0
        for q, gold in lib:
            prefix, ret = retrieval_prefix(vocab, mem, q)
            new, conf = reply(model, vocab,
                              [BOS, *prefix, U, *vocab.encode(q), A],
                              max_new, temp)
            out = vocab.decode(new).strip()
            gold = gold.strip()
            exact += int(out == gold)
            print(f"问: {q}")
            print(f"记: {ret}")
            print(f"它: {out}")
            print(f"答: {gold}")
            print(f"    (置信={conf:.2f}, 逐字={out == gold})")
        print(f"[eval] 库内逐字命中 {exact}/{len(lib)}")
        print("== 库外问题（诚实失败） ==")
        for q in PROMPTS:
            prefix, ret = retrieval_prefix(vocab, mem, q)
            new, conf = reply(model, vocab,
                              [BOS, *prefix, U, *vocab.encode(q), A],
                              max_new, temp)
            print(f"你: {q}")
            print(f"记: {ret if ret else '无命中'}")
            print(f"它: {vocab.decode(new)}")
            print(f"    (置信={conf:.2f})")
        return

    for q in PROMPTS:
        new, conf = reply(model, vocab, [BOS, U, *vocab.encode(q), A], max_new, temp)
        print(f"你: {q}")
        print(f"它: {vocab.decode(new)}")
        print(f"    (置信={conf:.2f})")


def _norm(s: str) -> str:
    """只保留字母数字与汉字，去掉标点空白，避免格式差异影响比对。"""
    return "".join(ch for ch in s if ch.isalnum())


def _dice(a: str, b: str) -> float:
    """字符 bigram Dice 系数：衡量“说的是不是同一件事”。"""
    def bg(s: str) -> set[str]:
        return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())

    A, B = bg(a), bg(b)
    if not A or not B:
        return 0.0
    return 2 * len(A & B) / (len(A) + len(B))


def _cover(gold: str, out: str) -> float:
    """答案被输出覆盖的比例：回答里到底抄到了多少原有内容。"""
    if not gold:
        return 0.0
    m = SequenceMatcher(None, gold, out, autojunk=False)
    return sum(b.size for b in m.get_matching_blocks()) / len(gold)


def _zh_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff") / len(s)


def _is_repeat(s: str) -> bool:
    """单字占比 > 0.5 视为复读（"哈哈哈哈"/"雪雪雪雪"）。"""
    if len(s) < 4:
        return False
    return max(s.count(ch) for ch in set(s)) / len(s) > 0.5


def pairs_run(pairs_path: str, n: int = 200, max_new: int = 60,
              temp: float = 0.6, ckpt: str | None = None,
              memory: bool = False, seed: int = 0) -> None:
    """在真实问答对上评估，输出可对比的五项指标。

    只用真实数据（`question/answer` 或 SFT 的 user→assistant 相邻轮），
    建议传一份**未参与训练**的 held-out 文件，否则分数会被记忆抬高。
    """
    model, vocab = load_model(ckpt)
    path = ckpt_path(ckpt)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pairs = C.load_qa_pairs(pairs_path, max_dialogues=0)
    if not pairs:
        print(f"[eval] {pairs_path} 里没有可用的问答对")
        return
    pick = random.Random(seed).sample(pairs, min(n, len(pairs)))
    mem = build_retrieval(pairs) if memory else None
    print(f"[eval] ckpt={path} step={ck.get('step')} stage={ck.get('stage') or '未知'} "
          f"pairs={pairs_path} n={len(pick)} mode={'memory' if memory else 'plain'}")

    rows = []
    for q, gold in pick:
        prefix = retrieval_prefix(vocab, mem, q)[0] if mem is not None else []
        new, conf = reply(model, vocab, [BOS, *prefix, U, *vocab.encode(q), A],
                          max_new, temp)
        out = vocab.decode(new).strip()
        g, o = _norm(gold), _norm(out)
        rows.append({"q": q, "gold": gold, "out": out, "conf": conf,
                     "dice": _dice(g, o), "cover": _cover(g, o),
                     "empty": not out, "zh": _zh_ratio(out),
                     "repeat": _is_repeat(out), "length": len(out)})

    k = len(rows)
    print(f"[eval] 相关(dice≥0.15) {sum(r['dice'] >= 0.15 for r in rows) / k:.1%}"
          f"  内容命中(覆盖≥0.5) {sum(r['cover'] >= 0.5 for r in rows) / k:.1%}"
          f"  空回复 {sum(r['empty'] for r in rows) / k:.1%}"
          f"  复读 {sum(r['repeat'] for r in rows) / k:.1%}"
          f"  中文占比 {sum(r['zh'] for r in rows) / k:.1%}"
          f"  平均长度 {sum(r['length'] for r in rows) / k:.1f} 字"
          f"  平均置信 {sum(r['conf'] for r in rows) / k:.2f}")
    for r in rows[:3]:
        print(f"问: {r['q'][:40]}")
        print(f"它: {r['out'][:80]}")
        print(f"答: {r['gold'][:80]}")
        print(f"    (dice={r['dice']:.2f} 覆盖={r['cover']:.2f} 置信={r['conf']:.2f})")
