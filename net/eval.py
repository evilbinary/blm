# -*- coding: utf-8 -*-
"""blm 评估：未见问法采样，看是真接话还是背原句。

`--memory` 时先检索外部库，把 top1 答案拼成前一轮再生成，并分两组报告：
库内问题（验证"检索→落地"机制）与库外问题（看是否诚实失败）。
"""
from __future__ import annotations

import os
import random
from collections import Counter
from difflib import SequenceMatcher

import torch

from .. import corpus as C
from ..vocab import A, BOS, EOS, U
from .sample import (RETRIEVAL_TEMP, build_retrieval, ckpt_path,
                     load_memory_pairs, load_model, reply, retrieval_prefix)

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
        memory: bool = False, n_mem: int = 6, top_k: int = 40,
        rep_penalty: float = 1.3, no_repeat: int = 3) -> None:
    model, vocab = load_model(ckpt)
    path = ckpt_path(ckpt)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    print(f"[eval] ckpt={path} step={ck.get('step')} stage={ck.get('stage') or '未知'} "
          f"位置={'rope' if model.cfg.rope else 'abs'} "
          f"mode={'memory' if memory else 'plain'} "
          f"decode={_decode_desc(temp, top_k, rep_penalty, no_repeat)}")
    if ck.get("stage") not in ("joint",):
        print("[warn] 该 ckpt 没经过 joint 对话训练，下面只是语料续写，不代表对话能力")

    if memory:
        pairs = load_memory_pairs()
        mem = build_retrieval(pairs)
        lib = random.Random(0).sample(pairs, min(n_mem, len(pairs)))
        print("== 库内问题（验证外部事实记忆→落地） ==")
        hit_ret = covered = 0
        for q, gold in lib:
            prefix, ret = retrieval_prefix(vocab, mem, q)
            new, conf, cmin = reply(model, vocab,
                                    [BOS, *prefix, U, *vocab.encode(q), A],
                                    max_new, temp, top_k, 0.9, rep_penalty,
                                    no_repeat)
            out = vocab.decode(new).strip()
            gold = gold.strip()
            r_gold, r_ret = _norm(gold), _norm(ret or "")
            ok_ret = bool(r_ret) and (r_ret == r_gold or r_gold[:20] in r_ret)
            cov = _cover(r_gold, _norm(_strip_boiler(out)))
            hit_ret += int(ok_ret)
            covered += int(cov >= 0.7)
            print(f"问: {q}")
            print(f"记: {ret or '无命中'}")
            print(f"它: {out}")
            print(f"答: {gold}")
            print(f"    (置信={conf:.2f}(min {cmin:.2f}), 检索对={ok_ret}, "
                  f"内容覆盖={cov:.2f})")
        print(f"[eval] 库内 检索命中 {hit_ret}/{len(lib)}  "
              f"内容覆盖(≥0.7) {covered}/{len(lib)}")
        print("== 库外问题（诚实失败） ==")
        for q in PROMPTS:
            prefix, ret = retrieval_prefix(vocab, mem, q)
            new, conf, cmin = reply(model, vocab,
                              [BOS, *prefix, U, *vocab.encode(q), A],
                              max_new, temp, top_k, 0.9, rep_penalty, no_repeat)
            print(f"你: {q}")
            print(f"记: {ret if ret else '无命中'}")
            print(f"它: {vocab.decode(new)}")
            print(f"    (置信={conf:.2f}(min {cmin:.2f}))")
        return

    for q in PROMPTS:
        new, conf, cmin = reply(model, vocab, [BOS, U, *vocab.encode(q), A],
                                max_new, temp, top_k, 0.9, rep_penalty,
                                no_repeat)
        print(f"你: {q}")
        print(f"它: {vocab.decode(new)}")
        print(f"    (置信={conf:.2f}(min {cmin:.2f}))")


def _decode_desc(temp: float, top_k: int, rep_penalty: float,
                 no_repeat: int) -> str:
    """把解码参数打在一行里：复述/记忆类结论必须能看出是不是贪心。"""
    greedy = temp <= 0.02 and top_k == 1 and rep_penalty == 1.0 and no_repeat == 0
    return (f"{'greedy' if greedy else 'sample'} temp={temp:g} top_k={top_k} "
            f"rep={rep_penalty:g} no_repeat={no_repeat}")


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


# 套话前缀：中文 SFT 数据里大量回答以它们开头，直接算重合会把"相关度"顶虚
# （"好的，我可以…"这类句子本身就能带来 0.2+ 的 bigram 重合）。
BOILER = ("好的", "当然可以", "当然", "没问题", "以下是", "以下", "我很乐意",
          "非常乐意", "很高兴", "乐意", "首先", "那么", "总之", "总结一下",
          "简单来说", "希望", "让我们", "我来", "为您", "根据您")
_PUNCT = "，。！？、：；,.!?:; \t\n\r—-~…\"'“”‘’()（）[]【】"


def _strip_boiler(s: str) -> str:
    """剥掉开头的礼貌套话与标点，只留下"实际内容"，最多两轮。"""
    s = s.strip()
    for _ in range(2):
        before = s
        s = s.lstrip(_PUNCT)
        for p in BOILER:
            if s.startswith(p) and len(s) > len(p) + 2:
                s = s[len(p):]
                break
        if s == before:
            break
    return s


# 事实字：答案里真正承载信息的字（专名、数字、名词），虚词/标点先剔掉再比。
# 不用外部 NER：固定的高频虚词表足够，且口径可复现。
_FUNC = set("的了是在我你他她它们这那就都也很与和及或而把被对从到等有个上下来去说做"
            "吗呢啊吧呀哦嗯什么怎样为因所如果但还又再些能会要可以没不之其于以为"
            "一二者过并却则因此所以然后而且或者以及对于关于通过进行以及")


def _fact_chars(s: str) -> list[str]:
    """从答案里抽出"事实字"：去掉标点、空白与高频虚词。"""
    return [c for c in _norm(s) if c not in _FUNC]


def _fact_recall(gold: str, out: str) -> float:
    """事实召回：gold 的事实字有多少比例出现在输出里（按多重集）。"""
    g = _fact_chars(gold)
    if not g:
        return 0.0
    pool = Counter(_fact_chars(out))
    hit = 0
    for c in g:
        if pool[c] > 0:
            pool[c] -= 1
            hit += 1
    return hit / len(g)


def pairs_run(pairs_path: str, n: int = 200, max_new: int = 60,
              temp: float = 0.6, ckpt: str | None = None,
              memory: bool = False, seed: int = 0, top_k: int = 40,
              rep_penalty: float = 1.3, no_repeat: int = 3,
              turns: int = 1) -> None:
    """在真实问答对上评估，输出可对比的五项指标。

    只用真实数据（`question/answer` 或 SFT 的 user→assistant 相邻轮），
    建议传一份**未参与训练**的 held-out 文件，否则分数会被记忆抬高。
    相关度与覆盖率都在剥掉开头套话后计算，避免"好的/当然"这类公共前缀虚高。

    另外：`--greedy` 时（temp≈0 / top_k=1 / 关重复惩罚）测的是**记忆下限**；
    默认采样配置会主动打散逐字复述，两套数字不能混着比。
    """
    model, vocab = load_model(ckpt)
    path = ckpt_path(ckpt)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pairs = C.load_qa_pairs(pairs_path, max_dialogues=0)
    if not pairs:
        print(f"[eval] {pairs_path} 里没有可用的问答对")
        return
    pick = random.Random(seed).sample(range(len(pairs)),
                                      min(n, len(pairs)))
    mem = build_retrieval(pairs) if memory else None
    print(f"[eval] ckpt={path} step={ck.get('step')} stage={ck.get('stage') or '未知'} "
          f"pairs={pairs_path} n={len(pick)} mode={'memory' if memory else 'plain'} "
          f"turns={turns} "
          f"decode={_decode_desc(temp, top_k, rep_penalty, no_repeat)}")

    rows = []
    for i in pick:
        q, gold = pairs[i]
        hist: list[int] = []
        if turns > 1:
            # 用文件里紧邻的前 turns-1 组问答拼历史（文件是平铺的，历史为合成上下文，
            # 只用于检验"带历史提问"是否比单轮更容易跑偏，不代表真实会话）
            for j in range(max(0, i - (turns - 1)), i):
                qj, aj = pairs[j]
                hist += [U, *vocab.encode(qj), A, *vocab.encode(aj), EOS]
        prefix = retrieval_prefix(vocab, mem, q)[0] if mem is not None else []
        ids = [BOS, *prefix, *hist, U, *vocab.encode(q), A]
        ids = ids[C.tail_at_turn(ids, model.cfg.ctx):]
        # 有检索命中时与 chat 同口径压温：答案已在上下文，不该被采样打散
        new, conf, cmin = reply(model, vocab, ids,
                                max_new, min(temp, RETRIEVAL_TEMP) if prefix else temp,
                                top_k, 0.9, rep_penalty, no_repeat)
        out = vocab.decode(new).strip()
        g = _norm(_strip_boiler(gold))
        o = _norm(_strip_boiler(out))
        rows.append({"q": q, "gold": gold, "out": out, "conf": conf,
                     "cmin": cmin,
                     "dice": _dice(g, o), "cover": _cover(g, o),
                     "fact": _fact_recall(gold, out),
                     "empty": not out, "zh": _zh_ratio(out),
                     "repeat": _is_repeat(out), "length": len(out)})

    k = len(rows)
    print(f"[eval] 相关(dice≥0.15) {sum(r['dice'] >= 0.15 for r in rows) / k:.1%}"
          f"  内容命中(覆盖≥0.5) {sum(r['cover'] >= 0.5 for r in rows) / k:.1%}"
          f"  事实命中(召回≥0.8) {sum(r['fact'] >= 0.8 for r in rows) / k:.1%}"
          f"  事实召回 {sum(r['fact'] for r in rows) / k:.2f}"
          f"  空回复 {sum(r['empty'] for r in rows) / k:.1%}"
          f"  复读 {sum(r['repeat'] for r in rows) / k:.1%}"
          f"  中文占比 {sum(r['zh'] for r in rows) / k:.1%}"
          f"  平均长度 {sum(r['length'] for r in rows) / k:.1f} 字"
          f"  平均置信 {sum(r['conf'] for r in rows) / k:.2f}")
    for r in rows[:3]:
        print(f"问: {r['q'][:40]}")
        print(f"它: {r['out'][:80]}")
        print(f"答: {r['gold'][:80]}")
        print(f"    (dice={r['dice']:.2f} 覆盖={r['cover']:.2f} "
              f"事实={r['fact']:.2f} 置信={r['conf']:.2f}(min {r['cmin']:.2f}))")
