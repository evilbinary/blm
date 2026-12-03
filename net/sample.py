# -*- coding: utf-8 -*-
"""blm 采样与对话：加载训练产物，按 <u>...<a> 格式续写。"""
from __future__ import annotations

import os
import time

import torch

from .. import corpus as C
from ..vocab import A, BOS, EOS, PAD, U, UNK, Vocab
from .brain import BrainNet, Config, load_state_compat
from .retrieval import RetrievalMemory

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = (os.environ.get("BLM_ARTIFACTS") or os.environ.get("E7_ARTIFACTS")
       or os.path.join(HERE, "artifacts"))
# 检索命中时的采样温度上限：上下文里已经给出标准答案，温度越高越容易回到
# "省份先验"这类训练分布（实测 temp 0.5 仍会输出"济东省"）。
RETRIEVAL_TEMP = 0.2


def load_memory_pairs() -> list[tuple[str, str]]:
    """外部记忆库的 (question, answer)：默认全量，`BLM_MEM_MAX` 可限量。

    限额（如 5 万）会把 82% 的事实随机丢出索引，出现"数据里有、检索无命中"
    （问「济南是哪个省的？」返回空，因为 `济南` 这个 bigram 根本不在库里）。
    全量 25.5 万条约 1.1GB 内存、建索引 4–5s，只在 `--memory` 时构建。
    """
    n = int(os.environ.get("BLM_MEM_MAX") or 0)
    return C.load_qa_pairs(max_dialogues=n)


def build_retrieval(pairs: list[tuple[str, str]] | None = None,
                    max_answer: int = 60) -> RetrievalMemory:
    return RetrievalMemory(pairs if pairs is not None else load_memory_pairs(),
                           max_answer=max_answer)


def retrieval_prefix(vocab: Vocab, mem: RetrievalMemory, query: str,
                     k: int = 1, min_cover: float | None = None
                     ) -> tuple[list[int], str | None]:
    """推理时的记忆轮：`<u>问<a>检索答案<eos>`，拼在真正问答之前。

    `min_cover` 是检索覆盖率阈值（None 用检索器默认值）：低于它的候选视为
    "无命中"——宁可退回普通对话，也不要把无关条目塞进上下文让模型照着改写。
    """
    hits = mem.search(query, k=k) if min_cover is None else \
        mem.search(query, k=k, min_cover=min_cover)
    if not hits:
        return [], None
    ret = hits[0][1]
    return [U, *vocab.encode(query), A, *vocab.encode(ret), EOS], ret


def ckpt_path(path: str | None = None) -> str:
    return path or os.path.join(ART, "ckpt.pt")


def load_model(path: str | None = None) -> tuple[BrainNet, Vocab]:
    path = ckpt_path(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"没有训练产物: {path}，先跑 train")
    vocab = Vocab.load(os.path.join(ART, "vocab.json"))
    ck = torch.load(path, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BrainNet(Config.from_dict(ck["cfg"])).to(device)
    load_state_compat(model, ck["state"])
    model.stage = ck.get("stage", "")
    model.eval()
    return model, vocab


def stream_reply(model: BrainNet, vocab: Vocab, history: list[int],
                 max_new: int = 80, temp: float = 0.8, top_k: int = 40,
                 top_p: float = 0.9, rep_penalty: float = 1.3,
                 no_repeat: int = 3, min_new: int = 2,
                 monotonic: bool = True, stop_when_done: bool = False,
                 no_repeat_scope: str = "all"):
    """逐 token 生成：yield 新 token，结束时 return 整句平均置信。

    置信取整句已生成 token 的平均（不再是最后位置那一次读数）：
    同题不同采样路径会落在不同结尾，单点读数噪声大；平均更能代表整句可信度。
    与 reply 共用同一套采样逻辑；chat 直接消费它做流式打印。
    含重复惩罚 + no-repeat n-gram + nucleus，抑制"嘻嘻嘻""雪雪雪"式复读。
    `min_new` 之后才允许生成 EOS，挡住"第一步就收尾"的空回复。

    复制游标（`monotonic`）：指针每步只能落在"上次抄到的位置之后"，防止
    content-based copy 的自相似打转（抄一遍→query 与刚抄内容相似→再抄一遍）。
    `stop_when_done`：可抄区被游标走完时立即收尾，避免"抄完不停、重复同一句"。
    """
    with torch.no_grad():
        ids = list(history)[-model.cfg.ctx:]
        base = len(ids)                  # 历史长度：之后的才是本轮生成
        dev = next(model.parameters()).device
        conf = 0.0
        confs: list[float] = []          # 每个已生成 token 的置信，末尾取平均
        gate = 0.0
        n_gen = 0
        cursor = -1                      # 复制游标：已抄到的源位置（绝对下标）
        for _ in range(max_new):
            x = torch.tensor([ids[-model.cfg.ctx:]], dtype=torch.long, device=dev)
            res = model(x)
            conf = float(res["conf"][0, -1])
            gate = float(res["gate"][0, -1])
            logits = res["logits"][0, -1].clone()
            # 只有 EOS 能作为终止；其余特殊 token 一律屏蔽，
            # 否则模型偶尔会吐 <u>/<a>/<unk>，解码后表现为空回复
            for t in (PAD, UNK, BOS, U, A):
                logits[t] = float("-inf")
            if n_gen < min_new:
                logits[EOS] = float("-inf")
            # 重复惩罚只看"本轮生成"：历史里必然有旧 <eos>/旧问句，
            # 算进去会压低 EOS（越聊越长）并惩罚掉用户刚说过的关键词。
            gen_ids = ids[base:]
            if rep_penalty and rep_penalty != 1.0:
                for t in set(gen_ids):
                    logits[t] = logits[t] / rep_penalty if logits[t] > 0 \
                        else logits[t] * rep_penalty
            # 禁重复默认扫**全序列**：它防的是"整段复读"，跨轮重复同样是循环。
            # 但检索模式下上下文里本来就有标准答案，全序列扫描会把"照抄答案"
            # 判成重复（"济南是山东省的"里的 `济南是` 已在上下文出现两次），
            # 于是把答案字全部屏蔽、输出跑偏。此时传 scope="gen" 只扫生成区。
            if no_repeat and len(ids) >= no_repeat:
                prefix = tuple(ids[-(no_repeat - 1):])
                start = base if no_repeat_scope == "gen" else 0
                for i in range(start, len(ids) - no_repeat + 1):
                    if tuple(ids[i:i + no_repeat - 1]) == prefix:
                        logits[ids[i + no_repeat - 1]] = float("-inf")
            logits = logits / max(temp, 1e-3)
            probs = torch.softmax(logits, -1)
            attn = None
            exhausted = False
            if gate > 1e-4:               # 复制门控：混合指针分布
                attn = res["copy_attn"][0, -1].clone()
                if monotonic and cursor >= 0:
                    attn[:cursor + 1] = 0.0       # 指针只能前移，禁止回头重抄
                left = float(attn.sum())
                if left <= 1e-8:
                    exhausted = True              # 可抄区已走完
                    gate = 0.0
                    attn = None
                else:
                    attn = attn / left
            if exhausted and stop_when_done and n_gen >= min_new:
                return _conf_stat(confs, conf)    # 抄完即止
            if attn is not None:
                pcopy = torch.zeros_like(probs)
                pcopy.scatter_add_(0, x[0], attn)
                # 指针不该吐特殊 token（否则会混进 <bos>/<u>，解码成空回复）；
                # 但 EOS 必须留着——检索段以 <eos> 结尾，指针落到它就是"抄完了"，
                # 训练时 hit 一直在教这件事，屏蔽掉等于废掉学到的停止信号。
                for t in (PAD, UNK, BOS, U, A):
                    pcopy[t] = 0.0
                if n_gen < min_new:
                    pcopy[EOS] = 0.0        # 只挡"一开口就收尾"，不做别的防御
                probs = gate * pcopy + (1.0 - gate) * probs
            fallback = probs.clone()      # 过滤前的分布，用于兜底
            if top_k:
                v, idx = torch.topk(probs, min(top_k, probs.numel()))
                keep = torch.zeros_like(probs)
                keep[idx] = 1.0
                probs = probs * keep
            if top_p and 0 < top_p < 1:
                sp, si = torch.sort(probs, descending=True)
                sp[torch.cumsum(sp, 0) - sp > top_p] = 0.0
                probs = torch.zeros_like(probs)
                probs[si] = sp
            total = probs.sum()
            if not torch.isfinite(total) or total <= 0:
                # top_k/top_p/no_repeat 极端情况会把候选全禁掉，回退到过滤前分布
                probs, total = fallback, fallback.sum()
                if not torch.isfinite(total) or total <= 0:
                    # 仍然非法（全 -inf）：退到"非特殊 token 均匀"做最后兜底
                    probs = torch.ones_like(probs)
                    for t in (PAD, UNK, BOS, EOS, U, A):
                        probs[t] = 0.0
                    total = probs.sum()
            probs = probs / total.clamp_min(1e-9)
            tok = int(torch.multinomial(probs, 1))
            if attn is not None and gate > 0.2:
                # 游标前移：跟随指针峰值位置（已屏蔽 ≤cursor，所以只会向前）
                cursor = max(cursor, int(torch.argmax(attn)))
            if tok == EOS:
                return _conf_stat(confs, conf)
            ids.append(tok)
            n_gen += 1
            confs.append(conf)
            yield tok
        return _conf_stat(confs, 0.0)


def _conf_stat(confs: list[float], fallback: float) -> tuple[float, float]:
    """整句置信：(平均, 最小值)。平均用于展示，min 用于拒答判定。"""
    if not confs:
        return fallback, fallback
    return sum(confs) / len(confs), min(confs)


@torch.no_grad()
def reply(model: BrainNet, vocab: Vocab, history: list[int],
          max_new: int = 80, temp: float = 0.8, top_k: int = 40,
          top_p: float = 0.9, rep_penalty: float = 1.3,
          no_repeat: int = 3, min_new: int = 2,
          no_repeat_scope: str = "all"
          ) -> tuple[list[int], float, float]:
    """history 已包含 <u>问题<a>；返回 (新 token, 整句平均置信, 最小置信)。"""
    out: list[int] = []
    conf, cmin = 0.0, 0.0
    gen = stream_reply(model, vocab, history, max_new, temp, top_k,
                       top_p, rep_penalty, no_repeat, min_new,
                       no_repeat_scope=no_repeat_scope)
    while True:
        try:
            out.append(next(gen))
        except StopIteration as e:
            conf, cmin = e.value or (0.0, 0.0)
            break
    return out, conf, cmin


REFUSE_TEXT = "我不确定这个问题的答案；换个问法，或补充更多信息可能更好。"


def _gen_once(model: BrainNet, vocab: Vocab, history: list[int],
              max_new: int, temp: float, top_k: int, top_p: float,
              rep_penalty: float, no_repeat: int,
              stream: bool = True, repeat_stop: int = 8,
              no_repeat_scope: str = "all"
              ) -> tuple[list[int], float, float, float, float]:
    """生成一轮回答：返回 (tokens, 平均置信, 最小置信, 首字耗时, 总耗时)。

    全局只保留这一份生成实现。`stream=True` 边生成边打印（正常对话）；
    `stream=False` 先攒完再打印（拒答要先看完整句置信才能决定怎么说）。

    `repeat_stop>0` 时做**文本级**重复检测：一旦末尾 N 个字符在前面出现过，
    就丢弃该 token 并停止。token 级的 `no_repeat` 挡不住"把上一句原样再抄一遍"
    （同一段文字在生成时的切词和 encode 时可能不同），字符级可以。
    """
    new: list[int] = []
    printed = 0
    conf, cmin = 0.0, 0.0
    t0 = time.perf_counter()
    t_first = 0.0
    gen = stream_reply(model, vocab, history, max_new, temp, top_k,
                       top_p, rep_penalty, no_repeat,
                       no_repeat_scope=no_repeat_scope)
    while True:
        try:
            tok = next(gen)
        except StopIteration as e:
            conf, cmin = e.value or (0.0, 0.0)
            break
        if not new:
            t_first = time.perf_counter() - t0
        new.append(tok)
        text = vocab.decode(new)
        if text.endswith("\ufffd"):
            text = text[:-1]
        if repeat_stop and len(text) >= repeat_stop * 2:
            tail = text[-repeat_stop:]
            if tail in text[:-repeat_stop]:     # 抄完/循环：停在重复开始前
                new.pop()
                break
        if stream:
            # BPE 单 token 可能是半个 UTF-8 字符：整体解码再去掉末尾未完成的
            # 替换符，只打印新增部分，避免出现 �
            if len(text) > printed:
                print(text[printed:], end="", flush=True)
                printed = len(text)
    return new, conf, cmin, t_first, time.perf_counter() - t0


def chat(temp: float = 0.8, max_new: int = 80, ckpt: str | None = None,
         top_k: int = 40, top_p: float = 0.9, rep_penalty: float = 1.3,
         no_repeat: int = 3, memory: bool = False,
         multi_turn: bool = False, refuse: float = 0.0,
         repeat_stop: int = 8) -> None:
    model, vocab = load_model(ckpt)
    vpath = os.path.join(ART, "vocab.json")
    print(f"[blm] ckpt={ckpt_path(ckpt)}")
    print(f"[blm] vocab={vpath} ({len(vocab)} tokens, {getattr(vocab, 'kind', 'char')})")
    mem = build_retrieval() if memory else None
    print(f"[blm] 功能链对话 | d={model.cfg.d} L={model.cfg.n_layer} "
          f"ctx={model.cfg.ctx} | 位置={'rope' if model.cfg.rope else 'abs'} | 阶段={model.stage or '未知'} | "
          f"记忆={'检索' if memory else '槽位'} | "
          f"轮次={'多轮' if (multi_turn and not memory) else '单轮'} | q 退出")
    if getattr(model, "stage", "") not in ("joint",):
        print("[warn] 该 ckpt 没经过 joint 对话训练，输出会是语料续写"
              "（HTML/代码/说明文模板）；先跑 train --stage joint 再来 chat")
    if memory and multi_turn:
        print("[warn] --memory 下每轮都会重置历史，--multi-turn 不生效")
    history: list[int] = [BOS]
    while True:
        try:
            line = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line in ("q", "quit", "exit"):
            break
        if not line:
            continue
        ret = ""
        if mem is not None:
            prefix, ret = retrieval_prefix(vocab, mem, line)
            history = [BOS, *prefix]          # 检索模式下每轮重置，对齐训练分布
            print(f"    (检索: {ret if ret else '无命中'})")
        elif not multi_turn:
            history = [BOS]                   # 默认单轮：训练样本 99.8% 是单轮
        history += [U, *vocab.encode(line), A]
        hit = mem is not None and bool(ret)
        # 检索命中 = 标准答案已在上下文：压温度让分布跟着上下文走，而不是采样到先验
        t_use = min(temp, RETRIEVAL_TEMP) if hit else temp
        if hit and t_use != temp:
            print(f"    (检索命中→压温 {temp:g}→{t_use:g})")
        need_check = refuse > 0 and not hit    # 有检索命中时答案是抄来的，不该拒答
        if not need_check:
            print("它: ", end="", flush=True)
        new, conf, cmin, t_first, dt = _gen_once(
            model, vocab, history, max_new, t_use, top_k, top_p,
            rep_penalty, no_repeat, stream=not need_check,
            repeat_stop=repeat_stop,
            no_repeat_scope="gen" if mem is not None else "all")
        if need_check and cmin < refuse:
            # 阈值用 min 而非平均——min 反映最没把握的那一步，区分度更好
            print(f"它: {REFUSE_TEXT}")
            print(f"    (拒答 min={cmin:.2f} < {refuse:.2f}；"
                  f"模型原本想答「{vocab.decode(new)[:20]}」)")
            shown = [*vocab.encode(REFUSE_TEXT), EOS]
        else:
            if need_check:
                print(f"它: {vocab.decode(new)}")
            else:
                print()                        # 流式输出已打印正文，这里换行
            n = len(new)
            speed = n / max(dt, 1e-9)
            ms = dt / max(n, 1) * 1000
            print(f"    (整句置信={conf:.2f}(min {cmin:.2f}), tokens={n}, {dt:.2f}s, "
                  f"{speed:.1f} tok/s, {ms:.0f} ms/token, 首字={t_first:.2f}s)")
            shown = [*new, EOS]
        if multi_turn:
            history += shown                   # 写回"用户实际看到的那句"
            history = history[C.tail_at_turn(history, model.cfg.ctx):]
