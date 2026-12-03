# -*- coding: utf-8 -*-
"""blm 数据管线：语料字符流 + 对话样本。"""
from __future__ import annotations

import collections
import difflib
import gzip
import itertools
import json
import os
import random
import re
import zlib

import numpy as np
import torch

from .vocab import A, BOS, EOS, U, Vocab

# 路径可用环境变量覆盖（换机器时不用改代码）：BLM_CORPUS / BLM_DIALOGUE / BLM_MYQA
# 兼容旧名 E7_*，避免已有环境变量文件失效后静默读到默认路径。
def _env(name: str, default: str) -> str:
    return os.environ.get(f"BLM_{name}") or os.environ.get(f"E7_{name}") or default


CORPUS_SRC = _env("CORPUS", r"blm\data\pretrain_t2t_mini.jsonl")
# 纯文本语料的扩展名（按空行切段，而不是按 JSON 行）
PLAIN_EXT = (".txt", ".text", ".md")
DIALOGUE_SRC = _env("DIALOGUE", r"blm\yuki_ruozhiba_1.5k.jsonl")
HERE = os.path.dirname(os.path.abspath(__file__))
LCCC_DIR = os.path.join(HERE, "data", "lccc")
# train 放最前：load_lccc 命中 max_dialogues 就提前返回，先取 train 才不会只拿到
# valid+test 那 3 万段；valid/test 作为补充（数据量够时根本走不到）。
LCCC_FILES = ("lccc_base_train.jsonl.gz",
              "lccc_base_valid.jsonl.gz", "lccc_base_test.jsonl.gz")
LCCC_MAX = 20_000
# 过滤口径（§14 下一步）：1–4 轮、回复 5–50 字、去复读、去广告、精确去重。
LCCC_MIN_UTT = 2
LCCC_MAX_UTT = 8
LCCC_MIN_REPLY = 5
LCCC_MAX_REPLY = 50
# Slim-LCCC-zh：LCCC base 的 ShareGPT 版（10K 条，Apache-2.0）。
SLIM_LCCC_SRC = _env("SLIM_LCCC", os.path.join(HERE, "data", "slim_lccc",
                                              "LCCC_sharegpt_10K.jsonl"))
SLIM_LCCC_MAX = 10_000
# NaturalConv：腾讯 AI Lab，19,919 段 / 平均 20.1 句，单个 JSON 数组，无角色标签
# （偶数句=说话人 A，记为 user）。
NATURALCONV_SRC = _env("NATURALCONV", os.path.join(HERE, "data", "naturalconv",
                                                   "dialog_release.json"))
NATURALCONV_MAX = 20_000
# 新数据集的逐句口径：4–120 字。这两份是自然对话，回复中位 11–20 字，
# 沿用 LCCC 的 5–50 会把一半对话整段毙掉（NaturalConv 只剩 16.9%）。
NEW_MIN_REPLY = 4
NEW_MAX_REPLY = 120
# 只保留尾部 4 个来回：ctx=192 大约就放得下，再长的部分本来也会被 tail_at_turn 截掉。
NEW_MAX_TURNS = 8
LCCC_AD = ("公众号", "加我", "私聊", "扫码", "代购", "薇信", "威信", "http",
           "www", "兼职", "刷单", "贷款", "加微")
# A 方案：真实问答对话（question/answer），长回复、有信息量，替代 LCCC。
MYQA_SRC = _env("MYQA", os.path.join(HERE, "data", "my.jsonl"))
MYQA_MAX = 50_000


SFT_KEYS = ("conversations", "messages", "conversation")
_ROLE_MAP = {"assistant": "assistant", "gpt": "assistant", "bot": "assistant",
             "ai": "assistant", "system": "user"}


def _turns_of(obj) -> list[tuple[str, str]]:
    """把 SFT 记录（`conversations` / `messages`）归一成 [(role, content)]。

    兼容 `{"role","content"}`、`{"from","value"}` 以及 content 为分段列表的形式。
    """
    raw = obj
    if isinstance(obj, dict):
        for k in SFT_KEYS:
            if k in obj:
                raw = obj[k]
                break
    if not isinstance(raw, list):
        return []
    out: list[tuple[str, str]] = []
    for t in raw:
        if not isinstance(t, dict):
            continue
        role = str(t.get("role") or t.get("from") or "").lower()
        content = t.get("content", t.get("value", ""))
        if isinstance(content, list):
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p)
                              for p in content)
        content = str(content).strip()
        if not content:
            continue
        out.append((_ROLE_MAP.get(role, "user"), content))
    return out


def corpus_files(src: str | None = None) -> list[str]:
    """把 `BLM_CORPUS` 解析成文件列表。

    支持三种写法（可用 `os.pathsep` 混排）：
    - 目录：取目录下 `.jsonl/.json/.txt/.md`，按文件名排序；
    - `.jsonl`：每行一个 `{"text": ...}` 或 SFT `{"conversations": [...]}`；
    - `.txt/.md`：纯文本，按空行切段。

    顺序即拼接顺序，所以 `--max-chars` 预算总是先花在列表靠前的源上。
    """
    src = src or CORPUS_SRC
    out: list[str] = []
    for part in [p for p in src.split(os.pathsep) if p]:
        if os.path.isdir(part):
            out.extend(os.path.join(part, n) for n in sorted(os.listdir(part))
                       if n.lower().endswith(PLAIN_EXT + (".jsonl", ".json")))
        elif os.path.exists(part):
            out.append(part)
        else:
            print(f"[corpus] 跳过不存在的语料源: {part}", flush=True)
    keep = []
    for p in out:
        if os.path.getsize(p) < 1024:
            print(f"[corpus] 跳过空文件（可能只是占位）: {p}", flush=True)
            continue
        keep.append(p)
    return keep


def _iter_plain(path: str, max_chars: int | None = None):
    """纯文本按空行切段，段内保留换行。"""
    n = 0
    buf: list[str] = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                buf.append(line.rstrip())
            elif buf:
                t = "\n".join(buf)
                buf.clear()
                yield t
                n += len(t)
                if max_chars and n >= max_chars:
                    return
    if buf:
        yield "\n".join(buf)


def iter_texts(path: str, max_chars: int | None = None):
    """流式读单份语料：`{"text": ...}`、SFT `{"conversations": [...]}` 或纯文本。"""
    if path.lower().endswith(PLAIN_EXT):
        yield from _iter_plain(path, max_chars)
        return
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                t = obj.get("text") or "\n".join(c for _, c in _turns_of(obj))
                if not t and obj.get("answer"):
                    t = f"{obj.get('question', '')}\n{obj['answer']}"
            else:
                t = ""
            if not t:
                continue
            yield t
            n += len(t)
            if max_chars and n >= max_chars:
                return


def iter_corpus(max_chars: int | None = None, src: str | None = None):
    """按 `corpus_files()` 的顺序拼接多份语料，`max_chars` 是总预算。"""
    total = 0
    for path in corpus_files(src):
        print(f"[corpus] 读 {path}", flush=True)
        for t in iter_texts(path):
            yield t
            total += len(t)
            if max_chars and total >= max_chars:
                return


def train_bpe_texts(texts, vocab_size: int = 32000):
    """在文本流上训 ByteLevel BPE，special 固定为 0–5。"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    from .vocab import BPEVocab, SPECIALS

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIALS, min_frequency=2,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, tr)
    return BPEVocab(tok)


def train_bpe(path: str | None = None, vocab_size: int = 32000,
              out: str | None = None, max_docs: int | None = None,
              max_chars: int | None = None) -> "BPEVocab":
    """在多份语料上训 BPE 并写 tokenizer.json + vocab.json（`path=None` 走 BLM_CORPUS）。"""
    def it():
        for i, t in enumerate(iter_corpus(max_chars, path)):
            if max_docs and i >= max_docs:
                return
            yield t

    vocab = train_bpe_texts(it(), vocab_size)
    if out:
        vocab.save(os.path.join(out, "vocab.json"))
    return vocab


def build_corpus(vocab: Vocab, path: str | None = None,
                 max_chars: int = 2_000_000, verbose: bool = True,
                 out: str | None = None):
    """文本流 -> token ids（字符级 / BPE 通用），分块转 numpy 控制内存。

    `out` 给定时**流式写盘**：token 先追加到 `<out>.bin`，再分块搬进 .npy 头，
    峰值内存 ≈ 一个 1 亿 token 的块，不再 `np.concatenate`（大语料下那是 2 倍峰值，
    8GB 的 minimind pretrain 会直接被打爆）。此时返回 token 数。
    `out=None` 维持旧行为，返回 ndarray。
    """
    stoi = getattr(vocab, "stoi", None)
    unk = stoi.get("<unk>", 1) if stoi is not None else 0
    dtype = np.uint16 if len(vocab) < 65536 else np.int32
    isz = np.dtype(dtype).itemsize

    def _batch_ids(texts: list[str]) -> list[np.ndarray]:
        # BPE 走 encode_batch（Rust 多线程）；字符级走查表
        seqs = vocab.encode_batch(texts) if stoi is None else \
            ([stoi.get(c, unk) for c in t] for t in texts)
        return [np.fromiter(s, dtype=dtype, count=len(s)) for s in seqs]

    chunks: list[np.ndarray] = []
    fbin = open(out + ".bin", "wb") if out else None
    n = 0
    mark = 50_000_000
    buf: list[str] = []

    def _flush() -> None:
        nonlocal n, mark
        for c in _batch_ids(buf):
            if fbin is not None:
                fbin.write(c.tobytes())
            else:
                chunks.append(c)
            n += len(c)
        buf.clear()
        if verbose and n >= mark:
            print(f"[corpus] {n / 1e6:.0f}M tokens", flush=True)
            mark += 50_000_000

    for t in iter_corpus(max_chars, path):
        buf.append(t)
        if len(buf) >= 256:
            _flush()
            if n >= max_chars:
                break
    _flush()

    if fbin is not None:
        fbin.close()
        tmp = out + ".bin"
        if n == 0:
            np.save(out, np.zeros(0, dtype=dtype))
        else:
            mm = np.lib.format.open_memmap(out, mode="w+", dtype=dtype,
                                           shape=(n,))
            step = 100_000_000
            with open(tmp, "rb") as rf:
                for off in range(0, n, step):
                    k = min(step, n - off)
                    mm[off:off + k] = np.fromfile(rf, dtype=dtype, count=k)
            mm.flush()
            del mm
            if verbose:
                print(f"[corpus] 写盘完成 {n} tokens "
                      f"({n * isz / 1e9:.2f}GB)", flush=True)
        os.remove(tmp)
        return n

    if not chunks:
        return np.zeros(0, dtype=dtype)
    arr = np.concatenate(chunks)
    return arr[:max_chars]


def _read_conversations(path: str) -> list[list[tuple[str, str]]]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                msgs = json.loads(line).get("conversations") or []
            except json.JSONDecodeError:
                continue
            turns = [(m.get("role", "user"), m.get("content", "").strip())
                     for m in msgs if m.get("content")]
            if turns:
                out.append(turns)
    return out


def _is_repeat_reply(r: str) -> bool:
    """回复里单一字符占比 > 0.5 视为复读（如"哈哈哈哈哈哈"）。"""
    if len(r) < LCCC_MIN_REPLY:
        return False
    top = collections.Counter(r).most_common(1)[0][1]
    return top / len(r) > 0.5


def _lccc_keep(utts: list[str]) -> bool:
    if not (LCCC_MIN_UTT <= len(utts) <= LCCC_MAX_UTT):
        return False
    for i in range(1, len(utts), 2):
        r = utts[i]
        if not (LCCC_MIN_REPLY <= len(r) <= LCCC_MAX_REPLY):
            return False
        if _is_repeat_reply(r):
            return False
    joined = "".join(utts)
    return not any(k in joined for k in LCCC_AD)


def load_lccc(max_dialogues: int = LCCC_MAX,
              dirpath: str = LCCC_DIR,
              min_utt: int = LCCC_MIN_UTT) -> list[list[tuple[str, str]]]:
    """LCCC 真实多轮对话（已在仓库外预处理为逐字空格分隔，这里去掉空格）。

    每个文件每行是一个 utterance 列表，用户/助手交替。按 §14 口径过滤：
    1–4 轮、回复 5–50 字、去复读、去广告、精确去重；`max_dialogues` 计过滤后保留数。
    `min_utt>=3` 时只留多段对话（2 段 = 一问一答，打包后仍是单轮）。
    """
    out: list[list[tuple[str, str]]] = []
    seen: set[tuple[str, ...]] = set()
    for name in LCCC_FILES:
        path = os.path.join(dirpath, name)
        if not os.path.exists(path):
            continue
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    utts = [str(t).replace(" ", "") for t in json.loads(line)]
                except json.JSONDecodeError:
                    continue
                utts = [t for t in utts if t]
                if len(utts) < max(2, min_utt):
                    continue
                if len(utts) % 2:          # 末尾只有用户发言，丢掉
                    utts = utts[:-1]
                if not _lccc_keep(utts):
                    continue
                key = tuple(utts)
                if key in seen:
                    continue
                seen.add(key)
                out.append([("user" if i % 2 == 0 else "assistant", t)
                            for i, t in enumerate(utts)])
                if max_dialogues and len(out) >= max_dialogues:
                    return out
    return out


def _new_kept(turns: list[tuple[str, str]]) -> bool:
    """新多轮源的逐句过滤：助手句 4–120 字、非复读、无广告。"""
    for role, text in turns:
        if role != "assistant":
            continue
        if not (NEW_MIN_REPLY <= len(text) <= NEW_MAX_REPLY):
            return False
        if _is_repeat_reply(text):
            return False
    return not any(k in text for _, text in turns for k in LCCC_AD)


def _new_turns(turns: list[tuple[str, str]],
               max_turns: int) -> list[tuple[str, str]]:
    """丢掉末尾只有用户发言的半轮，再只保留尾部 `max_turns` 句。"""
    if len(turns) % 2:
        turns = turns[:-1]
    return turns[-max_turns:] if max_turns else turns


def load_slim_lccc(path: str | None = None,
                   max_dialogues: int = SLIM_LCCC_MAX,
                   max_turns: int = NEW_MAX_TURNS
                   ) -> list[list[tuple[str, str]]]:
    """Slim-LCCC-zh：LCCC base 的 ShareGPT 版，一行一段
    `{"conversations":[{"from":"human"/"gpt","value":...}]}`。

    要求 human/gpt 严格交替（有空洞就整段丢，避免打包出 `<u>` 连发），
    再过 `_new_kept` 的逐句过滤，按文本精确去重。
    """
    path = path or SLIM_LCCC_SRC
    out: list[list[tuple[str, str]]] = []
    seen: set[tuple[str, ...]] = set()
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                turns = _turns_of(json.loads(line))
            except json.JSONDecodeError:
                continue
            if any(role != ("user" if i % 2 == 0 else "assistant")
                   for i, (role, _) in enumerate(turns)):
                continue
            turns = _new_turns(turns, max_turns)
            if len(turns) < 2 or not _new_kept(turns):
                continue
            key = tuple(t for _, t in turns)
            if key in seen:
                continue
            seen.add(key)
            out.append(turns)
            if max_dialogues and len(out) >= max_dialogues:
                break
    return out


def load_naturalconv(path: str | None = None,
                     max_dialogues: int = NATURALCONV_MAX,
                     max_turns: int = NEW_MAX_TURNS
                     ) -> list[list[tuple[str, str]]]:
    """NaturalConv（腾讯 AI Lab）：单个 JSON 数组，元素
    `{"dialog_id","document_id","content":[句, ...]}`。

    `content` 没有角色标签，按发言顺序偶数句=说话人 A（记为 user）、
    奇数句=说话人 B（记为 assistant）。整份 51.7MB 一次读入（约 200MB 内存）。
    """
    path = path or NATURALCONV_SRC
    out: list[list[tuple[str, str]]] = []
    seen: set[tuple[str, ...]] = set()
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for obj in data if isinstance(data, list) else []:
        utts = [str(t).strip() for t in (obj.get("content") or [])]
        if any(not t for t in utts):   # 有空句就没法保证角色交替，整段丢
            continue
        turns = _new_turns([("user" if i % 2 == 0 else "assistant", t)
                            for i, t in enumerate(utts)], max_turns)
        if len(turns) < 4 or not _new_kept(turns):
            continue
        key = tuple(t for _, t in turns)
        if key in seen:
            continue
        seen.add(key)
        out.append(turns)
        if max_dialogues and len(out) >= max_dialogues:
            break
    return out


# 额外多轮源注册表：一句话加数据只要在这里加一行（loader、默认上限、该源默认过滤参数），
# CLI / prep / build_dialogues 都不用改。规格写法 `NAME[:N][:k=v,k=v]`。
DIALOGUE_SOURCES = {
    "lccc": (load_lccc, LCCC_MAX, {"min_utt": LCCC_MIN_UTT}),
    "slim_lccc": (load_slim_lccc, SLIM_LCCC_MAX, {}),
    "naturalconv": (load_naturalconv, NATURALCONV_MAX, {}),
}


def parse_sources(specs) -> list[tuple[str, int, dict]]:
    """`NAME[:N][:k=v,k=v]` -> [(name, limit, kwargs)]；N 省略时用源默认上限。"""
    out: list[tuple[str, int, dict]] = []
    for spec in specs or []:
        name, _, rest = str(spec).partition(":")
        if name not in DIALOGUE_SOURCES:
            raise SystemExit(f"未知对话源 {name!r}，可选：{', '.join(DIALOGUE_SOURCES)}")
        limit, kwargs = 0, {}
        for part in (p for p in rest.split(":") if p):
            for kv in part.split(","):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    kwargs[k.strip()] = int(v)
                else:
                    limit = int(kv)
        out.append((name, limit, kwargs))
    return out


def load_extra_dialogues(specs=None) -> list[list[tuple[str, str]]]:
    """按 `parse_sources` 的规格加载额外多轮源；空规格 = 什么都不并。"""
    out: list[list[tuple[str, str]]] = []
    for name, limit, kwargs in parse_sources(specs):
        loader, default_limit, src_kw = DIALOGUE_SOURCES[name]
        extra = loader(max_dialogues=limit or default_limit, **{**src_kw, **kwargs})
        print(f"[dialogues] 并入 {name} {len(extra)} 段", flush=True)
        out.extend(extra)
    return out


def load_myqa(max_dialogues: int = MYQA_MAX, min_reply: int = 5,
              max_reply: int = 300, min_q: int = 2,
              seed: int = 0,
              path: str | None = None) -> list[list[tuple[str, str]]]:
    """真实问答对话（`my.jsonl` 的 question/answer）。

    过滤：问题 2 字以上、回复 5–300 字、去广告、精确去重；用 reservoir
    采样保留 `max_dialogues` 条以保证多样性。每条作为一轮 user/assistant。
    """
    rng = random.Random(seed)
    kept: list[list[tuple[str, str]]] = []
    seen: set[tuple[str, str]] = set()
    path = path or MYQA_SRC
    if not os.path.exists(path):
        return kept
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = str(obj.get("question", "")).strip()
            a = str(obj.get("answer", "")).strip()
            if not (min_q <= len(q) and min_reply <= len(a) <= max_reply):
                continue
            if any(k in q or k in a for k in LCCC_AD):
                continue
            key = (q, a)
            if key in seen:
                continue
            seen.add(key)
            turns = [("user", q), ("assistant", a)]
            if not max_dialogues or len(kept) < max_dialogues:
                kept.append(turns)
            else:
                j = rng.randint(0, len(seen) - 1)
                if j < max_dialogues:
                    kept[j] = turns
    return kept


def _is_sft(path: str) -> bool:
    """看首条非空记录是不是 `conversations` 这类 SFT 结构。"""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                return isinstance(obj, dict) and any(k in obj for k in SFT_KEYS)
    except (OSError, json.JSONDecodeError):
        return False
    return False


def iter_sft(path: str, max_dialogues: int = MYQA_MAX, max_turns: int = 8):
    """SFT 多轮对话，逐条产出（moss / sft_t2t 的 `conversations`）。

    全量 sft_t2t 有 400 万+ 行，整份读进 list 会吃掉十几 GB；这里流式 yield，
    由 build_dialogues 决定攒多少、写哪个分片。
    截前 `max_turns` 轮，丢掉含广告/网址的样本，`max_dialogues` 封顶。
    """
    kept = 0
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if n % 200000 == 0:
                print(f"[sft] 已读 {n} 行, 保留 {kept} 段", flush=True)
            line = line.strip()
            if not line:
                continue
            try:
                turns = _turns_of(json.loads(line))[:max_turns]
            except json.JSONDecodeError:
                continue
            if len(turns) < 2:
                continue
            if any(k in c for _, c in turns for k in LCCC_AD):
                continue
            yield turns
            kept += 1
            if max_dialogues and kept >= max_dialogues:
                return


def load_sft(path: str, max_dialogues: int = MYQA_MAX,
             max_turns: int = 8) -> list[list[tuple[str, str]]]:
    return list(iter_sft(path, max_dialogues=max_dialogues,
                         max_turns=max_turns))


def load_conversations(path: str | None = None,
                       **kw) -> list[list[tuple[str, str]]]:
    """对话数据源：自动识别 my.jsonl（question/answer）与 SFT（conversations）。"""
    return list(iter_conversations(path, **kw))


def iter_conversations(path: str | None = None, max_dialogues: int = MYQA_MAX):
    """同 load_conversations，但流式产出，供全量 SFT 建分片用。"""
    path = path or MYQA_SRC
    if os.path.exists(path) and _is_sft(path):
        yield from iter_sft(path, max_dialogues=max_dialogues)
    else:
        yield from load_myqa(path=path, max_dialogues=max_dialogues)


def tail_at_turn(ids: list[int], ctx: int) -> int:
    """尾部截断的起点：优先落在 <bos>/<u> 轮次边界，找不到再退回机械截断。

    多轮直接 `[-ctx:]` 会切在句子中间：样本可能以"没有 <u> 的问题片段"或
    "没有 <a> 的回答片段"开头，训练时逼模型凭空续写、推理时上下文畸形。
    """
    if len(ids) <= ctx:
        return 0
    start = len(ids) - ctx
    pos = start
    while pos < len(ids) - 1 and ids[pos] not in (BOS, U):
        pos += 1
    return pos if pos < len(ids) - 1 else start


class StreamCorpus:
    """在线语料：直接读 jsonl 原文、按样本 tokenize，跳过离线 corpus.npy。

    一次性短训（几小时 GPU）时，离线编码要十几分钟且占 3.6GB 磁盘；这里改为
    训练时现取现编：每个样本随机落一个锚点，读 `block` 行拼够 ctx+1 个 token。
    代价是每个 epoch 重新 tokenize，但样本级开销 ≈ 步时的 1%（bs32×512 ≈ 16k token）。
    多 epoch 长训仍应用离线 `corpus.npy`（一遍编码反复用）。
    """

    def __init__(self, path: str, vocab: Vocab, ctx: int, block: int = 8,
                 anchor_every: int = 8, seed: int = 0):
        self.path, self.vocab, self.ctx = path, vocab, ctx
        self.block, self.seed = block, seed
        self.rng = random.Random(seed)
        self.anchors = self._index(anchor_every)

    def _index(self, every: int) -> list[int]:
        """扫一遍文件记行首偏移（每 every 行一个锚点），8GB 约 20–40 秒。"""
        anchors: list[int] = []
        with open(self.path, "rb") as f:
            off = 0
            for i, line in enumerate(f):
                if i % every == 0:
                    anchors.append(off)
                off += len(line)
        if not anchors:
            raise ValueError(f"{self.path} 没有可用行")
        return anchors

    def _ids(self, f, pos: int) -> list[int]:
        f.seek(pos)
        texts: list[str] = []
        for _ in range(self.block):
            raw = f.readline()
            if not raw:
                break
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            t = obj.get("text") or "\n".join(c for _, c in _turns_of(obj))
            if t:
                texts.append(t)
        if not texts:
            return []
        ids: list[int] = []
        for seq in self.vocab.encode_batch(texts):
            ids.extend(seq)
        return ids

    def batch(self, bs: int):
        ctx = self.ctx
        x = np.zeros((bs, ctx), dtype=np.int64)
        y = np.zeros((bs, ctx), dtype=np.int64)
        got, tries = 0, 0
        with open(self.path, "rb") as f:
            while got < bs and tries < bs * 20:
                tries += 1
                ids = self._ids(f, self.rng.choice(self.anchors))
                if len(ids) < ctx + 1:
                    continue
                s = self.rng.randrange(0, len(ids) - ctx)
                x[got] = ids[s:s + ctx]
                y[got] = ids[s + 1:s + ctx + 1]
                got += 1
        if got < bs:                       # 兜底：重复已有样本填满
            for i in range(got, bs):
                x[i], y[i] = x[max(got - 1, 0)], y[max(got - 1, 0)]
        m = np.ones((bs, ctx), dtype=np.float32)
        r = np.full((bs, ctx), -100, dtype=np.int64)
        return (torch.from_numpy(x), torch.from_numpy(y),
                torch.from_numpy(m), torch.from_numpy(r))


def build_dialogues(vocab: Vocab, ctx: int,
                    path: str | None = None,
                    max_dialogues: int = MYQA_MAX,
                    extra=None,
                    shard_dir: str | None = None,
                    shard_size: int = 50000):
    """每段对话 -> x / y / lm_mask / role，已按 ctx 截断。

    role: 0=用户, 1=助手, 2=收尾(EOS), -100=不计（<bos>）。
    lm_mask: 1=要预测的部分（助手内容 + 收尾），与 role 解耦——
             收尾既要计入 LM（学会停句），又是独立角色类别。
    `extra` 是额外多轮源的规格列表（`NAME[:N][:k=v]`，见 `DIALOGUE_SOURCES`），
    与主对话源拼接后一起打包。

    打包不变量（2026-12-03 对 `artifacts_mix` 全部 59,475 条逐条审计通过）：
      - `x = ids[:-1]`、`y = ids[1:]`，故恒有 `y[t] == x[t+1]`，末位一定 `<eos>`；
      - `lm=1` 的 target 只可能是 `<a>` / 助手正文 / `<eos>`，不会出现 pad/bos/u；
      - `role` 与 target 一一对应：2↔`<eos>`、1↔其余助手 token、0↔用户侧，
        不留 -100/-1；
      - 每个 `<u>…<a>` 边界都监督「预测 `<a>`」；
      - 尾部截断只落在 `<bos>`/`<u>`，因此 3.3%（1,948/59,475）的超长对话样本
        以 `<u>` 开头（推理固定以 `<bos><u>` 开头；RoPE 位置相对，两者兼容）。

    `shard_dir` 给定时**流式落盘**：每 `shard_size` 条存一个 .pt 分片，
    返回 meta dict（含 n / sizes / max_len），内存只跟分片大小成正比。
    全量 sft_t2t（400 万段级）必须走这条，否则样本列表会撑到几十 GB。
    """
    samples: list[dict] = []
    shards: list[int] = []
    max_len = 0
    seen = 0
    step = 2000                        # 分块批量编码，BPE 下快 5–10 倍且内存可控
    if shard_dir:                      # 重建前清掉上次中断留下的分片
        os.makedirs(shard_dir, exist_ok=True)
        for f in os.listdir(shard_dir):
            if f.endswith(".pt"):
                os.remove(os.path.join(shard_dir, f))

    def _save_shard() -> None:
        nonlocal samples
        if not (shard_dir and samples):
            return
        os.makedirs(shard_dir, exist_ok=True)
        torch.save(samples, os.path.join(shard_dir, f"{len(shards):05d}.pt"))
        shards.append(len(samples))
        samples = []

    def _encode(chunk: list) -> None:
        nonlocal samples, max_len
        enc = vocab.encode_batch([c for turns in chunk for _, c in turns])
        j = 0
        for turns in chunk:
            ids: list[int] = [BOS]
            role: list[int] = [-1]              # -1=bos, 0=用户, 1=助手, 2=收尾
            lm: list[float] = [0.0]             # 1=助手内容或收尾
            for role_name, _ in turns:
                toks = enc[j]
                j += 1
                marker, sp = (U, 0) if role_name != "assistant" else (A, 1)
                for tok in [marker, *toks]:
                    ids.append(tok)
                    role.append(sp)
                    lm.append(1.0 if sp == 1 else 0.0)
                if sp == 1:
                    ids.append(EOS)
                    role.append(2)              # 收尾单独一类
                    lm.append(1.0)              # 收尾也要学

            if len(ids) < 3:
                continue
            if len(ids) - 1 > ctx:          # 按轮次边界保留尾部，避免切在句子中间
                cut = tail_at_turn(ids, ctx)
                if ids[cut] not in (BOS, U):
                    continue                # 窗口里没有轮次边界（整段是半截回答）：丢掉
                ids, role, lm = ids[cut:], role[cut:], lm[cut:]
            x = np.asarray(ids[:-1], dtype=np.int32)
            y = np.asarray(ids[1:], dtype=np.int32)
            lm_mask = np.asarray(lm[1:], dtype=np.float32)
            role_arr = np.asarray(role[1:], dtype=np.int32)

            if lm_mask.sum() == 0:
                continue
            max_len = max(max_len, len(x))
            samples.append({"x": x, "y": y, "lm": lm_mask, "role": role_arr})
            if shard_dir and len(samples) >= shard_size:
                _save_shard()

    it = iter_conversations(path, max_dialogues=max_dialogues)
    extras = load_extra_dialogues(extra)
    if extras:
        it = itertools.chain(extras, it)
    buf: list = []
    for turns in it:
        buf.append(turns)
        seen += 1
        if len(buf) >= step:
            _encode(buf)
            buf = []
            if seen % 20000 < step:
                print(f"[dialogues] {seen} 段, 样本 {sum(shards) + len(samples)}",
                      flush=True)
    if buf:
        _encode(buf)

    if shard_dir:
        _save_shard()
        meta = {"kind": "shards", "n": sum(shards), "sizes": shards,
                "ctx": ctx, "max_len": max_len}
        os.makedirs(shard_dir, exist_ok=True)
        with open(os.path.join(shard_dir, "meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f)
        return meta
    return samples


def load_qa_pairs(path: str | None = None,
                  max_dialogues: int = MYQA_MAX) -> list[tuple[str, str]]:
    """(question, answer) 对：多轮对话取相邻的 user→assistant 轮。"""
    out: list[tuple[str, str]] = []
    for turns in load_conversations(path, max_dialogues=max_dialogues):
        for i in range(len(turns) - 1):
            if turns[i][0] == "user" and turns[i + 1][0] == "assistant":
                out.append((turns[i][1], turns[i + 1][1]))
    return out


def build_memory_dialogues(vocab: Vocab, ctx: int, path: str | None = None,
                           max_answer: int = 60,
                           max_dialogues: int = MYQA_MAX) -> list[dict]:
    """外部事实记忆样本：`<bos><u>Q<a>RET<eos><u>Q<a>GOLD<eos>`。

    RET 取样本自身答案（检索库含自身时 top1 即它，避免标签噪声），只当上下文，
    不计 LM/role；第二轮才是要学的 GOLD。教模型"在上下文里定位并抽取答案"，
    超 ctx 的样本丢弃（2*|Q| + |RET| + |GOLD| + 7 <= ctx）。
    内部语义记忆（`Memory`）照常由 L 训练；检索本身在推理时跑（`retrieval.py`）。
    """
    pairs = load_qa_pairs(path, max_dialogues=max_dialogues)
    samples = []
    step = 2000                        # 分块批量编码（BPE 单条 encode 很慢）
    for lo in range(0, len(pairs), step):
        chunk = pairs[lo:lo + step]
        enc = vocab.encode_batch([t for q, a in chunk
                                  for t in (q, a[:max_answer], a)])
        j = 0
        for _q, _a in chunk:
            q_ids, ret_ids, a_ids = enc[j], enc[j + 1], enc[j + 2]
            j += 3
            ids: list[int] = [BOS]
            lm: list[float] = [0.0]
            role: list[int] = [-1]
            for tok in [U, *q_ids, A, *ret_ids, EOS]:
                ids.append(tok)
                lm.append(0.0)
                role.append(-1)
            for tok in [U, *q_ids]:
                ids.append(tok)
                lm.append(0.0)
                role.append(0)
            for tok in [A, *a_ids]:
                ids.append(tok)
                lm.append(1.0)
                role.append(1)
            ids.append(EOS)
            lm.append(1.0)
            role.append(2)

            if len(ids) - 1 > ctx:
                continue
            samples.append({
                "x": np.asarray(ids[:-1], dtype=np.int32),
                "y": np.asarray(ids[1:], dtype=np.int32),
                "lm": np.asarray(lm[1:], dtype=np.float32),
                "role": np.asarray(role[1:], dtype=np.int32),
        })
        if lo and lo % 20000 == 0:
            print(f"[memory] 已处理 {lo}/{len(pairs)} 对 -> {len(samples)} 样本",
                  flush=True)
    return samples


def _bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _dice(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


# ---- 答案级排序样本（§38）：A- 取「同模板、不同实体」的另一条真实答案 ----
_RANK_ENT = re.compile(r"^[^\s，。]{2,8}(?=是|位于|有|的)")


def q_template(q: str) -> str:
    """问句模板键：去掉句首实体保留句式（`济南是哪个省的` → `是哪个省的`）。"""
    return _RANK_ENT.sub("", q.strip())[:12]


def rank_probe_key(k: str) -> bool:
    """模板键是否留给探针（固定规则：crc32 % 5 == 0，约 1/5）。

    训练组不含这些模板，探针只在它们上测 —— 否则"排序能力涨了"可能只是
    把那 400 组背下来了（my.jsonl 只有 1 万多种问句，背得动）。
    """
    return zlib.crc32(k.encode("utf-8")) % 5 == 0


def mine_rank_pairs(pairs: list[tuple[str, str]], max_pairs: int = 40000,
                    seed: int = 0, min_a: int = 4, max_a: int = 60,
                    min_ratio: float = 0.6, max_ratio: float = 1.6,
                    max_a_sim: float = 0.5, group_max: int = 40,
                    scan: int = 0, probe: bool = False) -> list[dict]:
    """从真实问答里挖 (Q, A+, A-) 三元组，**不合成任何文本**。

    A- 是"另一条问题的真实答案"，模型只在排序目标里见到它，不会被要求生成它。
    三条过滤（与 §38 探针同口径）：
    - 问句首 2 字不同 ⇒ 实体不同，答错才是真的错；
    - 答案长度比 0.6–1.6 ⇒ 不让长度成为判别捷径（s 已按 token 平均）；
    - 答案 bigram 相似 < 0.5 ⇒ 排除"同一事实换个说法"，那种负例本身不算错。
    `probe=True` 只取 `rank_probe_key` 命中的模板（训练组默认不含它们）。
    """
    rng = random.Random(seed)
    pool = [(q.strip(), a.strip()) for q, a in pairs
            if min_a <= len(a.strip()) <= max_a and len(q.strip()) >= 5]
    rng.shuffle(pool)
    groups: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for q, a in (pool[:scan] if scan else pool):
        g = groups[q_template(q)]
        if len(g) < group_max:
            g.append((q, a))
    keys = [k for k, v in groups.items()
            if len(v) >= 3 and rank_probe_key(k) == probe]
    rng.shuffle(keys)
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for k in keys:
        items = groups[k]
        for _ in range(3 * len(items)):
            if len(out) >= max_pairs:
                break
            i, j = rng.sample(range(len(items)), 2)
            (q1, a1), (q2, a2) = items[i], items[j]
            if q1[:2] == q2[:2] or a1 == a2:
                continue
            if (q1, a2) in seen:               # 同一问句不重复配同一个负例
                continue
            if not (min_ratio <= len(a1) / len(a2) <= max_ratio):
                continue
            if _dice(_bigrams(a1), _bigrams(a2)) >= max_a_sim:
                continue
            seen.add((q1, a2))
            out.append({"q": q1, "pos": a1, "neg": a2})
        if len(out) >= max_pairs:
            break
    return out


def _rank_row(head: list[int], ans: list[int], ctx: int) -> dict | None:
    """`<bos><u>Q<a>A<eos>` 一行；lm 只标答案与收尾（与对话样本同口径）。"""
    ids = [*head, *ans, EOS]
    if len(ids) - 1 > ctx:
        return None
    lm = [0.0] * len(head) + [1.0] * (len(ids) - len(head))
    return {"x": np.asarray(ids[:-1], dtype=np.int32),
            "y": np.asarray(ids[1:], dtype=np.int32),
            "lm": np.asarray(lm[1:], dtype=np.float32)}


def build_rank_samples(vocab: Vocab, ctx: int = 192,
                       max_pairs: int = 40000,
                       path: str | None = None,
                       max_dialogues: int = 0
                       ) -> list[tuple[dict, dict]]:
    """(正例, 负例) 两行样本：同一问句、不同答案，供答案级排序损失用。"""
    triples = mine_rank_pairs(load_qa_pairs(path, max_dialogues=max_dialogues),
                              max_pairs=max_pairs)
    flat = [t for it in triples for t in (it["q"], it["pos"], it["neg"])]
    enc = vocab.encode_batch(flat)
    out: list[tuple[dict, dict]] = []
    for n, _it in enumerate(triples):
        head = [BOS, U, *enc[3 * n], A]
        pos = _rank_row(head, enc[3 * n + 1], ctx)
        neg = _rank_row(head, enc[3 * n + 2], ctx)
        if pos is not None and neg is not None:
            out.append((pos, neg))
    return out


def answer_align(src: str, tgt: str,
                 min_block: int = 3) -> list[tuple[int, int, int]]:
    """真实答案对齐：返回 [(src_i, tgt_j, size)]，只保留 ≥min_block 的连续块。

    difflib 最长公共子序列块，不造任何改写：块内是"该逐字落地"的片段
    （专名/数字/术语/固定搭配），块外就是必须重新组织的部分。
    """
    sm = difflib.SequenceMatcher(None, src, tgt, autojunk=False)
    return [(b.a, b.b, b.size) for b in sm.get_matching_blocks()
            if b.size >= min_block]


def mine_reconstruct_pairs(pairs: list[tuple[str, str]],
                           min_dice: float = 0.45, max_dice: float = 0.75,
                           min_keep: float = 0.2, max_keep: float = 0.5,
                           min_block: int = 3, min_len: int = 8,
                           max_len: int = 60, max_pairs: int = 20000
                           ) -> list[dict]:
    """按答案相似度挖真实"近似问法"配对，供重构训练。

    候选由答案字符 bigram 倒排生成，再用 dice 对齐措辞相近但不相同的答案；
    `min_keep/max_keep` 限制"逐字块覆盖率"——太低没得抄（退化成生成），
    太高等于整句照抄（正是 §20.1.1 要禁的）。所有配对都是真实 Q/A。
    """
    uniq: dict[str, tuple[str, str]] = {}
    for q, a in pairs:
        if min_len <= len(a) <= max_len and a not in uniq:
            uniq[a] = (q, a)
    answers = list(uniq.values())
    grams = [_bigrams(a) for _, a in answers]
    index: dict[str, list[int]] = collections.defaultdict(list)
    for i, gs in enumerate(grams):
        for g in gs:
            index[g].append(i)

    out: list[dict] = []
    for i, (q1, a1) in enumerate(answers):
        if len(out) >= max_pairs:
            break
        cand: collections.Counter[int] = collections.Counter()
        # 只用 df 小的 bigram 生成候选（高频 gram 没有区分度、还会拖慢）
        for g in sorted(grams[i], key=lambda x: len(index[x]))[:6]:
            for j in index[g]:
                if j != i:
                    cand[j] += 1
        best = None
        for j, _ in cand.most_common(20):
            q2, a2 = answers[j]
            if a1 == a2:
                continue
            dice = _dice(grams[i], grams[j])
            if not (min_dice <= dice <= max_dice):
                continue
            blocks = answer_align(a1, a2, min_block)
            if not blocks:
                continue
            keep = sum(b[2] for b in blocks) / len(a2)
            if not (min_keep <= keep <= max_keep):
                continue
            # 问题要真的是不同问法，否则等于自检索
            if q1 == q2 or _dice(_bigrams(q1), _bigrams(q2)) > 0.85:
                continue
            score = abs(dice - (min_dice + max_dice) / 2) - 0.3 * keep
            if best is None or score < best[0]:
                best = (score, q2, a2, keep)
        if best is None:
            continue
        _, q2, a2, keep = best
        out.append({"q1": q1, "a1": a1, "q2": q2, "a2": a2, "keep": keep})
        # 反向也是真实配对：同一个答案相似度，换个方向问
        blocks = answer_align(a2, a1, min_block)
        if blocks:
            out.append({"q1": q2, "a1": a2, "q2": q1, "a2": a1,
                        "keep": sum(b[2] for b in blocks) / len(a1)})
    return out


def _char_span_to_tokens(offsets, start: int, end: int) -> tuple[int, int] | None:
    """字符区间 [start, end) → 覆盖它的 token 下标区间 [t0, t1)。"""
    t0 = t1 = None
    for t, (s, e) in enumerate(offsets):
        if e <= start:
            continue
        if s >= end:
            break
        if t0 is None:
            t0 = t
        t1 = t + 1
    if t0 is None:
        return None
    return t0, t1


def _rec_sample(vocab: Vocab, ctx: int, q1: str, a1: str, q2: str, a2: str,
                min_block: int = 3) -> dict | None:
    """`<bos><u>Q1<a>A1<eos><u>Q2<a>A2<eos>` + 目标位置→源位置的对齐标注。"""
    q1_ids, q2_ids = vocab.encode(q1), vocab.encode(q2)
    a1_ids, a1_off = vocab.encode_offsets(a1)
    a2_ids, a2_off = vocab.encode_offsets(a2)
    ids: list[int] = [BOS]
    lm: list[float] = [0.0]
    role: list[int] = [-1]
    for tok in [U, *q1_ids, A, *a1_ids, EOS]:
        ids.append(tok)
        lm.append(0.0)
        role.append(-1)
    src_start = 3 + len(q1_ids)                 # 第一轮答案首字在 ids 里的下标
    for tok in [U, *q2_ids]:
        ids.append(tok)
        lm.append(0.0)
        role.append(0)
    tgt_start = len(ids) + 1                    # <a> 之后的第一个答案字
    for tok in [A, *a2_ids]:
        ids.append(tok)
        lm.append(1.0)
        role.append(1)
    ids.append(EOS)
    lm.append(1.0)
    role.append(2)
    if len(ids) - 1 > ctx:
        return None

    n = len(ids) - 1
    align = np.full(n, -100, dtype=np.int64)    # x 下标 → 源 token 下标
    gtg = np.full(n, -100.0, dtype=np.float32)  # 门控目标：1=该抄的片段
    for si, ti, size in answer_align(a1, a2, min_block):
        s_span = _char_span_to_tokens(a1_off, si, si + size)
        t_span = _char_span_to_tokens(a2_off, ti, ti + size)
        if s_span is None or t_span is None:
            continue
        s0, s1 = s_span
        t0, t1 = t_span
        ns, nt = s1 - s0, t1 - t0
        for k in range(nt):
            if t0 + k >= len(a2_ids):
                break
            # 源/目标 token 数一致时 1:1，否则按比例线性映射
            src_tok = s0 + (k if ns == nt else min(int(k * ns / max(nt, 1)), ns - 1))
            p = tgt_start + t0 + k - 1
            align[p] = src_start + src_tok
            gtg[p] = 1.0
    for p in range(n):
        if lm[p + 1] > 0 and gtg[p] < 0:
            gtg[p] = 0.0                         # 目标里其余位置不该逐字抄
    return {
        "x": np.asarray(ids[:-1], dtype=np.int32),
        "y": np.asarray(ids[1:], dtype=np.int32),
        "lm": np.asarray(lm[1:], dtype=np.float32),
        "role": np.asarray(role[1:], dtype=np.int32),
        "align": align,
        "gt_gate": gtg,
        "src": a1,
        "gold": a2,
        "q": q2,
    }


def build_reconstruct_dialogues(vocab: Vocab, ctx: int,
                                path: str | None = None,
                                max_ret: int = 60, max_pairs: int = 20000,
                                min_keep: float = 0.2,
                                max_keep: float = 0.5,
                                max_dialogues: int = MYQA_MAX) -> list[dict]:
    """重构样本：检索轮给真实近似问答，目标轮要求按当前问法重排答案。

    与 `build_memory_dialogues` 的区别：那里上下文就是标准答案（抄即最优），
    这里上下文答案与目标答案只共享"该逐字落地"的片段，其余必须改写。
    """
    items = mine_reconstruct_pairs(load_qa_pairs(path, max_dialogues=max_dialogues),
                                   max_pairs=max_pairs,
                                   min_keep=min_keep, max_keep=max_keep)
    samples = []
    for i, it in enumerate(items, 1):
        s = _rec_sample(vocab, ctx, it["q1"], it["a1"][:max_ret],
                        it["q2"], it["a2"][:max_ret])
        if s is not None:
            samples.append(s)
        if i % 5000 == 0:
            print(f"[reconstruct] {i}/{len(items)} 对 -> {len(samples)} 样本",
                  flush=True)
    return samples


def load_intents(vocab: Vocab,
                 path: str | None = None) -> tuple[list[dict], list[str]]:
    path = path or os.path.join(HERE, "data", "intent.jsonl")
    if not os.path.exists(path):
        return [], []
    labels: list[str] = []
    rows: list[tuple[list[int], str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text, label = obj.get("text", ""), obj.get("label", "")
            if not text or not label:
                continue
            if label not in labels:
                labels.append(label)
            rows.append((vocab.encode(text), label))
    return [{"ids": ids, "label": labels.index(label)} for ids, label in rows], labels


# ---- 意图标注（§38）：只按问句表面形式分 7 类，规则可复现，不用外部模型 ----
INTENT_RULES = (
    ("寒暄", ("你好", "您好", "谢谢", "再见", "晚安", "早安", "辛苦了", "在吗",
              "哈哈")),
    ("原因", ("为什么", "为何", "什么原因", "怎么会", "咋回事")),
    ("方法", ("怎么", "如何", "怎样", "咋办", "办法", "步骤")),
    ("是否", ("吗", "呢", "是否", "是不是", "能不能", "可不可以", "有没有",
              "会不会", "要不要", "行不行")),
    ("请求", ("帮我", "请帮", "推荐", "翻译", "写一篇", "生成", "给我",
              "介绍一下", "讲讲", "列个", "列一下")),
    ("事实", ("什么", "哪", "谁", "多少", "几", "何时", "什么时候", "多大",
              "多久", "多远", "定义", "是指", "意思")),
)
INTENT_OTHER = "其他"


def label_intent(q: str) -> str:
    """规则意图：按关键词优先序取第一个命中的类别，全不中记「其他」。"""
    q = q.strip()
    for name, words in INTENT_RULES:
        if any(w in q for w in words):
            return name
    return INTENT_OTHER


def build_intent_rows(vocab: Vocab, path: str | None = None,
                      max_pairs: int = 20000
                      ) -> tuple[list[dict], list[str]]:
    """真实问题 + 规则标签 → 意图头样本（`data/intent.jsonl` 缺失时的替代）。

    `ids` 是 `<bos><u>问题`：与推理时"读完问题、还没开口"的位置一致，
    意图头读的 h_T 就落在问题的最后一个 token 上。
    """
    seen: set[str] = set()
    rows: list[tuple[str, str]] = []
    labels: list[str] = []
    for q, _ in load_qa_pairs(path, max_dialogues=MYQA_MAX):
        q = q.strip()
        if not q or q in seen:
            continue
        seen.add(q)
        lab = label_intent(q)
        if lab not in labels:
            labels.append(lab)
        rows.append((q, lab))
        if len(rows) >= max_pairs:
            break
    enc = vocab.encode_batch([q for q, _ in rows])
    out = [{"ids": [BOS, U, *ids], "label": labels.index(lab)}
           for ids, (_, lab) in zip(enc, rows)]
    return out, labels
