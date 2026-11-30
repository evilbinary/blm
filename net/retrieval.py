# -*- coding: utf-8 -*-
"""blm 外部事实记忆：字符 bigram 倒排索引，无参数、确定性。

与内部语义记忆（`modules.Memory`，学习的 K/V）分工：具体、可写、可替换的事实
放这里；网络不把事实记进参数，只学着"读检索上下文、把答案落到输出"。
索引用 IDF 加权 + 余弦归一，避免长问题靠长度压过短问题。

两道防误命中：
1. 停用字 bigram（"的/了/是/我/你/什么/怎么"…）不参与匹配，否则任何中文问句
   都能跟库里某条撞上；
2. 候选必须满足"查询覆盖率 ≥ min_cover"，低于阈值直接返回空（宁可不答，
   也不要把无关条目塞进上下文——模型会照着改写，造成答非所问）。
"""
from __future__ import annotations

import math
from collections import defaultdict

# 停用字：只由这类字组成的 bigram 没有区分度，整条丢弃。
STOP_CHARS = set(
    "的了吗呢吧啊呀哦嗯是在有和就都也还很太更最不没要会能可以把被给对从到与及"
    "这那你我他她它们个一上下中内外里边左右前后多少什么怎么怎样如何哪些哪样"
    "请问帮想要知道能否是否如果因为所以但是而且然后还是或者一下一点一些这个那个"
    "谁何时地得着过吧嘛呗呀")


class RetrievalMemory:
    """外部事实记忆库：可写（重建索引）、无梯度，检索结果进序列当上下文。"""

    def __init__(self, pairs, max_answer: int = 60):
        self.questions = [q for q, _ in pairs]
        self.answers = [a[:max_answer] for _, a in pairs]
        self.grams = [self._bigrams(q) for q in self.questions]
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, gs in enumerate(self.grams):
            for g in gs:
                self.index[g].append(i)
        n = max(len(self.questions), 1)
        self.idf = {g: math.log((n + 1) / (len(ids) + 1)) + 1.0
                    for g, ids in self.index.items()}
        # 库里没出现过的 bigram 按"最罕见"计权，避免长尾词被忽略
        self.max_idf = max(self.idf.values(), default=1.0)
        self.norm = [math.sqrt(sum(self.idf[g] for g in gs)) or 1.0
                     for gs in self.grams]

    def __len__(self) -> int:
        return len(self.questions)

    @staticmethod
    def _bigrams(text: str) -> set[str]:
        text = text.strip()
        if len(text) < 2:
            return {text} if text else set()
        return {text[i:i + 2] for i in range(len(text) - 1)}

    @classmethod
    def _query_grams(cls, query: str) -> set[str]:
        """归一化问句后取 bigram：去标点，丢掉纯停用字组合。"""
        text = "".join(ch for ch in query if ch.isalnum())
        return {g for g in cls._bigrams(text)
                if not (g[0] in STOP_CHARS and g[1] in STOP_CHARS)}

    def search(self, query: str, k: int = 1, max_grams: int = 8,
               min_cover: float = 0.75) -> list[tuple[float, str]]:
        """返回 [(得分, 答案)]，按得分降序。

        无 bigram 命中、或候选的查询覆盖率低于 `min_cover` 时返回 []。
        覆盖率 = 命中的查询 bigram 数 / 查询 bigram 总数，衡量"问的是不是同一件事"；
        低于阈值的候选宁可丢弃，也不要把无关条目塞进上下文（模型会照着改写）。
        """
        qg = self._query_grams(query)
        if not qg:
            return []
        grams = sorted((g for g in qg if g in self.index),
                       key=lambda g: len(self.index[g]))[:max_grams]
        if not grams:
            return []
        qnorm = math.sqrt(sum(self.idf.get(g, 0.0) for g in qg)) or 1.0
        # IDF 加权的查询权重：罕见 bigram（专名、术语）权重高，套话权重低
        qw = sum(self.idf.get(g, self.max_idf) for g in qg) or 1.0
        scores: dict[int, float] = {}
        for g in grams:
            w = self.idf[g]
            for i in self.index[g]:
                scores[i] = scores.get(i, 0.0) + w
        out: list[tuple[float, str]] = []
        for i, s in sorted(scores.items(),
                           key=lambda x: (-x[1] / (qnorm * self.norm[x[0]]), x[0])):
            if sum(self.idf[g] for g in qg & self.grams[i]) / qw < min_cover:
                continue
            out.append((s / (qnorm * self.norm[i]), self.answers[i]))
            if len(out) >= k:
                break
        return out
