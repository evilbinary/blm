# -*- coding: utf-8 -*-
"""blm CLI: prep / train / chat / info。"""
from __future__ import annotations

import argparse
import os

from . import corpus as C
from .net import eval as evaluator
from .net import sample, train as trainer


def main() -> None:
    p = argparse.ArgumentParser(prog="blm", description="blm 可训练功能链")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prep", help="构建词表与数据缓存")
    pp.add_argument("--max-chars", type=int, default=2_000_000)
    pp.add_argument("--min-freq", type=int, default=2)
    pp.add_argument("--dialogues-only", action="store_true",
                    help="只重建对话缓存，保持现有词表")
    pp.add_argument("--corpus-only", action="store_true",
                    help="只重建语料缓存，保持现有词表")
    pp.add_argument("--memory", action="store_true",
                    help="构建检索式记忆样本 dialogues_mem.pt（配合 --dialogues-only）")
    pp.add_argument("--reconstruct", action="store_true",
                    help="构建重构样本 dialogues_rec.pt（近似问法 + span 对齐）")
    pp.add_argument("--no-corpus", action="store_true",
                    help="跳过离线 corpus.npy（训练用 --stream 直接读 jsonl）")
    pp.add_argument("--bpe", type=int, default=0,
                    help=">0 时改用 BPE 词表（如 32000）；配合 --corpus-only 只训分词器")
    pp.add_argument("--ctx", type=int, default=192, help="样本上下文长度（token）")
    pp.add_argument("--max-dialogues", type=int, default=50000,
                    help="对话样本上限，0=全量")
    pp.add_argument("--bpe-chars", type=int, default=50_000_000,
                    help="训练分词器时采样的字符数（全量会 OOM，5千万字足够 32k 词表）")
    pp.add_argument("--add-dialogue", action="append", default=[],
                    metavar="NAME[:N][:k=v]",
                    help="并入额外多轮源，可重复。可选 "
                         + "/".join(C.DIALOGUE_SOURCES) +
                         "；N 为条数上限（省略用该源默认），k=v 覆盖该源过滤参数，"
                         "如 lccc:20000:min_utt=3")

    pt = sub.add_parser("train", help="训练")
    pt.add_argument("--stage", choices=["lm", "joint"], default="lm")
    pt.add_argument("--steps", type=int, default=300)
    pt.add_argument("--bs", type=int, default=16)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--small", action="store_true")
    pt.add_argument("--big", action="store_true", help="d=384 / 6 层")
    pt.add_argument("--d", type=int, default=None, help="覆盖宽度（如 512 / 768）")
    pt.add_argument("--n-layer", type=int, default=None, help="覆盖层数")
    pt.add_argument("--n-head", type=int, default=None, help="覆盖头数")
    pt.add_argument("--ctx", type=int, default=None,
                    help="覆盖上下文长度（须与 prep --ctx 一致，如 512）")
    pt.add_argument("--mix-every", type=int, default=0,
                    help="记忆交错：每 N 层读一次记忆（0=只在最后读一次）")
    pt.add_argument("--mix-share", action="store_true",
                    help="多层共享同一次记忆读出（只读一次，后续复用）")
    pt.add_argument("--no-rope", dest="rope", action="store_false",
                    default=True,
                    help="退回学习式绝对位置（只用于兼容旧 ckpt；默认 RoPE）")
    pt.add_argument("--corpus-ratio", type=float, default=0.5,
                    help="joint 批里语料占比（默认 0.5；压语料模板可设 0.25）")
    pt.add_argument("--epochs", type=float, default=0.0,
                    help="joint 阶段按轮数跑：无放回打乱，每轮覆盖全部对话样本，"
                         "步数自动换算（优先于 --steps）")
    pt.add_argument("--prefix-drop", type=float, default=0.0,
                    help="答案前缀打洞率（如 0.15）：让答案局部前缀不可靠，"
                         "强制模型在每个位置回看问题")
    pt.add_argument("--fact-weight", type=float, default=0.0,
                    help="事实字加权 α（如 0.5）：按目标 token 频率给权重 "
                         "w=1+α·clip(log(p_med/p),0,2)，让低频专名/数字主导梯度")
    pt.add_argument("--rank-weight", type=float, default=0.0,
                    help="答案级排序损失 λ（如 0.5）：同题正/负答案的整句似然差 "
                         "应拉开；负例来自同模板不同实体的真实答案")
    pt.add_argument("--rank-pairs", type=int, default=40000,
                    help="--rank-weight>0 时挖多少组真实负例")
    pt.add_argument("--intent-weight", type=float, default=0.3,
                    help="意图头权重（0=关；无 data/intent.jsonl 时用规则标注）")
    pt.add_argument("--stream", nargs="?", const="auto", default="auto",
                    metavar="JSONL",
                    help="在线语料（默认开，不读 corpus.npy）：不给路径时用 "
                         "BLM_CORPUS/默认语料；指定路径则用它")
    pt.add_argument("--no-stream", dest="stream", action="store_const",
                    const=None,
                    help="改用离线 corpus.npy（多 epoch 长训，省重复 tokenize）")
    pt.add_argument("--resume", action="store_true")
    pt.add_argument("--save-every", type=int, default=200)
    pt.add_argument("--memory", action="store_true",
                    help="用检索上下文样本（dialogues_mem.pt）训练")
    pt.add_argument("--reconstruct", action="store_true",
                    help="用重构样本（dialogues_rec.pt）训练，带 span 对齐监督")

    pc = sub.add_parser("chat", help="对话")
    pc.add_argument("--temp", type=float, default=0.8)
    pc.add_argument("--max-new", type=int, default=80)
    pc.add_argument("--top-k", type=int, default=40)
    pc.add_argument("--top-p", type=float, default=0.9)
    pc.add_argument("--rep-penalty", type=float, default=1.3)
    pc.add_argument("--no-repeat", type=int, default=3)
    pc.add_argument("--ckpt", default=None)
    pc.add_argument("--memory", action="store_true",
                    help="推理前先检索外部库")
    pc.add_argument("--multi-turn", action="store_true",
                    help="保留历史做多轮（默认单轮：与训练分布一致）")
    pc.add_argument("--refuse", type=float, default=0.0,
                    help="拒答阈值：检索无命中且 min 置信低于该值时回“我不确定”（0=关）")
    pc.add_argument("--repeat-stop", type=int, default=8,
                    help="文本级重复终止：末尾 N 字符在前文出现过就停（0=关）")

    sub.add_parser("info", help="查看产物")
    pe = sub.add_parser("eval", help="未见问法采样")
    pe.add_argument("--max-new", type=int, default=60)
    pe.add_argument("--temp", type=float, default=0.8)
    pe.add_argument("--ckpt", default=None)
    pe.add_argument("--memory", action="store_true",
                    help="检索式评估：库内问题 + 库外问题")
    pe.add_argument("--n-mem", type=int, default=6,
                    help="库内抽检条数")
    pe.add_argument("--pairs", default=None,
                    help="真实问答文件（建议 held-out）：输出相关性/命中率等指标")
    pe.add_argument("--n", type=int, default=200,
                    help="--pairs 时抽样条数")
    pe.add_argument("--turns", type=int, default=1,
                    help="多轮评估：用文件里紧邻的前 N-1 组问答拼历史（1=单轮）")
    pe.add_argument("--greedy", action="store_true",
                    help="贪心解码（temp≈0 / top_k=1 / 关重复惩罚），测“逐字复述/记忆”")
    pe.add_argument("--top-k", type=int, default=40,
                    help="采样截断（--greedy 时被覆盖为 1）")
    pe.add_argument("--rep-penalty", type=float, default=1.3,
                    help="重复惩罚（1.0=关；--greedy 时强制 1.0）")
    pe.add_argument("--no-repeat", type=int, default=3,
                    help="禁 n-gram 重复（0=关；--greedy 时强制 0）")

    a = p.parse_args()
    if a.cmd == "prep":
        trainer.prep(a.max_chars, a.min_freq, a.dialogues_only, a.corpus_only,
                     a.memory, a.reconstruct, a.bpe, a.ctx, a.max_dialogues,
                     a.bpe_chars, skip_corpus=a.no_corpus,
                     extra=a.add_dialogue)
    elif a.cmd == "train":
        shape = {k: v for k, v in (("d", a.d), ("n_layer", a.n_layer),
                                   ("n_head", a.n_head), ("ctx", a.ctx),
                                   ("mix_every", a.mix_every)) if v}
        if a.mix_share:
            shape["mix_share"] = True
        if not a.rope:
            shape["rope"] = False
        trainer.train(a.stage, a.steps, a.bs, a.lr, a.small, a.resume,
                      save_every=a.save_every, big=a.big, memory=a.memory,
                      reconstruct=a.reconstruct, shape=shape,
                      corpus_ratio=a.corpus_ratio, epochs=a.epochs,
                      stream=a.stream, prefix_drop=a.prefix_drop,
                      fact_weight=a.fact_weight, rank_weight=a.rank_weight,
                      rank_pairs=a.rank_pairs, intent_weight=a.intent_weight)
    elif a.cmd == "chat":
        sample.chat(a.temp, a.max_new, a.ckpt, a.top_k, a.top_p,
                    a.rep_penalty, a.no_repeat, a.memory, a.multi_turn,
                    a.refuse, a.repeat_stop)
    elif a.cmd == "eval":
        temp, top_k, rp, nr = a.temp, a.top_k, a.rep_penalty, a.no_repeat
        if a.greedy:
            # 复述/记忆必须用贪心：重复惩罚与 nucleus 会主动打散逐字输出
            temp, top_k, rp, nr = 0.01, 1, 1.0, 0
        if a.pairs:
            evaluator.pairs_run(a.pairs, a.n, a.max_new, temp, a.ckpt,
                                a.memory, top_k=top_k, rep_penalty=rp,
                                no_repeat=nr, turns=a.turns)
        else:
            evaluator.run(a.max_new, temp, a.ckpt, a.memory, a.n_mem,
                          top_k, rp, nr)
    elif a.cmd == "info":
        for name in ("vocab.json", "corpus.npy", "dialogues.pt",
                     "dialogues_mem.pt", "dialogues_rec.pt", "ckpt.pt"):
            path = os.path.join(trainer.ART, name)
            if os.path.exists(path):
                print(f"{name:<16} {os.path.getsize(path)/1e6:.2f} MB")
            else:
                print(f"{name:<16} -")
        sd = os.path.join(trainer.ART, "dialogues_shards")
        if os.path.isdir(sd):
            sz = sum(os.path.getsize(os.path.join(sd, f)) for f in os.listdir(sd))
            print(f"{'dialogues_shards':<16} {sz/1e6:.2f} MB "
                  f"({len(os.listdir(sd)) - 1} 片)")


if __name__ == "__main__":
    main()
