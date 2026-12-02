# -*- coding: utf-8 -*-
"""汇出评估：用「从未训练过的语料尾部」量 held-out CE，和训练窗口 CE 对比。

为什么需要它：`metrics.jsonl` 里的 `lm`/`lm_corpus` 都是**训练窗口**上的损失，
数据变多、模型变大时它一定会降，不能用来判断"能力是不是真的涨了"。这里从语料源
尾部取一段训练没消费过的文本（`prep` 总是从文件开头顺序消费，`--max-chars` 之后
的内容必然未见过），用同一套词表编码，量纯生成头 CE。

判据（`gap = heldout - train`）：
- gap 明显 > 0 且两者都高 → 数据/目标受限，加数据会降 CE；
- gap ≈ 0 且都高 → 泛化已经到底，需要换目标或加容量；
- 换 N/D 后 heldout CE 下降 → 扩大有效（§14.1 的反例就是这么测出来的）。

python -m blm.smoke.holdout_ce
python -m blm.smoke.holdout_ce --ckpt artifacts_big/ckpt.pt --skip-chars 50000000
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from .. import corpus as C
from ..net.brain import BrainNet, Config, load_state_compat
from ..vocab import load_vocab

BLM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(BLM, "artifacts")


def _windows(arr, ctx: int, n: int, seed: int) -> list[np.ndarray]:
    rs = np.random.RandomState(seed)
    hi = len(arr) - ctx - 1
    starts = rs.randint(0, hi, size=n)
    return [np.asarray(arr[s:s + ctx + 1]) for s in starts]


@torch.no_grad()
def _ce(model: BrainNet, wins: list[np.ndarray], ctx: int, bs: int) -> float:
    """纯生成头 CE（不含复制头混合），与 §29.5 口径一致。"""
    loss, cnt = 0.0, 0
    for i in range(0, len(wins), bs):
        w = np.stack([x[:ctx + 1] for x in wins[i:i + bs]])
        x = torch.from_numpy(w[:, :-1].astype(np.int64))
        y = torch.from_numpy(w[:, 1:].astype(np.int64))
        logits = model(x)["logits"]
        loss += float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1),
            reduction="sum"))
        cnt += y.numel()
    return loss / max(cnt, 1)


def _heldout_ids(vocab, skip_chars: int, need_chars: int) -> np.ndarray:
    """从语料源顺序读到 skip_chars 之后，再取 need_chars 个字符并编码。"""
    seen, keep = 0, []
    for t in C.iter_texts(C.CORPUS_SRC):
        if seen + len(t) <= skip_chars:
            seen += len(t)
            continue
        keep.append(t)
        seen += len(t)
        if sum(len(s) for s in keep) >= need_chars:
            break
    blob = "".join(keep)[:need_chars]
    if not blob:
        raise RuntimeError(f"语料源里没有跳过 {skip_chars} 字符后的内容: {C.CORPUS_SRC}")
    return np.asarray(vocab.encode(blob), dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default=os.environ.get("BLM_ARTIFACTS") or ART)
    ap.add_argument("--ckpt", default=None, help="默认 <art>/ckpt.pt，可给相对 blm/ 或绝对路径")
    ap.add_argument("--skip-chars", type=int, default=50_000_000,
                    help="跳过语料源开头的字符数（prep 从开头顺序消费）")
    ap.add_argument("--chars", type=int, default=400_000, help="held-out 取多少字符")
    ap.add_argument("--n-win", type=int, default=512, help="每边评估窗口数")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()

    ck_path = a.ckpt or "ckpt.pt"
    if not os.path.isabs(ck_path):
        # 先按当前目录解析（如 blm/artifacts_big/ckpt.pt），找不到再当 <art>/ 下的文件名
        ck_path = ck_path if os.path.exists(ck_path) else os.path.join(a.art, ck_path)
    vocab = load_vocab(os.path.join(a.art, "vocab.json"))
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["cfg"])
    model = BrainNet(cfg).eval()
    load_state_compat(model, ck["state"])
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[holdout] ckpt={ck_path} step={ck.get('step')} stage={ck.get('stage') or '未知'} "
          f"params={n_par / 1e6:.2f}M ctx={cfg.ctx} 位置={'rope' if cfg.rope else 'abs'}")

    ids = _heldout_ids(vocab, a.skip_chars, a.chars)
    held = _windows(ids, cfg.ctx, a.n_win, seed=1)
    ce_hd = _ce(model, held, cfg.ctx, a.bs)
    print(f"[holdout] 跳过 {a.skip_chars / 1e6:.0f}M 字符后取 {a.chars / 1e3:.0f}k 字符 "
          f"-> {len(ids)} token，窗口 {len(held)}")
    print(f"[holdout] held-out CE = {ce_hd:.4f} nats  (ppl {np.exp(ce_hd):.1f})")

    cpath = os.path.join(a.art, "corpus.npy")
    if not os.path.exists(cpath):
        print("[holdout] 没有 corpus.npy，跳过训练窗口对照")
        return
    arr = np.load(cpath, mmap_mode="r")
    ce_tr = _ce(model, _windows(arr, cfg.ctx, a.n_win, seed=0), cfg.ctx, a.bs)
    print(f"[holdout] train CE     = {ce_tr:.4f} nats  (ppl {np.exp(ce_tr):.1f})")
    print(f"[holdout] gap          = {ce_hd - ce_tr:+.4f} nats")


if __name__ == "__main__":
    main()
