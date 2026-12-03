# -*- coding: utf-8 -*-
"""排序探针：同一问句下 s(Q,A+) > s(Q,A-) 的比例（§38 判据）。

A- 取"同模板、不同实体"的另一条**真实**答案（`corpus.mine_rank_pairs`），
s = 答案 token 的平均对数似然。训练前后用同一口径各跑一次，才知道
`--rank-weight` 有没有真的把"答案配不配"拉开。

python -m blm.smoke.rank_probe --art artifacts_mix
"""
from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F

from .. import corpus as C
from ..net.brain import BrainNet, Config, load_state_compat
from ..vocab import A, BOS, EOS, U, load_vocab

BLM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(BLM, "artifacts")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _margins(model: BrainNet, vocab, triples: list[dict], bs: int) -> list[float]:
    """逐组算 s(Q,A+) − s(Q,A-)；批次内正负相邻。"""
    out: list[float] = []
    for lo in range(0, len(triples), bs):
        chunk = triples[lo:lo + bs]
        rows, masks = [], []
        for it in chunk:
            head = [BOS, U, *vocab.encode(it["q"]), A]
            for ans in (it["pos"], it["neg"]):
                a_ids = vocab.encode(ans)
                ids = [*head, *a_ids, EOS]
                rows.append(ids)
                masks.append([0.0] * len(head) + [1.0] * (len(a_ids) + 1))
        T = max(len(r) for r in rows)
        x = torch.zeros((len(rows), T), dtype=torch.long)
        y = torch.zeros_like(x)
        m = torch.zeros((len(rows), T))
        for i, (ids, mk) in enumerate(zip(rows, masks)):
            x[i, :len(ids) - 1] = torch.tensor(ids[:-1])
            y[i, :len(ids) - 1] = torch.tensor(ids[1:])
            m[i, :len(mk)] = torch.tensor(mk)
        logp = F.log_softmax(model(x.to(DEV))["logits"], -1).gather(
            -1, y.to(DEV).unsqueeze(-1)).squeeze(-1).cpu()
        s = (logp * m).sum(-1) / m.sum(-1).clamp(min=1.0)
        for i in range(0, len(rows), 2):
            out.append(float(s[i] - s[i + 1]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default=os.environ.get("BLM_ARTIFACTS") or ART)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=400, help="探针组数")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--scan", type=int, default=0,
                    help="参与挖负例的问答条数（0=全量）")
    a = ap.parse_args()

    ck_path = a.ckpt or os.path.join(a.art, "ckpt.pt")
    vocab = load_vocab(os.path.join(a.art, "vocab.json"))
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = BrainNet(Config.from_dict(ck["cfg"])).to(DEV)
    load_state_compat(model, ck["state"])
    model.eval()
    print(f"[rank] ckpt={ck_path} step={ck.get('step')} "
          f"stage={ck.get('stage') or '未知'}")

    triples = C.mine_rank_pairs(C.load_qa_pairs(max_dialogues=0),
                                max_pairs=a.n, scan=a.scan, probe=True)
    if not triples:
        print("[rank] 没挖到负例：检查 my.jsonl 是否可读")
        return
    ms = _margins(model, vocab, triples, a.bs)
    pos = [x for x in ms if x > 0]
    neg = [x for x in ms if x <= 0]
    print(f"[rank] 真实负例 {len(triples)} 组，"
          f"s(Q,A+) > s(Q,A-) = {len(pos) / len(ms):.1%}")
    print(f"[rank] 平均 margin {sum(ms) / len(ms):+.3f} nats/token "
          f"(正 {sum(pos) / max(len(pos), 1):+.3f} / "
          f"负 {sum(neg) / max(len(neg), 1):+.3f})")
    for it in triples[:2]:
        print(f"  Q={it['q'][:30]}  A+={it['pos'][:20]}  A-={it['neg'][:20]}")


if __name__ == "__main__":
    main()
