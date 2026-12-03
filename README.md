# blm — 可训练功能链语言模型

`blm` 是一个**完全从零训练**的中文对话模型实现：不加载任何外部预训练权重，
所有参数都由自己的数据与调度训出来。核心思路是把语言能力拆成一条**可微分的
功能链**——感知、指代、对话状态、语义记忆、置信/元认知、意图、策略、表达——
每一环都参与梯度回传，而不是用规则、模板或硬查表拼接（那是上一代 e6 的做法，
本代全部替换为可微实现）。

仓库当前是第七代实现（前身为 `e6`）。

## 能力一览

| 功能 | 形式 | 模块 | 是否参与训练 |
|---|---|---|---|
| 感知 | `h⁰ = E[x] + P[pos]` | `Perception` | ✅ |
| 主干 | `h = Block^L(h⁰)`（因果注意力 + GELU FFN + LayerNorm） | `Block` | ✅ |
| 指代/省略 | `r_t = Σ_{i≤t} α_ti v_i`，逐位置因果池化 | `Reference` | ✅ |
| 对话状态 | `s_t = GRU(s_{t-1}, [h_t; r_t])` | `State` | ✅ |
| 语义记忆 | `m = Σ_j β_j v_j`，槽位 `K,V` 软检索 | `Memory` | ✅ |
| 置信/元认知 | `c_t = σ(w·h'_t)`，自监督（误差越小越自信） | `ConfHead` | ✅ |
| 意图/语用 | `u = softmax(W_u·h'_T)` | `IntentHead` | ✅ |
| 策略 | `π_t = softmax(W_a·h'_t)` | `PolicyHead` | ✅ |
| 表达 | `p(y_t) = softmax(W_e·h'_t)`，`W_e` 与 `E` 共享 | `lm` | ✅ |
| 逐字复制 | 门控 + 指针，从上下文拷专名/数字/术语 | `CopyHead` | ✅ |
| 外部事实记忆 | 字符 bigram + IDF 检索，无参数、不参与梯度 | `net/retrieval.py` | ❌ |

条件注入：`h'_t = h_t + FiLM_s(s_t) + FiLM_m(m)`，`FiLM` 零初始化，由训练自己
学出"状态与记忆如何影响措辞"。

## 设计原则

1. **单模型、多段调度**：不是一个任务一个模型，而是同一套参数先语料预热
   （`stage=lm`）、再对话联合（`stage=joint`），联合阶段所有模块一起解冻。
2. **只用真实数据**：不合成训练对话；对话能力来自真实 SFT / 问答语料，
   语料只做语言底子。
3. **训练期全分布，推理期才采样**：训练全程 teacher forcing + 分布输出，
   `argmax`/采样只出现在推理，避免训练/推理指标脱节。
4. **规模全参数化**：词表（字符级 / BPE）、上下文长度、对话条数、模型宽度深度
   都能从命令行切换，换机器只改环境变量，不改代码。
5. **可解释的失败**：置信头、复制门控、轮次角色头都是可单独观测的指标，
   出问题能定位到具体环节，而不是"loss 不降"。

## 训练路线

```
prep ──▶ corpus.npy + dialogues*.pt
             │
             ├─ stage=lm      语料 next-token 预热（语言底子）
             └─ stage=joint   对话窗口 + 语料窗口混批，端到端联合
                    ├─ --memory       检索记忆样本（教模型用外部事实）
                    └─ --reconstruct  重构样本（教部分逐字复制）
```

对话数据打包格式（`<u>` 用户轮、`<a>` 助手轮；loss 从**最后一个用户 token** 起算——
即包含「预测 `<a>`」和整段助手回复，直到「预测 `<eos>`」，用户轮本身不计损失）：

```
<bos> <u> 用户1 <a> 助手1 <eos> <u> 用户2 <a> 助手2 <eos>
```

特殊 token 固定占 id 0–5：`<pad> <unk> <bos> <eos> <u> <a>`。

> ⚠️ **做多轮对话时不要带 `--memory`。** memory 样本是
> `<u>Q<a>RET<eos><u>Q<a>GOLD`，`RET` 与 `GOLD` 讲同一个事实，导致「照抄上一段
> `<a>`」成为合法解；训完模型会把历史里的回答原样抄到新位置，1/3 轮历史的探针
> dice 从 0.047 掉到 0.004。详见 `ARCHITECTURE.md` §31。修好样本构造之前，
> 单轮检索与多轮对话只能二选一。

## 规模参考

| 配置 | d / L / H | ctx | 参数量（字符级） | 用途 |
|---|---|---|---|---|
| `--small` | 96 / 2 / 2 | 64 | ≈0.8M | 链路冒烟 |
| `--big` | 384 / 6 / 6 | 192 | 15.4M | 早期正式训练 |
| 推荐（BPE 32k） | 512 / 8 / 8 | 512 | 46.1M | 当前远端配方 |

参数量随词表增长（BPE 32k 时同架构 +13M 左右，来自输入输出共享的嵌入）。
经验口径：语料 token 数 / 参数量在 **4–8** 之间比较健康；低于 3 会明显背模板。

> 源码目录与部署包名都是 `blm`，下文命令本地、远端通用。
> 环境变量用 `BLM_*`（旧名 `E7_*` 仍兼容）。

## 依赖

```bash
pip install torch numpy
pip install tokenizers      # 仅使用 BPE 词表时需要
```

Python ≥ 3.10，CPU 可跑（慢），GPU 自动使用。

## 数据

只需要两份原始数据，其余全部由 `prep` 生成：

| 文件 | 说明 |
|---|---|
| `data/my.jsonl` | 真实问答，字段 `question` / `answer`，约 27 万条 |
| `pretrain_t2t_mini.jsonl` | 预训练语料（用 `BLM_CORPUS` 指定路径，默认是 Windows 本地路径） |

也支持 SFT 的 `{"conversations": [{"role": ..., "content": ...}]}`（或 `from`/`value`）
格式，直接把这类文件指给 `BLM_MYQA` / `BLM_CORPUS` 即可，语料取全部轮次、问答取
相邻的 user→assistant 轮：

多轮对话可另并额外数据源（不入库，出处/许可见 `docs/data_sources.md`），用可重复的
`--add-dialogue NAME[:N][:k=v]` 指定（N=条数上限，省略用源默认；`k=v` 覆盖该源的过滤参数）：

| 名字 | 文件 | 说明 |
|---|---|---|
| `lccc` | `data/lccc/lccc_base_*.jsonl.gz` | LCCC base（MIT）；`min_utt` 控制是否只要真多轮 |
| `slim_lccc` | `data/slim_lccc/LCCC_sharegpt_10K.jsonl` | Slim-LCCC-zh（Apache-2.0），1 万段 / 3.8 轮 |
| `naturalconv` | `data/naturalconv/dialog_release.json` | NaturalConv（腾讯 AI Lab），1.99 万段，无角色标签 |

```bash
python -m blm.run prep --dialogues-only \
    --add-dialogue lccc:20000:min_utt=3 --add-dialogue slim_lccc --add-dialogue naturalconv
```

新增数据源只需在 `corpus.DIALOGUE_SOURCES` 注册一行（loader + 默认上限 + 默认参数），
CLI 与 `prep`/`build_dialogues` 都不用改。后两份的路径可用 `BLM_SLIM_LCCC` /
`BLM_NATURALCONV` 覆盖。

换机器不用改代码，直接给环境变量：

```bash
export BLM_MYQA=/mnt/workspace/blm/data/my.jsonl
export BLM_CORPUS=/mnt/workspace/data/pretrain_t2t_mini.jsonl
```

`BLM_CORPUS` 支持**多份拼接**：用 `os.pathsep`（Linux `:`、Windows `;`）分隔，
或直接给一个目录（按文件名排序读 `.jsonl/.json/.txt/.md`）。纯文本按空行切段。
`--max-chars` 是总量预算，先花在列表靠前的源上。

```bash
# 混合：指令语料 + 清理后的名著文本
export BLM_CORPUS="/data/pretrain_t2t_mini.jsonl:/data/hlm.clean.txt:/data/xyj.clean.txt"
```

`data/mz/` 里的红楼梦、西游记是外部原始文本（有 OCR 乱码、版权页、脚注角标、
网站水印），清理成 `*.clean.txt` 后才能进语料，规则见 `ARCHITECTURE.md` §30.3。
`tinyshakespeare.txt` 是英文，中文 BPE 会切碎，不要放进去。

`data/`、`artifacts/` 不进仓库。

## 从头训练

```bash
# 1) 词表 + 语料 + 普通对话（默认只取 200 万字，要全量必须给 --max-chars）
python -m blm.run prep --max-chars 100000000

# 2) 派生样本（保持词表）
python -m blm.run prep --dialogues-only --memory        # 检索记忆样本
python -m blm.run prep --dialogues-only --reconstruct   # 重构样本（span 对齐）

# 3) 语料预热
python -m blm.run train --stage lm --big --steps 20000 --bs 16 --lr 3e-4 --save-every 1000

# 4) 联合训练：重构 1/2 + 普通对话 1/4 + 语料 1/4
python -m blm.run train --stage joint --reconstruct --big --resume \
    --steps 6000 --bs 16 --lr 5e-5 --save-every 500
```

注意：

- `--big` = d384/6 层/ctx192；`dialogues_mem.pt`、`dialogues_rec.pt` 按 ctx192 构建，
  `--memory` / `--reconstruct` 不能配 `--small`。
- 改过 `prep --ctx` 就必须在 train 传同样的 `--ctx`（如 `--ctx 512`），
  否则样本会被截断到模型 ctx，长对话白建。
- 续训 lr 不要超过 5e-5：1.5e-4 实测会把 bpc 从 2.24 抬到 3.2。
- 产物约 1.5 GB（`corpus.npy` 400MB、`dialogues*.pt` ~400MB、`ckpt.pt` 194MB）。

## 放大模型

`--big` 固定 d384/6 层/6 头（15.4M）。用 `--d` `--n-layer` `--n-head` 覆盖即可放大
（ctx 保持 192，样本不用重建；尺寸变了就不能 `--resume`）：

| d / L / H | 参数 | 权重+AdamW |
|---|---|---|
| 384 / 6 / 6（`--big`） | 15.4M | 0.19 GB |
| 512 / 8 / 8 | 32.6M | 0.39 GB |
| 640 / 10 / 10 | 59.8M | 0.72 GB |
| 768 / 12 / 12 | 99.3M | 1.19 GB |

```bash
python -m blm.run train --stage lm --d 512 --n-layer 8 --n-head 8 \
    --steps 20000 --bs 16 --lr 3e-4 --save-every 1000
```

数据量提醒：语料只有 1 亿字（`--max-chars 100000000`）时，按 20 token/参数 的粗略
口径，32M 参数需要 ~6.5 亿 token ≈ 21 万步（bs16/ctx192）；再大就会欠拟合数据、
先过拟合那 1.7 万条重构样本。当前数据下建议不超过 32M。

## 按轮训练（`--epochs`）

默认 joint 是**有放回**随机抽（`random.choices`），`--steps` 与数据量没有换算关系：
跑满「样本数/每步条数」步只覆盖 63% 的样本，要 95% 得 3 倍步数。

给 `--epochs N` 改成**按轮无放回**：轮内打乱、每轮每条样本恰好见一次，步数自动算。

```
步数 = ceil(样本数 × N / 每步对话条数)
每步对话条数 = bs - round(bs × corpus_ratio)
```

```bash
# QA-only 25.4 万条，bs16 + ratio0.25 → 每步 12 条 → 1 轮 21180 步
python -m blm.run train --stage joint --big --resume --epochs 1 \
    --bs 16 --lr 3e-5 --corpus-ratio 0.25
```

启动时打印换算：

```
[epoch] 样本 254165 × 1 轮，每步取 12 条 → 21180 步（无放回打乱，每轮全覆盖）
```

注意：

- `--epochs` 优先于 `--steps`，实际步数看日志那行；
- 只控制**对话批**的覆盖，语料批仍是无限流随机窗口（`bpc` 与旧实验可比）；
- 原来「有放回 4000 步」约等于 0.15 轮，换算成按轮跑要相应降 lr / 减轮数，
  否则同一份数据被反复强化会过拟合。机制细节见 `ARCHITECTURE.md` §32。

## 记忆交错（`--mix-every`）

默认 `0`：所有 block 跑完后统一读一次记忆（旧行为）。设成 `N` 表示**每 N 层**用当前层
隐状态读一次记忆并做 FiLM 调制；对话状态（GRU）仍然只算一次、全局调制，避免串行
开销翻倍。`Memory`/`FiLM` 参数各层共享，**参数量不变**，旧 ckpt 仍可加载。

加 `--mix-share` 则**多层共享同一次读出**（只读一次，后续混合点复用），属于一致性/正则
手段；不加则每个混合点按各自层隐状态重新读。

```bash
python -m blm.run train --stage joint --memory \
    --d 512 --n-layer 8 --n-head 8 --ctx 512 --mix-every 2 --resume --steps 4000
```

建议先在 `--memory` 训练把记忆激活（`gate_span` 明显高于 `gate_free`）之后再开，
详见 `ARCHITECTURE.md` §23。

## 切换词表（字符级 / BPE）

默认字符级（1 token = 1 字）。加 `--bpe 32000` 改为 ByteLevel BPE，special 固定占
id 0–5（`<pad> <unk> <bos> <eos> <u> <a>`），其余 token 从 6 开始。

```bash
# 只训分词器（CPU，写 artifacts/tokenizer.json + vocab.json）
python -m blm.run prep --corpus-only --bpe 32000

# 用 BPE + ctx512 + 全量对话重建全部数据（vocab.json 会带 "kind": "bpe"）
python -m blm.run prep --bpe 32000 --bpe-chars 50000000 --ctx 512 \
    --max-dialogues 0 --max-chars 490000000
python -m blm.run prep --dialogues-only --memory --ctx 512 --max-dialogues 0
python -m blm.run prep --dialogues-only --reconstruct --ctx 512 --max-dialogues 0

# 训练时 ctx 对齐（否则样本被截断）
python -m blm.run train --stage lm --d 512 --n-layer 8 --n-head 8 --ctx 512 \
    --steps 60000 --bs 16 --lr 3e-4 --save-every 2000 --resume

python -m blm.run train --stage joint \
    --d 512 --n-layer 8 --n-head 8 --ctx 512 --resume \
    --steps 24000 --bs 16 --lr 1e-4 --save-every 2000

python -m blm.run train --stage joint --memory \
    --d 512 --n-layer 8 --n-head 8 --ctx 512 --mix-every 2 --mix-share --resume \
    --steps 4000 --bs 16 --lr 5e-5 --save-every 1000

# 测试
python -m blm.run eval --temp 0.5 --max-new 60     # 横幅应为 阶段=joint

```

`--ctx`（默认 192）是对话样本的截断长度，`--max-dialogues`（默认 50000，0=全量）
是对话条数上限。两者只影响 `prep` 产物，需与训练的 `--ctx` 保持一致。



要点：

- `vocab.json` 的 `kind` 决定加载实现，训练/推理/评估自动识别，不用改命令；
- 字符级和 BPE 的产物互不兼容，换词表必须整套重建，且不能 `--resume` 旧 ckpt；
- 用 `BLM_ARTIFACTS` 把两套实验分目录，避免互相覆盖；
- BPE 下 `corpus.npy` 存 uint16（vocab < 65536），体积减半；
- 重构样本的 span 对齐已按 `encode_offsets` 做字符→token 映射（单测 9/9 命中），
  不用再假设"字符下标 = token 下标"。

## 远端从头训练（BPE + ctx512 + 全量对话）

这是 42M 级别的推荐配方：BPE 消除拉丁碎片，ctx512 容纳多轮，全量对话喂够样本。
产物放独立目录，不与旧实验互相覆盖。

```bash
cd /mnt/workspace
cat > blm.env <<'EOF'
# 产物目录沿用旧名 e7_bpe512，避免打断正在跑的训练；新实验可直接改成 blm_xxx
export BLM_ARTIFACTS=/mnt/workspace/e7_bpe512
export BLM_CORPUS=/mnt/workspace/minilm/data/sft/sft_t2t_mini.jsonl
export BLM_MYQA=/mnt/workspace/minilm/data/sft/moss_sft.jsonl
EOF
source blm.env
mkdir -p $BLM_ARTIFACTS
```

### 1. 建数据（顺序不能换）

```bash
# 1.1 词表(32k BPE) + corpus.npy + dialogues.pt
nohup python -m blm.run prep --bpe 32000 --bpe-chars 50000000 \
    --ctx 512 --max-dialogues 0 --max-chars 600000000 \
    > $BLM_ARTIFACTS/prep.log 2>&1 &

# 1.2 检索记忆样本
python -m blm.run prep --dialogues-only --memory --ctx 512 --max-dialogues 0
# 1.3 重构样本（最慢，单跑）
python -m blm.run prep --dialogues-only --reconstruct --ctx 512 --max-dialogues 0
```

`dialogues` 必须是几万以上；0 或几百说明 `BLM_MYQA` 指错文件或格式不被识别。

### 2. 校验（跳过这步可能白跑几小时）

```bash
python - <<'EOF'
import os, torch
from blm.vocab import Vocab
from blm.net.train import ART
v = Vocab.load(os.path.join(ART, 'vocab.json'))
print('vocab', len(v), getattr(v, 'kind', 'char'))
for n in ('dialogues.pt', 'dialogues_mem.pt', 'dialogues_rec.pt'):
    d = torch.load(os.path.join(ART, n), weights_only=False)
    print(n, len(d), '解码=', repr(v.decode(d[0]['x'][:40])))
EOF
```

要求：`kind=bpe`、三个缓存解码出**正常中文**。`prep` 会在缓存旁写
`.meta.json`（词表大小/kind/ctx），`train` 加载时校验，词表对不上直接抛错。

### 3. lm 段

```bash
nohup python -m blm.run train --stage lm \
    --d 512 --n-layer 8 --n-head 8 --ctx 512 \
    --steps 60000 --bs 16 --lr 3e-4 --save-every 2000 \
    > $BLM_ARTIFACTS/lm.log 2>&1 &
```

停的时候：每 5000 步看一次 bpc，连续两个窗口均值差 < 0.03 即可停（不必跑满），
然后 `cp $BLM_ARTIFACTS/ckpt.pt $BLM_ARTIFACTS/ckpt_lm_final.pt`。

### 4. joint：纯对话（1 个 epoch）

```bash
nohup python -m blm.run train --stage joint \
    --d 512 --n-layer 8 --n-head 8 --ctx 512 --resume \
    --steps 30000 --bs 16 --lr 1e-4 --save-every 2000 \
    > $BLM_ARTIFACTS/joint_plain.log 2>&1 &
```

步数按 `对话条数 / (bs/2)` 估：每步只有一半批次是对话，25 万条约 31k 步。
3k 步只覆盖 0.8%，看不到 `lm_dlg` 下降是算术问题。

### 5. joint：记忆样本（教它用检索）

```bash
cp $BLM_ARTIFACTS/ckpt.pt $BLM_ARTIFACTS/ckpt_joint_plain.pt
nohup python -m blm.run train --stage joint --memory \
    --d 512 --n-layer 8 --n-head 8 --ctx 512 --resume \
    --steps 4000 --bs 16 --lr 5e-5 --save-every 1000 \
    > $BLM_ARTIFACTS/joint_mem.log 2>&1 &
```

> 这一步产出的 ckpt 不能直接用来做多轮（会抄上一轮回答），要做多轮请回到第 4 步
> 的纯对话权重，或等 memory 样本修好。见 `ARCHITECTURE.md` §31。

### 6.多轮

```bash
# 重建对话缓存（只动用对话，不碰语料/词表）
python -m blm.run prep --dialogues-only --add-dialogue lccc:20000:min_utt=4

# 之后正常续训
python -m blm.run train --stage joint --resume --steps 4000 --lr 5e-5

python -m blm.run chat --multi-turn          # 多轮对话

```

`min_utt=4` 是关键：LCCC 里 2 段的单轮有 364 万条，`min_utt 2/3` 会把它们
全拉进来（和 `my.jsonl` 同质），只有 `4` 才是「≥2 轮」的真多轮（约 93.6 万条）。
另外多轮训练**不要**带 `--memory`，理由见 `ARCHITECTURE.md` §31。

### 7. 验收

```bash
# 用真实数据抽检（不要用 hi/你好 这类未出现在对话集里的输入）
python - <<'EOF'
import random
import blm.net.sample as S
from blm import corpus as C
from blm.vocab import BOS, U, A
m, v = S.load_model()
pairs = C.load_qa_pairs()
random.seed(1)
for q, gold in random.sample(pairs, 5):
    out, conf = S.reply(m, v, [BOS, U, *v.encode(q), A], max_new=60, temp=0.5)
    print("问:", q[:40]); print("它:", v.decode(out)[:80])
    print("金:", gold[:60]); print("---")
EOF

python -m blm.run eval --memory --n-mem 6 --temp 0.5   # 看"库内逐字命中 x/6"
```

| 阶段 | 指标 | 合格线 |
|---|---|---|
| prep | `[prep]` 输出 | vocab=32000、dialogues 几万以上 |
| lm | bpc | 稳在 4.4–4.7，且 5k 窗口不再降 |
| joint 纯对话 | `lm_dlg` | 降到 1.5 以下，`lm_corpus` 不超 3.4 |
| joint 记忆 | `lm_dlg` | 明显低于 2.0 |
| eval --memory | 库内逐字命中 | ≥ 3/6 |

### 踩过的坑

- **编码很慢**：`build_corpus` / `build_dialogues` 已改走 `encode_batch`
  （分别 256 行、2000 段一批），本地实测 BPE 快 5.7x；仍是单进程，别指望
  多卡并行。
- **BPE 转头直接 OOM**：`train_from_iterator` 会把整句当"词"计数，中文长句 +
  几亿字会吃掉全部内存（现象是 `已杀死`）。分词器只用 `--bpe-chars`（默认 5千万字）
  采样，与 `--max-chars`（语料体量）解耦；`build_corpus` 也已改成逐块 uint16，
  峰值从"两倍 int32"降到"一份 uint16"。
- **词表与对话缓存错位**：换 `--bpe` 时只重建了 `corpus.npy`，`dialogues*.pt`
  还是字符级 id，模型学到的是"任意 id 串映射"，`lm_dlg` 卡在 2.1 且 chat 全是乱码。
  换词表必须三步全重建；现在有 `.meta.json` 指纹校验兜底。
- **`--save-every` 太大**：chat/eval 只读已落盘的 `ckpt.pt`，1000 步间隔下中断
  就等于什么都没存。调试期用 200–2000。
- **ckpt 未落盘就测**：chat 横幅会打印 `阶段=`，非 `joint` 时输出只是语料续写。
- **演练 OOD 输入**：`hi / 你好 / ？` 不在对话集里，模型只能退回语料分布（HTML/代码
  模板），这类结果不代表对话能力。
- **`--reconstruct` 会背样本**：1.7 万条重构样本几百步后 `lm_dlg≈0.03`，
  同时 `conf_acc≈conf_mean`（假校准）。要提升普通对话必须单独跑纯对话 joint。

## RoPE 位置编码（默认开启，`--no-rope` 退回）

默认是 RoPE：对 q/k 做旋转，去掉位置表，位置由**相对距离**决定。
`--no-rope` 退回 GPT-2 式**学习式绝对位置**（`P[pos]`，`ctx` 行），只用于兼容 §29.5
之前的旧 ckpt；续训时位置编码以 ckpt 里的 `cfg.rope` 为准，命令行不会覆盖它。

**为什么要开**：训练样本长度中位只有 42 token，位置表 `P[100..191]` 几乎没被训练过
（停在初始化 std=0.02）。多轮对话序列必然 100+ token，那些位置等于没有编码。RoPE 让
所有距离共享同一套频率参数，不存在"某个位置没训过"的盲区。

**代价**：`perception.pos` 消失，旧权重无处安放，**必须从头训练**，不能 `--resume`。

### 本地 RoPE 训练（独立目录，不覆盖已有模型）

```bash
# 1. 建独立产物目录（复制词表/语料/对话，保留原模型）
mkdir -p blm/artifacts_rope
cp blm/artifacts_bpe/{vocab.json,tokenizer.json,corpus.npy,dialogues.pt,*.meta.json} blm/artifacts_rope/

export BLM_ARTIFACTS=e:/workspace/llm/blm/artifacts_rope
export BLM_MYQA=e:/workspace/llm/blm/data/my.jsonl

# 2. lm 预热（本次实测 0.8 s/步，12 核 CPU）
python -m blm.run train --stage lm --steps 12000 --bs 8 --lr 3e-4 --ctx 192 --save-every 1000

# 3. joint（位置编码从 ckpt 继承；做多轮不要带 --memory，见 §31）
python -m blm.run train --stage joint --steps 2000 --bs 16 --lr 5e-5 --ctx 192 --resume

# 4. 推理 / 评估
python -m blm.run chat
python -m blm.run eval --greedy
```

本次本地训练的启动记录：

```
[train] stage=lm steps=12000 bs=8 lr=3e-4 d=256 L=4 ctx=192 rope=True device=cpu
[0060/12000] lm=7.176  bpc=10.354  gate=0.281      # 随机初始化 bpc=12.97
```

### RoPE 的判据（不是"感觉更好"）

| 指标 | 怎么看 |
|---|---|
| **位置分桶 CE** | 按答案 token 的绝对位置分桶 `[0,32) [32,64) [64,96) [96,192)`，若长位置 CE 不再显著高于短位置，说明位置表盲区已消除 |
| 参数量 | 比绝对位置版少 `ctx×d`（本地 192×256=49,152） |
| 相对性单测 | 同一向量在不同位置时 `q_m·k_n` 只依赖 `m-n`，极差应 ≈0（实测 1.9e-6） |

### 远端 RoPE + ctx512（多轮前置条件）

```bash
python -m blm.run prep  --add-dialogue lccc:20000:min_utt=3 --ctx 512 --bpe 32000
python -m blm.run train --stage lm    --steps 20000 --bs 16 --lr 3e-4 --ctx 512
python -m blm.run train --stage joint --steps 8000  --bs 16 --lr 1e-4 --ctx 512 --resume --memory
```

注意：RoPE 只解决"长位置不被位置编码拖累"，**不产生多轮能力**；多轮仍然需要多轮样本
占主导（见 §28.1 的实验：掺 6% 多轮数据无效）。

### 本地实测结果（`artifacts_rope` vs `artifacts_bpe`）

同一份数据副本，只换位置编码。lm 12000 步（bs8）→ joint 2000 步（bs16, `--memory`）。
这一版 joint 带了 `--memory`，因此**只能用于库内检索，不能做多轮**（原因见 §31）。

| 阶段 | 绝对位置表 | RoPE |
|---|---|---|
| lm @2760 步 | 7.27 bpc | **6.85** |
| lm 终点 | 7.26（4000 步停） | **5.50**（12000 步） |
| joint `lm_corpus` | 3.81（2 万步） | 3.89（2 千步） |

位置分桶**纯生成** CE（256 个语料窗口；训练日志的 `bpc` 含复制头混合，数值偏低约 0.26 nats）：

| 位置区间 | 绝对位置 | RoPE |
|---|---|---|
| `[0,32)` | 4.482 | 4.389 |
| `[32,64)` | 4.216 | 4.142 |
| `[64,96)` | 4.184 | 4.072 |
| `[96,192)` | 4.190 | 4.095 |

结论：RoPE 全面小优（≈ −0.09 nats），远端不退化；两个模型在训练长度内位置都已平坦，
所以收益来自整体建模效率，不是"远端被修好"。归纳探针 induction top1 2.0% → 3.5%，
绝对值仍低——那是数据/规模问题。

查看是否生效：`chat`/`eval`/`train` 横幅都有 `位置=rope|abs`，它读的是 `ckpt['cfg']['rope']`，
指错 `BLM_ARTIFACTS` 会显示 `abs`。推理代码无需任何分支，旋转在 `Block.forward` 内完成。

## 推理

```bash
python -m blm.run chat                      # 纯模型对话（不检索外部事实）
python -m blm.run chat --memory             # 先检索外部记忆再回答
python -m blm.run eval                      # 普通模式抽检
python -m blm.run eval --memory --n-mem 8   # 检索式评估：库内 + 库外
python -m blm.run info                      # 查看产物
```

`chat` 启动时会打印实际加载的 **ckpt 路径、词表路径与规模、训练阶段**：

```
[blm] ckpt=/mnt/workspace/e7_bpe512/ckpt.pt
[blm] vocab=/mnt/workspace/e7_bpe512/vocab.json (32000 tokens, bpe)
[blm] 功能链对话 | d=512 L=8 ctx=512 | 阶段=joint | 记忆=检索 | q 退出
```

阶段不是 `joint` 时会打印 `[warn]`——此时输出只是语料续写，不代表对话能力。

## 评估（held-out 问答）

`eval` 默认那 8 个通用问题只能看“有没有崩”，不能衡量准确率。用真实问答文件评估：

```bash
# 建议切一份未参与训练的 held-out 文件，否则分数会被记忆抬高
python -m blm.run eval --pairs data/heldout.jsonl --n 200 --temp 0.5 --max-new 60
python -m blm.run eval --pairs data/heldout.jsonl --n 200 --temp 0.5 --memory
```

输出一行汇总 + 前 3 条样例：

| 指标 | 含义 | 看什么 |
|---|---|---|
| 相关(dice≥0.15) | 输出与答案的字符 bigram Dice | 是否在答同一件事（治“牛头不对马嘴”） |
| 内容命中(覆盖≥0.5) | 答案被输出覆盖的比例 | 是否抄到原有内容（事实题关键） |
| **事实命中(召回≥0.8)** | 答案的“事实字”（剔掉虚词/标点）有多大比例出现在输出里 | **事实对不对**；dice/覆盖都会被“同开头套话”哄抬 |
| 空回复 | 第一步就 EOS / 特殊 token | 解码健康度 |
| 复读 | 单字占比 > 0.5 | 自环 |
| 中文占比 | 汉字字符比例 | 是否回退英文 |
| 平均长度 / 平均置信 | — | 是否被截断、置信能否当信号 |

注意：「内容命中」对很短的答案（如 5 个字）会偏乐观，比较不同模型时只看相对变化。
「事实命中」是 2026-12-03 加的：`artifacts_mix` 在 150 条 held-out 上
dice 28.7%、覆盖 9.3%，但**事实命中只有 2.0%、事实召回 0.25**——例如
「济南是哪个省的？」答成「济南是中国的一个直辖市，属于海淀区」，
dice 0.19 / 覆盖 0.57 都过线，事实却是错的。

### 事实字加权（`--fact-weight`）

`CE` 是逐 token 平均，低频事实字（专名/数字）被高频虚词稀释。这个开关按目标 token
在训练缓存里的频率加权：

```
w(t) = 1 + α · clip(log(p_med / p_t), 0, 2)
```

`α=0.5` 时常见字权重 1、最罕见的字最高 2。只作用于对话批，语料批不变。
`α=0` 是原来的行为（默认关闭）。


### 贪心评估（`--greedy`）：把“记忆”和“采样”分开

默认解码是 `temp 0.6 + top_k 40 + rep_penalty 1.3 + no_repeat 3`，这三个设置都会主动
打散逐字输出——用它测“训练集复述率”会系统性偏低。测记忆必须贪心：

```bash
python -m blm.run eval --pairs data/train_subset.jsonl --n 200 --greedy --max-new 60
# 等价于 --temp 0.01 --top-k 1 --rep-penalty 1.0 --no-repeat 0
```

横幅会打印 `decode=greedy/sample ...`，两套数字不能混着比。四个参数
（`--temp/--top-k/--rep-penalty/--no-repeat`）也都能单独指定。

## 冒烟工具（`blm/smoke/`）

```bash
python -m blm.smoke.retrieval_hit                       # 检索命中率
python -m blm.smoke.copy_memory --mode copy --steps 3000 # 指针/门控是否可学
python -m blm.smoke.reconstruct --mode copy --ckpt artifacts/ckpt.pt --greedy 12
python -m blm.smoke.mix_chat --mix 0|1 --steps 1200     # 混训对比（1.46M，CPU 可跑）
python -m blm.smoke.holdout_ce                          # 训练窗口 vs 未见过语料尾部的 CE
```

`holdout_ce` 是唯一能回答"模型是真的变强了，还是只是见了更多数据"的指标：它从语料源
`--max-chars` 之后取文本（`prep` 顺序消费，这段必然没见过），量纯生成头 CE。跑法：

```bash
python -m blm.smoke.holdout_ce --art blm/artifacts_bpe --ckpt ckpt_base21800.pt
python -m blm.smoke.holdout_ce --art blm/artifacts_bpe --ckpt blm/artifacts_big/ckpt.pt
```

实测（`ARCHITECTURE.md` §14.1）：6.34M → 16.14M、D 同步扩大后 held-out CE
4.318 → 3.274（−1.04 nats，ppl 75.1 → 26.4）。

## 已知边界

- **纯 `chat` 依赖 joint 纯对话阶段**：`stage=lm` 的 ckpt 只见过语料，`<u>问<a>`
  前缀对它接近分布外，输出会退化成语料模板（HTML/代码/说明文）。跑过
  `train --stage joint` 后才会稳定进入"回答"模式。
- **只训 `--memory` 也不够**：全套训练样本都是「检索轮 + 问答轮」时，普通
  `<u>问<a>` 前缀仍不稳定；必须混入普通对话窗口（joint 已内置 1/2 对话）。
- **检索没有 abstain**：字符 bigram 打分在库内/库外完全重叠（库外中位 0.40 反而高于
  库内非自身 0.34），阈值不可行；"不知道"只能作为训练信号引入。
- **多轮不支持**：`chat --memory` 每轮重置历史（对齐训练分布），追问拿不到上一轮信息。
- **置信头需要足够训练量**：`conf_acc ≈ conf_mean` 时说明它只学到基准率，
  此阶段显示的置信度不可当作可靠性信号。
- **参数量受数据量约束**：语料 token / 参数 < 3 时，模型宁可背模板也不泛化，
  表现为"训练指标很好、实际答非所问"。

## 结构

```
blm/                    （包名 = 目录名）
  run.py               CLI: prep / train / chat / eval / info
  corpus.py            数据构建：BPE 训练、语料、对话、检索记忆、重构配对
  vocab.py             词表：字符级 Vocab / BPE BPEVocab（load_vocab 自动分发）
  net/brain.py         BrainNet、Config、损失（lm / role / conf / intent）
  net/modules.py       注意力、槽位 Memory、因果 Reference、CopyHead
  net/train.py         prep 与 lm/joint 训练、混批采样、ckpt 保存
  net/sample.py        采样、检索推理、交互 chat
  net/eval.py          固定问题集评估（普通 / 检索）
  net/retrieval.py     字符 bigram + IDF 的外部事实记忆（无参数）
  smoke/               小模型冒烟与对比实验
```

相关文档：[ARCHITECTURE.md](ARCHITECTURE.md) 记录每一处机制的设计动机、
公式、验证数据与踩坑（含 BPE 切换、ctx 参数化、词表指纹校验）。
