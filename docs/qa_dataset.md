# artifacts_qa：QA 单轮数据与训练过程

本文记录 `blm/artifacts_qa` 这一套实验的数据来源、构建步骤、产物指纹、
训练配置与已知问题。目标不是"复述命令"，而是让任何人能判断：**这份模型吃了什么、
为什么它对题但知识薄**。

## 1. 结论先行

| 问题 | 答案 |
|---|---|
| 对话数据是什么 | `blm/data/my.jsonl` 的 **25.4 万条单轮问答**，无合成、无模板 |
| 语料是什么 | 沿用 `artifacts_bpe` 的 `corpus.npy`，**1904 万 token**，内容是指令体合成文本 |
| 词表 | BPE 8000（special 占 id 0–5） |
| 上下文 | 192 |
| 为什么比 `artifacts_mini` 对题 | my.jsonl 答案具体（「北京市」「苏轼」），不读问题就掉分；mini 有约 15% 万金油回答 |
| 为什么知识仍然薄 | 语料只有 1904 万 token 且为模板化指令文本；「北京市」全库仅 251 条 |

## 2. 数据来源

| 文件 | 规模 | 字段 | 用途 |
|---|---|---|---|
| `blm/data/my.jsonl` | 274,148 条 | `question` / `answer` | 对话（唯一来源） |
| `artifacts_bpe/corpus.npy` | 19,042,767 token | uint16（BPE） | 语言底子 |

`my.jsonl` 统计：

```
问题数 274,148        答案中位 36 字（p10=9 / p90=84）
完全重复问句 26,960 条（9.8%）  空答案 37 条
答案里「我是一个」0.1%、「作为AI」0.2%、「当然可以」3.1%
最常见答案开头：这取决于个人(1631)、这取决于你的(1413)、这个问题需要(921)
```

与 `minimind sft_t2t_mini` 的关键差别（后者**未使用**）：

| 项 | my.jsonl | sft_t2t_mini |
|---|---|---|
| 结构 | 单轮 QA | 平均 2.9 轮，最多 22 轮 |
| 空消息 | 37 | 118,278（12%） |
| 元推理 `reasoning_content` | 无 | 308,390（34%） |
| 万金油回答（作为AI/无法/人工智能伦理） | ~2% | **~15%** |

## 3. 构建步骤

前提：`artifacts_bpe` 已存在（BPE 8000 词表 + `corpus.npy`）。qa 实验不重建这两样。

```bash
export BLM_ARTIFACTS=$PWD/blm/artifacts_qa
export BLM_MYQA=$PWD/blm/data/my.jsonl
mkdir -p $BLM_ARTIFACTS

# 1) 复用词表与语料（三者 corpus.npy 的 MD5 完全一致：4E929E46…）
cp blm/artifacts_bpe/vocab.json blm/artifacts_bpe/tokenizer.json $BLM_ARTIFACTS/
cp blm/artifacts_bpe/corpus.npy $BLM_ARTIFACTS/

# 2) 只用 my.jsonl 重建对话缓存（全量、ctx192）
python -m blm.run prep --dialogues-only --ctx 192 --max-dialogues 0
```

第 2 步产出 `dialogues.pt` + `dialogues.pt.meta.json`，其 `.meta.json` 同时是训练时的
一致性校验依据（词表大小 / kind / ctx 对不上会直接抛错）。

## 4. 产物与指纹

| 文件 | 大小 | 说明 |
|---|---|---|
| `vocab.json` | 66 B | `{"kind":"bpe"}` 指针 |
| `tokenizer.json` | 606 KB | BPE 8000 |
| `corpus.npy` | 38,085,662 B | MD5 `4E929E46…`，与 bpe/rope 完全一致 |
| `dialogues.pt` | 291,202,355 B | **254,165** 条 |
| `dialogues.pt.meta.json` | 55 B | `{"vocab":8000,"kind":"bpe","ctx":192,"n":254165}` |
| `ckpt.pt` | 193,722,943 B | d384 / L6 / 16.14M 参数，rope |

**254,165 vs 274,148**：少约 2 万条，原因未逐条核对，推测是长度/空值过滤
（`prep` 内部按 ctx 与最短长度裁掉）。这是**已知未查明项**，不影响结论，
但写报告时不要用 274,148 去算 epoch。

## 5. 校验

```bash
python - <<'EOF'
import os, torch
from blm.vocab import Vocab
v = Vocab.load('blm/artifacts_qa/vocab.json')
print('vocab', len(v))                      # 8000
d = torch.load('blm/artifacts_qa/dialogues.pt', weights_only=False)
print('n', len(d))                          # 254165
print('样例', repr(v.decode(d[0]['x'])))     # 应是正常中文问答
EOF
```

样本解码（前三条，实测）：

```
你好，最近怎么样？你好！我最近还不错，谢谢。
今天天气如何？今天的天气很晴朗。
你喜欢旅行吗？是的，我非常喜欢旅行。
```

打包后的 token 结构（`<bos><u>问题<a>答案<eos>`）：

```
idx  token   loss  role
 0   <bos>     0     0
 1   <u>       0     0
 …
 k   ？        1     1      ← 从最后一个用户 token 开始收损失（它的下一位是 <a>）
 k+1 <a>       1     1
 …
 15  。        1     2      ← role=2 = 收尾；<eos> 只出现在标签侧
```

用户段 loss=0、助手段 loss=1、末位 role=2 学停句。

## 6. 训练

从 `artifacts_big` 的 step 70000 续训（低学习率，避免冲掉已有能力）：

```bash
export BLM_ARTIFACTS=$PWD/blm/artifacts_qa
python -m blm.run train --stage joint --d 384 --n-layer 6 --n-head 6 \
    --ctx 192 --resume --steps 4000 --bs 8 --lr 3e-5 --corpus-ratio 0.25 \
    --save-every 500
```

日志末段（step 2070，耗时 2594 s，CPU）：

```
lm=2.672 conf=0.534 gate=0.000 conf_ece=0.081 role_acc=0.992 role_f1=0.941
lm_dlg=2.464 lm_corpus=2.880 bpc=3.855 intent_acc=1.000
```

`gate=0.000` 说明复制头未激活——**这个 ckpt 不要配 `--memory` 使用**（见
`ARCHITECTURE.md` §31：记忆样本会把多轮能力打死）。

## 7. 指标与诊断

问题对答案的贡献（150 条对照，答案不动、只换长度相同的问题，纯生成头）：

| 答案位置 | 真问题 CE | 换问题 CE | Δ |
|---|---|---|---|
| 第1（`<a>`） | 0.000 | 0.000 | 0.000 |
| 第2 | 2.958 | 11.119 | **8.161** |
| 第3 | 2.181 | 5.656 | 3.475 |
| 4–6 | 2.162 | 4.981 | 2.819 |
| 7–12 | 2.388 | 3.857 | 1.469 |
| 13+ | 2.703 | 3.238 | 0.536 |

读法：**问题只决定答案开头 2–3 个 token**，之后影响迅速衰减，所以"句子通顺但
内容跑偏"。贪婪开头检验：24 个问题 → 24 个不同且对题的开头，说明衔接本身是通的，
问题在后段与事实。

## 8. 已知问题

1. **重复问句 2.7 万条（9.8%）**：同问不同答，目标冲突，是"同一问题忽好忽坏"的来源；尚未去重。
2. **无寒暄数据**：`你好 / hi / 在吗` 精确命中 0 条，冷启动寒暄只会回到闲聊惯性。
3. **语料非自然文本**：1904 万 token 的指令体合成文本，学不到世界知识。
4. **事实密度低**：`北京市` 251 条、`唐朝` 309 条；事实题只能靠检索。
5. **2 万条差异未查明**（见 §4）。

## 9. 与其他实验对照

| 目录 | 对话 | 语料 | 多轮 dice（0/1/3 轮） | 备注 |
|---|---|---|---|---|
| `artifacts_qa` | my.jsonl 25.4 万 | 1904 万 | — | 单轮对题，冷启动寒暄缺失 |
| `artifacts_big` | my.jsonl + LCCC 45.4 万 | 同上 | 0.099 / 0.111 / 0.123 | 闲聊能接，事实仍错 |
| `artifacts_rope`（mem61000） | 同 big + 记忆样本 | 同上 | **0.004** | 库内逐字答对，但不能多轮 |
| `artifacts_mini` | minimind sft 分片 | minimind pretrain 流式 | — | 模板塌缩，仅作对照 |

## 10. 下一步（按性价比）

1. 去重 + 过滤套话（27.4 万 → 约 24 万），消掉目标冲突；
2. 掺 `blm/data/yuki_ruozhiba_1.5k.jsonl`（1500 轮真实闲聊，原 `chat_data.jsonl` 副本，约 10%）补寒暄；
3. 用 `--epochs N` 代替 `--steps`，保证每轮覆盖全部样本（见 `ARCHITECTURE.md` §32）；
4. 事实题走检索（需先修记忆样本构造，`ARCHITECTURE.md` §31）。
