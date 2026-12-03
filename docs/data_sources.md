# 训练数据来源与体检

本文盘点 `blm/data/` 下所有数据集的来源、规模、质量指标与推荐用途。
配套文档：`qa_dataset.md`（`artifacts_qa` 这套实验的具体构建过程）。

## 1. 一句话结论

**只有 `my.jsonl` 能直接当对话主力；真实多轮来源有 `lccc_base_train`、
`Slim-LCCC-zh`、`NaturalConv` 三份；`sft_t2t_mini` 与 `agent_rl*` 不可用于对话训练。**

## 1.1 出处登记

| 文件 | 出处 | 许可 / 备注 |
|---|---|---|
| `my.jsonl` | ModelScope：<br>https://www.modelscope.cn/datasets/qiaojiedongfeng/qiaojiedongfeng | 本地 58.9 MB / 274,148 条；远端同名数据由 `BLM_MYQA` 指向 `minilm/data/sft/moss_sft.jsonl` |
| `lccc/lccc_base_{train,valid,test}.jsonl.gz` | LCCC base（CDial-GPT）<br>https://github.com/thu-coai/CDial-GPT | MIT；train 370 MB / valid 1.1 MB / test 0.5 MB |
| `slim_lccc/LCCC_sharegpt_10K.jsonl` | Slim-LCCC-zh（ModelScope，LCCC base 的 ShareGPT 版）<br>https://www.modelscope.cn/datasets/AI-ModelScope/Slim-LCCC-zh | Apache-2.0；2.7 MB / 10,000 段 |
| `naturalconv/dialog_release.json` | NaturalConv（腾讯 AI Lab；HuggingFace 转存）<br>https://huggingface.co/datasets/xywang1/NaturalConv | 腾讯 AI Lab NaturalConv 条款（本地 `naturalconv/LICENSE`）；51.7 MB / 19,919 段；HF 直连超时，需 `HF_ENDPOINT=https://hf-mirror.com` 再 `snapshot_download` |
| `sft_t2t_mini.jsonl` | minimind 数据集（ModelScope）<br>https://www.modelscope.cn/datasets/gongjy/minimind_dataset | 完整版 `sft_t2t.jsonl` 14.10 GB，本地是 mini 子集 1.74 GB；HuggingFace 镜像 https://huggingface.co/datasets/jingyaogong/minimind_dataset |
| `pretrain_t2t_mini.jsonl` | 同上（minimind） | 完整版 `pretrain_t2t.jsonl` 8.28 GB，本地 mini 子集 1.24 GB |
| `yuki_ruozhiba_1.5k.jsonl` | ModelScope：<br>https://www.modelscope.cn/datasets/DanKe123abc/yuki_ruozhiba_1.5k | 1,500 轮人设闲聊；内容与已删除的 `blm/data/chat_data.jsonl` **MD5 完全相同**（`DD0DA5DB…`） |
| `agent_rl.jsonl` / `agent_rl_math.jsonl` | minimind 数据集（ModelScope）：<br>https://www.modelscope.cn/datasets/gongjy/minimind_dataset | Agent/工具调用轨迹；空消息 2.08%、问句重复 28.6%、套话 13.5%，**不进入正式配方** |
| `mz/hlm.txt` / `hlm.clean.txt` | 《红楼梦》公版文本，本地转存 | 无网络地址登记；85.1 万字 |
| `mz/xyj.txt` / `xyj.clean.txt` | 《西游记》公版文本，本地转存 | 无网络地址登记；80.2 万字 |
| `mz/tinyshakespeare.txt` | https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare | 公版；111 万字符，英文 |

复现 minimind 数据的脚本：`blm/kit/prep_mm.sh`（`DOWNLOAD=1` 会按 `gongjy/minimind_dataset`
下载完整版，约 23 GB；`SKIP_CORPUS=0` 才会额外编码 `corpus.npy`）。

**`blm/data/chat_data.jsonl` 已删除；同内容的 `yuki_ruozhiba_1.5k.jsonl` 保留，
两者 MD5 相同（`DD0DA5DB…`）。`yuki` 出处为 ModelScope
`DanKe123abc/yuki_ruozhiba_1.5k`，使用前仍需自行确认许可。**

## 2. 体检表

口径：每个文件抽样前 2 万条；「空消息」= `content` 为空串的比例；「问句重复」=
前 40 字相同的比例；「套话」= 答案含 `作为AI / 我是一个 / 无法 / 当然可以 /
人工智能 / 我不具备` 任一词的比例；「中文」= 汉字字符数 / 总字符数（LCCC 原始
按字用空格分隔，故显示 56%）。

| 数据 | 条数 | 轮 | 空消息 | 问句重复 | 套话答案 | 中文 | 答长 |
|---|---|---|---|---|---|---|---|
| **my.jsonl** | 274,148 | 1.0 | 0.02% | 9.8% | 4.1% | 86.5% | 45 字 |
| **lccc_base_train** | 690 万段级 | 3.8 | 0.00% | 4.8% | 0.0% | 56%* | — |
| **slim_lccc_10k** | 10,000 | 3.8 | 0% | 3.2% | 0.1% | 90.1% | 11 字 |
| **naturalconv** | 19,919 | 20.1 | 0% | 15.9% | 0.4% | 87.2% | 20 字 |
| yuki_ruozhiba_1.5k | 1,500 | 2.0 | 0% | 0.0% | 1.1% | 78.7% | 140 字 |
| agent_rl.jsonl | 8 万级 | 5.0 | 2.08% | 28.6% | 13.5% | 73.2% | 119 字 |
| agent_rl_math.jsonl | — | 3.0 | 0% | 2.9% | 0% | 17.4% | — |
| sft_t2t_mini | 905,718 条记录 | 7.2 | 12% | 44.6% | 23.7% | 85.0% | 98 字 |
| pretrain_t2t_mini | 158,780 锚点 | 1.0 | 0% | 0% | 0% | 77.1% | — |
| mz/hlm.txt | 85.1 万字 | — | — | — | — | 见 §3.7 | — |
| mz/xyj.txt | 80.2 万字 | — | — | — | — | 见 §3.9 | — |
| mz/tinyshakespeare.txt | 111 万字符 | — | — | — | — | 英文 | — |

\* LCCC 去空格后为纯中文；56% 只是「汉字 / 含分隔空格的总字符」。

## 3. 逐个说明

### 3.1 my.jsonl（对话主力）

- 来源：ModelScope `qiaojiedongfeng/qiaojiedongfeng`（https://www.modelscope.cn/datasets/qiaojiedongfeng/qiaojiedongfeng），字段 `question` / `answer`，单轮；
- 规模：274,148 条，中文 86.5%，答案中位 36 字（p10=9 / p90=84）；
- 优点：真实、问答对齐、答案具体（「北京市」「苏轼」），不读问题就掉分；
- 风险：
  - 重复问句 26,960 条（9.8%），同问不同答 → 目标冲突；
  - 无寒暄（`你好 / hi / 在吗` 精确命中 0 条）；
  - 事实密度低（`北京市` 251 条、`唐朝` 309 条）；
  - 常用套话开头：`这取决于个人`(1631)、`这取决于你的`(1413)、`这个问题需要`(921)。

### 3.2 lccc_base_train（唯一真实多轮）

- 来源：LCCC base train（THUCoAI，MIT），`blm/data/lccc/lccc_base_train.jsonl.gz`（370 MB）；
- 结构：一行一个会话，`[[q, a], [q, a], …]`，原始按字用空格分隔（读入时去掉空格）；
- 规模：690 万段级，平均 3.8 轮，空消息 0%；
- 风险：短消息 8.9%（<5 字，多为「哈哈/嗯/哦」）、问句重复 4.8%、复读/广告；
- 用法：过滤后作为多轮来源，**占比不宜超过 30%**（§29 §31 的教训：LCCC 风格会
  把模型带成「闲聊角色」）。

### 3.3 yuki_ruozhiba_1.5k.jsonl（原 chat_data 副本）

- 1,500 轮人设闲聊，2 轮/条，答案平均 140 字，套话 1.1%，中文 78.7%；
- 用途：补冷启动寒暄与人设，10% 左右配比；
- **注意：`blm/data/chat_data.jsonl` 已删除，本文件与之内容完全一致
  （MD5 `DD0DA5DB…`），是同一份数据。出处：ModelScope
  `DanKe123abc/yuki_ruozhiba_1.5k`（https://www.modelscope.cn/datasets/DanKe123abc/yuki_ruozhiba_1.5k）。**

### 3.4 agent_rl.jsonl / agent_rl_math.jsonl（不建议）

- 结构：5 轮 / 3 轮的 Agent/工具调用轨迹，来自 minimind 数据集
  （https://www.modelscope.cn/datasets/gongjy/minimind_dataset）；
- 质量：空消息 2.08%、问句重复 28.6%、套话 13.5%；math 那份中文仅 17.4%
  （大量英文与公式）；
- 结论：不是对话数据，混入只会污染语气与人设。

### 3.5 sft_t2t_mini.jsonl（不建议，仅作对照）

- minimind 的 SFT（1.74 GB，90.6 万条），平均 7.2 轮、最多 22 轮；
- 缺陷：
  - **问句重复 44.6%**、「你最近有没有」27,955 次、「What i…」31,605 次；
  - **套话 23.7%**（`作为AI` 1.7%、`无法` 7.1%、`人工智能` 6.9%）；
  - **空消息 12%**（118,278 条）；
  - **34% 带 `reasoning_content`**（合成 CoT）；
  - 同一 record 内是「电影→剧→书→天气」的模板排列，轮间无承接。
- 后果：`artifacts_mini` 的模板塌缩（问导弹答量子计算、8/24 落到「我作为AI模型」）
  就来自这份数据。

### 3.6 pretrain_t2t_mini.jsonl（语料）

- 1.24 GB，158,780 个锚点，中文 77.1%；
- 内容是指令体合成文本（「给我推荐一本热门的小说。如果您喜欢科幻小说…《三体》」）；
- 用途：只提供语言底子，**不提供世界知识**；当前 1904 万 token 的 `corpus.npy` 即由此而来。

### 3.7 mz/（自然文本，做对照）

| 文件 | 体量 | 状态 |
|---|---|---|
| `hlm.txt` / `hlm.clean.txt` | 85.1 万字 | 原著，含 OCR 残留（空括号、半角句点）；`.clean` 是清洗版（未逐字校验） |
| `xyj.txt` / `xyj.clean.txt` | 80.2 万字 | 原著，开头有出版社 CIP/ISBN 版权页；`.clean` 为去页首版本（未逐字校验） |
| `tinyshakespeare.txt` | 111 万字符 | **英文**，中文 BPE 会切碎，不用于中文训练 |

- 合计约 166 万字 ≈ 现有语料的 9%，掺入不足以改变分布；
- 正确用法：作为「自然语料 vs 指令语料」的对照组，而不是直接混进去。

### 3.8 slim_lccc/LCCC_sharegpt_10K.jsonl（真实多轮，短）

- 来源：ModelScope `AI-ModelScope/Slim-LCCC-zh`（Apache-2.0），LCCC base 的
  ShareGPT 转换版，`{"conversations":[{"from":"human"/"gpt","value":…}]}`；
- 规模：10,000 段、平均 3.8 轮、空消息 0%、中文 90.1%、答案中位 11 字；
- 质量：问句重复 3.2%、套话 0.1%，比 `my.jsonl` 干净，但**答案太短（11 字）**，
  只能教「接话」，不教「答得具体」；
- 过滤后保留 **8,224 段（82.2%）**：human/gpt 严格交替、末尾半轮丢弃、
  助手句 4–120 字、非复读、无广告、文本精确去重、只留尾部 8 句；
- 用法：`prep --add-dialogue slim_lccc`（默认 10000 段，过滤后 8224），建议占比 5%。

### 3.9 naturalconv/dialog_release.json（真实多轮，长）

- 来源：腾讯 AI Lab NaturalConv（本地 `naturalconv/LICENSE`），HuggingFace 转存
  `xywang1/NaturalConv`；单个 JSON **数组** 19,919 段，元素
  `{"dialog_id","document_id","content":[句, …]}`；
- **`content` 没有角色标签**，只能按发言顺序假设「偶数句=说话人 A」；训练时
  A 记为 user、B 记为 assistant。这是本数据最大的语义风险：两人是平等闲聊，
  不是问答，`I(A;Q)` 天然偏小；
- 规模：19,919 段 / 400,562 句 / 平均 20.1 句、空消息 0%、中文 87.2%、
  答案中位 20 字；问句重复 15.9%（话题句被反复追问）；
- 套话 0.4%（199,716 条助手句里 796 条命中）：`当然可以` 430、`人工智能` 177、
  `无法` 150、`我是一个` 39，`作为AI` / `我不具备` 0 条。命中的 `当然可以`
  多是「行啊/可以呀」类自然承接，不是 AI 模板，所以这份数据没有 `sft_t2t_mini`
  那种套话塌缩风险；
- 过滤后保留 **11,326 段（56.9%）**：只留尾部 8 句（4 个来回，正好落在 ctx=192
  内，否则 20 句会被 `tail_at_turn` 随机截掉一半）、助手句 4–120 字、无广告、
  文本精确去重。注意：如果按「全部 20 句都合格」卡（LCCC 的 5–50 口径），
  只剩 16.9%，会把这份数据废掉；
- 用法：`prep --add-dialogue naturalconv`（默认 20000 段，过滤后 11326），建议占比 10%。

两份新数据都只走 `corpus.load_slim_lccc` / `load_naturalconv` → `load_extra_dialogues`
→ `build_dialogues` 的 `itertools.chain`，打包格式与 `my.jsonl` 完全相同
（`<bos><u>…<a>…<eos>`），不引入任何新结构。

## 4. 推荐配比

```
对话：my.jsonl 去重约 24.7 万（65%）
    + lccc_base_train 过滤后（15%）
    + NaturalConv 过滤后 1.13 万（10%，真多轮，平均 4 个来回）
    + Slim-LCCC-zh 过滤后 8.2 千（5%）
    + yuki_ruozhiba_1.5k（5%，原 chat_data）
语料：pretrain_t2t_mini 为主 + mz 清洗后 10%（自然语料对照）
不用：sft_t2t_mini、agent_rl*、tinyshakespeare
```

三份多轮源加起来占 30%，卡在 §3.2 的「闲聊占比 ≤ 30%」线上——再多就会把模型
带成陪聊角色、冲掉问答对齐。

判据（沿用 `ARCHITECTURE.md` §30 的位置分桶 ΔCE）：

| 指标 | 现状（qa 模型） | 目标 |
|---|---|---|
| 第 2 位 ΔCE | 8.16 | ≥ 6（不许掉） |
| 13+ 位 ΔCE | 0.54 | ≥ 1.0 |
| 贪婪开头对题率 | 24/24 | 保持 |
| 多轮 dice（1/3 轮） | 0.111 / 0.123（big） | ≥ 0.12 / 0.13 |
| 冷启动寒暄（你好/hi） | 分布外 | 能回寒暄且置信 ≥0.3 |

**已实跑过一版**：`my.jsonl` 4 万 + Slim-LCCC 8,224 + NaturalConv 11,326（多轮 32.9%）
训 1.3 遍（step 83889）的结果是——贪婪对题 24/24 保持、多轮 dice 与 qa 基线持平
（±0.01）、答案区 CE 2.38→2.13，但 **ΔCE 13+ 位只从 0.54 挪到 0.561**（判据 ≥1.0）。
即"掺数据"能提升表达自然度，不动问题的长程影响，细节见 `ARCHITECTURE.md` §35。

## 5. 复现体检

口径固定为：每文件抽样前 2 万条 → 条数、平均轮数、空消息比例（`content` 为空串）、
问句重复率（前 40 字相同）、套话率（答案含 `作为AI / 我是一个 / 无法 / 当然可以 /
人工智能 / 我不具备`）、中文比（汉字 / 总字符）、平均答长。LCCC 需额外处理
`[[q,a],…]` 结构与逐字空格。

本文所有数字都由同一套口径实测；`sft_t2t_mini` 的全量统计（空消息 118,278、
`reasoning_content` 308,390、`你最近有没有` 27,955、`What i…` 31,605）来自全表扫描，
不是抽样。

## 6. 与 qa_dataset.md 的关系

- `qa_dataset.md`：**已经被训练使用的那一份**（`artifacts_qa`）怎么做的、产物指纹、指标；
- 本文：**数据池里有哪几份、各自能不能用、该怎么配比**。
