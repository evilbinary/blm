#!/usr/bin/env bash
# 用 minimind 的【完整版】数据集构建 blm 训练产物（词表 / 语料 / 对话缓存）。
#
# 数据（ModelScope: gongjy/minimind_dataset，与 minimind 主线一致）：
#   pretrain_t2t.jsonl   8.28GB  {"text": ...}                          → 语言底子
#   sft_t2t.jsonl        14.10GB {"conversations": [{"role","content"}]} → 多轮对话
#
# 用法：
#   DOWNLOAD=1 bash blm/kit/prep_mm.sh        # 缺数据时先下载（约 23GB）
#   bash blm/kit/prep_mm.sh                   # 只 prep
#   CTX=512 VOCAB=16000 MAX_TOKENS=3000000000 MAX_DLG=300000 bash blm/kit/prep_mm.sh
#
# 下载走 python 模块，不依赖 PATH 上的 modelscope 可执行文件：
#   MODELSCOPE="python -m modelscope.cli.cli"   （默认就是它，可用环境变量改）
#
# 产物：blm/artifacts_mm/{vocab.json,tokenizer.json,corpus.npy,dialogues.pt,*.meta.json}
# 整个目录拷到 GPU 机器即可训练（见 train_mm.sh）。磁盘/内存预估：
#   corpus.npy ≈ 2×token 数（uint16，18 亿 token ≈ 3.6GB），prep 峰值内存 ≈ 2×corpus。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${MM_DATA:-$ROOT/blm/data}"
OUT="${OUT:-$ROOT/blm/artifacts_mm}"
DATASET="${DATASET:-gongjy/minimind_dataset}"
CTX="${CTX:-512}"
VOCAB="${VOCAB:-16000}"
MAX_TOKENS="${MAX_TOKENS:-3000000000}"   # 语料上限（≈ 整份 pretrain_t2t，18 亿 token）
MAX_DLG="${MAX_DLG:-300000}"             # 对话样本上限，0=全量（全量 .pt 会超过 10GB）
BPE_CHARS="${BPE_CHARS:-30000000}"       # 训分词器采样字符数（1 亿会吃 ~8GB 内存）
DOWNLOAD="${DOWNLOAD:-0}"
export PYTHON="${PYTHON:-python}"
MODELSCOPE="${MODELSCOPE:-$PYTHON -m modelscope.cli.cli}"

export BLM_CORPUS="${BLM_CORPUS:-$DATA/pretrain_t2t.jsonl}"
export BLM_MYQA="${BLM_MYQA:-$DATA/sft_t2t.jsonl}"
export BLM_ARTIFACTS="$OUT"

if [ "$DOWNLOAD" = "1" ]; then
  "$PYTHON" -c "import modelscope" 2>/dev/null || { echo "先 $PYTHON -m pip install modelscope"; exit 1; }
  mkdir -p "$DATA"
  for f in pretrain_t2t.jsonl sft_t2t.jsonl; do
    [ -f "$DATA/$f" ] && { echo "已存在 $DATA/$f"; continue; }
    $MODELSCOPE download --dataset "$DATASET" "$f" --local_dir "$DATA"
  done
fi

[ -f "$BLM_CORPUS" ] || { echo "缺少 $BLM_CORPUS（用 DOWNLOAD=1 下载）"; exit 1; }
[ -f "$BLM_MYQA" ] || { echo "缺少 $BLM_MYQA（用 DOWNLOAD=1 下载）"; exit 1; }
mkdir -p "$OUT"
cd "$ROOT"

"$PYTHON" -m blm.run prep \
  --bpe "$VOCAB" --bpe-chars "$BPE_CHARS" \
  --ctx "$CTX" --max-chars "$MAX_TOKENS" --max-dialogues "$MAX_DLG"

echo "--- 产物 ---"
du -sh "$OUT" 2>/dev/null || true
ls -lh "$OUT"
