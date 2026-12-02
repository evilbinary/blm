#!/usr/bin/env bash
# 用 minimind 的【完整版】数据集准备 blm 训练产物。
#
# 默认模式（stream）：只训分词器 + 建对话分片，**不编码 corpus.npy**。
# 训练时 --stream 直接从 jsonl 现取现编，省掉十几分钟的离线编码和 3.6GB 磁盘。
#
# 数据（ModelScope: gongjy/minimind_dataset）：
#   pretrain_t2t.jsonl   8.28GB  {"text": ...}                          → 语言底子
#   sft_t2t.jsonl        14.10GB {"conversations": [{"role","content"}]} → 多轮对话
#
# 用法：
#   DOWNLOAD=1 bash blm/kit/prep_mm.sh     # 缺数据时先下载（约 23GB）
#   bash blm/kit/prep_mm.sh                # 分词器 + 对话分片（默认，约 5–10 分钟）
#   SKIP_CORPUS=0 bash blm/kit/prep_mm.sh  # 额外编码 corpus.npy（多 epoch 长训用）
#   BPE_RETRAIN=1 bash blm/kit/prep_mm.sh  # 强制重训分词器
#   MAX_DLG=200000 bash blm/kit/prep_mm.sh # 只建 20 万条对话（约 2GB）
#
# 下载走 python 模块，不依赖 PATH 上的 modelscope 可执行文件：
#   MODELSCOPE="python -m modelscope.cli.cli"   （默认就是它，可用环境变量改）
#
# 产物：blm/artifacts_mm/{vocab.json,tokenizer.json,dialogues_shards/[,corpus.npy]}
# 对话缓存走分片（每片 5 万样本），内存只跟一片成正比；整个目录拷到 GPU 机器即可训练。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${MM_DATA:-$ROOT/blm/data}"
OUT="${OUT:-$ROOT/blm/artifacts_mm}"
DATASET="${DATASET:-gongjy/minimind_dataset}"
CTX="${CTX:-512}"
VOCAB="${VOCAB:-16000}"
MAX_TOKENS="${MAX_TOKENS:-3000000000}"   # 仅在 SKIP_CORPUS=0 时生效
MAX_DLG="${MAX_DLG:-0}"                  # 0=全量 sft_t2t（分片落盘，约 30GB）
BPE_CHARS="${BPE_CHARS:-30000000}"       # 训分词器采样字符数（1 亿会吃 ~8GB 内存）
DOWNLOAD="${DOWNLOAD:-0}"
SKIP_CORPUS="${SKIP_CORPUS:-1}"          # 1=不建 corpus.npy（训练默认 --stream）
BPE_RETRAIN="${BPE_RETRAIN:-0}"          # 1=即使有词表也重训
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

CORPUS_ARGS=()
[ "$SKIP_CORPUS" = "1" ] && CORPUS_ARGS=(--no-corpus)

if [ -f "$OUT/vocab.json" ] && [ -f "$OUT/tokenizer.json" ] \
   && [ "$BPE_RETRAIN" != "1" ]; then
  echo "--- 复用已有分词器（BPE_RETRAIN=1 可强制重训）---"
  "$PYTHON" -m blm.run prep --dialogues-only --ctx "$CTX" \
    --max-dialogues "$MAX_DLG"
  if [ "$SKIP_CORPUS" != "1" ]; then
    "$PYTHON" -m blm.run prep --corpus-only --max-chars "$MAX_TOKENS"
  fi
else
  echo "--- 训练分词器 + 建对话分片 ---"
  "$PYTHON" -m blm.run prep \
    --bpe "$VOCAB" --bpe-chars "$BPE_CHARS" "${CORPUS_ARGS[@]}" \
    --ctx "$CTX" --max-chars "$MAX_TOKENS" --max-dialogues "$MAX_DLG"
fi

echo "--- 产物 ---"
du -sh "$OUT" 2>/dev/null || true
ls -lh "$OUT"
