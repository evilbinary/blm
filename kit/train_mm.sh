#!/usr/bin/env bash
# blm 完整训练（minimind 完整版数据）。
#
# 默认走 **在线语料**：--stream 直接读 pretrain_t2t.jsonl，不读 corpus.npy，
# 起训前只扫一遍行偏移（约半分钟），不用等十几分钟的离线编码。
#
# 用法：
#   DOWNLOAD=1 bash blm/kit/train_mm.sh    # 下载 + prep + 训练，一条龙
#   bash blm/kit/train_mm.sh               # 64M（d768/L8/H8/ctx512）
#   D=384 L=6 H=6 bash blm/kit/train_mm.sh # 16M，显存/时间紧时用
#   LM_STEPS=3000 JOINT_STEPS=600 bash blm/kit/train_mm.sh
#   STREAM=0 bash blm/kit/train_mm.sh      # 改用离线 corpus.npy（需先 SKIP_CORPUS=0 prep）
#   SKIP_PREP=1 bash blm/kit/train_mm.sh   # 产物已 prep 好
#
# 规模口径（bs32 × ctx512 = 16,384 token/优化步）：
#   - stream 下语料总量 ≈ 16 亿 token，1 epoch ≈ 10 万步；默认 1 epoch；
#   - joint 从 lm 的 ckpt 续训（--resume），对话批 / 语料批各半；
#   - ckpt.pt = fp32 权重 + Adam 两份动量 ≈ 12 B/参数 → 64M 约 780MB（覆盖写，不累积）。
#   - 单卡 fp32，无 DDP/AMP：64M 约 1–2s/步，先跑 100 步看实际步时再定步数。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${OUT:-$ROOT/blm/artifacts_mm}"
CTX="${CTX:-512}"
D="${D:-768}"; L="${L:-8}"; H="${H:-8}"
BS="${BS:-32}"
LM_STEPS="${LM_STEPS:-100000}"
JOINT_STEPS="${JOINT_STEPS:-12000}"
SKIP_PREP="${SKIP_PREP:-0}"
STREAM="${STREAM:-1}"
export PYTHON="${PYTHON:-python}"

export BLM_ARTIFACTS="$OUT"
export BLM_CORPUS="${BLM_CORPUS:-$ROOT/blm/data/pretrain_t2t.jsonl}"
export BLM_MYQA="${BLM_MYQA:-$ROOT/blm/data/sft_t2t.jsonl}"
cd "$ROOT"

if [ "$STREAM" = "0" ]; then
  [ -f "$OUT/corpus.npy" ] || { echo "STREAM=0 需要 corpus.npy：先 SKIP_CORPUS=0 bash blm/kit/prep_mm.sh"; exit 1; }
  CORPUS_ARGS=(--no-stream)
else
  CORPUS_ARGS=(--stream "$BLM_CORPUS")
fi

"$PYTHON" - <<'PY'
import torch
print(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
PY

# lm 段只需要 vocab.json：不 prep、不建对话，启动即训
"$PYTHON" -m blm.run train --stage lm \
  --steps "$LM_STEPS" --bs "$BS" --lr 3e-4 \
  --ctx "$CTX" --d "$D" --n-layer "$L" --n-head "$H" --save-every 1000 \
  "${CORPUS_ARGS[@]}"

# joint 段才需要对话产物：跑完 lm 再补，避免占用训练前的等待时间
if [ "$JOINT_STEPS" != "0" ]; then
  if [ "$SKIP_PREP" != "1" ] && [ ! -d "$OUT/dialogues_shards" ] \
     && [ ! -f "$OUT/dialogues.pt" ]; then
    MAX_DLG="${MAX_DLG:-200000}" bash "$ROOT/blm/kit/prep_mm.sh"
  fi
  "$PYTHON" -m blm.run train --stage joint \
    --steps "$JOINT_STEPS" --bs "$BS" --lr 5e-5 --corpus-ratio 0.5 \
    --ctx "$CTX" --d "$D" --n-layer "$L" --n-head "$H" \
    --resume --save-every 500 "${CORPUS_ARGS[@]}"
fi
