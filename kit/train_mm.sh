#!/usr/bin/env bash
# blm 完整训练（minimind 完整版数据）：缺产物自动 prep → lm 语料预热 → joint 对话联合。
#
# 用法：
#   DOWNLOAD=1 bash blm/kit/train_mm.sh          # 下载 + prep + 训练，一条龙
#   bash blm/kit/train_mm.sh                     # 64M（d768/L8/H8/ctx512）
#   D=384 L=6 H=6 bash blm/kit/train_mm.sh       # 16M 小档，显存/时间紧时用
#   LM_STEPS=20000 JOINT_STEPS=6000 bash blm/kit/train_mm.sh
#   SKIP_PREP=1 bash blm/kit/train_mm.sh         # 产物已 prep 好
#
# 规模口径（bs32 × ctx512 = 16,384 token/优化步）：
#   - corpus ≈ 18 亿 token → 1 epoch ≈ 110k 步；默认 1 epoch，2 epoch 设 LM_STEPS=220000；
#   - joint 从 lm 的 ckpt 续训（--resume），对话批 / 语料批各半，12k 步≈训练 19 万个对话样本；
#   - ckpt.pt = fp32 权重 + Adam 两份动量 ≈ 12 B/参数 → 64M 约 780MB（每次覆盖，不累积）。
#   - blm 没有 DDP/AMP：单卡 fp32，64M 约 1s/步；用 bf16 需自己加 autocast，先别动数值。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${OUT:-$ROOT/blm/artifacts_mm}"
CTX="${CTX:-512}"
D="${D:-768}"; L="${L:-8}"; H="${H:-8}"
BS="${BS:-32}"
LM_STEPS="${LM_STEPS:-110000}"
JOINT_STEPS="${JOINT_STEPS:-12000}"
SKIP_PREP="${SKIP_PREP:-0}"
export PYTHON="${PYTHON:-python}"

export BLM_ARTIFACTS="$OUT"
export BLM_CORPUS="${BLM_CORPUS:-$ROOT/blm/data/pretrain_t2t.jsonl}"
export BLM_MYQA="${BLM_MYQA:-$ROOT/blm/data/sft_t2t.jsonl}"
cd "$ROOT"

if [ "$SKIP_PREP" != "1" ] && [ ! -f "$OUT/dialogues.pt" ] \
   && [ ! -d "$OUT/dialogues_shards" ]; then
  bash "$ROOT/blm/kit/prep_mm.sh"
fi

"$PYTHON" - <<'PY'
import torch
print(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
PY

"$PYTHON" -m blm.run train --stage lm \
  --steps "$LM_STEPS" --bs "$BS" --lr 3e-4 \
  --ctx "$CTX" --d "$D" --n-layer "$L" --n-head "$H" --save-every 1000

"$PYTHON" -m blm.run train --stage joint \
  --steps "$JOINT_STEPS" --bs "$BS" --lr 5e-5 --corpus-ratio 0.5 \
  --ctx "$CTX" --d "$D" --n-layer "$L" --n-head "$H" \
  --resume --save-every 500
