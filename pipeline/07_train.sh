#!/usr/bin/env bash
# LoRA r16 SFT of TokenRhythm/NeoHorse-1-4B on data/sft-v3 (2 epochs, 1474 steps, ~15-20 h on one 40 GB A100), then the
# uniform average of the merged checkpoints 1200/1400/1474 ("avg3", +1.0..+1.3 LB over the final checkpoint).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
CUDA_VISIBLE_DEVICES=${GPU:?set GPU} .venv-sft/bin/python scripts/train_sft.py --config configs/sft/neohorse-lora-r16.json \
  --data data/sft-v3/train.jsonl --out models/neohorse-sft-v3-lora --merged models/neohorse-sft-v3 2>&1 | tee -a runs/logs/train_v3.log
CUDA_VISIBLE_DEVICES= .venv-sft/bin/python scripts/average_checkpoints.py \
  --adapters models/neohorse-sft-v3-lora/checkpoint-{1200,1400,1474} --out models/neohorse-sft-v3-avg3
