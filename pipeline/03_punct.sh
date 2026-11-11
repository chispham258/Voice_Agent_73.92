#!/usr/bin/env bash
# Punctuation + case restorer: XLM-R base token classification on train-minus-dev audio_text + FLEURS-vi raw text
# (needs data_asr/fleurs_vi_train from stage 02).  GPU=0 pipeline/03_punct.sh
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/make_punct_data.py                       # data_asr/punct/{train,dev}.jsonl
CUDA_VISIBLE_DEVICES=${GPU:?set GPU} .venv-punct/bin/python -m asr_train.punct_train --out models/punct-xlmr   # 6 epochs, lr 5e-5, bs 32
.venv-punct/bin/python scripts/punct_hyps.py --model models/punct-xlmr \
  --hyps runs/asr-gipformer1.5-ft-replay20-b8/hyps.jsonl --out runs/asr-gipformer1.5-ft-replay20-b8/hyps-punct.jsonl
