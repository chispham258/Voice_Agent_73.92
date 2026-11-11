#!/usr/bin/env bash
# ASR: fine-tune gipformer1.5-68M-rnnt on LifeMate train-minus-dev + FLEURS-vi/VIVOS replay (1:1 hours), 20 epochs,
# early stop patience 4 on dev WER, then export ONNX for sherpa-onnx.  GPU=0 pipeline/02_asr_finetune.sh
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=${GPU:?set GPU}
init=g-group-ai-lab/gipformer1.5-68M-rnnt out=models/gipformer1.5-ft-replay20
mkdir -p runs/logs
.venv/bin/python scripts/make_asr_manifests.py          # data_asr/lifemate_{train,dev}/data.tsv (train = train minus dev ids)
.venv/bin/python scripts/fetch_replay_asr.py --workers 16  # data_asr/{fleurs_vi_train,fleurs_vi_test,vivos_train}, codec-simulated
CUDA_VISIBLE_DEVICES=$gpu .venv-icefall/bin/python -m asr_train.gip_finetune --init $init \
  --train data_asr/lifemate_train/data.tsv --replay data_asr/fleurs_vi_train/data.tsv data_asr/vivos_train/data.tsv \
  --replay-ratio 1.0 --epochs 20 --patience 4 --out $out 2>&1 | tee runs/logs/ft-gipformer1.5-ft-replay20.log
CUDA_VISIBLE_DEVICES= .venv-icefall/bin/python -m asr_train.gip_export --init $init --ckpt $out/best.pt --out $out/onnx
# dev check (expected: WER ~8.0 with beam 8, raw greedy ~7.5 per log.jsonl)
.venv-sherpa/bin/python scripts/run_asr.py --model gipformer1.5-ft-replay20-b8 --ids-file data_splits/dev_ids.txt \
  --out runs/asr-gipformer1.5-ft-replay20-b8 --batch 16
.venv/bin/python scripts/asr_eval.py --split train --hyp runs/asr-gipformer1.5-ft-replay20-b8/hyps.jsonl --turn all | tail -1
