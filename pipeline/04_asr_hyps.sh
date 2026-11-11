#!/usr/bin/env bash
# ASR transcripts of the train split, the inputs the teacher sees besides the gold text ("oracle"):
#   ft    = gipformer1.5-ft-replay20 beam 8 + punct-xlmr (the inference ASR)
#   stock = gipformer1.5 base model (noisier ASR, teaches robustness)
# train-minus-dev ids: the ASR was trained on them (low WER); dev ids: never seen by the ASR. full415 = dev + held-out ids.
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${GPU:-0}
for m in gipformer1.5 gipformer1.5-ft-replay20-b8; do
  for ids in train_nodev dev; do
    out=runs/asr-$m-$ids
    [ -s $out/hyps.jsonl ] || CUDA_VISIBLE_DEVICES=$GPU .venv-sherpa/bin/python scripts/run_asr.py --model $m --split train \
      --ids-file data_splits/${ids}_ids.txt --out $out --batch 16
  done
done
for ids in train_nodev dev; do
  out=runs/asr-gipformer1.5-ft-replay20-b8-$ids
  [ -s $out/hyps-punct.jsonl ] || CUDA_VISIBLE_DEVICES=$GPU .venv-punct/bin/python scripts/punct_hyps.py --model models/punct-xlmr \
    --hyps $out/hyps.jsonl --out $out/hyps-punct.jsonl
done
mkdir -p runs/asr-full415
FT="runs/asr-gipformer1.5-ft-replay20-b8-train_nodev/hyps-punct.jsonl runs/asr-gipformer1.5-ft-replay20-b8-dev/hyps-punct.jsonl"
ST="runs/asr-gipformer1.5-train_nodev/hyps.jsonl runs/asr-gipformer1.5-dev/hyps.jsonl"
cat $FT > runs/asr-full415/hyps-ft-all.jsonl
pick() { .venv/bin/python -c "
import json, sys
keep = set(open('data_splits/dev_plus_heldout_ids.txt').read().split())
for f in sys.argv[1:]:
    for line in open(f, encoding='utf-8'):
        if json.loads(line)['id'] in keep: sys.stdout.write(line)" "$@"; }
pick $FT > runs/asr-full415/hyps-ft.jsonl
pick $ST > runs/asr-full415/hyps-stock.jsonl
wc -l runs/asr-full415/*.jsonl   # expected 5036 / 1262 / 1262 turns
