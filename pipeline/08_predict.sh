#!/usr/bin/env bash
# public_test submission, sequential (1 worker, as the grader runs it): ASR beam 8 -> punct -> vLLM + agent -> validate.
#   GPU=0 pipeline/08_predict.sh            -> runs/public-v3-avg3/submission.jsonl
# Same steps as docker/predict.sh. KV budget 16400 MiB, as on the LB runs (A100 40 GB x 0.4).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull ASR=runs/asr-gipformer1.5-ft-replay20-b8-public OUT=runs/public-v3-avg3
export PORT=${PORT:-8003}
CUDA_VISIBLE_DEVICES=${GPU:?set GPU} .venv-sherpa/bin/python scripts/run_asr.py --model gipformer1.5-ft-replay20-b8 \
  --split public_test --out $ASR --batch 16
CUDA_VISIBLE_DEVICES=$GPU .venv-punct/bin/python scripts/punct_hyps.py --model models/punct-xlmr --hyps $ASR/hyps.jsonl --out $ASR/hyps-punct.jsonl
total=$(nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits)
util=$(python3 -c "print(round(min(0.9, 16400 / $total), 3))")
GPU=$GPU GPU_UTIL=$util MAX_SEQS=4 MAX_LEN=16384 setsid scripts/serve_vllm.sh configs/llm/$NAME.json > runs/serve_public.log 2>&1 &
pg=$!
for _ in $(seq 1 240); do curl -sf http://127.0.0.1:$PORT/health > /dev/null && break; kill -0 $pg 2>/dev/null || break; sleep 5; done
.venv/bin/python scripts/run_oracle.py --config configs/llm/$NAME.json --split public_test --hyp-file $ASR/hyps-punct.jsonl \
  --out $OUT --workers 1
kill -- -"$pg" 2>/dev/null || true
cd data/train+public_test && PYTHONPATH=public_test python3 -m zaic_tools --split public_test --root . --validate ../../$OUT/submission.jsonl
