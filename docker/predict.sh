#!/usr/bin/env bash
# Docker entrypoint: /data (one split: <split>.jsonl, audio/, zaic_tools/, ...) -> $RESULT_DIR/submission.jsonl.
# Same pipeline as scripts/make_submission.sh: sherpa-onnx ASR (CPU, beam 8) -> punct-xlmr -> vLLM + agent, sequential.
# Env: DATA_DIR (/data), RESULT_DIR (/result), LLM_CONFIG (Docker candidate), KV_MB (vLLM memory budget, MiB).
set -euo pipefail
cd /app
DATA=${DATA_DIR:-/data} OUT=${RESULT_DIR:-/result} WORK=${WORK_DIR:-/tmp/lifemate}
LLM_CONFIG=${LLM_CONFIG:-neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull}
split=$(basename "$(ls "$DATA"/*.jsonl | grep -v sample_submission | head -1)" .jsonl)
echo "[predict] split=$split data=$DATA out=$OUT config=$LLM_CONFIG"
mkdir -p "$WORK/root" "$OUT"
ln -sfn "$(readlink -f "$DATA")" "$WORK/root/$split"
export LIFEMATE_DATA_ROOT=$WORK/root PORT=${PORT:-8003}

python3 scripts/run_asr.py --model gipformer1.5-ft-replay20-b8 --split "$split" --out "$WORK/asr" --batch 16
python3 scripts/punct_hyps.py --model models/punct-xlmr --hyps "$WORK/asr/hyps.jsonl" --out "$WORK/asr/hyps-punct.jsonl"

# Same KV budget as the LB runs (0.4 x 40 GB): GPU_UTIL = KV_MB / total memory
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
util=$(python3 -c "print(round(min(0.9, ${KV_MB:-16400} / $total), 3))")
GPU=0 GPU_UTIL=$util MAX_SEQS=4 MAX_LEN=16384 setsid scripts/serve_vllm.sh "configs/llm/$LLM_CONFIG.json" > "$WORK/serve.log" 2>&1 &
pg=$!
for _ in $(seq 1 240); do curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break; kill -0 $pg 2>/dev/null || break; sleep 5; done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { tail -20 "$WORK/serve.log"; exit 1; }

python3 scripts/run_oracle.py --config "configs/llm/$LLM_CONFIG.json" --split "$split" \
  --hyp-file "$WORK/asr/hyps-punct.jsonl" --out "$WORK/run" --workers 1
kill -- -"$pg" 2>/dev/null || true
cp "$WORK/run/submission.jsonl" "$OUT/submission.jsonl"
echo "[predict] wrote $OUT/submission.jsonl ($(wc -l < "$OUT/submission.jsonl") lines)"
