#!/usr/bin/env bash
# Serve one LLM config on GPU $GPU (default 3), port $PORT (default 8003):  scripts/serve_vllm.sh configs/llm/qwen3-2507.json
cd "$(dirname "$0")/.." || exit 1
args=$(python3 - "$1" <<'EOF'
import json, os, shlex, sys
c = json.load(open(sys.argv[1]))
a = [c["model"], "--port", os.environ.get("PORT", "8003"), "--max-model-len", os.environ.get("MAX_LEN", "16384"), "--seed", "0", "--gpu-memory-utilization", os.environ.get("GPU_UTIL", "0.6"),
     "--enable-auto-tool-choice", "--tool-call-parser", c["tool_parser"]]
if os.environ.get("MAX_SEQS"):  # small KV budget on a shared GPU: fewer Mamba cache blocks than the default 256 sequences
    a += ["--max-num-seqs", os.environ["MAX_SEQS"]]
if c["reasoning_parser"]:
    a += ["--reasoning-parser", c["reasoning_parser"]]
print(shlex.join(a + c["serve_args"]))
EOF
) || exit 1
export CUDA_VISIBLE_DEVICES=${GPU:-3}
export VLLM_USE_FLASHINFER_SAMPLER=0  # no CUDA toolkit/ninja on the host: FlashInfer's sampler would JIT-compile and crash
eval ".venv-vllm/bin/vllm serve $args"
