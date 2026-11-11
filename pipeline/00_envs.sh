#!/usr/bin/env bash
# Python envs (uv). One env per stack, because the pins conflict (torch 2.8 for icefall/punct, torch 2.13 for vLLM/SFT).
set -euo pipefail
cd "$(dirname "$0")/.."
mk() { uv venv -q "$1" --python "$2"; }
mk .venv 3.12        && uv pip install -q --python .venv/bin/python -r requirements-dev.txt huggingface_hub
mk .venv-vllm 3.12   && uv pip install -q --python .venv-vllm/bin/python -r requirements-vllm.txt
mk .venv-sherpa 3.12 && uv pip install -q --python .venv-sherpa/bin/python -r requirements-sherpa.txt
mk .venv-punct 3.11  && uv pip install -q --python .venv-punct/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 \
  && uv pip install -q --python .venv-punct/bin/python -r requirements-punct.txt
mk .venv-sft 3.12    && uv pip install -q --python .venv-sft/bin/python -r requirements-sft.txt
bash asr_train/setup_icefall.sh   # .venv-icefall (torch 2.8 cu128 + k2 + kaldifeat) + third_party/icefall @1c388ad9be94
.venv/bin/pytest -q
