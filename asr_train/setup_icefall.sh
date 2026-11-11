#!/usr/bin/env bash
# .venv-icefall (torch 2.8 cu128 + k2 + kaldifeat) and a pinned icefall clone in third_party/icefall.
set -euo pipefail
cd "$(dirname "$0")/.."
ICEFALL_COMMIT=1c388ad9be94
uv venv -q .venv-icefall --python 3.12
uv pip install -q --python .venv-icefall/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
uv pip install -q --python .venv-icefall/bin/python --no-deps -f https://k2-fsa.github.io/k2/cuda.html k2==1.24.4.dev20250807+cuda12.8.torch2.8.0
uv pip install -q --python .venv-icefall/bin/python --no-deps -f https://csukuangfj.github.io/kaldifeat/cuda.html kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0
uv pip install -q --python .venv-icefall/bin/python sentencepiece==0.2.1 sherpa-onnx==1.13.8 sherpa-onnx-core==1.13.8 \
  onnx==1.17.0 onnxruntime==1.20.1 numpy soundfile scipy huggingface_hub num2words==0.5.14 pytest kaldialign pypinyin==0.50.0 tensorboard
if [ ! -d third_party/icefall/.git ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/k2-fsa/icefall.git third_party/icefall
fi
git -C third_party/icefall checkout -q "$ICEFALL_COMMIT"
git -C third_party/icefall log -1 --format='icefall %h %cI'
