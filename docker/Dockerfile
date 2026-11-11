# LifeMate solution image. Build from the repo root:  docker build -f docker/Dockerfile -t lifemate:latest .
# Run:  docker run --rm --gpus all --network none -v <split dir>:/data -v <out dir>:/result lifemate:latest
FROM vllm/vllm-openai:v0.32.0
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONHASHSEED=0 \
    VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=/app
RUN pip install --no-cache-dir sherpa-onnx==1.13.8 soundfile==0.14.0 scipy
WORKDIR /app
COPY models/neohorse-sft-v3-avg3 models/neohorse-sft-v3-avg3
COPY models/gipformer1.5-ft-replay20/onnx models/gipformer1.5-ft-replay20/onnx
COPY models/punct-xlmr models/punct-xlmr
COPY lifemate lifemate
COPY scripts scripts
COPY configs configs
COPY docker docker
# serve_vllm.sh calls .venv-vllm/bin/vllm: point it at the image's vllm
RUN mkdir -p .venv-vllm/bin && ln -s "$(command -v vllm)" .venv-vllm/bin/vllm
ENTRYPOINT ["bash", "/app/docker/predict.sh"]
