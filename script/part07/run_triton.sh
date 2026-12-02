#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
image=nvcr.io/nvidia/tritonserver:25.08-py3
builder_image=${CH36_BUILDER_IMAGE:-ch36-trt-build:local}
mkdir -p outputs/part07
docker image inspect "$image" >/dev/null
docker image inspect "$builder_image" >/dev/null
for precision in fp32 fp16; do
  flags=()
  if [[ "$precision" == fp16 ]]; then flags+=(--fp16); fi
  docker run --rm --gpus all --shm-size=1g -v "$PWD":/workspace -w /workspace \
    "$builder_image" python3 script/part07/build_trt.py "${flags[@]}" \
    >"outputs/part07/build-${precision}.log" 2>&1
done
docker run -d --name ch36-triton --gpus all --shm-size=1g \
  -p 127.0.0.1:18500:8000 -p 127.0.0.1:18502:8002 -p 127.0.0.1:18504:8001 \
  -v "$PWD/outputs/part07/build/triton_models":/models:ro \
  "$image" tritonserver --model-repository=/models --disable-auto-complete-config
