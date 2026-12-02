#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Run in the prepared builder container. GPU Compute Time is separate from H2D/D2H.
for precision in fp32 fp16; do
  docker exec ch36-trt-build /usr/src/tensorrt/bin/trtexec \
    --loadEngine="/workspace/outputs/part07/build/triton_models/bge_${precision}/1/model.plan" \
    --shapes=input_ids:8x128,attention_mask:8x128,token_type_ids:8x128 \
    --loadInputs=input_ids:/workspace/outputs/part07/build/input-8-128-input_ids.bin,attention_mask:/workspace/outputs/part07/build/input-8-128-attention_mask.bin,token_type_ids:/workspace/outputs/part07/build/input-8-128-token_type_ids.bin \
    --warmUp=200 --duration=0 --iterations=30 \
    --exportTimes="/workspace/outputs/part07/trtexec-${precision}-times.json" \
    > "outputs/part07/trtexec-${precision}.txt" 2>&1
done
