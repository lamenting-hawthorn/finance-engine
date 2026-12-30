#!/bin/bash
# Start the model servers on a machine with Docker and an NVIDIA GPU.
#
#   gpu/serve.sh            the reader, on port 8000 (tested on 96 GB; the model itself needs about 20 GB)
#   gpu/serve.sh rerank     also the optional re-ranker, on port 8001
#
# Versions are fixed to the ones used for the published results.
# The first start downloads the image and the model, then compiles for a few minutes.
set -euo pipefail
IMAGE=vllm/vllm-openai@sha256:3da4b71c560f6ed863048d8cc01f4c55113ed0494f81b36714ce804d8fb40a7b # nightly of 2026-12-26
CACHE=${HF_HOME:-$HOME/.cache/huggingface}
READER_SHARE=${READER_SHARE:-0.72} # share of GPU memory

start() { # name, port, vLLM arguments
  local name=$1 port=$2
  shift 2
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker run -d --name "$name" --gpus all --ipc=host -p "127.0.0.1:$port:8000" \
    -v "$CACHE:/root/.cache/huggingface" "$IMAGE" "$@" >/dev/null
  echo "waiting for $name on port $port"
  until curl -sf -m 3 "localhost:$port/health" >/dev/null; do
    [ "$(docker inspect -f '{{.State.Running}}' "$name")" = true ] || { docker logs --tail 30 "$name"; exit 1; }
    sleep 3
  done
  echo "$name is ready"
}

start reader 8000 thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c \
  --served-model-name inkling --reasoning-parser inkling --max-model-len 32768 \
  --gpu-memory-utilization "$READER_SHARE" --enable-prefix-caching --max-num-seqs 128

if [ "${1:-}" = rerank ]; then
  start rerank 8001 Qwen/Qwen3-Reranker-4B --revision 22e683669bc0f0bd69640a1354a6d0aebcfeede5 \
    --served-model-name rerank --runner pooling --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.2 \
    --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}'
fi
