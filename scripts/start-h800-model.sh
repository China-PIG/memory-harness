#!/usr/bin/env bash
# Run one service per terminal/tmux window. GPU assignment follows the dual-H800 plan.
set -eo pipefail

role="${1:?Usage: bash scripts/start-h800-model.sh qwen|gpt-oss [GPU]}"
source /opt/miniconda/etc/profile.d/conda.sh
conda activate vllm

extra=()
case "$role" in
    qwen)
        gpu="${2:-0}"
        path=/mnt/models/f2228bbd-dcff-4645-b90b-2fbc8b25dbf5
        name=qwen-task
        port=8000
        utilization="${UTIL:-0.80}"
        extra=(--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder)
        ;;
    gpt-oss)
        gpu="${2:-1}"
        path=/mnt/models/2ecb4acb-3fa9-47fb-b649-776748a707be
        name=harness-strong
        port=8001
        utilization="${UTIL:-0.95}"
        ;;
    *) echo "Choose qwen or gpt-oss" >&2; exit 2 ;;
esac

if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
    echo "This deployment expects one GPU per service; provide a single GPU index." >&2
    exit 2
fi
test -f "$path/config.json"
export CUDA_VISIBLE_DEVICES="$gpu"

exec vllm serve "$path" \
    --served-model-name "$name" \
    --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 1 \
    --max-model-len "${CONTEXT:-32768}" \
    --gpu-memory-utilization "$utilization" \
    --max-num-seqs 1 --max-num-batched-tokens 1024 \
    --generation-config vllm "${extra[@]}"
