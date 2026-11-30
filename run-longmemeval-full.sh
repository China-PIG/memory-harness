#!/usr/bin/env bash
# Full LongMemEval-S: n learning episodes -> offline maintenance -> three future arms.
set -euo pipefail

root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python="${HARNESS_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
    python="$(command -v python3)"
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

config="${HARNESS_CONFIG:-$root/server-h800.json}"
output="${HARNESS_OUTPUT:-$root/runs/local/longmemeval-offline-full}"
data_dir="$root/runs/local/official-bench/data"
learn_n="${LEARN_N:-12}"
prepare_only=0
preflight=1
forward=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) config="${2:?--config needs a file}"; shift 2 ;;
        --root) output="${2:?--root needs a directory}"; shift 2 ;;
        --learn-n) learn_n="${2:?--learn-n needs a count}"; shift 2 ;;
        --data-dir) data_dir="${2:?--data-dir needs a directory}"; shift 2 ;;
        --prepare-only) prepare_only=1; shift ;;
        --skip-preflight) preflight=0; shift ;;
        -h|--help)
            cat <<'HELP'
Usage: bash run-longmemeval-full.sh [--config server-h800.json] [--root DIR]
       [--learn-n 12] [--prepare-only] [--skip-preflight]
       [--data-dir DIR] [--seeds 42 43] [--max-repairs 10] [--threshold 0.75]

Schedules all 500 LongMemEval-S cleaned questions: the first n learning episodes,
then native/replay/harness arms on every remaining question, per seed. Reports
history-disjoint future tasks separately from shared-history exploratory tasks.
The local 120B answer judge uses the pinned original rubric; this is not the
official GPT-4o judge track. Identical inputs/configuration resume in the same root.
Dependencies: Python 3.11+, curl, tokenizers==0.21.4. No LoCoMo download/run.
HELP
            exit 0 ;;
        *) forward+=("$1"); shift ;;
    esac
done

"$python" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"; import tokenizers' || {
    echo "Use a Python 3.11+ environment with: python -m pip install -e '$root[longmemeval]'" >&2
    exit 2
}
if [[ ! -f "$config" ]]; then
    echo "Config missing: $config" >&2
    echo "After both services are ready: python -m memory_harness.server_setup configure --out '$config'" >&2
    exit 2
fi
mkdir -p "$output/logs"
log="$output/logs/$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$log") 2>&1
echo "LongMemEval offline three-arm study; learn_n=$learn_n; output=$output"
echo "Log: $log"
args=(--config "$config" --root "$output" --data-dir "$data_dir" --learn-n "$learn_n")
if [[ ${#forward[@]} -gt 0 ]]; then
    args+=("${forward[@]}")
fi
if [[ "$prepare_only" -eq 1 ]]; then
    exec "$python" -m memory_harness.longmemeval_offline "${args[@]}" --prepare-only
fi
if [[ "$preflight" -eq 1 ]]; then
    "$python" -m memory_harness.server_setup check --config "$config"
fi
exec "$python" -m memory_harness.longmemeval_offline "${args[@]}"
