#!/usr/bin/env bash
# Full LongMemEval-S: continuous learning, offline maintenance every n tasks.
set -euo pipefail

root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python="${HARNESS_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
    python="$(command -v python3)"
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

config="${HARNESS_CONFIG:-$root/server-qwen.json}"
output="${HARNESS_OUTPUT:-$root/runs/local/longmemeval-periodic-full}"
data_dir="$root/runs/local/official-bench/data"
interval="${MAINTENANCE_EVERY:-${LEARN_N:-12}}"
prepare_only=0
preflight=1
forward=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) config="${2:?--config needs a file}"; shift 2 ;;
        --root) output="${2:?--root needs a directory}"; shift 2 ;;
        --maintenance-every|--learn-n) interval="${2:?Maintenance interval needs a count}"; shift 2 ;;
        --data-dir) data_dir="${2:?--data-dir needs a directory}"; shift 2 ;;
        --prepare-only) prepare_only=1; shift ;;
        --skip-preflight) preflight=0; shift ;;
        -h|--help)
            cat <<'HELP'
Usage: bash run-longmemeval-full.sh [--config server-qwen.json] [--root DIR]
       [--maintenance-every 12] [--prepare-only] [--skip-preflight]
       [--data-dir DIR] [--seeds 42 43] [--max-repairs 10] [--threshold 0.75]
       [--memory-system reasoningbank|expel]
       [--scorer-profile trajectory-quality-v3|qa-evidence-v2|qa-strict-v1|agent-v1]

Scores all 500 tasks before writing their own experience. All three arms keep
learning; the harness arm performs offline maintenance after every n tasks.
The first batch shares one realized prefix. --learn-n is an interval alias.
--mode single explicitly selects the old one-maintenance/frozen-test protocol.
The configured answer judge uses the pinned original rubric; this is not the
official GPT-4o judge track. Default profile: local task Qwen, original cloud roles.
Identical inputs/configuration resume in the same root.
Default scorer: trajectory-quality-v3 (five behavioral dimensions, low-quality screening).
Strict ratings; at threshold 0.75, overall 1/2/3 reach operation review; 4 skips it.
The operation agent decides memory edits or NOOP; paired replay decides writeback.
Use a NEW root when changing scorer profiles; old receipts remain immutable.
Dependencies: Python 3.11+, curl, tokenizers==0.21.4. No LoCoMo download/run.
ExpeL uses native rule updates and bounded reflection retries in every arm.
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
    echo "After Qwen is ready: python -m memory_harness.server_setup configure --task-only --out '$config'" >&2
    exit 2
fi
mkdir -p "$output/logs"
log="$output/logs/$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$log") 2>&1
echo "LongMemEval periodic three-arm study; maintenance_every=$interval; output=$output"
echo "Log: $log"
args=(--config "$config" --root "$output" --data-dir "$data_dir" --maintenance-every "$interval")
if [[ ${#forward[@]} -gt 0 ]]; then
    args+=("${forward[@]}")
fi
if [[ "$prepare_only" -eq 1 ]]; then
    exec "$python" -m memory_harness.longmemeval_offline "${args[@]}" --prepare-only
fi
if [[ "$preflight" -eq 1 ]]; then
    "$python" -m memory_harness.server_setup check --config "$config" --task-mode qa
fi
exec "$python" -m memory_harness.longmemeval_offline "${args[@]}"
