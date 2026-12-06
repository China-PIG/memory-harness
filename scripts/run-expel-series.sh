#!/usr/bin/env bash
# Run the three ExpeL variants in order in one server tmux session.
set -euo pipefail

launcher_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
old_repo="${EXPEL_ASSET_REPO:-$HOME/memory-harness}"
output_base="${EXPEL_OUTPUT_BASE:-$HOME/memory-harness-output-v2}"
config="${EXPEL_CONFIG:-$HOME/memory-harness-output-v2/reasoningbank-seed42-window-net/run-config.json}"
py="${EXPEL_PYTHON:-$old_repo/.venv-run/bin/python}"
data="$old_repo/runs/local/official-bench/data/longmemeval_s_cleaned.json"
study="$old_repo/runs/local/lme-periodic-qwen-glm-trajectory-v3-strict"
upstream="$study/upstream"
rubric=LongMemEval/src/evaluation/evaluate_qa.py
if [[ ! -r "$upstream/$rubric" ]]; then
  upstream="$old_repo/runs/local/official-bench/upstream"
fi

for required in "$data" "$study/study-plan.json" "$config" "$upstream/$rubric"; do
  if [[ ! -r "$required" ]]; then
    printf 'Required file is unreadable: %s\n' "$required" >&2
    exit 1
  fi
done
if [[ ! -x "$py" ]]; then
  printf 'Python is not executable: %s\n' "$py" >&2
  exit 1
fi

checkout() {
  local branch="$1" target="$2"
  if [[ ! -d "$target" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch --branch "$branch" \
      https://github.com/China-PIG/memory-harness.git "$target"
  fi
  if [[ "$(git -C "$target" branch --show-current)" != "$branch" ]] ||
     ! git -C "$target" diff HEAD --quiet; then
    printf 'Expected a clean checkout of %s at %s\n' "$branch" "$target" >&2
    exit 1
  fi
}

window_repo="$HOME/memory-harness-expel-window-net"
trace_repo="$HOME/memory-harness-expel-trace-agent"
checkout codex/expel-trimem-prompts "$launcher_repo"
checkout codex/expel-window-net "$window_repo"
checkout codex/expel-system-operation-agent "$trace_repo"

if [[ -z "${MAAS_API_KEY:-}" ]]; then
  read -r -s -p 'Huawei Cloud MaaS API key: ' MAAS_API_KEY </dev/tty
  printf '\n'
fi
if [[ -z "$MAAS_API_KEY" ]]; then
  printf 'A Huawei Cloud MaaS API key is required.\n' >&2
  exit 1
fi
export MAAS_API_KEY

run_variant() (
  local repo="$1" variant="$2"
  shift 2
  cd "$repo"
  export PYTHONPATH="$PWD"
  local out="$output_base/expel-seed42-$variant"
  mkdir -p "$out"
  printf '\n== %s (%s) ==\n' "$variant" "$(git rev-parse --short HEAD)"
  "$py" -u -m memory_harness.reasoningbank_periodic --memory-system expel \
    --data "$data" --order-plan "$study/study-plan.json" --upstream "$upstream" \
    --config "$config" --out "$out" --seeds 42 --maintenance-every 10 --preflight \
    "$@" 2>&1 | tee -a "$out/run.log"
  "$py" -u -m memory_harness.reasoningbank_benchmark \
    --root "$out" --out "${out}-eval" --data "$data" --config "$config" --upstream "$upstream" \
    2>&1 | tee -a "$out/score.log"
)

run_variant "$window_repo" window-net --replay-gate window-net --system-stages delivery
run_variant "$trace_repo" trace-agent --replay-gate window-net \
  --system-operation trace-agent --system-stages delivery rank recall
run_variant "$launcher_repo" trimem --replay-gate answer-net --prompt-evolution \
  --system-operation trace-agent --system-stages delivery rank recall
