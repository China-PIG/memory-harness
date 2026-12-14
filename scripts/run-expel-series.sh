#!/usr/bin/env bash
# Run all three ExpeL variants, or one named variant, in a server tmux session.
set -euo pipefail

variant="${1:-all}"
case "$variant" in
  all|window-net|trace-agent|trimem) ;;
  *) echo "Usage: bash scripts/run-expel-series.sh [all|window-net|trace-agent|trimem]" >&2; exit 2 ;;
esac

launcher_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkout_root="${EXPEL_CHECKOUT_ROOT:-$HOME}"
old_repo="${EXPEL_ASSET_REPO:-$HOME/memory-harness}"
output_base="${EXPEL_OUTPUT_BASE:-$HOME/memory-harness-output-v2/expel-deepseek}"
config="${EXPEL_CONFIG:-$launcher_repo/assets/offline-maintenance-expel-deepseek.json}"
default_python="$old_repo/.venv-run/bin/python"
if [[ ! -x "$default_python" ]]; then
  default_python="$old_repo/.venv/bin/python"
fi
py="${EXPEL_PYTHON:-$default_python}"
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

window_repo="$checkout_root/memory-harness-expel-window-net"
trace_repo="$checkout_root/memory-harness-expel-system-operation-agent"
if [[ ! -d "$trace_repo" && -d "$checkout_root/memory-harness-expel-trace-agent" ]]; then
  trace_repo="$checkout_root/memory-harness-expel-trace-agent"
fi
if [[ "$variant" == all || "$variant" == window-net ]]; then
  checkout codex/expel-window-net "$window_repo"
fi
if [[ "$variant" == all || "$variant" == trace-agent ]]; then
  checkout codex/expel-system-operation-agent "$trace_repo"
fi
if [[ "$variant" == all || "$variant" == trimem ]]; then
  checkout codex/expel-trimem-prompts "$launcher_repo"
fi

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

if [[ "$variant" == all || "$variant" == window-net ]]; then
  run_variant "$window_repo" window-net --replay-gate window-net --system-stages delivery
fi
if [[ "$variant" == all || "$variant" == trace-agent ]]; then
  run_variant "$trace_repo" trace-agent --replay-gate window-net \
    --system-operation trace-agent --system-stages delivery rank recall
fi
if [[ "$variant" == all || "$variant" == trimem ]]; then
  run_variant "$launcher_repo" trimem --replay-gate answer-net --prompt-evolution \
    --system-operation trace-agent --system-stages delivery rank recall
fi
