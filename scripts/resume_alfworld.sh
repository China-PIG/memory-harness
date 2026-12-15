#!/usr/bin/env bash
# Recover a v1 ReasoningBank overflow offline. Continuing the suite requires --allow-paid.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source_run="${TE_SOURCE_RUN:-$PWD/runs/alfworld-full-seed42}"
export TE_RUN_DIR="${source_run%/}-rbfix"
export TE_DATA="${TE_DATA:-$PWD/data/alfworld-official}"
export TE_MANIFEST="$TE_RUN_DIR/task_manifest.json"
export TE_CONFIG="${TE_CONFIG:-$PWD/configs/base.json}"
unset TE_ARCHIVE

case "$*" in
    ""|--allow-paid|"--allow-paid --retry-interrupted") ;;
    *) echo 'Usage: bash scripts/resume_alfworld.sh [--allow-paid [--retry-interrupted]]' >&2; exit 2 ;;
esac
if [[ -d .venv-alfworld ]]; then source .venv-alfworld/bin/activate; fi
if [[ ! -d "$TE_RUN_DIR" ]]; then
    python -m traceevo.recover --source "$source_run" --output "$TE_RUN_DIR" --config "$TE_CONFIG"
fi
echo "Run directory: $TE_RUN_DIR"
if (($#==0)); then exit 0; fi
if [[ -z "${MAAS_API_KEY:-}" && -t 0 ]]; then
    read -rsp 'MaaS API key: ' MAAS_API_KEY
    echo
    export MAAS_API_KEY
fi
: "${MAAS_API_KEY:?Set MAAS_API_KEY to resume the paid run}"
exec > >(tee -a "$TE_RUN_DIR/overnight.log") 2>&1
trap 'rc=$?; printf "Finished %s exit=%s\n" "$(date -Is)" "$rc"' EXIT
bash scripts/alfworld.sh all "$@"
cat "$TE_RUN_DIR/dev/comparison.csv"
