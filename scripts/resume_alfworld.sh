#!/usr/bin/env bash
# Import a sealed writer response offline. Continuing the suite requires --allow-paid.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
import_args=()
if [[ "${1:-}" == --from-learn ]]; then
    shift
    source_run="${TE_SOURCE_RUN:-$PWD/runs/alfworld-full-seed42-rbfix}"
    export TE_RUN_DIR="${source_run%/}-continued"
    import_args+=(--from-learn)
else
    source_run="${TE_SOURCE_RUN:-$PWD/runs/alfworld-full-seed42}"
    export TE_RUN_DIR="${source_run%/}-rbfix"
fi
export TE_DATA="${TE_DATA:-$PWD/data/alfworld-official}"
export TE_MANIFEST="$TE_RUN_DIR/task_manifest.json"
export TE_CONFIG="${TE_CONFIG:-$PWD/configs/base.json}"
unset TE_ARCHIVE

paid=false
phase=all
for opt in "$@"; do
    case "$opt" in
        --allow-paid) paid=true ;;
        --retry-interrupted) ;;
        --slow-maas) phase=dev ;;
        --quarantine-invalid) import_args+=(--quarantine-invalid) ;;
        *) echo "Unknown option: $opt" >&2; exit 2 ;;
    esac
done
if [[ -d .venv-alfworld ]]; then source .venv-alfworld/bin/activate; fi
if [[ ! -d "$TE_RUN_DIR" ]]; then
    [[ "$phase" != dev ]] || { echo "Missing original run: $TE_RUN_DIR" >&2; exit 1; }
    python -m traceevo.recover --source "$source_run" --output "$TE_RUN_DIR" --config "$TE_CONFIG" "${import_args[@]}"
fi
echo "Run directory: $TE_RUN_DIR"
if [[ "$paid" == false ]]; then exit 0; fi
if [[ -z "${MAAS_API_KEY:-}" && -t 0 ]]; then
    read -rsp 'MaaS API key: ' MAAS_API_KEY
    echo
    export MAAS_API_KEY
fi
: "${MAAS_API_KEY:?Set MAAS_API_KEY to resume the paid run}"
exec > >(tee -a "$TE_RUN_DIR/overnight.log") 2>&1
trap 'rc=$?; printf "Finished %s exit=%s\n" "$(date -Is)" "$rc"' EXIT
bash scripts/alfworld.sh "$phase" "$@"
cat "$TE_RUN_DIR/dev/comparison.csv"
