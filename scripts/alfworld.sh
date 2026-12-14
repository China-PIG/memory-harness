#!/usr/bin/env bash
# Linux entry point. All dataset and run paths are relative to the repository root by default.
set -euo pipefail
cd "$(dirname "$0")/.."
command="${1:-preflight}"
if (($#)); then shift; fi
source_dir="${TE_ALFWORLD_SOURCE:-$PWD/vendor/alfworld}"
config="${TE_CONFIG:-$PWD/configs/base.json}"
run="${TE_RUN_DIR:-$PWD/runs/alfworld-seed42}"
manifest="${TE_MANIFEST:-$run/task_manifest.json}"
data="${TE_DATA:-${ALFWORLD_DATA:-$HOME/.cache/alfworld}}"
if [[ -n "${TE_ARCHIVE:-}" && -z "${TE_DATA:-}" ]]; then data="$PWD/data/alfworld"; fi
if [[ "$command" == setup ]]; then
    if [[ ! -d .venv-alfworld ]]; then "${PYTHON:-python3.11}" -m venv .venv-alfworld; fi
    source .venv-alfworld/bin/activate
    pin=$(python -c 'from traceevo.alfworld_adapter import ALF_COMMIT;print(ALF_COMMIT)')
    if [[ ! -e "$source_dir" ]]; then
        git init -q "$source_dir"
        git -C "$source_dir" fetch --depth=1 https://github.com/alfworld/alfworld.git "$pin"
        git -C "$source_dir" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$source_dir" rev-parse HEAD)" == "$pin" ]] || { echo "Set TE_ALFWORLD_SOURCE to a clean checkout of $pin"; exit 1; }
    python -m pip install --upgrade pip
    python -m pip install -r requirements-alfworld.txt -e "$source_dir" -e .
    python -m pip check
    exit
fi
if [[ -d .venv-alfworld ]]; then source .venv-alfworld/bin/activate; fi
if [[ "$command" == preflight && -n "${TE_ARCHIVE:-}" && ! -e "$data" ]]; then
    python -m scripts.prepare_data --archive "$TE_ARCHIVE" --output "$data"
fi
if [[ "${data%/}" == */json_2.1.1 ]]; then data="$(dirname "$data")"; fi
[[ -d "$data/json_2.1.1/train" && -d "$data/json_2.1.1/valid_seen" ]] || {
    echo "Set TE_DATA to the directory containing json_2.1.1, or TE_ARCHIVE to an ALFWorld tar.gz and run preflight."
    exit 1
}
export ALFWORLD_DATA="$data"
common=(--data "$data" --alfworld-source "$source_dir")
case "$command" in
    preflight)
        seed=$(python -c 'from traceevo.cli import load_config; import sys; print(load_config(sys.argv[1])[0]["selection_seed"])' "$config")
        env_seed=$(python -c 'from traceevo.cli import load_config; import sys; print(load_config(sys.argv[1])[0]["environment_seed"])' "$config")
        python -m traceevo.cli manifest "${common[@]}" --output "$manifest" --seed "$seed" --eval-set "${TE_EVAL:-sample}"
        python -m scripts.check_adapter "${common[@]}" --manifest "$manifest" --seed "$env_seed" --output "$run/adapter_preflight.json"
        ;;
    smoke|learn|dev|all)
        [[ -f "$run/adapter_preflight.json" ]] || { echo 'Run preflight first.'; exit 1; }
        mkdir -p "$run/logs"
        python -u -m traceevo.compare "$command" "${common[@]}" --manifest "$manifest" --config "$config" \
            --run-dir "$run" "$@" 2>&1 | tee "$run/logs/$command-$(date -u +%Y%m%dT%H%M%S)-$$.log"
        ;;
    *) echo 'Usage: bash scripts/alfworld.sh setup|preflight|smoke|learn|dev|all [--allow-paid] [--retry-interrupted]'; exit 2 ;;
esac
