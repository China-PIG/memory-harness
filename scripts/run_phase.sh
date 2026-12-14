#!/usr/bin/env bash
# Run from the TraceEvo-Base root in the approved virtualenv.
set -euo pipefail
phase="${1:?Usage: bash scripts/run_phase.sh smoke|learn|dev [--retry-interrupted]}"; shift
case "$phase" in smoke|learn|dev) ;; *) echo 'Invalid phase'; exit 2;; esac
: "${TE_RUN_DIR:?set TE_RUN_DIR}"
: "${TE_ALFWORLD_SOURCE:?set TE_ALFWORLD_SOURCE}"
: "${TE_DATA:?set TE_DATA}"
: "${TE_MANIFEST:?set TE_MANIFEST}"
: "${TE_CONFIG:?set TE_CONFIG}"
mkdir -p "$TE_RUN_DIR/logs"
log="$TE_RUN_DIR/logs/${phase}-$(date -u +%Y%m%dT%H%M%S)-$$.log"
python -u -m traceevo.cli run --phase "$phase" --run-dir "$TE_RUN_DIR" --alfworld-source "$TE_ALFWORLD_SOURCE" --data "$TE_DATA" --manifest "$TE_MANIFEST" --config "$TE_CONFIG" "$@" 2>&1 | tee "$log"
