#!/usr/bin/env bash
set -eu
repo="$(cd "$(dirname "$0")" && pwd -P)"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec "${BENCHMARK_PYTHON:-$repo/.venv/bin/python}" -P -m memory_harness.benchmark_reproduce small "$@"
