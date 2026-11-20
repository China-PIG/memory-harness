#!/usr/bin/env bash
# Run the checkout with its own Python while resolving user paths from the caller's directory.
set -eu

root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    python="$(command -v python3)" || { echo '需要 Python 3.11+。' >&2; exit 2; }
fi
if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo '需要 Python 3.11+。请用受支持的解释器在项目根目录创建 .venv。' >&2
    exit 2
fi

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" -P -m memory_harness.launcher "$@"
