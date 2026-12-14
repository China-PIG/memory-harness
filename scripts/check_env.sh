#!/usr/bin/env bash
set -euo pipefail
printf 'Directory: '; pwd
printf 'Python: '; command -v python
python -V
uname -a
python - <<'PY'
import os,sys,importlib.util,platform
print('Executable:',sys.executable)
print('Virtual environment:',os.environ.get('VIRTUAL_ENV') or os.environ.get('CONDA_DEFAULT_ENV') or '(not active)')
for name in ('alfworld','textworld','torch'):
    print(name, 'installed' if importlib.util.find_spec(name) else 'not installed')
print('MAAS_API_KEY:', 'present (not displayed)' if os.environ.get('MAAS_API_KEY') else 'not set')
PY
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; else echo 'nvidia-smi unavailable (CPU-only TextWorld/API path does not require GPU)'; fi
if command -v nvcc >/dev/null 2>&1; then nvcc --version; fi
git --version
