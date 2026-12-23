#!/usr/bin/env bash
# One-time setup (macOS / Linux):  bash setup.sh
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || { echo "Python 3.11+ needed"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q
[ -f .env ] || { cp .env.example .env; echo "Created .env: paste your GEMINI_API_KEY and NVIDIA_API_KEY into it."; }
python -m scripts.doctor || true
