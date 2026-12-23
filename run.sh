#!/usr/bin/env bash
# Start the tutor:  bash run.sh   then open http://127.0.0.1:8000
set -e
cd "$(dirname "$0")"
[ -d .venv ] || { echo "Run: bash setup.sh"; exit 1; }
. .venv/bin/activate
echo "AI Tutor on http://127.0.0.1:${PORT:-8000}  (Ctrl+C to stop)"
exec uvicorn app.main:app --host 127.0.0.1 --port "${PORT:-8000}"
