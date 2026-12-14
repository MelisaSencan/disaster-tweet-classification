#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/data/huggingface}"
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 "$@"
