#!/usr/bin/env bash
# Запуск FastAPI на 127.0.0.1:8080.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
exec .venv/bin/python -m block1
