#!/usr/bin/env bash
# Локальная LLM: Qwen3-4B Q4_K_M через llama.cpp. Веса уже есть в block2-runtime.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${BLOCK1_LLM_MODEL_PATH:-$ROOT/../block2-runtime/models/Qwen3-4B-Q4_K_M.gguf}"
PORT="${BLOCK1_LLM_PORT:-8090}"

if [[ ! -f "$MODEL" ]]; then
  echo "Модель не найдена: $MODEL" >&2
  echo "Укажите BLOCK1_LLM_MODEL_PATH на GGUF-файл." >&2
  exit 1
fi

exec llama-server \
  -m "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c 4096 \
  -ngl 99 \
  --jinja \
  --no-webui \
  --alias qwen3-4b
