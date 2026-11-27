#!/usr/bin/env bash
# Снимает фактический Swagger UI запущенного API.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/artifacts/eval/api-docs.png"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

if [[ ! -x "$CHROME" ]]; then
  echo "Chrome не найден: $CHROME" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
"$CHROME" \
  --headless=new \
  --disable-gpu \
  --hide-scrollbars \
  --window-size=1400,1100 \
  --screenshot="$OUT" \
  "http://127.0.0.1:${BLOCK1_PORT:-8080}/docs" >/dev/null 2>&1
echo "$OUT"
