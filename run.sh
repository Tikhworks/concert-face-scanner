#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")"

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

if [ -n "${CONCERT_PYTHON:-}" ]; then
  PY="$CONCERT_PYTHON"
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif [ -x "/opt/homebrew/Caskroom/miniconda/base/envs/facefusion/bin/python" ]; then
  PY="/opt/homebrew/Caskroom/miniconda/base/envs/facefusion/bin/python"
else
  PY="python3"
fi

exec "$PY" -m uvicorn app:app --host "$HOST" --port "$PORT"
