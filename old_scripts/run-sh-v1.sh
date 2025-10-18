#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Ensure a local venv
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

# Sensible defaults; override by exporting before running if you like.
: "${LLAMA_URL:=http://127.0.0.1:8080/v1/chat/completions}"
: "${LLAMA_TIMEOUT:=120}"
export LLAMA_URL LLAMA_TIMEOUT

exec python app.py

