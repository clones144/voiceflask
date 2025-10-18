#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

: "${LLAMA_URL:=http://127.0.0.1:8080/v1/chat/completions}"
: "${LLAMA_TIMEOUT:=180}"
: "${LLAMA_MAX_TOKENS:=512}"
export LLAMA_URL LLAMA_TIMEOUT LLAMA_MAX_TOKENS

exec python app.py

