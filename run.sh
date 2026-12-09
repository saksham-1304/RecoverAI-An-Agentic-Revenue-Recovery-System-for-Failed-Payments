#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
source .venv/bin/activate
python -c "import fastapi, uvicorn, sklearn, xgboost" >/dev/null 2>&1 || python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env

if ! python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=1)" >/dev/null 2>&1; then
    (sleep 3; if command -v xdg-open >/dev/null 2>&1; then xdg-open http://127.0.0.1:8000; elif command -v open >/dev/null 2>&1; then open http://127.0.0.1:8000; fi) &
    exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
fi

if command -v xdg-open >/dev/null 2>&1; then
    xdg-open http://127.0.0.1:8000
elif command -v open >/dev/null 2>&1; then
    open http://127.0.0.1:8000
fi
echo "RecoverAI is already running at http://127.0.0.1:8000"
