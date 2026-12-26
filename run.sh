#!/usr/bin/env sh
# Linux/macOS one-step start. Needs Python 3.12 or 3.13 (Node 20+ only to rebuild the dashboard).
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
[ -d frontend/dist ] || (cd frontend && npm install && npm run build)
echo "Open http://localhost:8000"
exec python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
