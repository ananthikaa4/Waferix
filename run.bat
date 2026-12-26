@echo off
rem Windows one-step start. Needs Python 3.12 or 3.13 (Node 20+ only to rebuild the dashboard).
cd /d "%~dp0"
if not exist .venv python -m venv .venv || exit /b 1
call .venv\Scripts\activate
pip install -r requirements.txt || exit /b 1
if not exist frontend\dist (
  pushd frontend
  call npm install || exit /b 1
  call npm run build || exit /b 1
  popd
)
echo Open http://localhost:8000
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
