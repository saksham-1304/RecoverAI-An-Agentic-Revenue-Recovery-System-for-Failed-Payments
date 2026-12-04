@echo off
where python >nul 2>nul
if %errorlevel%==0 (set PYTHON=python) else (set PYTHON=py -3)
if not exist .venv\Scripts\python.exe %PYTHON% -m venv .venv
call .venv\Scripts\activate
python -m pip install -r requirements.txt
if not exist .env copy .env.example .env
.venv\Scripts\python.exe -m app.seed
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
