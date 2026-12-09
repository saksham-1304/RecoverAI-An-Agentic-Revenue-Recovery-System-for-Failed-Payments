@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 (
    echo Could not open the RecoverAI project folder.
    pause
    exit /b 1
)

set "APP_URL=http://127.0.0.1:8000"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    where py >nul 2>nul
    if errorlevel 1 (
        where python >nul 2>nul
        if errorlevel 1 (
            echo Python 3 is required. Install Python and enable the Python launcher or PATH option.
            pause
            exit /b 1
        )
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 (
        echo Could not create the project virtual environment.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" -c "import fastapi, uvicorn, sklearn, xgboost" >nul 2>nul
if errorlevel 1 (
    echo Installing or repairing RecoverAI dependencies...
    "%PYTHON_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed. Check your internet connection and requirements.txt.
        pause
        exit /b 1
    )
)

if not exist .env (
    if not exist .env.example (
        echo .env.example is missing.
        pause
        exit /b 1
    )
    copy /y .env.example .env >nul
    if errorlevel 1 (
        echo Could not create .env from .env.example.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" -c "import urllib.request; r=urllib.request.urlopen('%APP_URL%/api/health',timeout=1); raise SystemExit(0 if r.status==200 else 1)" >nul 2>nul
if errorlevel 1 (
    echo Starting RecoverAI on %APP_URL% ...
    start "RecoverAI server" /D "%~dp0" "%PYTHON_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    powershell -NoProfile -Command "$until=(Get-Date).AddSeconds(45); do { try { $health=Invoke-RestMethod 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($health.status -eq 'ok') { exit 0 } } catch {}; Start-Sleep -Seconds 1 } while ((Get-Date) -lt $until); exit 1"
    if errorlevel 1 (
        echo RecoverAI did not become ready. Check the RecoverAI server window for errors.
        pause
        exit /b 1
    )
) else (
    echo RecoverAI is already running.
)

echo Opening the RecoverAI live demo...
start "" "%APP_URL%"
exit /b 0
