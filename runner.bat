@echo off
setlocal

set "VENV_CREATED=0"

REM Check if .venv exists
if not exist ".venv" (
    echo [INFO] Creating virtual environment .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
    set "VENV_CREATED=1"
)

REM Activate virtual environment
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo [ERROR] Virtual environment activation script not found.
    exit /b 1
)

REM Install dependencies only if venv was just created
if "%VENV_CREATED%"=="1" (
    if exist "requirements.txt" (
        echo [INFO] Installing required packages from requirements.txt...
        pip install -r requirements.txt
        if errorlevel 1 (
            echo [ERROR] Failed to install packages.
            exit /b 1
        )
    )
)

echo [INFO] Running main.py...
python main.py

endlocal
