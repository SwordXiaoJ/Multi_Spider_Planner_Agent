@echo off
setlocal enabledelayedexpansion

:: ---- Paths ----
set SCRIPT_DIR=%~dp0
set SCRIPT_DIR=%SCRIPT_DIR:~0,-1%
for %%i in ("%SCRIPT_DIR%") do set PARENT_DIR=%%~dpi
set PARENT_DIR=%PARENT_DIR:~0,-1%

echo ============================================
echo   Multi_Spider_Planner_Agent  Startup
echo ============================================

:: ---- Load .env ----
if exist "%SCRIPT_DIR%\.env" (
    for /f "usebackq tokens=1* delims== eol=#" %%k in ("%SCRIPT_DIR%\.env") do (
        set "key=%%k"
        set "val=%%l"
        :: Skip blank keys and lines that are only whitespace
        if not "!key!"=="" if not "!key: =!"=="" (
            set "!key!=!val!"
        )
    )
    echo [OK] Loaded .env
) else (
    echo [WARN] .env not found, using system environment variables
)

:: ---- Activate venv (optional) ----
if exist "%SCRIPT_DIR%\venv\Scripts\activate.bat" (
    call "%SCRIPT_DIR%\venv\Scripts\activate.bat"
    echo [OK] Activated venv
) else (
    echo [WARN] venv not found, using system Python
)

:: ---- Show config ----
echo.
echo   Gateway : http://localhost:%GATEWAY_PORT%
echo   Planner : http://localhost:%PLANNER_PORT%
echo   LLM     : %LLM_MODEL%
echo.
echo Press Ctrl+C to stop
echo ---

:: ---- Run (from parent dir so the package name resolves correctly) ----
cd /d "%PARENT_DIR%"
python -m Multi_Spider_Planner_Agent.main

endlocal
pause
