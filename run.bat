@echo off
setlocal
cd /d "%~dp0"

title Lecture RAG Study Assistant

echo ================================================================
echo   Lecture RAG Study Assistant - Quick Launcher
echo ================================================================
echo.

REM 1. Check for .env file; copy from .env.example if missing
if not exist ".env" (
    echo [!] File .env was not found.
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo [+] Created .env from .env.example.
        echo.
        echo Please open .env and set your GEMINI_API_KEY, then run run.bat again.
        echo Opening .env in Notepad...
        start "" notepad ".env"
    ) else (
        echo [ERROR] .env.example is missing. Please create .env with GEMINI_API_KEY.
    )
    echo.
    pause
    exit /b 1
)

REM 2. Warn if GEMINI_API_KEY still has the placeholder value
findstr /C:"GEMINI_API_KEY=your_gemini_api_key_here" ".env" >nul
if %errorlevel%==0 (
    echo [!] GEMINI_API_KEY in .env is still set to the placeholder value.
    echo Please update GEMINI_API_KEY in .env with your real API key, then run run.bat again.
    start "" notepad ".env"
    echo.
    pause
    exit /b 1
)

REM 3. Launch Streamlit and open the browser automatically
echo [*] Starting Lecture RAG Study Assistant...
echo [*] Your browser will open automatically at http://localhost:8501
echo [*] Press Ctrl+C in this window to stop the server.
echo.

if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\python.exe" -m streamlit run src/ui/app.py --server.headless false
) else (
    py -m streamlit run src/ui/app.py --server.headless false
)

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Failed to start Streamlit. Make sure dependencies are installed:
    echo         py -m pip install -r requirements.txt
    echo.
    pause
)

endlocal
