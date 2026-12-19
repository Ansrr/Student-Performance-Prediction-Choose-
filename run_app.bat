@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating the app's Python environment...
    python -m venv .venv
    if errorlevel 1 goto :error
)

if not exist ".venv\Scripts\streamlit.exe" (
    echo Installing project dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

echo Starting Student Performance Prediction...
".venv\Scripts\python.exe" -m streamlit run app.py
goto :end

:error
echo.
echo Setup or launch failed. Check that Python is installed and available as "python".
pause
exit /b 1

:end
endlocal
