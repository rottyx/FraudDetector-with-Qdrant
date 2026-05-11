@echo off
echo ==========================================
echo  Fraud Detector - Starting Streamlit app
echo ==========================================
echo.

:: Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

:: Install dependencies if needed (silent, only missing packages)
echo Checking dependencies...
python -m pip install -q -r requirements.txt

:: Start Streamlit and open browser
echo Starting app...
start http://localhost:8501
python -m streamlit run app.py

pause
