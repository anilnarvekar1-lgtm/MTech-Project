@echo off
REM Change directory to the folder where this batch script is located
cd /d "%~dp0"

echo Checking and installing required Python packages...
python -m pip install -r requirements.txt

echo Starting the Multimodal GSE Prediction System UI...
python -m streamlit run app.py

pause