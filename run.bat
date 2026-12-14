@echo off
cd /d "%~dp0"
start "SentiScope API" cmd /k python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
python -m streamlit run app.py
