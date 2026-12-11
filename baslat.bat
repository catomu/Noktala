@echo off
chcp 65001 >nul
title Noktala - Baglam Duyarli Turkce Karakter Duzeltici (Bi-LSTM)
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo [HATA] .venv sanal ortami bulunamadi!
    pause
    exit /b 1
)

echo ==============================================================
echo   Noktala (Bi-LSTM) Arayuzu Baslatiliyor...
echo   Tarayiciniz otomatik acilacaktir: http://localhost:8501
echo ==============================================================
".venv\Scripts\streamlit.exe" run app.py --server.port 8501
pause
