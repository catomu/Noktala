@echo off
chcp 65001 >nul
echo Noktala (Streamlit 8501) arka plan islemleri kapatiliyor...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8501" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)
echo Tamamlandi.
timeout /t 2 >nul
