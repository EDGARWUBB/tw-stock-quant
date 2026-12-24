@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 首次啟動：正在建立 Python 虛擬環境並安裝套件，請稍候...
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip -q
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt -q
)
echo 正在啟動「台股 W 底量化回測 ^& 每日盤後訊號系統」...
.\.venv\Scripts\python.exe -m streamlit run app.py
pause
