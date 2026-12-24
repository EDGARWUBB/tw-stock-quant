# 台股 W 底型態量化回測 & 每日盤後訊號系統

專為台股（上市 `.TW`、上櫃 `.TWO`、ETF）設計的無未來函數技術型態回測與每日盤後訊號掃描網站。

## 本機啟動方式

直接雙擊專案資料夾內的 `start_app.bat`，或在終端機執行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 雲端免手動維護部署方式

專案已備妥標準 `requirements.txt` 與 `.gitignore`：
1. 將此資料夾推送至 GitHub Repository（可使用 `gh repo create` 或請 AI 代理直接建立並 push）。
2. 在 **Streamlit Community Cloud** 或 **Zeabur / Render** 連結該 GitHub Repo，主程式選 `app.py`，即可獲得專屬雲端網址（手機與電腦皆可隨時開啟查看盤後訊號）。
