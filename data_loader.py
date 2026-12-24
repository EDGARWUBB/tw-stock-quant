"""台股日 K 資料抓取與本地 SQLite 快取模組（支援 yfinance 還原權息與 FinMind API）。"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

from stock_universe import candidate_yf_symbols, normalize_code

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "stock_cache.db"


def _get_conn() -> sqlite3.Connection:
    os.makedirs(DB_PATH.parent, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_ohlcv (
            code TEXT NOT NULL,
            source TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            PRIMARY KEY (code, source, date)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_meta (
            code TEXT NOT NULL,
            source TEXT NOT NULL,
            resolved_symbol TEXT,
            last_updated TEXT NOT NULL,
            min_date TEXT NOT NULL,
            max_date TEXT NOT NULL,
            PRIMARY KEY (code, source)
        )
        """
    )
    return conn


def _fetch_from_yfinance(
    code: str, start_date: str, end_date: str
) -> Tuple[pd.DataFrame, str]:
    """從 yfinance 抓取還原權息日 K（auto_adjust=True），自動嘗試 .TW 與 .TWO。"""
    # yfinance 的 end 為不含當日，往後加 2 天確保包含最新收盤日
    end_dt = dt.date.fromisoformat(end_date) + dt.timedelta(days=2)
    end_exclusive = end_dt.isoformat()

    for yf_sym in candidate_yf_symbols(code):
        try:
            ticker = yf.Ticker(yf_sym)
            hist = ticker.history(
                start=start_date,
                end=end_exclusive,
                interval="1d",
                auto_adjust=True,
            )
            if hist is None or hist.empty:
                continue

            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)

            df = hist.reset_index()
            date_col = "Date" if "Date" in df.columns else df.columns[0]
            df["date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
            df = df.rename(
                columns={
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            req_cols = ["date", "open", "high", "low", "close", "volume"]
            if not all(c in df.columns for c in req_cols):
                continue

            df = df[req_cols].dropna(subset=["open", "high", "low", "close"])
            df = df[(df["close"] > 0) & (df["high"] >= df["low"])]
            df = df[df["date"] <= end_date]
            df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            if len(df) >= 10:
                return df, yf_sym
        except Exception:
            continue

    return pd.DataFrame(), ""


def _fetch_from_finmind(
    code: str, start_date: str, end_date: str, api_token: str = ""
) -> Tuple[pd.DataFrame, str]:
    """從 FinMind API 抓取台股還原股價（TaiwanStockPriceAdj，若無權限則回退 TaiwanStockPrice）。"""
    clean = normalize_code(code)
    url = "https://api.finmindtrade.com/api/v4/data"
    headers = {"Authorization": f"Bearer {api_token.strip()}"} if api_token.strip() else {}

    for dataset in ("TaiwanStockPriceAdj", "TaiwanStockPrice"):
        try:
            params = {
                "dataset": dataset,
                "data_id": clean,
                "start_date": start_date,
                "end_date": end_date,
            }
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            payload = resp.json()
            rows = payload.get("data", [])
            if not rows:
                continue

            raw_df = pd.DataFrame(rows)
            df = pd.DataFrame(
                {
                    "date": raw_df["date"].astype(str),
                    "open": pd.to_numeric(raw_df["open"], errors="coerce"),
                    "high": pd.to_numeric(raw_df["max"], errors="coerce"),
                    "low": pd.to_numeric(raw_df["min"], errors="coerce"),
                    "close": pd.to_numeric(raw_df["close"], errors="coerce"),
                    "volume": pd.to_numeric(raw_df["Trading_Volume"], errors="coerce"),
                }
            ).dropna()
            df = df[(df["close"] > 0) & (df["high"] >= df["low"])]
            df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            if len(df) >= 10:
                return df, f"{clean} ({dataset})"
        except Exception:
            continue

    return pd.DataFrame(), ""


def load_stock_data(
    code: str,
    start_date: str = "2020-01-01",
    end_date: Optional[str] = None,
    source: str = "yfinance",
    finmind_token: str = "",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    載入指定台股歷史還原日 K 資料，自動利用本地 SQLite 快取。
    為了確保除權息還原比例前後一致，當快取非今日更新或涵蓋區間不足時會重抓完整區間並覆寫快取。
    """
    clean_code = normalize_code(code)
    if not clean_code:
        return pd.DataFrame()

    today_str = dt.date.today().isoformat()
    if not end_date:
        end_date = today_str

    src_key = "finmind" if (source == "finmind" and finmind_token.strip()) else "yfinance"
    conn = _get_conn()
    try:
        if not force_refresh:
            meta = conn.execute(
                "SELECT last_updated, min_date, max_date FROM cache_meta WHERE code = ? AND source = ?",
                (clean_code, src_key),
            ).fetchone()

            if meta:
                last_updated, cached_min, cached_max = meta
                # 若今天已更新過，且快取起始日涵蓋需求區間，直接由 SQLite 秒讀
                if last_updated == today_str and cached_min <= start_date:
                    cached_df = pd.read_sql_query(
                        """
                        SELECT date, open, high, low, close, volume
                        FROM daily_ohlcv
                        WHERE code = ? AND source = ? AND date >= ? AND date <= ?
                        ORDER BY date ASC
                        """,
                        conn,
                        params=(clean_code, src_key, start_date, end_date),
                    )
                    if not cached_df.empty:
                        return cached_df

        # 往前多抓一點歷史（預設至少從 2019-01-01 或 start_date 較早者開始），讓後續切換區間不需重抓
        fetch_start = min(start_date, "2019-01-01")
        if src_key == "finmind":
            df, resolved = _fetch_from_finmind(clean_code, fetch_start, today_str, finmind_token)
            if df.empty:
                # 若 FinMind 無資料，優雅回退至 yfinance
                df, resolved = _fetch_from_yfinance(clean_code, fetch_start, today_str)
                src_key = "yfinance"
        else:
            df, resolved = _fetch_from_yfinance(clean_code, fetch_start, today_str)

        if df.empty:
            # 若網路失敗但本地有舊快取，回傳舊快取避免崩潰
            fallback_df = pd.read_sql_query(
                """
                SELECT date, open, high, low, close, volume
                FROM daily_ohlcv
                WHERE code = ? AND date >= ? AND date <= ?
                ORDER BY date ASC
                """,
                conn,
                params=(clean_code, start_date, end_date),
            )
            return fallback_df

        # 更新 SQLite 快取（覆寫該股票該來源的完整還原序列）
        conn.execute(
            "DELETE FROM daily_ohlcv WHERE code = ? AND source = ?",
            (clean_code, src_key),
        )
        records = [
            (
                clean_code,
                src_key,
                row.date,
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.volume),
            )
            for row in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO daily_ohlcv
            (code, source, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO cache_meta
            (code, source, resolved_symbol, last_updated, min_date, max_date)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                clean_code,
                src_key,
                resolved,
                today_str,
                str(df["date"].iloc[0]),
                str(df["date"].iloc[-1]),
            ),
        )
        conn.commit()

        result = df[(df["date"] >= start_date) & (df["date"] <= end_date)].reset_index(drop=True)
        return result
    finally:
        conn.close()
