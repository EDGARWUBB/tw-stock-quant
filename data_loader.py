"""台股日 K 資料抓取、多執行緒批次下載與本地 SQLite 快取模組。"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

from stock_universe import candidate_yf_symbols, normalize_code, primary_yf_symbol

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


def _clean_ohlcv_df(raw_hist: pd.DataFrame, end_date: str) -> pd.DataFrame:
    """標準化單一標的 OHLCV DataFrame。"""
    if raw_hist is None or raw_hist.empty:
        return pd.DataFrame()

    hist = raw_hist.copy()
    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(-1)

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
        return pd.DataFrame()

    df = df[req_cols].dropna(subset=["open", "high", "low", "close"])
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    df = df[(df["close"] > 0) & (df["high"] >= df["low"])]
    df = df[df["date"] <= end_date]
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df if len(df) >= 10 else pd.DataFrame()


def _fetch_from_yfinance(
    code: str, start_date: str, end_date: str
) -> Tuple[pd.DataFrame, str]:
    """從 yfinance 抓取單檔還原權息日 K（auto_adjust=True），支援個股 (.TW/.TWO) 與指數 (^TWII)。"""
    end_dt = dt.date.fromisoformat(end_date) + dt.timedelta(days=2)
    end_exclusive = end_dt.isoformat()

    syms = [code.strip().upper()] if code.strip().startswith("^") else candidate_yf_symbols(code)
    for yf_sym in syms:
        try:
            ticker = yf.Ticker(yf_sym)
            hist = ticker.history(
                start=start_date,
                end=end_exclusive,
                interval="1d",
                auto_adjust=True,
            )
            df = _clean_ohlcv_df(hist, end_date)
            if not df.empty:
                return df, yf_sym
        except Exception:
            continue

    return pd.DataFrame(), ""


def _fetch_from_finmind(
    code: str, start_date: str, end_date: str, api_token: str = ""
) -> Tuple[pd.DataFrame, str]:
    """從 FinMind API 抓取台股還原股價。"""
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


def _save_df_to_sqlite(
    conn: sqlite3.Connection,
    clean_code: str,
    src_key: str,
    resolved_sym: str,
    today_str: str,
    df: pd.DataFrame,
) -> None:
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
            resolved_sym,
            today_str,
            str(df["date"].iloc[0]),
            str(df["date"].iloc[-1]),
        ),
    )


def load_stock_data(
    code: str,
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    source: str = "yfinance",
    finmind_token: str = "",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """載入單檔台股歷史還原日 K 資料，自動利用本地 SQLite 快取。"""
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
                "SELECT last_updated, min_date FROM cache_meta WHERE code = ? AND source = ?",
                (clean_code, src_key),
            ).fetchone()

            if meta:
                last_updated, cached_min = meta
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

        fetch_start = min(start_date, "2018-01-01")
        if src_key == "finmind":
            df, resolved = _fetch_from_finmind(clean_code, fetch_start, today_str, finmind_token)
            if df.empty:
                df, resolved = _fetch_from_yfinance(clean_code, fetch_start, today_str)
                src_key = "yfinance"
        else:
            df, resolved = _fetch_from_yfinance(clean_code, fetch_start, today_str)

        if df.empty:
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

        _save_df_to_sqlite(conn, clean_code, src_key, resolved, today_str, df)
        conn.commit()

        return df[(df["date"] >= start_date) & (df["date"] <= end_date)].reset_index(drop=True)
    finally:
        conn.close()


def batch_load_stock_data(
    codes: List[str],
    start_date: str,
    end_date: Optional[str] = None,
    force_refresh: bool = False,
    chunk_size: int = 80,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    針對全市場數百檔活躍股的高速批次載入引擎：
    1. 已在當日 SQLite 快取中的標的，使用單次 SQL 查詢秒讀。
    2. 尚未快取的標的，透過 yfinance.download 多執行緒分批（每批 80 檔）高速下載並寫入快取。
    """
    clean_codes = []
    seen = set()
    for c in codes:
        nc = normalize_code(c)
        if nc and nc not in seen:
            seen.add(nc)
            clean_codes.append(nc)

    if not clean_codes:
        return {}

    today_str = dt.date.today().isoformat()
    if not end_date:
        end_date = today_str

    result_map: Dict[str, pd.DataFrame] = {}
    missing_codes: List[str] = []

    conn = _get_conn()
    try:
        if not force_refresh:
            placeholders = ",".join(["?"] * len(clean_codes))
            meta_rows = conn.execute(
                f"""
                SELECT code, last_updated, min_date
                FROM cache_meta
                WHERE source = 'yfinance' AND code IN ({placeholders})
                """,
                tuple(clean_codes),
            ).fetchall()
            valid_cached = {
                r[0]
                for r in meta_rows
                if r[1] == today_str and str(r[2]) <= start_date
            }

            if valid_cached:
                if progress_callback:
                    progress_callback(0.08, f"正在從本地快取秒讀 {len(valid_cached)} 檔已更新資料...")
                c_list = list(valid_cached)
                # 分段查詢避免 SQLite 變數上限 (999)
                for i in range(0, len(c_list), 400):
                    sub = c_list[i : i + 400]
                    ph = ",".join(["?"] * len(sub))
                    bulk_df = pd.read_sql_query(
                        f"""
                        SELECT code, date, open, high, low, close, volume
                        FROM daily_ohlcv
                        WHERE source = 'yfinance'
                          AND date >= ? AND date <= ?
                          AND code IN ({ph})
                        ORDER BY code ASC, date ASC
                        """,
                        conn,
                        params=(start_date, end_date, *sub),
                    )
                    for g_code, g_df in bulk_df.groupby("code", sort=False):
                        result_map[str(g_code)] = g_df.drop(columns=["code"]).reset_index(drop=True)

            missing_codes = [c for c in clean_codes if c not in result_map]
        else:
            missing_codes = list(clean_codes)

        if not missing_codes:
            if progress_callback:
                progress_callback(1.0, f"全部 {len(result_map)} 檔快取讀取完成！")
            return result_map

        # 分批透過 yf.download 多執行緒高速下載缺漏標的
        end_exclusive = (dt.date.fromisoformat(end_date) + dt.timedelta(days=2)).isoformat()
        total_missing = len(missing_codes)

        for start_i in range(0, total_missing, chunk_size):
            batch_codes = missing_codes[start_i : start_i + chunk_size]
            sym_to_code = {primary_yf_symbol(c): c for c in batch_codes}
            yf_syms = list(sym_to_code.keys())

            done_cnt = min(start_i + len(batch_codes), total_missing)
            if progress_callback:
                frac = 0.1 + 0.88 * (done_cnt / total_missing)
                progress_callback(
                    min(frac, 0.99),
                    f"批次高速下載歷史日K ({done_cnt}/{total_missing} 檔)...",
                )

            try:
                raw_batch = yf.download(
                    yf_syms,
                    start=start_date,
                    end=end_exclusive,
                    interval="1d",
                    auto_adjust=True,
                    group_by="ticker",
                    threads=True,
                    progress=False,
                )
            except Exception:
                raw_batch = pd.DataFrame()

            if raw_batch is not None and not raw_batch.empty:
                is_multi = isinstance(raw_batch.columns, pd.MultiIndex)
                lvl0 = set(raw_batch.columns.get_level_values(0)) if is_multi else set()

                for yf_s, orig_code in sym_to_code.items():
                    try:
                        if is_multi:
                            if yf_s not in lvl0:
                                continue
                            sub_hist = raw_batch[yf_s]
                        else:
                            # 單檔時 yf.download 可能回傳單層欄位
                            if len(yf_syms) == 1:
                                sub_hist = raw_batch
                            else:
                                continue

                        clean_df = _clean_ohlcv_df(sub_hist, end_date)
                        if not clean_df.empty:
                            _save_df_to_sqlite(conn, orig_code, "yfinance", yf_s, today_str, clean_df)
                            sliced = clean_df[
                                (clean_df["date"] >= start_date) & (clean_df["date"] <= end_date)
                            ].reset_index(drop=True)
                            if not sliced.empty:
                                result_map[orig_code] = sliced
                    except Exception:
                        continue
                conn.commit()

        return result_map
    finally:
        conn.close()


def load_market_regime(
    start_date: str = "2020-01-01",
    end_date: Optional[str] = None,
    ma_period: int = 60,
    force_refresh: bool = False,
) -> Tuple[Dict[str, bool], Dict[str, object]]:
    """
    載入台股加權指數（^TWII，失敗時優雅備援 0050）並計算逐日是否站上季線（MA60）。
    往前多抓 150 個日曆日確保回測起始日當天季線即已完成暖機（無 NaN 空窗期）。

    回傳:
        (bull_map, latest_info)
        - bull_map: {date_str: True(多頭可開新倉) | False(空頭防禦休兵)}
        - latest_info: {"symbol", "date", "close", "ma", "is_bull"}
    """
    today_str = dt.date.today().isoformat()
    end_s = end_date or today_str
    # 往前多抓 170 個日曆日（約 115+ 個交易日），確保起始日當天 MA60 與 60 日相對強弱 (RS60) 皆無空窗期
    warm_start = (dt.date.fromisoformat(start_date) - dt.timedelta(days=170)).isoformat()

    mkt_df = load_stock_data("^TWII", start_date=warm_start, end_date=end_s, force_refresh=force_refresh)
    used_sym = "加權指數 ^TWII"
    if mkt_df.empty:
        mkt_df = load_stock_data("0050", start_date=warm_start, end_date=end_s, force_refresh=force_refresh)
        used_sym = "0050 台灣50"

    if mkt_df.empty:
        return {}, {"symbol": used_sym, "date": "", "close": 0.0, "ma": 0.0, "is_bull": True, "ret60_map": {}}

    mkt_df = mkt_df.sort_values("date").reset_index(drop=True)
    ma_s = mkt_df["close"].rolling(window=ma_period, min_periods=min(20, ma_period)).mean()
    ret60_s = mkt_df["close"].pct_change(60) * 100.0

    bull_map: Dict[str, bool] = {}
    ret60_map: Dict[str, float] = {}
    for d_str, c_val, m_val, r60_val in zip(mkt_df["date"].astype(str), mkt_df["close"], ma_s, ret60_s):
        if pd.isna(m_val):
            bull_map[d_str] = True
        else:
            bull_map[d_str] = bool(float(c_val) >= float(m_val))
        if not pd.isna(r60_val):
            ret60_map[d_str] = round(float(r60_val), 3)

    last_idx = len(mkt_df) - 1
    last_d = str(mkt_df["date"].iloc[last_idx])
    last_c = round(float(mkt_df["close"].iloc[last_idx]), 1)
    last_m = round(float(ma_s.iloc[last_idx]), 1) if not pd.isna(ma_s.iloc[last_idx]) else last_c
    latest_info = {
        "symbol": used_sym,
        "date": last_d,
        "close": last_c,
        "ma": last_m,
        "is_bull": bull_map.get(last_d, True),
        "ret60_map": ret60_map,
    }
    return bull_map, latest_info
