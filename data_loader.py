"""台股日 K 資料抓取、多執行緒批次下載與本地 SQLite 快取模組（無競態、跨重載 100% 一致版）。"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

from stock_universe import (
    DEFAULT_STOCK_POOL,
    candidate_yf_symbols,
    normalize_code,
    primary_yf_symbol,
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "stock_cache.db"

# 統一採用台灣時區 (UTC+8)，避免 Streamlit Cloud (UTC) 與本機跨日不一致
TW_TZ = dt.timezone(dt.timedelta(hours=8))
CANONICAL_BACKTEST_START = "2018-01-01"
# 指標預暖機緩衝（180 日曆日 ≈ 125+ 交易日，確保 MA60、RS60、50~70 日箱型與 W 底轉折於回測首日即完成暖機無 NaN 空窗）
WARMUP_CALENDAR_DAYS = 180
CANONICAL_WARMUP_START = "2017-06-01"


def compute_warmup_start_date(start_date: str, warmup_days: int = WARMUP_CALENDAR_DAYS) -> str:
    """往前推算指標預暖機起始日（日曆日），消滅回測起始日前 3.5 個月的冷啟動空手失真。"""
    try:
        d = dt.date.fromisoformat(str(start_date)[:10])
        return (d - dt.timedelta(days=max(0, int(warmup_days)))).isoformat()
    except ValueError:
        return start_date

# 跨執行緒 SQLite 讀寫鎖（防止 Streamlit 多分頁／重整同時寫入覆蓋）
_DB_LOCK = threading.RLock()


def get_tw_now() -> dt.datetime:
    """取得台灣標準時間 (UTC+8)。"""
    return dt.datetime.now(TW_TZ)


def get_tw_today() -> dt.date:
    """取得台灣標準日期 (UTC+8)。"""
    return get_tw_now().date()


def get_cache_stamp(now_tw: Optional[dt.datetime] = None) -> str:
    """
    產生考慮台股收盤時點 (13:50 TST) 的快取印記：
    - 平日 13:50 前為盤中／開盤前印記 (`YYYY-MM-DD-pre`)，避免盤中未收盤半根 K 棒永久鎖死當日收盤快取。
    - 平日 13:50 後與週末例假日為收盤定版印記 (`YYYY-MM-DD-eod`)，同一收盤日重整 100% 命中同一份快照。
    """
    cur = now_tw or get_tw_now()
    d_iso = cur.date().isoformat()
    if cur.weekday() >= 5:
        return f"{d_iso}-eod"
    if (cur.hour, cur.minute) >= (13, 50):
        return f"{d_iso}-eod"
    return f"{d_iso}-pre"


def _get_conn() -> sqlite3.Connection:
    os.makedirs(DB_PATH.parent, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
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
    """標準化單一標的 OHLCV DataFrame，統一四捨五入至小數第 4 位消除 float32/float64 端點微差。"""
    if raw_hist is None or raw_hist.empty:
        return pd.DataFrame()

    hist = raw_hist.copy()
    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(-1)

    df = hist.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    dt_series = pd.to_datetime(df[date_col])
    if getattr(dt_series.dt, "tz", None) is not None:
        dt_series = dt_series.dt.tz_convert(TW_TZ)
    df["date"] = dt_series.dt.strftime("%Y-%m-%d")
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

    df = df[req_cols].dropna(subset=["open", "high", "low", "close"]).copy()
    for px_col in ("open", "high", "low", "close"):
        df[px_col] = pd.to_numeric(df[px_col], errors="coerce").round(4)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).round(0)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["high"] >= df["low"])]
    df = df[df["date"] <= end_date]
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df if len(df) >= 10 else pd.DataFrame()


def _fetch_from_yfinance(
    code: str,
    start_date: str,
    end_date: str,
    max_retries: int = 2,
) -> Tuple[pd.DataFrame, str]:
    """
    從 yfinance 抓取單檔還原權息日 K（auto_adjust=True），支援個股 (.TW/.TWO) 與指數 (^TWII)。
    優先使用與批次下載完全一致的 yf.download 端點並附帶指數退避重試與 Ticker.history 備援，
    徹底消除不同端點精度差異與偶發 Cookie/Crumb 逾時造成的重載結果漂移。
    """
    end_dt = dt.date.fromisoformat(end_date) + dt.timedelta(days=2)
    end_exclusive = end_dt.isoformat()

    syms = [code.strip().upper()] if code.strip().startswith("^") else candidate_yf_symbols(code)

    for attempt in range(max_retries + 1):
        if attempt > 0:
            time.sleep(0.5 * attempt)

        for yf_sym in syms:
            # 1. 優先與 batch_load_stock_data 走同一套 yf.download 管道，確保單股與組合回測數值 100% 一致
            try:
                raw_dl = yf.download(
                    [yf_sym],
                    start=start_date,
                    end=end_exclusive,
                    interval="1d",
                    auto_adjust=True,
                    group_by="ticker",
                    threads=False,
                    progress=False,
                )
                if raw_dl is not None and not raw_dl.empty:
                    sub = (
                        raw_dl[yf_sym]
                        if (isinstance(raw_dl.columns, pd.MultiIndex) and yf_sym in raw_dl.columns.get_level_values(0))
                        else raw_dl
                    )
                    df = _clean_ohlcv_df(sub, end_date)
                    if not df.empty:
                        return df, yf_sym
            except Exception:
                pass

            # 2. 備援：Ticker.history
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
                    "open": pd.to_numeric(raw_df["open"], errors="coerce").round(4),
                    "high": pd.to_numeric(raw_df["max"], errors="coerce").round(4),
                    "low": pd.to_numeric(raw_df["min"], errors="coerce").round(4),
                    "close": pd.to_numeric(raw_df["close"], errors="coerce").round(4),
                    "volume": pd.to_numeric(raw_df["Trading_Volume"], errors="coerce").round(0),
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
    cache_stamp: str,
    df: pd.DataFrame,
) -> None:
    """
    安全寫入 SQLite 快取：
    保護機制：若庫內已有更早的完整歷史資料（例如 2018~2026 長回測快取），
    絕不允許較短區間的掃描下載（例如僅抓近 1 年的盤後掃描）把 2018~2024 的歷史資料刪光！
    """
    new_min = str(df["date"].iloc[0])
    new_max = str(df["date"].iloc[-1])

    existing_meta = conn.execute(
        "SELECT min_date, max_date FROM cache_meta WHERE code = ? AND source = ?",
        (clean_code, src_key),
    ).fetchone()
    if existing_meta:
        old_min = str(existing_meta[0])
        # 若新抓的區間起點比既有快取晚超過 30 天，禁止以短區間覆寫長區間快取
        if old_min and new_min > old_min:
            try:
                gap_days = (dt.date.fromisoformat(new_min) - dt.date.fromisoformat(old_min)).days
            except ValueError:
                gap_days = 0
            if gap_days > 30:
                return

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
            cache_stamp,
            new_min,
            new_max,
        ),
    )


def _is_stamp_fresh(last_updated: str, current_stamp: str, today_str: str) -> bool:
    """相容新舊版 last_updated 印記：當日 EOD 快取一旦寫入即全天恆定。"""
    if last_updated == current_stamp:
        return True
    if last_updated == f"{today_str}-eod":
        return True
    # 相容舊版純日期字串（僅在非盤中或週末視為有效）
    if last_updated == today_str and current_stamp.endswith("-eod"):
        return True
    return False


def _is_cached_min_sufficient(cached_min: str, requested_start: str) -> bool:
    """
    判斷快取最早日期是否足以涵蓋 requested_start：
    例如要求 '2018-01-01'（元旦休市），而首個交易日為 '2018-01-02'（相差 <= 10 天），應視為完整命中快取！
    舊版 `cached_min <= start_date` 因 `'2018-01-02' <= '2018-01-01'` 為 False，導致每次載入都誤判快取未命中而重抓網路！
    """
    if cached_min <= requested_start:
        return True
    try:
        d_cache = dt.date.fromisoformat(str(cached_min)[:10])
        d_req = dt.date.fromisoformat(str(requested_start)[:10])
        return (d_cache - d_req).days <= 10
    except ValueError:
        return False


def load_stock_data(
    code: str,
    start_date: str = CANONICAL_BACKTEST_START,
    end_date: Optional[str] = None,
    source: str = "yfinance",
    finmind_token: str = "",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """載入單檔台股歷史還原日 K 資料，自動利用執行緒安全本地 SQLite 快取。"""
    clean_code = normalize_code(code)
    if not clean_code:
        return pd.DataFrame()

    now_tw = get_tw_now()
    today_str = now_tw.date().isoformat()
    cache_stamp = get_cache_stamp(now_tw)
    if not end_date:
        end_date = today_str

    src_key = "finmind" if (source == "finmind" and finmind_token.strip()) else "yfinance"

    with _DB_LOCK:
        conn = _get_conn()
        try:
            existing_min: Optional[str] = None
            meta = conn.execute(
                "SELECT last_updated, min_date FROM cache_meta WHERE code = ? AND source = ?",
                (clean_code, src_key),
            ).fetchone()
            if meta:
                last_updated, cached_min = str(meta[0]), str(meta[1])
                existing_min = cached_min
                if (
                    not force_refresh
                    and _is_stamp_fresh(last_updated, cache_stamp, today_str)
                    and _is_cached_min_sufficient(cached_min, start_date)
                ):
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
        finally:
            conn.close()

    # 網路抓取置於 DB 鎖之外避免阻塞其他讀取，抓完再加鎖原子寫入（自動涵蓋 2017-06-01 暖機起點）
    fetch_candidates = [start_date, CANONICAL_WARMUP_START]
    if existing_min:
        fetch_candidates.append(existing_min)
    fetch_start = min(fetch_candidates)

    if src_key == "finmind":
        df, resolved = _fetch_from_finmind(clean_code, fetch_start, today_str, finmind_token)
        if df.empty:
            df, resolved = _fetch_from_yfinance(clean_code, fetch_start, today_str)
            src_key = "yfinance"
    else:
        df, resolved = _fetch_from_yfinance(clean_code, fetch_start, today_str)

    with _DB_LOCK:
        conn = _get_conn()
        try:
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

            _save_df_to_sqlite(conn, clean_code, src_key, resolved, cache_stamp, df)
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
    針對全市場數百檔活躍股的高速批次載入引擎（無快取截斷競態版）：
    1. 已在當日 SQLite 快取中的標的，使用單次 SQL 查詢秒讀。
    2. 若標的先前已存有長區間回測快取（如 2018 起），即使盤後掃描傳入短區間 force_refresh，
       也會自動從既有最早日期抓取，絕不截斷或汙染單股／組合回測快取！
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

    now_tw = get_tw_now()
    today_str = now_tw.date().isoformat()
    cache_stamp = get_cache_stamp(now_tw)
    if not end_date:
        end_date = today_str

    result_map: Dict[str, pd.DataFrame] = {}
    missing_codes: List[str] = []
    existing_min_map: Dict[str, str] = {}

    with _DB_LOCK:
        conn = _get_conn()
        try:
            placeholders = ",".join(["?"] * len(clean_codes))
            meta_rows = conn.execute(
                f"""
                SELECT code, last_updated, min_date
                FROM cache_meta
                WHERE source = 'yfinance' AND code IN ({placeholders})
                """,
                tuple(clean_codes),
            ).fetchall()
            for r_code, r_upd, r_min in meta_rows:
                existing_min_map[str(r_code)] = str(r_min)

            if not force_refresh:
                valid_cached = {
                    str(r[0])
                    for r in meta_rows
                    if _is_stamp_fresh(str(r[1]), cache_stamp, today_str)
                    and _is_cached_min_sufficient(str(r[2]), start_date)
                }

                if valid_cached:
                    if progress_callback:
                        progress_callback(0.08, f"正在從本地快取秒讀 {len(valid_cached)} 檔已更新資料...")
                    c_list = list(valid_cached)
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
        finally:
            conn.close()

    if not missing_codes:
        if progress_callback:
            progress_callback(1.0, f"全部 {len(result_map)} 檔快取讀取完成！")
        return result_map

    # 若待抓清單中含有核心 42 檔、回測長歷史起點或先前已快取過長歷史的標的，自動對齊 2017-06-01 暖機起點，防止短區間覆寫或首季無暖機
    need_long_history = (start_date <= "2018-06-01") or any(
        (c in DEFAULT_STOCK_POOL)
        or (c in existing_min_map and existing_min_map[c] < start_date)
        for c in missing_codes
    )
    eff_download_start = (
        min([start_date, CANONICAL_WARMUP_START] + [existing_min_map[c] for c in missing_codes if c in existing_min_map])
        if need_long_history
        else start_date
    )

    end_exclusive = (dt.date.fromisoformat(max(end_date, today_str)) + dt.timedelta(days=2)).isoformat()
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

        raw_batch = pd.DataFrame()
        for attempt in range(2):
            if attempt > 0:
                time.sleep(0.6)
            try:
                raw_batch = yf.download(
                    yf_syms,
                    start=eff_download_start,
                    end=end_exclusive,
                    interval="1d",
                    auto_adjust=True,
                    group_by="ticker",
                    threads=True,
                    progress=False,
                )
                if raw_batch is not None and not raw_batch.empty:
                    break
            except Exception:
                raw_batch = pd.DataFrame()

        if raw_batch is not None and not raw_batch.empty:
            is_multi = isinstance(raw_batch.columns, pd.MultiIndex)
            lvl0 = set(raw_batch.columns.get_level_values(0)) if is_multi else set()

            cleaned_to_save: List[Tuple[str, str, pd.DataFrame]] = []
            for yf_s, orig_code in sym_to_code.items():
                try:
                    if is_multi:
                        if yf_s not in lvl0:
                            continue
                        sub_hist = raw_batch[yf_s]
                    else:
                        if len(yf_syms) == 1:
                            sub_hist = raw_batch
                        else:
                            continue

                    clean_df = _clean_ohlcv_df(sub_hist, max(end_date, today_str))
                    if not clean_df.empty:
                        cleaned_to_save.append((orig_code, yf_s, clean_df))
                        sliced = clean_df[
                            (clean_df["date"] >= start_date) & (clean_df["date"] <= end_date)
                        ].reset_index(drop=True)
                        if not sliced.empty:
                            result_map[orig_code] = sliced
                except Exception:
                    continue

            if cleaned_to_save:
                with _DB_LOCK:
                    conn = _get_conn()
                    try:
                        for orig_code, yf_s, clean_df in cleaned_to_save:
                            _save_df_to_sqlite(conn, orig_code, "yfinance", yf_s, cache_stamp, clean_df)
                        conn.commit()
                    finally:
                        conn.close()

        # 若批次下載有少數漏抓（例如上櫃股被預設猜成 .TW 或偶發網路掉包），逐檔從快取或 candidate_yf_symbols 補救
        still_missing = [c for c in batch_codes if c not in result_map]
        for miss_code in still_missing:
            single_df = load_stock_data(
                miss_code,
                start_date=start_date,
                end_date=end_date,
                force_refresh=force_refresh,
            )
            if not single_df.empty:
                result_map[miss_code] = single_df

    return result_map


def _read_any_cached_ohlcv(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """當外部 API 瞬斷時，優先讀取本地 SQLite 已存的大盤歷史序列，避免在 ^TWII 與 0050 間隨機跳動。"""
    clean_code = normalize_code(code)
    with _DB_LOCK:
        conn = _get_conn()
        try:
            return pd.read_sql_query(
                """
                SELECT date, open, high, low, close, volume
                FROM daily_ohlcv
                WHERE code = ? AND date >= ? AND date <= ?
                ORDER BY date ASC
                """,
                conn,
                params=(clean_code, start_date, end_date),
            )
        finally:
            conn.close()


def load_market_regime(
    start_date: str = CANONICAL_BACKTEST_START,
    end_date: Optional[str] = None,
    ma_period: int = 60,
    force_refresh: bool = False,
) -> Tuple[Dict[str, bool], Dict[str, object]]:
    """
    載入台股加權指數（^TWII）並計算逐日是否站上季線（MA60）與近 60 日報酬（供 RS60 強弱濾網使用）。
    穩定性保證：
    1. ^TWII 內建多端點重試，且若網路瞬斷必先採用本地已快取的 ^TWII，絕不在兩次重新整理之間隨機退回 0050 導致回測數字跳動！
    2. 僅在 ^TWII 從未快取且連續重試皆無法取得時，才退回 0050 並於介面明確標示。
    """
    today_str = get_tw_today().isoformat()
    end_s = end_date or today_str
    # 往前多抓 200 個日曆日（與個股預暖機完全一致，約 135+ 個交易日），確保起始日當天 MA60 與 RS60 皆已完成暖機無空窗期
    warm_start = compute_warmup_start_date(start_date, WARMUP_CALENDAR_DAYS)

    mkt_df = load_stock_data("^TWII", start_date=warm_start, end_date=end_s, force_refresh=force_refresh)
    used_sym = "加權指數 ^TWII"
    if mkt_df.empty:
        mkt_df = _read_any_cached_ohlcv("^TWII", start_date=warm_start, end_date=end_s)
    if mkt_df.empty:
        mkt_df = load_stock_data("0050", start_date=warm_start, end_date=end_s, force_refresh=force_refresh)
        used_sym = "0050 台灣50 (備援)"

    if mkt_df.empty:
        return {}, {
            "symbol": used_sym,
            "date": "",
            "close": 0.0,
            "ma": 0.0,
            "is_bull": True,
            "ret60_map": {},
        }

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
