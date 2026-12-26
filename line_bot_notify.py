"""
台股盤後自動掃描與 LINE Messaging API 推播腳本。

用途：
- 搭配 GitHub Actions 週一至週五台股盤後定時執行（亦可手動 workflow_dispatch 或本機 --dry-run 測試）。
- 沿用專案既有的全市場流動性篩選（stock_universe.py）、歷史日 K 載入（data_loader.py）、
  箱型突破引擎（patterns/trend_breakout.py）與掃描器（scanner.py）。
- 純做多（Long-Only）、無未來函數（No Look-ahead Bias）。
- 即使當日無任何突破或觀察標的，仍固定推播一則大盤狀態訊息，確認機器人正常運作。

環境變數：
- LINE_CHANNEL_ACCESS_TOKEN: LINE Developers Messaging API 的 Channel Access Token (long-lived)
- LINE_USER_ID: 接收推播的 LINE User ID（或群組 Group ID）
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from data_loader import batch_load_stock_data, load_market_regime
from patterns.trend_breakout import TrendBreakoutConfig
from patterns.w_bottom import WBottomConfig
from scanner import scan_daily_signals
from stock_universe import get_liquid_market_tickers

# 台灣時區 (UTC+8)
TW_TZ = dt.timezone(dt.timedelta(hours=8))

# Streamlit 雲端網站網址
STREAMLIT_APP_URL = "https://tw-stock-quant-lkv7lfnepezz6kv3r3k2mk.streamlit.app/"

# LINE Messaging API Push Endpoint
LINE_PUSH_API_URL = "https://api.line.me/v2/bot/message/push"
LINE_MAX_TEXT_LEN = 4900  # LINE 單則文字上限 5,000 字，預留緩衝

# 固定策略參數（10萬零股實戰預註冊定案凍結版：50日ATR箱型 / 1.5x量比 / 0.75%風險 / 5檔 / 30%上限 / 20日通道）
ENTRY_LOOKBACK = 50
EXIT_LOOKBACK = 20
MAX_BOX_ATR = 6.5
MAX_BOX_HEIGHT_PCT = 15.0
VOL_MULTIPLIER = 1.5
BOX_REENTRY_STOP_PCT = 5.0  # 假突破停損價 = 箱頂 × 0.95
WATCH_DISTANCE_PCT = 3.0    # 距離箱頂 3% 以內（-3% ~ 0%）
MIN_AVG_LOTS_20D = 1000.0
MIN_AVG_TURNOVER_M_20D = 50.0
DEFAULT_ACCOUNT_CAPITAL = 100_000.0
DEFAULT_RISK_PER_TRADE_PCT = 0.75
DEFAULT_MAX_POS_PCT = 30.0


def build_fixed_trend_config() -> TrendBreakoutConfig:
    """建立已回測驗證的固定箱型突破策略設定（純做多、50日ATR箱型、量縮+爆量1.8x、RS60與MA60濾網）。"""
    return TrendBreakoutConfig(
        entry_lookback=ENTRY_LOOKBACK,
        exit_lookback=EXIT_LOOKBACK,
        use_ma_filter=True,
        trend_ma_period=60,
        require_ma_alignment=True,
        use_vol_filter=True,
        vol_ma_period=20,
        vol_multiplier=VOL_MULTIPLIER,
        use_box_tightness_filter=True,
        box_height_mode="atr",
        max_box_atr=MAX_BOX_ATR,
        max_box_height_pct=MAX_BOX_HEIGHT_PCT,
        use_horizontal_filter=True,
        max_box_drift_ratio=0.60,
        use_vol_contraction=True,
        max_vol_contraction_ratio=1.15,
        use_rs_filter=True,
        min_rs_60d_pct=0.0,
        use_liquidity_filter=True,
        min_avg_lots_20d=MIN_AVG_LOTS_20D,
        min_avg_turnover_m_20d=MIN_AVG_TURNOVER_M_20D,
    )


def _filter_to_latest_trading_date(
    stock_dfs: Dict[str, pd.DataFrame],
    breakout_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    market_date: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    確保只回報「最新交易日」當天的訊號，排除停牌或資料延遲的舊日期標的。
    回傳: (filtered_breakout_df, filtered_watchlist_df, effective_date)
    """
    stock_last_dates = [
        str(df["date"].iloc[-1])
        for df in stock_dfs.values()
        if df is not None and not df.empty
    ]
    max_stock_date = max(stock_last_dates) if stock_last_dates else ""
    effective_date = max_stock_date or market_date or dt.datetime.now(TW_TZ).date().isoformat()

    b_out = breakout_df.copy()
    w_out = watchlist_df.copy()

    if max_stock_date:
        if not b_out.empty and "突破日" in b_out.columns:
            b_out = b_out[b_out["突破日"].astype(str) == max_stock_date].reset_index(drop=True)
        if not w_out.empty and "最新日期" in w_out.columns:
            w_out = w_out[w_out["最新日期"].astype(str) == max_stock_date].reset_index(drop=True)

    return b_out, w_out, effective_date


def _fmt_price(val: Any) -> str:
    """格式化股價（最多兩位小數，去掉多餘尾零）。"""
    try:
        num = float(val)
        return f"{num:.2f}".rstrip("0").rstrip(".")
    except (ValueError, TypeError):
        return str(val)


def format_line_message(
    report_date: str,
    market_info: Dict[str, Any],
    breakout_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    total_universe: int = 0,
    scanned_count: int = 0,
    max_items_per_section: int = 15,
    app_url: str = STREAMLIT_APP_URL,
) -> str:
    """組裝手機易讀的 LINE 盤後推播純文字訊息（單則控制於 5,000 字內）。"""
    lines: List[str] = [f"📊 台股箱型突破盤後快報 ({report_date})", ""]

    # 1. 大盤狀態
    lines.append("【大盤狀態】")
    mkt_close = float(market_info.get("close", 0.0) or 0.0)
    mkt_ma = float(market_info.get("ma", 0.0) or 0.0)
    mkt_sym = str(market_info.get("symbol", "加權指數 ^TWII"))
    is_bull = bool(market_info.get("is_bull", True))

    if mkt_close > 0 and mkt_ma > 0:
        diff_pct = (mkt_close - mkt_ma) / mkt_ma * 100.0
        sign = "+" if diff_pct >= 0 else ""
        if is_bull:
            lines.append(f"🟢 {mkt_sym}：{mkt_close:,.1f}")
            lines.append(f"季線(60MA)：{mkt_ma:,.1f} ({sign}{diff_pct:.2f}%) → 多頭可操作")
        else:
            lines.append(f"🔴 {mkt_sym}：{mkt_close:,.1f}")
            lines.append(f"季線(60MA)：{mkt_ma:,.1f} ({sign}{diff_pct:.2f}%) → 跌破季線（保護傘啟動，建議觀望）")
    else:
        lines.append("⚠️ 大盤資料暫時無法取得，請留意市場風險")

    if total_universe > 0 and scanned_count > 0:
        lines.append(f"掃描範圍：全市場 {total_universe} 檔 → 流動性達標 {scanned_count} 檔")
    lines.append(
        f"凍結參數：{ENTRY_LOOKBACK}日ATR箱型(≤{MAX_BOX_ATR:g}x)｜量縮+突破量≥{VOL_MULTIPLIER}x｜RS60≥0%｜停損-{BOX_REENTRY_STOP_PCT:.0f}%"
    )
    lines.append("")

    # 2. 今日已突破標的
    b_total = len(breakout_df)
    lines.append(f"🚀 今日已突破標的 ({b_total} 檔)")
    if b_total == 0:
        lines.append("今日無符合標的")
    else:
        show_b = breakout_df.head(max_items_per_section)
        for idx in range(len(show_b)):
            row_dict = show_b.iloc[idx]
            code = row_dict["代碼"]
            name = row_dict["名稱"]
            close_px = _fmt_price(row_dict["最新收盤"])
            box_top = _fmt_price(row_dict["箱頂突破價"])
            box_h = float(row_dict["箱幅(%)"])
            vol_r = float(row_dict["突破量比"])
            fail_stop = _fmt_price(
                row_dict.get(
                    "假突破停損價",
                    round(float(row_dict["箱頂突破價"]) * (1.0 - BOX_REENTRY_STOP_PCT / 100.0), 2),
                )
            )
            limit_tag = (
                f"｜T+1上限 {_fmt_price(row_dict['T+1追買上限價'])}"
                if "T+1追買上限價" in row_dict and pd.notna(row_dict["T+1追買上限價"])
                else ""
            )
            note_raw = str(row_dict.get("處置/價格校驗", "正常") or "正常")
            note_suffix = f" ({note_raw})" if note_raw != "正常" else ""
            lines.append(f"{idx + 1}. {code} {name}{note_suffix}")
            lines.append(
                f"   收盤 {close_px}｜箱頂 {box_top}｜箱幅 {box_h:.1f}%{limit_tag}"
            )
            lines.append(f"   量比 {vol_r:.2f}x｜假突破停損 {fail_stop}")
        if b_total > max_items_per_section:
            lines.append(f"...其餘 {b_total - max_items_per_section} 檔請至網站查看")
    lines.append("")

    # 3. 即將突破觀察名單（距離箱頂 <= 3%）
    w_total = len(watchlist_df)
    lines.append(f"👀 即將突破觀察名單 (距箱頂≤{WATCH_DISTANCE_PCT:.0f}%，共 {w_total} 檔)")
    if w_total == 0:
        lines.append("今日無符合標的")
    else:
        show_w = watchlist_df.head(max_items_per_section)
        for idx in range(len(show_w)):
            row_dict = show_w.iloc[idx]
            code = row_dict["代碼"]
            name = row_dict["名稱"]
            close_px = _fmt_price(row_dict["最新收盤"])
            box_top = _fmt_price(row_dict["箱頂突破價"])
            dist_pct = float(row_dict["距突破(%)"])
            box_h = float(row_dict["箱幅(%)"])
            lines.append(f"{idx + 1}. {code} {name}｜差 {dist_pct:.2f}%")
            lines.append(f"   收盤 {close_px}｜箱頂 {box_top}｜箱幅 {box_h:.1f}%")
        if w_total > max_items_per_section:
            lines.append(f"...其餘 {w_total - max_items_per_section} 檔請至網站查看")
    lines.append("")

    # 4. 網站連結
    lines.append("🔗 查看 K 線圖與完整回測：")
    lines.append(app_url)

    msg = "\n".join(lines)
    if len(msg) > LINE_MAX_TEXT_LEN:
        footer = f"\n...\n🔗 查看完整名單與 K 線圖：\n{app_url}"
        msg = msg[: LINE_MAX_TEXT_LEN - len(footer)] + footer
    return msg


def send_line_push_message(
    text: str,
    channel_access_token: str,
    user_id: str,
    timeout: int = 15,
) -> requests.Response:
    """呼叫 LINE Messaging API Push endpoint 發送文字訊息。"""
    if not channel_access_token.strip():
        raise ValueError("缺少 LINE_CHANNEL_ACCESS_TOKEN 環境變數")
    if not user_id.strip():
        raise ValueError("缺少 LINE_USER_ID 環境變數")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {channel_access_token.strip()}",
    }
    payload = {
        "to": user_id.strip(),
        "messages": [
            {
                "type": "text",
                "text": text,
            }
        ],
    }
    resp = requests.post(LINE_PUSH_API_URL, headers=headers, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(
            f"LINE Messaging API 推播失敗 (HTTP {resp.status_code}): {resp.text}"
        )
    return resp


def run_daily_scan_and_build_message(
    force_refresh: bool = True,
    max_stocks: Optional[int] = None,
) -> Tuple[str, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """執行全市場盤後箱型突破掃描，回傳組裝好的 LINE 推播文字與明細表。"""
    today_tw = dt.datetime.now(TW_TZ).date()
    today_str = today_tw.isoformat()
    # 往前抓 260 個日曆日，確保 MA60 與 40 日箱型完全暖機
    start_str = (today_tw - dt.timedelta(days=260)).isoformat()

    print(f"[1/4] 載入台股大盤指數 (^TWII) 季線狀態 (截至 {today_str})...")
    _, market_latest = load_market_regime(
        start_date=start_str,
        end_date=today_str,
        ma_period=60,
        force_refresh=force_refresh,
    )

    print("[2/4] 取得全市場流動性達標清單 (≥1,000 張 或 ≥5,000 萬)...")
    liquid_codes, total_univ = get_liquid_market_tickers(
        min_lots=MIN_AVG_LOTS_20D,
        min_turnover_m=MIN_AVG_TURNOVER_M_20D,
        include_etf=False,
        max_stocks=max_stocks,
        force_refresh=force_refresh,
    )
    print(f"      全市場母體 {total_univ} 檔 -> 流動性達標 {len(liquid_codes)} 檔")

    print("[3/4] 批次下載歷史還原日 K...")
    stock_dfs = batch_load_stock_data(
        liquid_codes,
        start_date=start_str,
        end_date=today_str,
        force_refresh=force_refresh,
        chunk_size=80,
    )
    print(f"      成功載入 {len(stock_dfs)} 檔日 K 資料")

    print("[4/4] 執行箱型突破掃描 (50日ATR箱型 / 量縮+量比≥1.8x / RS60 / MA60)...")
    trend_cfg = build_fixed_trend_config()
    mkt_ret60_map = market_latest.get("ret60_map", {}) if isinstance(market_latest, dict) else {}
    mkt_is_bull = bool(market_latest.get("is_bull", True)) if isinstance(market_latest, dict) else True
    breakout_df, watchlist_df, _ = scan_daily_signals(
        stock_dfs=stock_dfs,
        w_config=WBottomConfig(),
        strategy_type="trend",
        trend_config=trend_cfg,
        recent_breakout_bars=1,  # 僅限今日正式突破
        watch_distance_pct=WATCH_DISTANCE_PCT,
        stop_loss_pct=7.0,
        use_box_reentry_stop=True,
        box_reentry_stop_pct=BOX_REENTRY_STOP_PCT,
        risk_per_trade_pct=DEFAULT_RISK_PER_TRADE_PCT,
        account_capital=DEFAULT_ACCOUNT_CAPITAL,
        max_position_pct=DEFAULT_MAX_POS_PCT,
        use_market_filter=True,
        market_is_bull=mkt_is_bull,
        market_ret60_map=mkt_ret60_map,  # type: ignore[arg-type]
    )

    breakout_df, watchlist_df, effective_date = _filter_to_latest_trading_date(
        stock_dfs=stock_dfs,
        breakout_df=breakout_df,
        watchlist_df=watchlist_df,
        market_date=str(market_latest.get("date", "")),
    )

    msg = format_line_message(
        report_date=effective_date,
        market_info=market_latest,
        breakout_df=breakout_df,
        watchlist_df=watchlist_df,
        total_universe=total_univ,
        scanned_count=len(stock_dfs),
    )
    return msg, breakout_df, watchlist_df, market_latest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="台股箱型突破盤後 LINE 推播機器人")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只執行掃描並印出推播內容，不實際發送 LINE 訊息",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="允許使用本地 SQLite 快取（本機測試加速用；GitHub Actions 預設強制重抓）",
    )
    parser.add_argument(
        "--max-stocks",
        type=int,
        default=None,
        help="限制最多掃描檔數（僅供本機快速測試用，正式執行請留空掃全市場）",
    )
    args = parser.parse_args(argv)

    msg, breakout_df, watchlist_df, _ = run_daily_scan_and_build_message(
        force_refresh=not args.use_cache,
        max_stocks=args.max_stocks,
    )

    print("\n" + "=" * 50)
    print(msg)
    print("=" * 50 + "\n")
    print(f"統計：今日突破 {len(breakout_df)} 檔｜觀察名單 {len(watchlist_df)} 檔｜訊息長度 {len(msg)} 字")

    if args.dry_run:
        print("[DRY-RUN] 跳過實際 LINE 推播。")
        return 0

    token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
    user_id = os.environ.get("LINE_USER_ID", "")
    send_line_push_message(msg, channel_access_token=token, user_id=user_id)
    print("[SUCCESS] LINE 盤後推播已成功發送！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
