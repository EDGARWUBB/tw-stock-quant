"""每日盤後訊號掃描器：篩選「最新突破買進訊號」與「右腳成形接近頸線觀察名單」。"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from patterns.w_bottom import WBottomConfig, WBottomPattern, detect_w_bottoms
from stock_universe import get_stock_name, normalize_code


def scan_daily_signals(
    stock_dfs: Dict[str, pd.DataFrame],
    w_config: WBottomConfig,
    recent_breakout_bars: int = 1,
    watch_distance_pct: float = 4.0,
    stop_loss_pct: float = 7.0,
    target_multiplier: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, WBottomPattern]]:
    """
    掃描股票池截至最新收盤日的狀態：
    - 清單 A（breakout_df）：近 recent_breakout_bars 個交易日內（預設 1 = 最新交易日）剛突破頸線的股票。
    - 清單 B（watchlist_df）：已確認右腳 L2、尚未突破，且最新收盤價距離頸線在 watch_distance_pct (%) 以內。
    - pattern_lookup：以 code 為 key 儲存對應的 WBottomPattern，供點擊直接繪製預覽 K 線圖。
    """
    breakout_rows: List[Dict] = []
    watchlist_rows: List[Dict] = []
    pattern_lookup: Dict[str, WBottomPattern] = {}

    for raw_code, df in stock_dfs.items():
        if df is None or len(df) < 30:
            continue

        code = normalize_code(raw_code)
        name = get_stock_name(code)
        triggered, forming = detect_w_bottoms(df, w_config)

        last_idx = len(df) - 1
        last_date = str(df["date"].iloc[last_idx])
        last_close = float(df["close"].iloc[last_idx])

        # 檢查清單 A：最新 N 個交易日內觸發的突破訊號
        matched_breakout = None
        for pat in reversed(triggered):
            if pat.breakout_idx is not None and (last_idx - pat.breakout_idx) < recent_breakout_bars:
                matched_breakout = pat
                break

        if matched_breakout is not None:
            pat = matched_breakout
            pct_stop_price = last_close * (1.0 - stop_loss_pct / 100.0)
            suggested_stop = max(pat.l2_low, pct_stop_price)
            target_price = pat.measured_target(target_multiplier)

            breakout_rows.append(
                {
                    "代碼": code,
                    "名稱": name,
                    "突破日期": pat.breakout_date,
                    "最新收盤價": round(last_close, 2),
                    "頸線價": round(pat.neckline, 2),
                    "超過頸線(%)": round((last_close - pat.neckline) / pat.neckline * 100.0, 2),
                    "突破量比(倍)": pat.breakout_vol_ratio,
                    "左腳日期": pat.l1_date,
                    "右腳日期": pat.l2_date,
                    "右腳支撐價": round(pat.l2_low, 2),
                    "參考停損價": round(suggested_stop, 2),
                    "等幅參考目標": round(target_price, 2),
                }
            )
            pattern_lookup[f"A:{code}"] = pat
            continue

        # 檢查清單 B：已確認右腳、距離頸線在 0% ~ watch_distance_pct% 內的準突破股
        if forming:
            # 取右腳最新的一組候選型態
            pat = forming[-1]
            if last_close <= pat.neckline and pat.neckline > 0:
                dist_to_neck_pct = (pat.neckline - last_close) / pat.neckline * 100.0
                if 0.0 <= dist_to_neck_pct <= watch_distance_pct:
                    target_price = pat.measured_target(target_multiplier)
                    watchlist_rows.append(
                        {
                            "代碼": code,
                            "名稱": name,
                            "最新資料日": last_date,
                            "最新收盤價": round(last_close, 2),
                            "頸線價": round(pat.neckline, 2),
                            "距頸線差距(%)": round(dist_to_neck_pct, 2),
                            "底部深度(%)": pat.depth_pct,
                            "左腳日期": pat.l1_date,
                            "左腳低點": round(pat.l1_low, 2),
                            "右腳日期": pat.l2_date,
                            "右腳低點": round(pat.l2_low, 2),
                            "突破後等幅目標": round(target_price, 2),
                        }
                    )
                    pattern_lookup[f"B:{code}"] = pat

    breakout_df = pd.DataFrame(breakout_rows)
    if not breakout_df.empty:
        breakout_df = breakout_df.sort_values(
            by=["突破日期", "突破量比(倍)"], ascending=[False, False]
        ).reset_index(drop=True)

    watchlist_df = pd.DataFrame(watchlist_rows)
    if not watchlist_df.empty:
        watchlist_df = watchlist_df.sort_values(
            by=["距頸線差距(%)"], ascending=[True]
        ).reset_index(drop=True)

    return breakout_df, watchlist_df, pattern_lookup
