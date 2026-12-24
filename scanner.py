"""每日盤後訊號掃描器：同時支援「順勢突破追蹤（純做多）」與「W 底頸線突破（純做多）」，附 20 日均量顯示。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from patterns.trend_breakout import TrendBreakoutConfig, detect_trend_breakouts
from patterns.w_bottom import WBottomConfig, detect_w_bottoms
from stock_universe import get_stock_name, normalize_code


def scan_daily_signals(
    stock_dfs: Dict[str, pd.DataFrame],
    w_config: WBottomConfig,
    strategy_type: str = "trend",
    trend_config: Optional[TrendBreakoutConfig] = None,
    recent_breakout_bars: int = 3,
    watch_distance_pct: float = 4.0,
    stop_loss_pct: float = 7.0,
    use_box_reentry_stop: bool = True,
    box_reentry_stop_pct: float = 2.5,
    target_multiplier: float = 1.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """掃描股票池截至最新收盤日的狀態（純做多、已排除無量股）。"""
    t_cfg = trend_config or TrendBreakoutConfig()
    breakout_rows: List[Dict] = []
    watchlist_rows: List[Dict] = []
    signal_lookup: Dict[str, Any] = {}

    for raw_code, df in stock_dfs.items():
        if df is None or len(df) < 30:
            continue

        code = normalize_code(raw_code)
        name = get_stock_name(code)
        last_idx = len(df) - 1
        last_date = str(df["date"].iloc[last_idx])
        last_close = float(df["close"].iloc[last_idx])

        if strategy_type == "trend":
            triggered, latest_near = detect_trend_breakouts(df, t_cfg)

            matched_sig = None
            for sig in reversed(triggered):
                if (last_idx - sig.signal_idx) < recent_breakout_bars:
                    matched_sig = sig
                    break

            if matched_sig is not None:
                pct_stop_price = last_close * (1.0 - stop_loss_pct / 100.0)
                box_fail_price = (
                    matched_sig.breakout_level * (1.0 - box_reentry_stop_pct / 100.0)
                    if use_box_reentry_stop
                    else 0.0
                )
                suggested_stop = max(matched_sig.defense_low, pct_stop_price, box_fail_price)
                row_item = {
                    "代碼": code,
                    "名稱": name,
                    "突破日": matched_sig.signal_date,
                    "最新收盤": round(last_close, 2),
                    "箱頂突破價": round(matched_sig.breakout_level, 2),
                    "箱幅(%)": matched_sig.box_height_pct,
                    "突破量比": matched_sig.vol_ratio,
                    "20日均量(張)": int(matched_sig.avg_lots_20d),
                }
                if use_box_reentry_stop:
                    row_item["假突破停損價"] = round(box_fail_price, 2)
                row_item[f"{t_cfg.exit_lookback}日防守價"] = round(matched_sig.defense_low, 2)
                row_item["參考停損價"] = round(suggested_stop, 2)
                breakout_rows.append(row_item)
                signal_lookup[f"A:{code}"] = matched_sig
                continue

            if latest_near is not None and latest_near.breakout_level > 0:
                dist_pct = (
                    (latest_near.breakout_level - last_close)
                    / latest_near.breakout_level
                    * 100.0
                )
                if 0.0 <= dist_pct <= watch_distance_pct:
                    watchlist_rows.append(
                        {
                            "代碼": code,
                            "名稱": name,
                            "最新收盤": round(last_close, 2),
                            "箱頂突破價": round(latest_near.breakout_level, 2),
                            "距突破(%)": round(dist_pct, 2),
                            "箱幅(%)": latest_near.box_height_pct,
                            "20日均量(張)": int(latest_near.avg_lots_20d),
                            f"{t_cfg.exit_lookback}日防守價": round(latest_near.defense_low, 2),
                            "最新日期": last_date,
                        }
                    )
                    signal_lookup[f"B:{code}"] = latest_near

        else:
            triggered_w, forming_w = detect_w_bottoms(df, w_config)

            matched_pat = None
            for pat in reversed(triggered_w):
                if pat.breakout_idx is not None and (last_idx - pat.breakout_idx) < recent_breakout_bars:
                    matched_pat = pat
                    break

            if matched_pat is not None:
                pat = matched_pat
                pct_stop_price = last_close * (1.0 - stop_loss_pct / 100.0)
                suggested_stop = max(pat.l2_low, pct_stop_price)
                target_price = pat.measured_target(target_multiplier)
                breakout_rows.append(
                    {
                        "代碼": code,
                        "名稱": name,
                        "突破日": pat.breakout_date,
                        "最新收盤": round(last_close, 2),
                        "頸線價": round(pat.neckline, 2),
                        "突破量比": pat.breakout_vol_ratio,
                        "20日均量(張)": int(pat.avg_lots_20d),
                        "右腳支撐": round(pat.l2_low, 2),
                        "參考停損價": round(suggested_stop, 2),
                        "等幅目標": round(target_price, 2),
                    }
                )
                signal_lookup[f"A:{code}"] = pat
                continue

            if forming_w:
                pat = forming_w[-1]
                if last_close <= pat.neckline and pat.neckline > 0:
                    dist_to_neck_pct = (pat.neckline - last_close) / pat.neckline * 100.0
                    if 0.0 <= dist_to_neck_pct <= watch_distance_pct:
                        target_price = pat.measured_target(target_multiplier)
                        watchlist_rows.append(
                            {
                                "代碼": code,
                                "名稱": name,
                                "最新收盤": round(last_close, 2),
                                "頸線價": round(pat.neckline, 2),
                                "距突破(%)": round(dist_to_neck_pct, 2),
                                "20日均量(張)": int(pat.avg_lots_20d),
                                "左腳低點": round(pat.l1_low, 2),
                                "右腳低點": round(pat.l2_low, 2),
                                "等幅目標": round(target_price, 2),
                            }
                        )
                        signal_lookup[f"B:{code}"] = pat

    breakout_df = pd.DataFrame(breakout_rows)
    if not breakout_df.empty:
        breakout_df = breakout_df.sort_values(
            by=["突破日", "突破量比"], ascending=[False, False]
        ).reset_index(drop=True)

    watchlist_df = pd.DataFrame(watchlist_rows)
    if not watchlist_df.empty:
        watchlist_df = watchlist_df.sort_values(
            by=["距突破(%)"], ascending=[True]
        ).reset_index(drop=True)

    return breakout_df, watchlist_df, signal_lookup
