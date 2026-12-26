"""
每日盤後訊號掃描器 & 既有持倉出場／移動防守健檢模組：
1. 與回測引擎 100% 同口徑之含稅費、最低手續費低消、單邊滑價之風險零股股數反推（compute_risk_sized_shares）。
2. 連動大盤季線保護傘（跌破季線自動標示暫停新倉）、T+1 開盤不追高上限價、今日新突破 vs 前幾日舊突破分流。
3. 自動串接證交所／櫃買中心最新處置股（分盤／預收款券）警示與官方原始收盤價除權息校驗。
4. 支援既有持倉盤後健檢（evaluate_held_positions）：一鍵診斷「順勢續抱 ✅」或「明日開盤賣出 🚨」。
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backtester import compute_risk_sized_shares, compute_tw_trade_cashflows
from patterns.trend_breakout import (
    TrendBreakoutConfig,
    compute_causal_atr,
    compute_trend_indicators,
    detect_trend_breakouts,
)
from patterns.w_bottom import WBottomConfig, detect_w_bottoms
from stock_universe import (
    fetch_active_disposal_stocks,
    get_latest_official_close_map,
    get_stock_name,
    get_stock_sector,
    is_etf,
    normalize_code,
)


def _check_price_and_disposal_notes(
    code: str,
    yf_last_close: float,
    disposal_map: Dict[str, str],
    official_close_map: Dict[str, float],
) -> Tuple[str, float]:
    """
    檢核處置股狀態與 Yahoo Finance 前復權最新收盤價是否與證交所／櫃買官方原始收盤價一致：
    - Yahoo Finance auto_adjust=True 為「向過去前復權」，正常情況下最新一日收盤價即等於真實原始下單市價（比例 = 1.0）。
    - 若當日剛除權息或資料源尚未同步導致偏差 > 0.5%，自動計算原始價換算比例並輸出明確警示，防止下單價錯位！
    """
    notes: List[str] = []
    raw_scale = 1.0

    if code in disposal_map:
        notes.append(disposal_map[code])

    off_px = official_close_map.get(code, 0.0)
    if off_px > 0 and yf_last_close > 0:
        diff_pct = abs(yf_last_close - off_px) / off_px * 100.0
        if diff_pct > 0.5:
            raw_scale = off_px / yf_last_close
            notes.append(f"⚠️除權息價差校驗(官方收{off_px:g})")

    return (" ｜ ".join(notes) if notes else "正常"), raw_scale


def scan_daily_signals(
    stock_dfs: Dict[str, pd.DataFrame],
    w_config: WBottomConfig,
    strategy_type: str = "trend",
    trend_config: Optional[TrendBreakoutConfig] = None,
    recent_breakout_bars: int = 3,
    watch_distance_pct: float = 4.0,
    stop_loss_pct: float = 7.0,
    use_pct_stop: bool = False,
    use_atr_stop: bool = True,
    atr_stop_multiplier: float = 2.0,
    use_box_reentry_stop: bool = True,
    box_reentry_stop_pct: float = 5.0,
    target_multiplier: float = 1.2,
    risk_per_trade_pct: float = 1.0,
    account_capital: float = 100_000.0,
    max_position_pct: float = 25.0,
    fee_discount: float = 0.28,
    min_fee_twd: float = 20.0,
    slippage_pct: float = 0.15,
    use_market_filter: bool = True,
    market_is_bull: bool = True,
    max_next_open_gap_pct: float = 5.0,
    max_entry_chase_pct: float = 10.0,
    market_ret60_map: Optional[Dict[str, float]] = None,
    disposal_map: Optional[Dict[str, str]] = None,
    official_close_map: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """掃描股票池截至最新收盤日的狀態（與回測引擎 100% 稅費低消對齊、支援處置股警示與 T+1 不追高上限價）。"""
    t_cfg = trend_config or TrendBreakoutConfig()
    disp_lookup = disposal_map if disposal_map is not None else fetch_active_disposal_stocks()
    off_px_lookup = official_close_map if official_close_map is not None else get_latest_official_close_map()
    market_blocked = bool(use_market_filter and (not market_is_bull))

    breakout_rows: List[Dict] = []
    watchlist_rows: List[Dict] = []
    signal_lookup: Dict[str, Any] = {}

    for raw_code, df in stock_dfs.items():
        if df is None or len(df) < 30:
            continue

        code = normalize_code(raw_code)
        name = get_stock_name(code)
        sec = get_stock_sector(code)
        etf_flag = is_etf(code)
        last_idx = len(df) - 1
        last_date = str(df["date"].iloc[last_idx])
        last_close = float(df["close"].iloc[last_idx])
        note_tag, raw_scale = _check_price_and_disposal_notes(code, last_close, disp_lookup, off_px_lookup)
        is_disposal = code in disp_lookup

        if strategy_type == "trend":
            triggered, latest_near = detect_trend_breakouts(
                df, t_cfg, market_ret60_map=market_ret60_map
            )

            matched_sig = None
            for sig in reversed(triggered):
                if (last_idx - sig.signal_idx) < recent_breakout_bars:
                    matched_sig = sig
                    break

            if matched_sig is not None:
                bars_ago = last_idx - matched_sig.signal_idx
                atr_s = compute_causal_atr(df, period=14)
                atr_now = (
                    float(atr_s.iloc[last_idx])
                    if (not atr_s.empty and not pd.isna(atr_s.iloc[last_idx]) and float(atr_s.iloc[last_idx]) > 0)
                    else last_close * 0.03
                )
                # 以原始市價尺度校正所有下單參考價位（正常未除權息錯位時 raw_scale == 1.0）
                eff_close = last_close * raw_scale
                eff_box_top = matched_sig.breakout_level * raw_scale
                eff_def_low = matched_sig.defense_low * raw_scale
                eff_atr = atr_now * raw_scale

                stop_cands = [eff_def_low]
                box_fail_price = (
                    eff_box_top * (1.0 - box_reentry_stop_pct / 100.0)
                    if use_box_reentry_stop
                    else 0.0
                )
                if use_box_reentry_stop and 0 < box_fail_price < eff_close:
                    stop_cands.append(box_fail_price)
                if use_atr_stop:
                    atr_stop_px = eff_close - atr_stop_multiplier * eff_atr
                    if 0 < atr_stop_px < eff_close:
                        stop_cands.append(atr_stop_px)
                if use_pct_stop:
                    pct_stop_price = eff_close * (1.0 - stop_loss_pct / 100.0)
                    if 0 < pct_stop_price < eff_close:
                        stop_cands.append(pct_stop_price)

                suggested_stop = max(stop_cands) if stop_cands else eff_close * 0.93
                max_buy_limit = min(
                    (matched_sig.signal_close * raw_scale) * (1.0 + max_next_open_gap_pct / 100.0),
                    eff_box_top * (1.0 + max_entry_chase_pct / 100.0),
                )
                chase_from_box_pct = (
                    (eff_close - eff_box_top) / eff_box_top * 100.0 if eff_box_top > 0 else 0.0
                )

                raw_rec_shares, est_cost_twd, est_risk_twd = compute_risk_sized_shares(
                    account_equity=account_capital,
                    available_cash=account_capital,
                    entry_price=eff_close,
                    stop_price=suggested_stop,
                    risk_per_trade_pct=risk_per_trade_pct,
                    max_position_pct=max_position_pct,
                    fee_discount=fee_discount,
                    min_fee_twd=min_fee_twd,
                    slippage_pct=slippage_pct,
                    is_etf_flag=etf_flag,
                    sizing_mode="risk",
                )

                if market_blocked:
                    action_tag = "🛑 大盤破季線暫停新倉"
                    rec_shares = 0
                elif is_disposal:
                    action_tag = f"⚠️ {disp_lookup[code]} (建議略過)"
                    rec_shares = 0
                elif bars_ago == 0:
                    if chase_from_box_pct > max_entry_chase_pct:
                        action_tag = f"⚠️ 當日已拉離箱頂+{chase_from_box_pct:.1f}%勿追"
                        rec_shares = 0
                    else:
                        action_tag = "🟢 明日T+1開盤可買"
                        rec_shares = raw_rec_shares
                else:
                    if eff_close > max_buy_limit or chase_from_box_pct > 5.0:
                        action_tag = f"⏳ 已突破+{bars_ago}日(+{chase_from_box_pct:.1f}%勿追)"
                        rec_shares = 0
                    else:
                        action_tag = f"🟡 突破+{bars_ago}日(未遠離箱頂)"
                        rec_shares = raw_rec_shares

                row_item = {
                    "代碼": code,
                    "名稱": name,
                    "產業": sec,
                    "操作建議": action_tag,
                    "突破日": matched_sig.signal_date,
                    "最新收盤": round(eff_close, 2),
                    "箱頂突破價": round(eff_box_top, 2),
                    "T+1追買上限價": round(max_buy_limit, 2),
                    "參考停損價": round(suggested_stop, 2),
                }
                if use_box_reentry_stop:
                    row_item["假突破停損價"] = round(box_fail_price, 2)
                row_item[f"{t_cfg.exit_lookback}日防守價"] = round(eff_def_low, 2)
                row_item[f"建議股數({risk_per_trade_pct:g}%風險)"] = rec_shares
                row_item["預估投入(元)"] = int(round(est_cost_twd)) if rec_shares > 0 else 0
                row_item["預估停損風險(元)"] = int(round(est_risk_twd)) if rec_shares > 0 else 0
                row_item["箱幅(%)"] = matched_sig.box_height_pct
                row_item["箱高(ATR)"] = matched_sig.box_height_atr
                row_item["相對大盤RS(%)"] = matched_sig.rs_60d_pct
                row_item["突破量比"] = matched_sig.vol_ratio
                row_item["20日均量(張)"] = int(matched_sig.avg_lots_20d)
                row_item["處置/價格校驗"] = note_tag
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
                    eff_close = last_close * raw_scale
                    eff_brk = latest_near.breakout_level * raw_scale
                    eff_def = latest_near.defense_low * raw_scale
                    eff_atr = (
                        latest_near.atr_at_signal * raw_scale
                        if latest_near.atr_at_signal > 0
                        else eff_brk * 0.03
                    )
                    est_stops = [eff_def]
                    if use_box_reentry_stop:
                        est_stops.append(eff_brk * (1.0 - box_reentry_stop_pct / 100.0))
                    if use_atr_stop:
                        est_stops.append(eff_brk - atr_stop_multiplier * eff_atr)
                    est_stop_px = max([p for p in est_stops if 0 < p < eff_brk] or [eff_brk * 0.93])
                    est_shares, est_cost, _ = compute_risk_sized_shares(
                        account_equity=account_capital,
                        available_cash=account_capital,
                        entry_price=eff_brk,
                        stop_price=est_stop_px,
                        risk_per_trade_pct=risk_per_trade_pct,
                        max_position_pct=max_position_pct,
                        fee_discount=fee_discount,
                        min_fee_twd=min_fee_twd,
                        slippage_pct=slippage_pct,
                        is_etf_flag=etf_flag,
                    )
                    req_lots = int(math.ceil(max(1.0, latest_near.avg_lots_20d) * t_cfg.vol_multiplier))
                    watchlist_rows.append(
                        {
                            "代碼": code,
                            "名稱": name,
                            "產業": sec,
                            "最新收盤": round(eff_close, 2),
                            "箱頂突破價": round(eff_brk, 2),
                            "距突破(%)": round(dist_pct, 2),
                            "達標突破量(張)": req_lots,
                            "預估停損價": round(est_stop_px, 2),
                            f"預估股數({risk_per_trade_pct:g}%風險)": 0 if (market_blocked or is_disposal) else est_shares,
                            "預估投入(元)": 0 if (market_blocked or is_disposal) else int(round(est_cost)),
                            "箱幅(%)": latest_near.box_height_pct,
                            "箱高(ATR)": latest_near.box_height_atr,
                            "相對大盤RS(%)": latest_near.rs_60d_pct,
                            "20日均量(張)": int(latest_near.avg_lots_20d),
                            f"{t_cfg.exit_lookback}日防守價": round(eff_def, 2),
                            "處置/價格校驗": note_tag,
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
                bars_ago = last_idx - int(pat.breakout_idx or last_idx)
                atr_s = compute_causal_atr(df, period=14)
                atr_now = (
                    float(atr_s.iloc[last_idx])
                    if (not atr_s.empty and not pd.isna(atr_s.iloc[last_idx]) and float(atr_s.iloc[last_idx]) > 0)
                    else last_close * 0.03
                )
                eff_close = last_close * raw_scale
                eff_neck = pat.neckline * raw_scale
                eff_l2 = pat.l2_low * raw_scale
                eff_atr = atr_now * raw_scale

                w_stops = [eff_l2]
                if use_atr_stop and (eff_close - atr_stop_multiplier * eff_atr) > 0:
                    w_stops.append(eff_close - atr_stop_multiplier * eff_atr)
                if use_pct_stop:
                    w_stops.append(eff_close * (1.0 - stop_loss_pct / 100.0))
                valid_w_stops = [p for p in w_stops if 0 < p < eff_close]
                suggested_stop = max(valid_w_stops) if valid_w_stops else eff_close * 0.93

                sig_c = float(pat.breakout_close or last_close) * raw_scale
                max_buy_limit = min(
                    sig_c * (1.0 + max_next_open_gap_pct / 100.0),
                    eff_neck * (1.0 + max_entry_chase_pct / 100.0),
                )
                target_price = pat.measured_target(target_multiplier) * raw_scale

                raw_rec_shares, est_cost_twd, _ = compute_risk_sized_shares(
                    account_equity=account_capital,
                    available_cash=account_capital,
                    entry_price=eff_close,
                    stop_price=suggested_stop,
                    risk_per_trade_pct=risk_per_trade_pct,
                    max_position_pct=max_position_pct,
                    fee_discount=fee_discount,
                    min_fee_twd=min_fee_twd,
                    slippage_pct=slippage_pct,
                    is_etf_flag=etf_flag,
                )
                if market_blocked:
                    action_tag = "🛑 大盤破季線暫停新倉"
                    rec_shares = 0
                elif is_disposal:
                    action_tag = f"⚠️ {disp_lookup[code]} (建議略過)"
                    rec_shares = 0
                elif bars_ago == 0:
                    action_tag = "🟢 明日T+1開盤可買"
                    rec_shares = raw_rec_shares
                else:
                    action_tag = f"⏳ 已突破+{bars_ago}日(勿追高)" if eff_close > max_buy_limit else f"🟡 突破+{bars_ago}日"
                    rec_shares = 0 if eff_close > max_buy_limit else raw_rec_shares

                breakout_rows.append(
                    {
                        "代碼": code,
                        "名稱": name,
                        "產業": sec,
                        "操作建議": action_tag,
                        "突破日": pat.breakout_date,
                        "最新收盤": round(eff_close, 2),
                        "頸線價": round(eff_neck, 2),
                        "T+1追買上限價": round(max_buy_limit, 2),
                        "參考停損價": round(suggested_stop, 2),
                        f"建議股數({risk_per_trade_pct:g}%風險)": rec_shares,
                        "預估投入(元)": int(round(est_cost_twd)) if rec_shares > 0 else 0,
                        "突破量比": pat.breakout_vol_ratio,
                        "20日均量(張)": int(pat.avg_lots_20d),
                        "右腳支撐": round(eff_l2, 2),
                        "等幅目標": round(target_price, 2),
                        "處置/價格校驗": note_tag,
                    }
                )
                signal_lookup[f"A:{code}"] = pat
                continue

            if forming_w:
                pat = forming_w[-1]
                if last_close <= pat.neckline and pat.neckline > 0:
                    dist_to_neck_pct = (pat.neckline - last_close) / pat.neckline * 100.0
                    if 0.0 <= dist_to_neck_pct <= watch_distance_pct:
                        eff_close = last_close * raw_scale
                        eff_neck = pat.neckline * raw_scale
                        eff_l1 = pat.l1_low * raw_scale
                        eff_l2 = pat.l2_low * raw_scale
                        target_price = pat.measured_target(target_multiplier) * raw_scale
                        req_lots = int(math.ceil(max(1.0, pat.avg_lots_20d) * w_config.vol_multiplier))
                        watchlist_rows.append(
                            {
                                "代碼": code,
                                "名稱": name,
                                "產業": sec,
                                "最新收盤": round(eff_close, 2),
                                "頸線價": round(eff_neck, 2),
                                "距突破(%)": round(dist_to_neck_pct, 2),
                                "達標突破量(張)": req_lots,
                                "20日均量(張)": int(pat.avg_lots_20d),
                                "左腳低點": round(eff_l1, 2),
                                "右腳低點": round(eff_l2, 2),
                                "等幅目標": round(target_price, 2),
                                "處置/價格校驗": note_tag,
                                "最新日期": last_date,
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


def parse_holdings_text(raw_text: str) -> List[Dict[str, Any]]:
    """
    解析使用者輸入的既有持倉清單，每行一檔，支援彈性格式：
    - `代碼 買進成本價 箱頂價 股數`（例如：`3231 115.5 113.5 150`）
    - `代碼, 買進成本價, 箱頂價` 或僅 `代碼 買進成本價`（未填箱頂價時自動以近期突破箱頂或成本價推算）
    """
    items: List[Dict[str, Any]] = []
    if not raw_text or not raw_text.strip():
        return items

    for line in raw_text.strip().splitlines():
        clean_line = line.strip()
        if not clean_line or clean_line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[,，\s;；|]+", clean_line) if p]
        if not parts:
            continue
        code = normalize_code(parts[0])
        if not code:
            continue
        nums: List[float] = []
        for tok in parts[1:]:
            try:
                nums.append(float(tok))
            except ValueError:
                continue
        entry_px = nums[0] if len(nums) >= 1 else 0.0
        box_px = nums[1] if len(nums) >= 2 else 0.0
        shares = int(round(nums[2])) if len(nums) >= 3 else 0
        items.append(
            {
                "code": code,
                "entry_price": entry_px,
                "breakout_price": box_px,
                "shares": shares,
            }
        )
    return items


def evaluate_held_positions(
    holdings: List[Dict[str, Any]],
    stock_dfs: Dict[str, pd.DataFrame],
    trend_config: Optional[TrendBreakoutConfig] = None,
    main_exit_mode: str = "channel",
    atr_trail_multiplier: float = 3.5,
    use_box_reentry_stop: bool = True,
    box_reentry_stop_pct: float = 5.0,
    use_atr_stop: bool = True,
    atr_stop_multiplier: float = 2.0,
    fee_discount: float = 0.28,
    min_fee_twd: float = 20.0,
    slippage_pct: float = 0.15,
) -> pd.DataFrame:
    """
    針對使用者目前手中既有持股執行盤後出場與移動停損健檢：
    嚴格對齊回測引擎三大出場防線：
    1. 結構假突破停損（收盤 <= 箱頂 × (1 - box_reentry_stop_pct%)）
    2. ATR 初始波動停損（收盤 <= 成本價 - atr_stop_multiplier × ATR14）
    3. 波段主出場（收盤 < 近 M 日最低價通道 或 收盤 <= 創高收盤 - K × ATR14）
    明確輸出「🚨 明日開盤賣出」、「⚠️ 警戒（距防守≤2%）」或「✅ 順勢續抱」。
    """
    if not holdings:
        return pd.DataFrame()

    t_cfg = trend_config or TrendBreakoutConfig()
    rows: List[Dict[str, Any]] = []

    for h in holdings:
        code = normalize_code(str(h.get("code", "")))
        df = stock_dfs.get(code)
        name = get_stock_name(code)
        if df is None or df.empty or len(df) < 15:
            rows.append(
                {
                    "標的": f"{code} {name}".strip(),
                    "動作診斷": "❓ 查無日K資料",
                    "最新收盤": 0.0,
                    "買進成本": h.get("entry_price", 0.0),
                    "淨損益(%)": 0.0,
                    "今日有效防守價": 0.0,
                    "距防守(%)": 0.0,
                    "防守明細": "請確認代碼是否正確",
                    "資料日期": "—",
                }
            )
            continue

        ind = compute_trend_indicators(df, t_cfg)
        last_i = len(ind) - 1
        last_d = str(ind["date"].iloc[last_i])
        last_c = float(ind["close"].iloc[last_i])
        atr_now = (
            float(ind["atr14"].iloc[last_i])
            if (not pd.isna(ind["atr14"].iloc[last_i]) and float(ind["atr14"].iloc[last_i]) > 0)
            else last_c * 0.03
        )
        exit_ch_now = (
            float(ind["exit_channel"].iloc[last_i])
            if not pd.isna(ind["exit_channel"].iloc[last_i])
            else float(df["low"].iloc[max(0, last_i - t_cfg.exit_lookback) : last_i].min())
        )

        entry_px = float(h.get("entry_price", 0.0) or 0.0)
        if entry_px <= 0:
            entry_px = last_c
        brk_px = float(h.get("breakout_price", 0.0) or 0.0)
        if brk_px <= 0:
            sigs, _ = detect_trend_breakouts(df, t_cfg, precomputed_ind=ind)
            brk_px = float(sigs[-1].breakout_level) if sigs else entry_px

        shares = int(h.get("shares", 0) or 0)
        eff_shares = shares if shares > 0 else max(1, int(20_000 // max(entry_px, 1.0)))
        cf_now = compute_tw_trade_cashflows(
            eff_shares,
            entry_px,
            last_c,
            fee_discount=fee_discount,
            min_fee_twd=min_fee_twd,
            slippage_pct=slippage_pct,
            is_etf_flag=is_etf(code),
        )
        net_ret_now = round(cf_now["net_return_pct"], 2)

        # 近 60 日（或近期波段）最高收盤供 ATR 吊燈參考
        recent_hi_close = max(entry_px, float(ind["close"].iloc[max(0, last_i - 40) : last_i + 1].max()))

        box_fail_px = brk_px * (1.0 - box_reentry_stop_pct / 100.0) if (use_box_reentry_stop and brk_px > 0) else 0.0
        atr_stop_px = (entry_px - atr_stop_multiplier * atr_now) if use_atr_stop else 0.0
        if main_exit_mode == "atr_trail":
            wave_exit_px = recent_hi_close - atr_trail_multiplier * atr_now
            wave_lbl = f"ATR吊燈({wave_exit_px:.2f})"
        else:
            wave_exit_px = exit_ch_now
            wave_lbl = f"{t_cfg.exit_lookback}日低點({wave_exit_px:.2f})"

        breached: List[str] = []
        if use_box_reentry_stop and box_fail_px > 0 and last_c <= box_fail_px:
            breached.append(f"跌回箱頂-{box_reentry_stop_pct:g}%({box_fail_px:.2f})")
        if use_atr_stop and atr_stop_px > 0 and last_c <= atr_stop_px:
            breached.append(f"ATR初始停損({atr_stop_px:.2f})")
        if main_exit_mode == "channel" and wave_exit_px > 0 and last_c < wave_exit_px:
            breached.append(f"跌破{t_cfg.exit_lookback}日低點({wave_exit_px:.2f})")
        elif main_exit_mode == "atr_trail" and wave_exit_px > 0 and last_c <= wave_exit_px:
            breached.append(f"跌破ATR吊燈({wave_exit_px:.2f})")

        active_def_cands = [p for p in (box_fail_px, atr_stop_px, wave_exit_px) if p > 0]
        eff_defense = max(active_def_cands) if active_def_cands else entry_px * 0.93
        dist_def_pct = ((last_c - eff_defense) / last_c * 100.0) if last_c > 0 else 0.0

        if breached:
            status = f"🚨 明日開盤賣出（{' / '.join(breached)}）"
        elif dist_def_pct <= 2.0:
            status = f"⚠️ 警戒續抱（距防守僅 {dist_def_pct:.1f}%）"
        else:
            status = f"✅ 順勢續抱（安全緩衝 +{dist_def_pct:.1f}%）"

        detail_parts = []
        if box_fail_px > 0:
            detail_parts.append(f"假突破停損 {box_fail_px:.2f}")
        if atr_stop_px > 0:
            detail_parts.append(f"ATR停損 {atr_stop_px:.2f}")
        detail_parts.append(wave_lbl)

        row_out: Dict[str, Any] = {
            "標的": f"{code} {name}",
            "動作診斷": status,
            "最新收盤": round(last_c, 2),
            "買進成本": round(entry_px, 2),
            "淨損益(%)": net_ret_now,
        }
        if shares > 0:
            row_out["未實現損益(元)"] = int(round(cf_now["net_pnl_twd"]))
        row_out["今日有效防守價"] = round(eff_defense, 2)
        row_out["距防守(%)"] = round(dist_def_pct, 2)
        row_out["三道防線明細"] = " ｜ ".join(detail_parts)
        row_out["資料日期"] = last_d
        rows.append(row_out)

    return pd.DataFrame(rows)
