"""
台股純做多（Long-Only）雙策略回測引擎：
支援：
1. 「順勢突破追蹤（海龜 N 日新高突破 + 均線多頭濾網 + M 日低點通道出場）」
2. 「W 底（雙重底）頸線突破」
皆內建台股手續費折數、證交稅（股票 0.3% / ETF 0.1%）、滑價與漲停一字鎖死過濾。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from patterns.trend_breakout import (
    TrendBreakoutConfig,
    TrendSignal,
    compute_causal_atr,
    compute_trend_indicators,
    detect_trend_breakouts,
)
from patterns.w_bottom import WBottomConfig, WBottomPattern, detect_w_bottoms
from stock_universe import get_stock_name, get_stock_sector, is_etf, normalize_code


@dataclass
class BacktestConfig:
    strategy_type: str = "trend"        # "trend" (順勢突破做多) | "w_bottom" (W底突破做多)
    initial_capital: float = 1_000_000.0
    position_pct: float = 100.0         # 單股回測單筆投入比例 (%)
    fee_discount: float = 0.28          # 券商手續費折數（2.8 折填 0.28）
    slippage_pct: float = 0.1           # 單邊滑價 (%)
    # 大盤環境保護傘（台股加權指數 ^TWII 站上季線 60MA 才開新倉）
    use_market_filter: bool = True
    # 通用進場保護與風控
    use_chase_filter: bool = True       # 隔日開盤跳空過高不追買
    max_next_open_gap_pct: float = 5.0  # 隔日開盤相對突破日收盤跳空上限 (%)
    max_entry_chase_pct: float = 10.0   # 隔日開盤相對箱頂／頸線累計上限 (%)
    # P1 簡化出場架構：單一初始防線（結構停損 + 波動率 ATR 保護）+ 單一波段主出場（二選一，不疊床架屋）
    use_atr_stop: bool = True           # 波動率正規化初始停損（進場價 - K * ATR14，取代僵化固定 -7%）
    atr_stop_multiplier: float = 2.0    # 初始 ATR 停損倍數（預設 2.0x ATR14）
    use_pct_stop: bool = False          # 舊版固定百分比停損（預設關閉，避免與結構／ATR 停損重複干擾）
    stop_loss_pct: float = 7.0          # 固定停損幅度 (%)
    main_exit_mode: str = "channel"     # 主出場二選一: "channel" (跌破 M 日低點通道) | "atr_trail" (ATR 吊燈移動停損)
    atr_trail_multiplier: float = 3.5   # ATR 吊燈移動停損倍數（highest_close - K * ATR14，預設 3.5x）
    use_trailing_stop: bool = False     # 舊版固定 % 移動停損（預設關閉，實測易在波動放大時把大波段贏家洗出場）
    trailing_stop_pct: float = 12.0     # 固定移動停損回落幅度 (%)
    use_time_stop: bool = False         # 時間到期出場（順勢策略預設關閉讓獲利奔跑）
    max_hold_days: int = 50             # 最長持有交易日數
    # 順勢突破專屬出場
    use_box_reentry_stop: bool = True   # 假突破停損：收盤跌回箱頂下方 X% 視為突破失敗出場
    box_reentry_stop_pct: float = 5.0   # 跌回箱頂下方幅度 (%)，預設 5.0%
    use_channel_exit: bool = True       # 跌破過去 M 日最低價平倉出場（當 main_exit_mode == "channel" 時生效）
    # W 底專屬出場
    use_foot_stop: bool = True          # 跌破右腳低點 L2 停損
    use_target_tp: bool = True          # W 底等幅滿足點停利（可關閉改走通道／ATR 順勢追蹤）
    target_multiplier: float = 1.2      # 等幅目標倍數


@dataclass
class TradeRecord:
    strategy_type: str
    code: str
    name: str
    signal_date: str
    signal_idx: int
    entry_date: str
    entry_idx: int
    entry_price: float
    exit_date: str
    exit_idx: int
    exit_price: float
    hold_days: int
    gross_return_pct: float
    net_return_pct: float
    exit_reason: str
    is_open: bool
    breakout_price: float               # W 底為頸線價；順勢突破為 N 日箱頂突破價
    support_price: float                # W 底為右腳低點；順勢突破為進場時 M 日防守低點
    target_price: Optional[float] = None
    w_pattern: Optional[WBottomPattern] = None
    trend_signal: Optional[TrendSignal] = None
    # P1 風險倉位與進場初始停損資訊（全數僅依進場當下已知因果資訊計算）
    initial_stop_price: float = 0.0
    stop_distance_pct: float = 0.0
    shares: int = 0
    alloc_capital: float = 0.0
    alloc_pct: float = 0.0
    risk_budget_pct: float = 0.0
    sector: str = ""

    def priority_score(self) -> float:
        """
        同日多檔訊號競爭有限倉位時的優先度評分（越高越優先進場）：
        - 箱型突破：優先選「突破量比大」且「箱型壓縮最緊密（箱幅小）」的強勢股。
        - W 底突破：優先選「突破量比大」且「雙腳對稱度高」的標的。
        """
        if self.trend_signal is not None:
            vol_r = float(self.trend_signal.vol_ratio or 1.0)
            tight_bonus = max(0.0, (25.0 - float(self.trend_signal.box_height_pct)) * 0.08)
            return vol_r + tight_bonus
        if self.w_pattern is not None:
            vol_r = float(self.w_pattern.breakout_vol_ratio or 1.0)
            sym_bonus = max(0.0, (8.0 - abs(float(self.w_pattern.foot_diff_pct))) * 0.1)
            return vol_r + sym_bonus
        return 1.0

    def focus_slice_bounds(self, total_bars: int) -> Tuple[int, int]:
        """計算手機版「單筆交易特寫圖」的最佳前後截取範圍（約 45~90 根 K 線，清晰不擁擠）。"""
        if self.w_pattern is not None:
            start = max(0, self.w_pattern.l1_idx - 10)
        elif self.trend_signal is not None:
            start = max(0, self.trend_signal.lookback_start_idx - 6)
        else:
            start = max(0, self.signal_idx - 20)

        end = min(total_bars, self.exit_idx + 10)
        # 若持倉天數極長（例如大波段抱了 120 天），仍完整涵蓋進出場，但前端仍遠比 1700 根清晰
        return start, max(start + 20, end)


def _resolve_sell_execution(
    trigger_idx: int,
    trigger_reason: str,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    n: int,
) -> Tuple[int, float, str, bool]:
    """
    處理出場執行與台股「開盤一字跌停鎖死賣不掉」順延邏輯：
    - 訊號於第 trigger_idx 日收盤確認後，預設於第 j = trigger_idx + 1 日開盤賣出。
    - 若第 j 日開盤跌幅 <= -9.5% 且全日最高 == 最低（一字跌停鎖死無成交機會），
      則自動順延至下一個打開跌停的交易日開盤賣出。
    """
    if trigger_idx + 1 >= n:
        return trigger_idx, float(closes[trigger_idx]), f"{trigger_reason} (待隔日開盤)", True

    delayed_days = 0
    for j in range(trigger_idx + 1, n):
        prev_c = closes[j - 1]
        is_limit_down_locked = False
        if prev_c > 0:
            open_drop = (opens[j] - prev_c) / prev_c
            if open_drop <= -0.095 and abs(highs[j] - lows[j]) < 1e-6:
                is_limit_down_locked = True

        if not is_limit_down_locked:
            reason = (
                f"{trigger_reason}(跌停延{delayed_days}日)"
                if delayed_days > 0
                else trigger_reason
            )
            return j, float(opens[j]), reason, False

        delayed_days += 1

    return (
        n - 1,
        float(closes[n - 1]),
        f"{trigger_reason} (跌停鎖死待平倉)",
        True,
    )


DEFAULT_OOS_SPLIT_DATE = "2025-01-01"
MIN_RELIABLE_SAMPLE_SIZE = 30


def _compute_benchmark_stats(
    equity_df: Optional[pd.DataFrame],
    years: float,
    base_bm_equity: Optional[float] = None,
) -> Dict[str, float]:
    """從 equity_df['benchmark_equity'] 計算基準買進持有報酬、年化與最大回撤。"""
    empty_bm = {
        "has_benchmark": False,
        "benchmark_return_pct": 0.0,
        "benchmark_cagr_pct": 0.0,
        "benchmark_mdd_pct": 0.0,
    }
    if (
        equity_df is None
        or equity_df.empty
        or "benchmark_equity" not in equity_df.columns
    ):
        return empty_bm

    bm_vals = (
        pd.to_numeric(equity_df["benchmark_equity"], errors="coerce")
        .dropna()
        .to_numpy(dtype=float)
    )
    bm_vals = bm_vals[bm_vals > 0]
    if len(bm_vals) == 0:
        return empty_bm

    bm_start = float(base_bm_equity) if (base_bm_equity is not None and base_bm_equity > 0) else float(bm_vals[0])
    bm_end = float(bm_vals[-1])
    if bm_start <= 0:
        return empty_bm

    bm_ret = (bm_end - bm_start) / bm_start * 100.0
    if bm_end > 0 and years >= 0.1:
        bm_cagr = ((bm_end / bm_start) ** (1.0 / years) - 1.0) * 100.0
    else:
        bm_cagr = bm_ret

    dd_track = (
        np.concatenate(([bm_start], bm_vals))
        if (base_bm_equity is not None and base_bm_equity > 0)
        else bm_vals
    )
    bm_peak = np.maximum.accumulate(dd_track)
    bm_mdd = float(((dd_track - bm_peak) / bm_peak * 100.0).min())

    return {
        "has_benchmark": True,
        "benchmark_return_pct": round(bm_ret, 2),
        "benchmark_cagr_pct": round(bm_cagr, 2),
        "benchmark_mdd_pct": round(bm_mdd, 2),
    }


def _compute_summary_metrics(
    trades: List[TradeRecord],
    equity_df: pd.DataFrame,
    initial_capital: float,
    recompute_drawdown: bool = False,
    base_bm_equity: Optional[float] = None,
) -> Dict[str, float]:
    n_trades = len(trades)
    years = 0.0
    if equity_df is not None and not equity_df.empty:
        eq_arr = pd.to_numeric(equity_df["equity"], errors="coerce").dropna().to_numpy(dtype=float)
        final_equity = float(eq_arr[-1]) if len(eq_arr) > 0 else initial_capital
        base_cap = initial_capital if initial_capital > 0 else 1.0
        total_return_pct = (final_equity - base_cap) / base_cap * 100.0

        if recompute_drawdown or "drawdown_pct" not in equity_df.columns:
            dd_arr = np.concatenate(([base_cap], eq_arr)) if len(eq_arr) > 0 else np.array([base_cap])
            eq_peak = np.maximum.accumulate(dd_arr)
            mdd_pct = float(((dd_arr - eq_peak) / eq_peak * 100.0).min())
        else:
            mdd_pct = float(equity_df["drawdown_pct"].min())

        d0 = pd.to_datetime(equity_df["date"].iloc[0])
        d1 = pd.to_datetime(equity_df["date"].iloc[-1])
        years = max((d1 - d0).days / 365.25, 1 / 365.25)
        if final_equity > 0 and base_cap > 0 and years >= 0.1:
            cagr_pct = ((final_equity / base_cap) ** (1.0 / years) - 1.0) * 100.0
        else:
            cagr_pct = total_return_pct
    else:
        final_equity = initial_capital
        total_return_pct = 0.0
        mdd_pct = 0.0
        cagr_pct = 0.0

    bm_stats = _compute_benchmark_stats(equity_df, years, base_bm_equity=base_bm_equity)
    excess_ret = (
        round(total_return_pct - bm_stats["benchmark_return_pct"], 2)
        if bm_stats["has_benchmark"]
        else 0.0
    )

    if n_trades == 0:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "avg_hold_days": 0.0,
            "total_return_pct": round(total_return_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "mdd_pct": round(mdd_pct, 2),
            "final_equity": round(final_equity, 0),
            "low_sample": True,
            **bm_stats,
            "excess_return_pct": excess_ret,
        }

    rets = np.array([t.net_return_pct for t in trades], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]

    win_rate = len(wins) / n_trades * 100.0
    gross_profit = float(np.sum(wins)) if len(wins) > 0 else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if len(losses) > 0 else 0.0
    profit_factor = (
        (gross_profit / gross_loss)
        if gross_loss > 0
        else (99.99 if gross_profit > 0 else 0.0)
    )

    return {
        "total_trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy_pct": round(float(np.mean(rets)), 2),
        "avg_win_pct": round(float(np.mean(wins)) if len(wins) > 0 else 0.0, 2),
        "avg_loss_pct": round(float(np.mean(losses)) if len(losses) > 0 else 0.0, 2),
        "avg_hold_days": round(float(np.mean([t.hold_days for t in trades])), 1),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "final_equity": round(final_equity, 0),
        "low_sample": n_trades < MIN_RELIABLE_SAMPLE_SIZE,
        **bm_stats,
        "excess_return_pct": excess_ret,
    }


def compute_period_split_metrics(
    trades: List[TradeRecord],
    equity_df: pd.DataFrame,
    initial_capital: float,
    split_date: str = DEFAULT_OOS_SPLIT_DATE,
) -> Dict[str, Dict]:
    """
    將回測結果切分為「樣本內 (IS: < split_date)」與「樣本外 (OOS: >= split_date)」：
    - 交易歸屬依「進場日 (entry_date)」嚴格切分，無未來資訊洩漏且筆數完全加總守恆。
    - 區間報酬與回撤以切分點前一日收盤淨值為基準獨立重算，滿足 (1 + R_IS) * (1 + R_OOS) = (1 + R_Full)。
    """
    full_m = _compute_summary_metrics(trades, equity_df, initial_capital)
    full_range = (
        f"{equity_df['date'].iloc[0]} ~ {equity_df['date'].iloc[-1]}"
        if (equity_df is not None and not equity_df.empty)
        else "無資料"
    )
    full_m["date_range"] = full_range
    full_m["has_data"] = bool(equity_df is not None and not equity_df.empty)

    if equity_df is None or equity_df.empty:
        empty_seg = dict(full_m, date_range="無資料", has_data=False)
        return {"split_date": split_date, "is": empty_seg, "oos": dict(empty_seg), "full": full_m}

    dates_s = equity_df["date"].astype(str)
    eq_is = equity_df[dates_s < split_date].reset_index(drop=True)
    eq_oos = equity_df[dates_s >= split_date].reset_index(drop=True)

    trades_is = [t for t in trades if str(t.entry_date) < split_date]
    trades_oos = [t for t in trades if str(t.entry_date) >= split_date]

    if not eq_is.empty:
        is_base_bm = (
            float(eq_is["benchmark_equity"].iloc[0])
            if "benchmark_equity" in eq_is.columns
            else None
        )
        is_m = _compute_summary_metrics(
            trades_is,
            eq_is,
            initial_capital=initial_capital,
            recompute_drawdown=True,
            base_bm_equity=is_base_bm,
        )
        is_m["date_range"] = f"{eq_is['date'].iloc[0]} ~ {eq_is['date'].iloc[-1]}"
        is_m["has_data"] = True
    else:
        is_m = _compute_summary_metrics([], pd.DataFrame(), initial_capital)
        is_m["date_range"] = f"< {split_date} (無區間資料)"
        is_m["has_data"] = False

    if not eq_oos.empty:
        oos_base_cap = (
            float(eq_is["equity"].iloc[-1]) if not eq_is.empty else initial_capital
        )
        oos_base_bm: Optional[float] = None
        if "benchmark_equity" in equity_df.columns:
            oos_base_bm = (
                float(eq_is["benchmark_equity"].iloc[-1])
                if not eq_is.empty
                else float(eq_oos["benchmark_equity"].iloc[0])
            )
        oos_m = _compute_summary_metrics(
            trades_oos,
            eq_oos,
            initial_capital=oos_base_cap,
            recompute_drawdown=True,
            base_bm_equity=oos_base_bm,
        )
        oos_m["date_range"] = f"{eq_oos['date'].iloc[0]} ~ {eq_oos['date'].iloc[-1]}"
        oos_m["has_data"] = True
    else:
        oos_m = _compute_summary_metrics([], pd.DataFrame(), initial_capital)
        oos_m["date_range"] = f">= {split_date} (無區間資料)"
        oos_m["has_data"] = False

    return {
        "split_date": split_date,
        "is": is_m,
        "oos": oos_m,
        "full": full_m,
    }


def simulate_stock_trades(
    code: str,
    df: pd.DataFrame,
    w_config: WBottomConfig,
    bt_config: BacktestConfig,
    trend_config: Optional[TrendBreakoutConfig] = None,
    market_bull_map: Optional[Dict[str, bool]] = None,
    oos_split_date: str = DEFAULT_OOS_SPLIT_DATE,
) -> Dict:
    """對單一檔台股執行指定純做多策略（順勢突破 或 W底突破）回測。"""
    clean_code = normalize_code(code)
    name = get_stock_name(clean_code)
    t_cfg = trend_config or TrendBreakoutConfig()

    if df is None or df.empty:
        empty_eq = pd.DataFrame()
        return {
            "code": clean_code,
            "name": name,
            "strategy_type": bt_config.strategy_type,
            "trades": [],
            "patterns": [],
            "forming_patterns": [],
            "trend_signals": [],
            "near_trend_signal": None,
            "indicator_df": pd.DataFrame(),
            "pending_latest_signals": [],
            "skipped_limit_up": 0,
            "equity_df": empty_eq,
            "metrics": _compute_summary_metrics([], empty_eq, bt_config.initial_capital),
            "split_metrics": compute_period_split_metrics(
                [], empty_eq, bt_config.initial_capital, split_date=oos_split_date
            ),
        }

    dates = df["date"].astype(str).to_numpy()
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    n = len(df)

    buy_fee_rate = 0.001425 * bt_config.fee_discount
    sell_fee_rate = 0.001425 * bt_config.fee_discount
    tax_rate = 0.001 if is_etf(clean_code) else 0.003
    slip = bt_config.slippage_pct / 100.0

    trades: List[TradeRecord] = []
    pending_latest_signals = []
    skipped_limit_up = 0
    skipped_chase = 0
    skipped_bear_market = 0
    occupied_until_idx = -1

    triggered_w: List[WBottomPattern] = []
    forming_w: List[WBottomPattern] = []
    triggered_trend: List[TrendSignal] = []
    near_trend: Optional[TrendSignal] = None
    ind_df = pd.DataFrame()

    sector_name = get_stock_sector(clean_code)

    if bt_config.strategy_type == "trend":
        ind_df = compute_trend_indicators(df, t_cfg)
        exit_channel_arr = ind_df["exit_channel"].to_numpy(dtype=float)
        atr_arr = ind_df["atr14"].to_numpy(dtype=float)
        triggered_trend, near_trend = detect_trend_breakouts(df, t_cfg)

        for sig in triggered_trend:
            sig_idx = sig.signal_idx
            if sig_idx <= occupied_until_idx:
                continue
            if (
                bt_config.use_market_filter
                and market_bull_map is not None
                and not market_bull_map.get(sig.signal_date, True)
            ):
                skipped_bear_market += 1
                continue
            if sig_idx + 1 >= n:
                pending_latest_signals.append(sig)
                continue

            entry_idx = sig_idx + 1
            prev_close = closes[sig_idx]
            raw_entry = float(opens[entry_idx])

            if prev_close > 0:
                open_jump = (raw_entry - prev_close) / prev_close
                if open_jump >= 0.095 and abs(highs[entry_idx] - lows[entry_idx]) < 1e-6:
                    skipped_limit_up += 1
                    continue

            # 不追高跳空保護：隔日開盤相對突破日收盤跳空 > 5%，或相對箱頂累計 > 10% 則放棄進場
            if bt_config.use_chase_filter:
                gap_pct = ((raw_entry - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
                chase_pct = (
                    ((raw_entry - sig.breakout_level) / sig.breakout_level * 100.0)
                    if sig.breakout_level > 0
                    else 0.0
                )
                if gap_pct > bt_config.max_next_open_gap_pct or chase_pct > bt_config.max_entry_chase_pct:
                    skipped_chase += 1
                    continue

            # 進場開盤當下已知的因果 ATR（截至昨日 sig_idx 收盤，絕不使用進場當日尚未走完的高低點）
            entry_atr = (
                float(atr_arr[sig_idx])
                if (not np.isnan(atr_arr[sig_idx]) and atr_arr[sig_idx] > 0)
                else raw_entry * 0.03
            )
            box_fail_price = sig.breakout_level * (1.0 - bt_config.box_reentry_stop_pct / 100.0)
            atr_stop_price = raw_entry - bt_config.atr_stop_multiplier * entry_atr

            # 計算進場當下已知的有效初始停損價（供風險倉位反推買進股數）
            stop_candidates: List[float] = []
            if bt_config.use_box_reentry_stop and 0 < box_fail_price < raw_entry:
                stop_candidates.append(box_fail_price)
            if bt_config.use_atr_stop and 0 < atr_stop_price < raw_entry:
                stop_candidates.append(atr_stop_price)
            if bt_config.use_pct_stop:
                pct_px = raw_entry * (1.0 - bt_config.stop_loss_pct / 100.0)
                if 0 < pct_px < raw_entry:
                    stop_candidates.append(pct_px)
            if (
                bt_config.main_exit_mode == "channel"
                and bt_config.use_channel_exit
                and not np.isnan(exit_channel_arr[sig_idx])
                and 0 < float(exit_channel_arr[sig_idx]) < raw_entry
            ):
                stop_candidates.append(float(exit_channel_arr[sig_idx]))

            init_stop_px = max(stop_candidates) if stop_candidates else raw_entry * 0.93
            stop_dist_pct = (
                max(2.0, (raw_entry - init_stop_px) / raw_entry * 100.0)
                if raw_entry > 0
                else 7.0
            )

            highest_close = closes[entry_idx]
            exit_idx = n - 1
            raw_exit = float(closes[n - 1])
            exit_reason = "持倉中 (順勢續抱)"
            is_open = True

            for i in range(entry_idx, n):
                if closes[i] > highest_close:
                    highest_close = closes[i]
                hold_bars = i - entry_idx + 1

                trigger_reason: Optional[str] = None
                # 1. 初始防線 A（結構性假突破停損）：收盤跌回箱頂下方 X%
                if bt_config.use_box_reentry_stop and closes[i] <= box_fail_price:
                    trigger_reason = f"跌回箱型停損(-{bt_config.box_reentry_stop_pct:.1f}%)"
                # 2. 初始防線 B（波動率 ATR 初始停損）：防止隔日開盤跳空追買時離箱頂太遠
                elif bt_config.use_atr_stop and closes[i] <= atr_stop_price:
                    trigger_reason = f"ATR初始停損(-{bt_config.atr_stop_multiplier:.1f}ATR)"
                # （向下相容）舊版固定百分比停損，預設關閉
                elif (
                    bt_config.use_pct_stop
                    and ((closes[i] - raw_entry) / raw_entry * 100.0) <= -bt_config.stop_loss_pct
                ):
                    trigger_reason = f"固定停損(-{bt_config.stop_loss_pct:.1f}%)"
                # 3. 單一波段主出場（二選一：M日低點通道 或 ATR 吊燈移動停損，互不打架）
                elif (
                    bt_config.main_exit_mode == "channel"
                    and bt_config.use_channel_exit
                    and (not np.isnan(exit_channel_arr[i]))
                    and closes[i] < exit_channel_arr[i]
                ):
                    trigger_reason = f"跌破{t_cfg.exit_lookback}日低點出場"
                elif (
                    bt_config.main_exit_mode == "atr_trail"
                    and (not np.isnan(atr_arr[i]))
                    and atr_arr[i] > 0
                    and closes[i] <= (highest_close - bt_config.atr_trail_multiplier * atr_arr[i])
                ):
                    trigger_reason = f"ATR吊燈停利(-{bt_config.atr_trail_multiplier:.1f}ATR)"
                # （向下相容）舊版固定百分比移動停損，預設關閉
                elif (
                    bt_config.use_trailing_stop
                    and highest_close > 0
                    and ((highest_close - closes[i]) / highest_close * 100.0)
                    >= bt_config.trailing_stop_pct
                ):
                    trigger_reason = f"移動停利/停損(-{bt_config.trailing_stop_pct:.1f}%)"
                # 4. 時間出場（預設關閉）
                elif bt_config.use_time_stop and hold_bars >= bt_config.max_hold_days:
                    trigger_reason = f"時間出場({bt_config.max_hold_days}日)"

                if trigger_reason is not None:
                    exit_idx, raw_exit, exit_reason, is_open = _resolve_sell_execution(
                        i, trigger_reason, opens, highs, lows, closes, n
                    )
                    break

            occupied_until_idx = exit_idx
            exec_buy = raw_entry * (1.0 + slip)
            exec_sell = raw_exit * (1.0 - slip)
            unit_cost = exec_buy * (1.0 + buy_fee_rate)
            unit_proceeds = exec_sell * (1.0 - sell_fee_rate - tax_rate)

            gross_ret_pct = (raw_exit - raw_entry) / raw_entry * 100.0
            net_ret_pct = (unit_proceeds - unit_cost) / unit_cost * 100.0

            trades.append(
                TradeRecord(
                    strategy_type="trend",
                    code=clean_code,
                    name=name,
                    signal_date=sig.signal_date,
                    signal_idx=sig_idx,
                    entry_date=str(dates[entry_idx]),
                    entry_idx=entry_idx,
                    entry_price=round(raw_entry, 2),
                    exit_date=str(dates[exit_idx]),
                    exit_idx=exit_idx,
                    exit_price=round(raw_exit, 2),
                    hold_days=exit_idx - entry_idx + 1,
                    gross_return_pct=round(gross_ret_pct, 2),
                    net_return_pct=round(net_ret_pct, 2),
                    exit_reason=exit_reason,
                    is_open=is_open,
                    breakout_price=round(sig.breakout_level, 2),
                    support_price=round(sig.defense_low, 2),
                    target_price=None,
                    trend_signal=sig,
                    initial_stop_price=round(init_stop_px, 2),
                    stop_distance_pct=round(stop_dist_pct, 2),
                    sector=sector_name,
                )
            )

    else:
        # W 底頸線突破做多策略
        ind_df = compute_trend_indicators(df, t_cfg)
        exit_channel_arr = ind_df["exit_channel"].to_numpy(dtype=float)
        atr_arr = compute_causal_atr(df, period=14).to_numpy(dtype=float)
        triggered_w, forming_w = detect_w_bottoms(df, w_config)

        for pat in triggered_w:
            sig_idx = pat.breakout_idx
            if sig_idx is None or sig_idx <= occupied_until_idx:
                continue
            sig_d = pat.breakout_date or str(dates[sig_idx])
            if (
                bt_config.use_market_filter
                and market_bull_map is not None
                and not market_bull_map.get(sig_d, True)
            ):
                skipped_bear_market += 1
                continue
            if sig_idx + 1 >= n:
                pending_latest_signals.append(pat)
                continue

            entry_idx = sig_idx + 1
            prev_close = closes[sig_idx]
            raw_entry = float(opens[entry_idx])

            if prev_close > 0:
                open_jump = (raw_entry - prev_close) / prev_close
                if open_jump >= 0.095 and abs(highs[entry_idx] - lows[entry_idx]) < 1e-6:
                    skipped_limit_up += 1
                    continue

            # W 底同樣套用隔日開盤跳空 > 5% 或離頸線 > 10% 不追買保護
            if bt_config.use_chase_filter:
                gap_pct = ((raw_entry - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
                chase_pct = (
                    ((raw_entry - pat.neckline) / pat.neckline * 100.0)
                    if pat.neckline > 0
                    else 0.0
                )
                if gap_pct > bt_config.max_next_open_gap_pct or chase_pct > bt_config.max_entry_chase_pct:
                    skipped_chase += 1
                    continue

            entry_atr = (
                float(atr_arr[sig_idx])
                if (not np.isnan(atr_arr[sig_idx]) and atr_arr[sig_idx] > 0)
                else raw_entry * 0.03
            )
            atr_stop_price = raw_entry - bt_config.atr_stop_multiplier * entry_atr

            w_stops: List[float] = []
            if bt_config.use_foot_stop and 0 < pat.l2_low < raw_entry:
                w_stops.append(float(pat.l2_low))
            if bt_config.use_atr_stop and 0 < atr_stop_price < raw_entry:
                w_stops.append(atr_stop_price)
            if bt_config.use_pct_stop:
                pct_px = raw_entry * (1.0 - bt_config.stop_loss_pct / 100.0)
                if 0 < pct_px < raw_entry:
                    w_stops.append(pct_px)

            init_stop_px = max(w_stops) if w_stops else raw_entry * 0.93
            stop_dist_pct = (
                max(2.0, (raw_entry - init_stop_px) / raw_entry * 100.0)
                if raw_entry > 0
                else 7.0
            )

            target_price = pat.measured_target(bt_config.target_multiplier)
            highest_close = closes[entry_idx]
            exit_idx = n - 1
            raw_exit = float(closes[n - 1])
            exit_reason = "持倉中 (未平倉)"
            is_open = True

            for i in range(entry_idx, n):
                if closes[i] > highest_close:
                    highest_close = closes[i]
                hold_bars = i - entry_idx + 1

                trigger_reason = None
                if bt_config.use_foot_stop and closes[i] < pat.l2_low:
                    trigger_reason = "跌破右腳停損"
                elif bt_config.use_atr_stop and closes[i] <= atr_stop_price:
                    trigger_reason = f"ATR初始停損(-{bt_config.atr_stop_multiplier:.1f}ATR)"
                elif (
                    bt_config.use_pct_stop
                    and ((closes[i] - raw_entry) / raw_entry * 100.0) <= -bt_config.stop_loss_pct
                ):
                    trigger_reason = f"固定停損(-{bt_config.stop_loss_pct:.1f}%)"
                elif bt_config.use_target_tp and closes[i] >= target_price:
                    trigger_reason = "等幅滿足停利"
                elif (
                    bt_config.main_exit_mode == "channel"
                    and bt_config.use_channel_exit
                    and (not np.isnan(exit_channel_arr[i]))
                    and closes[i] < exit_channel_arr[i]
                ):
                    trigger_reason = f"跌破{t_cfg.exit_lookback}日低點出場"
                elif (
                    bt_config.main_exit_mode == "atr_trail"
                    and (not np.isnan(atr_arr[i]))
                    and atr_arr[i] > 0
                    and closes[i] <= (highest_close - bt_config.atr_trail_multiplier * atr_arr[i])
                ):
                    trigger_reason = f"ATR吊燈停利(-{bt_config.atr_trail_multiplier:.1f}ATR)"
                elif (
                    bt_config.use_trailing_stop
                    and highest_close > 0
                    and ((highest_close - closes[i]) / highest_close * 100.0)
                    >= bt_config.trailing_stop_pct
                ):
                    trigger_reason = f"移動停損(-{bt_config.trailing_stop_pct:.1f}%)"
                elif bt_config.use_time_stop and hold_bars >= bt_config.max_hold_days:
                    trigger_reason = f"時間出場({bt_config.max_hold_days}日)"

                if trigger_reason is not None:
                    exit_idx, raw_exit, exit_reason, is_open = _resolve_sell_execution(
                        i, trigger_reason, opens, highs, lows, closes, n
                    )
                    break

            occupied_until_idx = exit_idx
            exec_buy = raw_entry * (1.0 + slip)
            exec_sell = raw_exit * (1.0 - slip)
            unit_cost = exec_buy * (1.0 + buy_fee_rate)
            unit_proceeds = exec_sell * (1.0 - sell_fee_rate - tax_rate)

            gross_ret_pct = (raw_exit - raw_entry) / raw_entry * 100.0
            net_ret_pct = (unit_proceeds - unit_cost) / unit_cost * 100.0

            trades.append(
                TradeRecord(
                    strategy_type="w_bottom",
                    code=clean_code,
                    name=name,
                    signal_date=str(dates[sig_idx]),
                    signal_idx=sig_idx,
                    entry_date=str(dates[entry_idx]),
                    entry_idx=entry_idx,
                    entry_price=round(raw_entry, 2),
                    exit_date=str(dates[exit_idx]),
                    exit_idx=exit_idx,
                    exit_price=round(raw_exit, 2),
                    hold_days=exit_idx - entry_idx + 1,
                    gross_return_pct=round(gross_ret_pct, 2),
                    net_return_pct=round(net_ret_pct, 2),
                    exit_reason=exit_reason,
                    is_open=is_open,
                    breakout_price=round(pat.neckline, 2),
                    support_price=round(pat.l2_low, 2),
                    target_price=round(target_price, 2) if bt_config.use_target_tp else None,
                    w_pattern=pat,
                    initial_stop_price=round(init_stop_px, 2),
                    stop_distance_pct=round(stop_dist_pct, 2),
                    sector=sector_name,
                )
            )

    # 計算逐日淨值與回撤曲線
    equity = np.full(n, bt_config.initial_capital, dtype=float)
    cash = bt_config.initial_capital
    pos_frac = min(max(bt_config.position_pct / 100.0, 0.01), 1.0)

    trade_map = {tr.entry_idx: tr for tr in trades}
    active_tr: Optional[TradeRecord] = None
    allocated_capital = 0.0
    unit_entry_cost = 1.0

    for i in range(n):
        if active_tr is None and i in trade_map:
            active_tr = trade_map[i]
            allocated_capital = cash * pos_frac
            cash -= allocated_capital
            exec_buy = active_tr.entry_price * (1.0 + slip)
            unit_entry_cost = exec_buy * (1.0 + buy_fee_rate)

        if active_tr is not None:
            if i == active_tr.exit_idx:
                settled_value = allocated_capital * (1.0 + active_tr.net_return_pct / 100.0)
                if not active_tr.is_open:
                    cash += settled_value
                    equity[i] = cash
                    active_tr = None
                    allocated_capital = 0.0
                else:
                    equity[i] = cash + settled_value
            else:
                mtm_sell = closes[i] * (1.0 - slip) * (1.0 - sell_fee_rate - tax_rate)
                mtm_value = allocated_capital * (mtm_sell / unit_entry_cost)
                equity[i] = cash + mtm_value
        else:
            equity[i] = cash

    running_peak = np.maximum.accumulate(equity)
    drawdown_pct = (equity - running_peak) / running_peak * 100.0
    benchmark_equity = bt_config.initial_capital * (closes / closes[0])

    equity_df = pd.DataFrame(
        {
            "date": dates,
            "equity": np.round(equity, 0),
            "drawdown_pct": np.round(drawdown_pct, 2),
            "benchmark_equity": np.round(benchmark_equity, 0),
        }
    )

    metrics = _compute_summary_metrics(trades, equity_df, bt_config.initial_capital)
    split_metrics = compute_period_split_metrics(
        trades, equity_df, bt_config.initial_capital, split_date=oos_split_date
    )

    return {
        "code": clean_code,
        "name": name,
        "strategy_type": bt_config.strategy_type,
        "trades": trades,
        "patterns": triggered_w,
        "forming_patterns": forming_w,
        "trend_signals": triggered_trend,
        "near_trend_signal": near_trend,
        "indicator_df": ind_df,
        "pending_latest_signals": pending_latest_signals,
        "skipped_limit_up": skipped_limit_up,
        "skipped_chase": skipped_chase,
        "skipped_bear_market": skipped_bear_market,
        "equity_df": equity_df,
        "metrics": metrics,
        "split_metrics": split_metrics,
    }


def trades_to_dataframe(trades: List[TradeRecord], compact_mobile: bool = False) -> pd.DataFrame:
    """將交易紀錄轉為 DataFrame；compact_mobile=True 時精簡欄位讓手機螢幕不需左右狂滑。"""
    if not trades:
        return pd.DataFrame()

    has_sizing = any(t.shares > 0 for t in trades)
    rows = []
    for idx, t in enumerate(trades, start=1):
        if compact_mobile:
            row_c = {
                "#": idx,
                "標的": f"{t.code} {t.name}",
                "進場日": t.entry_date,
                "進→出價": f"{t.entry_price} → {t.exit_price}",
            }
            if has_sizing:
                row_c["股數(倉位%)"] = f"{t.shares:,}股 ({t.alloc_pct:.1f}%)"
            row_c["淨報酬(%)"] = t.net_return_pct
            row_c["天數"] = t.hold_days
            row_c["出場原因"] = t.exit_reason
            rows.append(row_c)
        else:
            row = {
                "#": idx,
                "代碼": t.code,
                "名稱": t.name,
                "產業": t.sector or get_stock_sector(t.code),
                "突破訊號日": t.signal_date,
                "突破價/頸線": t.breakout_price,
                "初始停損價": t.initial_stop_price,
                "停損距離(%)": t.stop_distance_pct,
                "防守支撐價": t.support_price,
                "進場日": t.entry_date,
                "進場價": t.entry_price,
                "出場日": t.exit_date,
                "出場價": t.exit_price,
                "持有天數": t.hold_days,
                "毛報酬(%)": t.gross_return_pct,
                "淨報酬(含稅費%)": t.net_return_pct,
                "出場原因": t.exit_reason,
            }
            if has_sizing:
                row["買進股數"] = t.shares
                row["投入金額(TWD)"] = int(round(t.alloc_capital))
                row["佔總淨值(%)"] = t.alloc_pct
                row["單筆風險(%)"] = t.risk_budget_pct
            if t.w_pattern is not None:
                row["左腳日期"] = t.w_pattern.l1_date
                row["左腳低點"] = round(t.w_pattern.l1_low, 2)
                row["右腳日期"] = t.w_pattern.l2_date
                row["右腳低點"] = round(t.w_pattern.l2_low, 2)
            rows.append(row)
    return pd.DataFrame(rows)


def _build_aligned_benchmark_equity(
    sorted_dates: List[str],
    benchmark_df: Optional[pd.DataFrame],
    initial_capital: float,
) -> Optional[np.ndarray]:
    """將 0050 或加權指數日 K 對齊至組合交易日序列，換算為同初始資金的買進持有淨值曲線。"""
    if not sorted_dates or benchmark_df is None or benchmark_df.empty:
        return None
    if "date" not in benchmark_df.columns or "close" not in benchmark_df.columns:
        return None

    bm_clean = (
        benchmark_df[["date", "close"]]
        .dropna(subset=["close"])
        .assign(
            date=lambda d: d["date"].astype(str),
            close=lambda d: pd.to_numeric(d["close"], errors="coerce"),
        )
        .dropna(subset=["close"])
    )
    bm_clean = bm_clean[bm_clean["close"] > 0].drop_duplicates(subset=["date"])
    if bm_clean.empty:
        return None

    bm_series = bm_clean.set_index("date")["close"]
    union_dates = sorted(set(sorted_dates) | set(bm_series.index))
    aligned = bm_series.reindex(union_dates).ffill().bfill().reindex(sorted_dates)
    arr = aligned.to_numpy(dtype=float)
    if len(arr) == 0 or np.isnan(arr[0]) or arr[0] <= 0:
        return None

    return np.round(initial_capital * (arr / arr[0]), 0)


def run_portfolio_backtest(
    stock_dfs: Dict[str, pd.DataFrame],
    w_config: WBottomConfig,
    bt_config: BacktestConfig,
    trend_config: Optional[TrendBreakoutConfig] = None,
    max_positions: int = 5,
    market_bull_map: Optional[Dict[str, bool]] = None,
    benchmark_df: Optional[pd.DataFrame] = None,
    benchmark_label: str = "0050 買進持有",
    oos_split_date: str = DEFAULT_OOS_SPLIT_DATE,
    sizing_mode: str = "risk",          # "risk" (固定風險反推整數股數) | "equal" (等權重空位分配)
    risk_per_trade_pct: float = 1.0,    # 單筆最大承受總資金風險 (%)，建議 0.5% ~ 1.5%
    max_position_pct: float = 25.0,     # 單檔最高佔當下總淨值上限 (%)
    max_per_sector: int = 2,            # 同產業最多同時持倉檔數（0 = 不限制）
) -> Dict:
    """
    多檔股票池實盤級組合回測：
    - 支援「固定風險反推股數（依進場價至初始停損價距離 + 台股稅費滑價反推整數股數）」與「等權空位」兩種資金管理模式。
    - 支援「最多同時持倉 N 檔」、「單檔最高倉位 % 上限」與「同產業集中度上限（防半導體／金融訊號群聚重疊）」。
    """
    all_trades: List[TradeRecord] = []
    per_stock_rows = []
    all_dates_set = set()

    for code, df in stock_dfs.items():
        if df is None or df.empty:
            continue
        res = simulate_stock_trades(
            code,
            df,
            w_config,
            bt_config,
            trend_config=trend_config,
            market_bull_map=market_bull_map,
            oos_split_date=oos_split_date,
        )
        st_trades: List[TradeRecord] = res["trades"]
        all_trades.extend(st_trades)
        all_dates_set.update(df["date"].astype(str).tolist())

        m = res["metrics"]
        per_stock_rows.append(
            {
                "標的": f"{res['code']} {res['name']}",
                "產業": get_stock_sector(res["code"]),
                "交易數": m["total_trades"],
                "策略報酬(%)": m["total_return_pct"],
                "買進持有(%)": m["benchmark_return_pct"],
                "勝率(%)": m["win_rate_pct"],
                "單筆期望值(%)": m["expectancy_pct"],
                "賺賠比": m["profit_factor"],
                "均持天數": m["avg_hold_days"],
            }
        )

    # 同一進場日若有多檔訊號，優先挑選「量比最強、箱幅最緊密」的標的，不再依股票代碼數字順序盲挑
    all_trades.sort(key=lambda x: (x.entry_date, -x.priority_score(), x.code))
    sorted_dates = sorted(all_dates_set)

    empty_sizing_summary = {
        "sizing_mode": sizing_mode,
        "risk_per_trade_pct": risk_per_trade_pct,
        "max_position_pct": max_position_pct,
        "max_per_sector": max_per_sector,
        "avg_exposure_pct": 0.0,
        "avg_alloc_pct": 0.0,
        "avg_risk_pct": 0.0,
        "skipped_max_pos": 0,
        "skipped_sector_cap": 0,
        "skipped_cash": 0,
    }

    if not sorted_dates:
        empty_eq = pd.DataFrame()
        empty_split = compute_period_split_metrics(
            [], empty_eq, bt_config.initial_capital, split_date=oos_split_date
        )
        return {
            "all_trades": [],
            "portfolio_trades": [],
            "per_stock_df": pd.DataFrame(),
            "equity_df": empty_eq,
            "benchmark_label": benchmark_label,
            "all_sample_metrics": _compute_summary_metrics([], empty_eq, bt_config.initial_capital),
            "portfolio_metrics": _compute_summary_metrics([], empty_eq, bt_config.initial_capital),
            "split_metrics": empty_split,
            "all_sample_split_metrics": empty_split,
            "sizing_summary": empty_sizing_summary,
        }

    close_lookup: Dict[str, Dict[str, float]] = {}
    for code, df in stock_dfs.items():
        if df is not None and not df.empty:
            c_clean = normalize_code(code)
            close_lookup[c_clean] = dict(zip(df["date"].astype(str), df["close"].astype(float)))

    entries_by_date: Dict[str, List[TradeRecord]] = {}
    for tr in all_trades:
        entries_by_date.setdefault(tr.entry_date, []).append(tr)

    buy_fee_rate = 0.001425 * bt_config.fee_discount
    sell_fee_rate = 0.001425 * bt_config.fee_discount
    slip = bt_config.slippage_pct / 100.0
    min_order_twd = min(5_000.0, bt_config.initial_capital * 0.02)

    max_slots = max(1, int(max_positions))
    sec_cap = max(0, int(max_per_sector))
    cash = bt_config.initial_capital
    active_slots: List[Dict] = []
    executed_portfolio_trades: List[TradeRecord] = []
    equity_series = np.zeros(len(sorted_dates), dtype=float)
    exposure_series = np.zeros(len(sorted_dates), dtype=float)

    skipped_max_pos = 0
    skipped_sector_cap = 0
    skipped_cash = 0

    for idx, cur_date in enumerate(sorted_dates):
        remaining_slots = []
        for slot in active_slots:
            tr: TradeRecord = slot["trade"]
            if cur_date >= tr.exit_date and not tr.is_open:
                settled = slot["alloc"] * (1.0 + tr.net_return_pct / 100.0)
                cash += settled
            else:
                remaining_slots.append(slot)
        active_slots = remaining_slots

        if cur_date in entries_by_date:
            # 以開盤前已知之昨日收盤市值估算當下總淨值（零盤中未來函數）
            prior_open_val = sum(
                s["alloc"] * (s["last_close"] / s["trade"].entry_price if s["trade"].entry_price > 0 else 1.0)
                for s in active_slots
            )
            cur_equity = max(cash + prior_open_val, 1.0)

            for tr in entries_by_date[cur_date]:
                if any(s["trade"].code == tr.code for s in active_slots):
                    continue
                if len(active_slots) >= max_slots:
                    skipped_max_pos += 1
                    continue

                sec = tr.sector or get_stock_sector(tr.code)
                if sec_cap > 0:
                    same_sec_cnt = sum(1 for s in active_slots if s["sector"] == sec)
                    if same_sec_cnt >= sec_cap:
                        skipped_sector_cap += 1
                        continue

                tax_rate = 0.001 if is_etf(tr.code) else 0.003
                unit_entry_cost = tr.entry_price * (1.0 + slip) * (1.0 + buy_fee_rate)
                if unit_entry_cost <= 0:
                    continue

                stop_px = tr.initial_stop_price if tr.initial_stop_price > 0 else tr.entry_price * 0.93
                unit_stop_proceeds = stop_px * (1.0 - slip) * (1.0 - sell_fee_rate - tax_rate)

                if sizing_mode == "risk":
                    # 單股停損距離下限保底 2.0%，防止極窄停損產生過度集中槓桿
                    per_share_risk = max(
                        unit_entry_cost - unit_stop_proceeds,
                        unit_entry_cost * 0.02,
                    )
                    risk_budget_twd = cur_equity * (max(risk_per_trade_pct, 0.05) / 100.0)
                    raw_shares = int(risk_budget_twd // per_share_risk)
                    cap_twd = min(cur_equity * (max(max_position_pct, 1.0) / 100.0), cash)
                    cap_shares = int(cap_twd // unit_entry_cost)
                    shares = min(raw_shares, cap_shares)
                else:
                    free_slots = max_slots - len(active_slots)
                    target_twd = (cash / free_slots) if free_slots > 0 else 0.0
                    if 0 < max_position_pct < 100.0:
                        target_twd = min(target_twd, cur_equity * (max_position_pct / 100.0), cash)
                    shares = int(target_twd // unit_entry_cost)

                if shares < 1:
                    skipped_cash += 1
                    continue

                alloc = shares * unit_entry_cost
                if alloc < min_order_twd or alloc > cash + 1e-6:
                    skipped_cash += 1
                    continue

                actual_risk_twd = shares * max(0.0, unit_entry_cost - unit_stop_proceeds)
                actual_risk_pct = round(actual_risk_twd / cur_equity * 100.0, 2)
                actual_alloc_pct = round(alloc / cur_equity * 100.0, 1)

                sized_tr = replace(
                    tr,
                    shares=shares,
                    alloc_capital=round(alloc, 0),
                    alloc_pct=actual_alloc_pct,
                    risk_budget_pct=actual_risk_pct,
                    sector=sec,
                )

                cash -= alloc
                active_slots.append(
                    {
                        "trade": sized_tr,
                        "alloc": alloc,
                        "last_close": sized_tr.entry_price,
                        "sector": sec,
                    }
                )
                executed_portfolio_trades.append(sized_tr)

        open_val = 0.0
        for slot in active_slots:
            tr = slot["trade"]
            c_map = close_lookup.get(tr.code, {})
            if cur_date in c_map:
                slot["last_close"] = c_map[cur_date]
            if cur_date == tr.exit_date and tr.is_open:
                open_val += slot["alloc"] * (1.0 + tr.net_return_pct / 100.0)
            else:
                gross_ratio = slot["last_close"] / tr.entry_price if tr.entry_price > 0 else 1.0
                open_val += slot["alloc"] * gross_ratio

        tot_eq_today = cash + open_val
        equity_series[idx] = tot_eq_today
        exposure_series[idx] = (open_val / tot_eq_today * 100.0) if tot_eq_today > 0 else 0.0

    running_peak = np.maximum.accumulate(equity_series)
    dd_series = (equity_series - running_peak) / running_peak * 100.0

    eff_bm_df = benchmark_df
    eff_bm_label = benchmark_label
    if (eff_bm_df is None or eff_bm_df.empty) and "0050" in stock_dfs:
        eff_bm_df = stock_dfs["0050"]
        eff_bm_label = "0050 買進持有"

    bm_equity_arr = _build_aligned_benchmark_equity(
        sorted_dates, eff_bm_df, bt_config.initial_capital
    )

    eq_cols: Dict[str, object] = {
        "date": sorted_dates,
        "equity": np.round(equity_series, 0),
        "drawdown_pct": np.round(dd_series, 2),
        "exposure_pct": np.round(exposure_series, 1),
    }
    if bm_equity_arr is not None:
        eq_cols["benchmark_equity"] = bm_equity_arr
    equity_df = pd.DataFrame(eq_cols)

    all_sample_metrics = _compute_summary_metrics(all_trades, equity_df, bt_config.initial_capital)
    portfolio_metrics = _compute_summary_metrics(
        executed_portfolio_trades, equity_df, bt_config.initial_capital
    )
    split_metrics = compute_period_split_metrics(
        executed_portfolio_trades,
        equity_df,
        bt_config.initial_capital,
        split_date=oos_split_date,
    )
    all_sample_split_metrics = compute_period_split_metrics(
        all_trades,
        equity_df,
        bt_config.initial_capital,
        split_date=oos_split_date,
    )

    per_stock_df = pd.DataFrame(per_stock_rows)
    if not per_stock_df.empty:
        per_stock_df = per_stock_df.sort_values(
            by=["交易數", "單筆期望值(%)"], ascending=[False, False]
        ).reset_index(drop=True)

    sizing_summary = {
        "sizing_mode": sizing_mode,
        "risk_per_trade_pct": risk_per_trade_pct,
        "max_position_pct": max_position_pct,
        "max_per_sector": max_per_sector,
        "avg_exposure_pct": round(float(np.mean(exposure_series)), 1) if len(exposure_series) > 0 else 0.0,
        "avg_alloc_pct": (
            round(float(np.mean([t.alloc_pct for t in executed_portfolio_trades])), 1)
            if executed_portfolio_trades
            else 0.0
        ),
        "avg_risk_pct": (
            round(float(np.mean([t.risk_budget_pct for t in executed_portfolio_trades])), 2)
            if executed_portfolio_trades
            else 0.0
        ),
        "skipped_max_pos": skipped_max_pos,
        "skipped_sector_cap": skipped_sector_cap,
        "skipped_cash": skipped_cash,
    }

    return {
        "all_trades": all_trades,
        "portfolio_trades": executed_portfolio_trades,
        "per_stock_df": per_stock_df,
        "equity_df": equity_df,
        "benchmark_label": eff_bm_label,
        "all_sample_metrics": all_sample_metrics,
        "portfolio_metrics": portfolio_metrics,
        "split_metrics": split_metrics,
        "all_sample_split_metrics": all_sample_split_metrics,
        "sizing_summary": sizing_summary,
    }
