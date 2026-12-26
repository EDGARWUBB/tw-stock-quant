"""
台股純做多（Long-Only）雙策略回測引擎：
支援：
1. 「順勢突破追蹤（海龜 N 日新高突破 + 均線多頭濾網 + M 日低點通道出場）」
2. 「W 底（雙重底）頸線突破」
皆內建台股手續費折數、證交稅（股票 0.3% / ETF 0.1%）、滑價與漲停一字鎖死過濾。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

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

ENGINE_VERSION = "2026.12.27-v2.2"


@dataclass
class BacktestConfig:
    strategy_type: str = "trend"        # "trend" (順勢突破做多) | "w_bottom" (W底突破做多)
    initial_capital: float = 1_000_000.0
    position_pct: float = 100.0         # 單股回測單筆投入比例 (%)
    fee_discount: float = 0.28          # 券商手續費折數（2.8 折填 0.28）
    min_fee_twd: float = 1.0            # 單筆最低手續費 (元)：數位券商零股優惠填 1，一般未優惠／整張低消填 20（填 0 為純比例無低消）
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
    # 實盤台幣損益與摩擦成本（考慮最低手續費低消、證交稅與滑價後之真實金額）
    net_pnl_twd: float = 0.0
    total_friction_twd: float = 0.0
    equity_impact_pct: float = 0.0

    def priority_score(self) -> float:
        """
        同日多檔訊號競爭有限倉位時的優先度評分（越高越優先進場）：
        - 箱型突破：優先選「突破量比大」、「箱型波動壓縮最緊（ATR / %）」且「相對大盤 RS60 領先」的強勢領頭股。
        - W 底突破：優先選「突破量比大」且「雙腳對稱度高」的標的。
        """
        if self.trend_signal is not None:
            vol_r = float(self.trend_signal.vol_ratio or 1.0)
            if self.trend_signal.box_height_atr > 0:
                tight_bonus = max(0.0, (9.0 - float(self.trend_signal.box_height_atr)) * 0.22)
            else:
                tight_bonus = max(0.0, (25.0 - float(self.trend_signal.box_height_pct)) * 0.08)
            rs_bonus = max(-0.5, min(1.5, float(self.trend_signal.rs_60d_pct) * 0.03))
            return vol_r + tight_bonus + rs_bonus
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


def compute_tw_order_fee(notional_twd: float, fee_discount: float, min_fee_twd: float = 1.0) -> float:
    """計算台股單筆委託手續費：實務上無條件捨去小數並套用最低手續費低消（零股優惠 1 元／一般 20 元）。"""
    if notional_twd <= 0:
        return 0.0
    raw_fee = notional_twd * 0.001425 * max(0.0, float(fee_discount))
    if min_fee_twd <= 0:
        return raw_fee
    floor_fee = float(int(math.floor(raw_fee)))
    return max(float(min_fee_twd), floor_fee)


def compute_tw_sell_tax(sell_notional_twd: float, is_etf_flag: bool, integer_round: bool = True) -> float:
    """計算台股賣出證交稅（普通股 0.3%、ETF 0.1%，實務無條件捨去至整數元）。"""
    if sell_notional_twd <= 0:
        return 0.0
    tax_rate = 0.001 if is_etf_flag else 0.003
    raw_tax = sell_notional_twd * tax_rate
    return float(int(math.floor(raw_tax))) if integer_round else raw_tax


def _fast_mtm_sell_proceeds(
    shares: int,
    mark_price: float,
    fee_discount: float,
    min_fee_twd: float,
    slippage_pct: float,
    is_etf_flag: bool,
) -> float:
    """高速純純量逐日清算市值計算（零 dict 配置，與 compute_tw_trade_cashflows['sell_proceeds_twd'] 100% 數值恆等，加速矩陣回測 5 倍）。"""
    if shares <= 0 or mark_price <= 0:
        return 0.0
    slip = max(0.0, float(slippage_pct)) / 100.0
    sell_notional = shares * mark_price * (1.0 - slip)
    if sell_notional <= 0:
        return 0.0
    raw_fee = sell_notional * 0.001425 * max(0.0, float(fee_discount))
    tax_rate = 0.001 if is_etf_flag else 0.003
    if min_fee_twd > 0:
        sell_fee = max(float(min_fee_twd), float(int(math.floor(raw_fee))))
        sell_tax = float(int(math.floor(sell_notional * tax_rate)))
    else:
        sell_fee = raw_fee
        sell_tax = sell_notional * tax_rate
    return max(0.0, sell_notional - sell_fee - sell_tax)


def compute_tw_trade_cashflows(
    shares: int,
    entry_price: float,
    exit_price: float,
    fee_discount: float = 0.28,
    min_fee_twd: float = 1.0,
    slippage_pct: float = 0.10,
    is_etf_flag: bool = False,
) -> Dict[str, float]:
    """
    精算台股整數股買進總成本、賣出淨拿回現金、真實台幣淨損益與總摩擦成本（含低消、稅、雙邊滑價）。
    滿足會計恆等式：net_pnl_twd == sell_proceeds_twd - buy_cost_twd。
    """
    if shares <= 0 or entry_price <= 0:
        return {
            "buy_cost_twd": 0.0,
            "sell_proceeds_twd": 0.0,
            "net_pnl_twd": 0.0,
            "net_return_pct": 0.0,
            "buy_fee_twd": 0.0,
            "sell_fee_twd": 0.0,
            "sell_tax_twd": 0.0,
            "total_friction_twd": 0.0,
        }

    slip = max(0.0, float(slippage_pct)) / 100.0
    int_round = min_fee_twd > 0

    exec_buy_px = entry_price * (1.0 + slip)
    exec_sell_px = max(0.0, exit_price * (1.0 - slip))

    buy_notional = shares * exec_buy_px
    sell_notional = shares * exec_sell_px

    buy_fee = compute_tw_order_fee(buy_notional, fee_discount, min_fee_twd)
    sell_fee = compute_tw_order_fee(sell_notional, fee_discount, min_fee_twd)
    sell_tax = compute_tw_sell_tax(sell_notional, is_etf_flag, integer_round=int_round)

    buy_cost = buy_notional + buy_fee
    sell_proceeds = max(0.0, sell_notional - sell_fee - sell_tax)
    net_pnl = sell_proceeds - buy_cost
    net_ret_pct = (net_pnl / buy_cost * 100.0) if buy_cost > 0 else 0.0

    gross_pnl = shares * (exit_price - entry_price)
    total_friction = max(0.0, gross_pnl - net_pnl)

    return {
        "buy_cost_twd": buy_cost,
        "sell_proceeds_twd": sell_proceeds,
        "net_pnl_twd": net_pnl,
        "net_return_pct": net_ret_pct,
        "buy_fee_twd": buy_fee,
        "sell_fee_twd": sell_fee,
        "sell_tax_twd": sell_tax,
        "total_friction_twd": total_friction,
    }


def compute_risk_sized_shares(
    account_equity: float,
    available_cash: float,
    entry_price: float,
    stop_price: float,
    risk_per_trade_pct: float = 1.0,
    max_position_pct: float = 25.0,
    fee_discount: float = 0.28,
    min_fee_twd: float = 1.0,
    slippage_pct: float = 0.10,
    is_etf_flag: bool = False,
    sizing_mode: str = "risk",
    free_slots: int = 1,
) -> Tuple[int, float, float]:
    """
    統一回測引擎與盤後掃描器的實盤整數股倉位計算器（含買賣手續費低消、證交稅與滑價）：
    回傳: (買進整數股數 shares, 含買方手續費與滑價總投入成本 buy_cost_twd, 觸及初始停損時之實際台幣虧損風險 actual_risk_twd)
    """
    if entry_price <= 0 or account_equity <= 0 or available_cash <= 0:
        return 0, 0.0, 0.0

    slip = max(0.0, float(slippage_pct)) / 100.0
    fee_rate = 0.001425 * max(0.0, float(fee_discount))
    tax_rate = 0.001 if is_etf_flag else 0.003

    exec_buy_px = entry_price * (1.0 + slip)
    prop_unit_cost = exec_buy_px * (1.0 + fee_rate)
    eff_stop_px = stop_price if (0 < stop_price < entry_price) else (entry_price * 0.93)
    prop_unit_stop = eff_stop_px * (1.0 - slip) * (1.0 - fee_rate - tax_rate)

    cap_twd = available_cash
    if 0 < max_position_pct < 100.0:
        cap_twd = min(cap_twd, account_equity * (max(max_position_pct, 1.0) / 100.0))
    elif max_position_pct >= 100.0:
        cap_twd = min(cap_twd, account_equity)

    # 先扣除可能的最低手續費保底，避免加計 20 元低消後買進總額微幅超出現金上限
    max_affordable_shares = int(max(0.0, cap_twd - max(0.0, min_fee_twd)) // exec_buy_px)
    prop_cap_shares = int(cap_twd // prop_unit_cost)
    cap_shares = min(max_affordable_shares, prop_cap_shares) if min_fee_twd > 0 else prop_cap_shares
    if cap_shares < 1:
        return 0, 0.0, 0.0

    if sizing_mode == "risk":
        # 單股停損距離保底 2.0%，防止極窄停損產生過度集中部位
        per_share_risk = max(prop_unit_cost - prop_unit_stop, prop_unit_cost * 0.02)
        risk_budget_twd = account_equity * (max(risk_per_trade_pct, 0.05) / 100.0)
        raw_shares = int(risk_budget_twd // per_share_risk)
        shares = min(raw_shares, cap_shares)
        # 若啟用 20 元低消導致小額單加上雙邊低消後超出風險預算，微調縮減股數以嚴守風險上限
        if shares > 1 and min_fee_twd > 1.0 and risk_budget_twd > 2.5 * min_fee_twd:
            stop_cf = compute_tw_trade_cashflows(
                shares, entry_price, eff_stop_px, fee_discount, min_fee_twd, slippage_pct, is_etf_flag
            )
            stop_loss_twd = max(0.0, -stop_cf["net_pnl_twd"])
            if stop_loss_twd > risk_budget_twd + 1.0:
                excess = stop_loss_twd - risk_budget_twd
                trim = int(math.ceil(excess / per_share_risk))
                shares = max(1, shares - trim)
    else:
        slots = max(1, int(free_slots))
        target_twd = min(available_cash / slots, cap_twd)
        shares_a = int(max(0.0, target_twd - max(0.0, min_fee_twd)) // exec_buy_px)
        shares_b = int(target_twd // prop_unit_cost)
        shares = min(shares_a, shares_b) if min_fee_twd > 0 else shares_b

    if shares < 1:
        return 0, 0.0, 0.0

    stop_cf_final = compute_tw_trade_cashflows(
        shares, entry_price, eff_stop_px, fee_discount, min_fee_twd, slippage_pct, is_etf_flag
    )
    buy_cost = stop_cf_final["buy_cost_twd"]
    if buy_cost > available_cash + 1e-6:
        while shares > 0 and buy_cost > available_cash + 1e-6:
            shares -= 1
            stop_cf_final = compute_tw_trade_cashflows(
                shares, entry_price, eff_stop_px, fee_discount, min_fee_twd, slippage_pct, is_etf_flag
            )
            buy_cost = stop_cf_final["buy_cost_twd"]

    if shares < 1:
        return 0, 0.0, 0.0

    actual_risk_twd = max(0.0, -stop_cf_final["net_pnl_twd"])
    return shares, buy_cost, actual_risk_twd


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


def _compute_equity_path_stats(
    equity_df: Optional[pd.DataFrame],
    initial_capital: float,
) -> Dict[str, Any]:
    """從逐日淨值曲線計算 Sharpe Ratio、曝險調整後 Active Sharpe 與最長水下未創新高交易日數 (Underwater Days)。"""
    if equity_df is None or equity_df.empty or "equity" not in equity_df.columns:
        return {
            "sharpe_ratio": 0.0,
            "active_sharpe_ratio": 0.0,
            "max_underwater_days": 0,
        }

    eq_arr = pd.to_numeric(equity_df["equity"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(eq_arr) < 2:
        return {
            "sharpe_ratio": 0.0,
            "active_sharpe_ratio": 0.0,
            "max_underwater_days": 0,
        }

    base_cap = initial_capital if initial_capital > 0 else float(eq_arr[0])
    full_path = np.concatenate(([base_cap], eq_arr))
    prev_eq = full_path[:-1]
    valid_mask = prev_eq > 0
    daily_rets = np.zeros(len(eq_arr), dtype=float)
    daily_rets[valid_mask] = (full_path[1:][valid_mask] - prev_eq[valid_mask]) / prev_eq[valid_mask]

    std_all = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 2 else 0.0
    sharpe_all = (float(np.mean(daily_rets)) / std_all * math.sqrt(252.0)) if std_all > 1e-12 else 0.0

    # 曝險調整後 Sharpe：僅統計實際有部位曝險之交易日，避免長期空手現金稀釋波動與報酬意義
    active_sharpe = sharpe_all
    if "exposure_pct" in equity_df.columns and len(equity_df) == len(daily_rets):
        exp_arr = pd.to_numeric(equity_df["exposure_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        # 當日或前一日有持倉變動之活躍日
        prev_exp = np.concatenate(([0.0], exp_arr[:-1]))
        act_mask = (exp_arr > 0.01) | (prev_exp > 0.01)
        act_rets = daily_rets[act_mask]
        if len(act_rets) > 5:
            std_act = float(np.std(act_rets, ddof=1))
            active_sharpe = (float(np.mean(act_rets)) / std_act * math.sqrt(252.0)) if std_act > 1e-12 else 0.0

    # 計算最長水下時間（從前波淨值最高峰跌落至重新創高之間的最長連續交易日數）
    peak = base_cap
    cur_uw = 0
    max_uw = 0
    for v in eq_arr:
        if v >= peak - 1e-6:
            peak = v
            cur_uw = 0
        else:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw

    return {
        "sharpe_ratio": round(sharpe_all, 2),
        "active_sharpe_ratio": round(active_sharpe, 2),
        "max_underwater_days": int(max_uw),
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

    calmar_ratio = (
        round(cagr_pct / abs(mdd_pct), 2)
        if abs(mdd_pct) >= 0.05
        else (99.99 if cagr_pct > 0 else 0.0)
    )
    path_stats = _compute_equity_path_stats(equity_df, initial_capital)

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
            "pct_profit_factor": 0.0,
            "expectancy_pct": 0.0,
            "portfolio_expectancy_pct": 0.0,
            "expectancy_twd": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "avg_hold_days": 0.0,
            "total_return_pct": round(total_return_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "mdd_pct": round(mdd_pct, 2),
            "calmar_ratio": calmar_ratio,
            **path_stats,
            "max_consecutive_losses": 0,
            "worst_trade_impact_pct": 0.0,
            "total_friction_twd": 0.0,
            "final_equity": round(final_equity, 0),
            "low_sample": True,
            **bm_stats,
            "excess_return_pct": excess_ret,
        }

    rets = np.array([t.net_return_pct for t in trades], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]

    gross_profit_pct = float(np.sum(wins)) if len(wins) > 0 else 0.0
    gross_loss_pct = float(np.abs(np.sum(losses))) if len(losses) > 0 else 0.0
    pct_pf = (
        (gross_profit_pct / gross_loss_pct)
        if gross_loss_pct > 0
        else (99.99 if gross_profit_pct > 0 else 0.0)
    )

    # 真實台幣金額賺賠比 (Dollar Profit Factor)：考量不同停損寬度之實際倉位金額與最低手續費低消
    has_dollar_pnl = any(abs(t.net_pnl_twd) > 1e-6 for t in trades)
    if has_dollar_pnl:
        pnls = np.array([t.net_pnl_twd for t in trades], dtype=float)
        win_twd = pnls[pnls > 0]
        loss_twd = pnls[pnls <= 0]
        win_rate = len(win_twd) / n_trades * 100.0
        gp_twd = float(np.sum(win_twd)) if len(win_twd) > 0 else 0.0
        gl_twd = float(np.abs(np.sum(loss_twd))) if len(loss_twd) > 0 else 0.0
        dollar_pf = (gp_twd / gl_twd) if gl_twd > 0 else (99.99 if gp_twd > 0 else 0.0)
        expectancy_twd = float(np.mean(pnls))
        impacts = np.array([t.equity_impact_pct for t in trades], dtype=float)
        port_exp_pct = float(np.mean(impacts))
        worst_impact_pct = float(np.min(impacts)) if len(impacts) > 0 else 0.0
        tot_friction = float(np.sum([t.total_friction_twd for t in trades]))
        outcome_flags = [t.net_pnl_twd <= 0 for t in sorted(trades, key=lambda x: (x.exit_date, x.entry_date))]
    else:
        win_rate = len(wins) / n_trades * 100.0
        dollar_pf = pct_pf
        expectancy_twd = 0.0
        port_exp_pct = float(np.mean(rets))
        worst_impact_pct = float(np.min(rets)) if len(rets) > 0 else 0.0
        tot_friction = 0.0
        outcome_flags = [t.net_return_pct <= 0 for t in sorted(trades, key=lambda x: (x.exit_date, x.entry_date))]

    max_loss_streak = 0
    cur_streak = 0
    for is_loss in outcome_flags:
        if is_loss:
            cur_streak += 1
            if cur_streak > max_loss_streak:
                max_loss_streak = cur_streak
        else:
            cur_streak = 0

    return {
        "total_trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(dollar_pf, 2),
        "pct_profit_factor": round(pct_pf, 2),
        "expectancy_pct": round(float(np.mean(rets)), 2),
        "portfolio_expectancy_pct": round(port_exp_pct, 3),
        "expectancy_twd": round(expectancy_twd, 0),
        "avg_win_pct": round(float(np.mean(wins)) if len(wins) > 0 else 0.0, 2),
        "avg_loss_pct": round(float(np.mean(losses)) if len(losses) > 0 else 0.0, 2),
        "avg_hold_days": round(float(np.mean([t.hold_days for t in trades])), 1),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "calmar_ratio": calmar_ratio,
        **path_stats,
        "max_consecutive_losses": int(max_loss_streak),
        "worst_trade_impact_pct": round(worst_impact_pct, 2),
        "total_friction_twd": round(tot_friction, 0),
        "final_equity": round(final_equity, 0),
        "low_sample": n_trades < MIN_RELIABLE_SAMPLE_SIZE,
        **bm_stats,
        "excess_return_pct": excess_ret,
    }


def compute_annual_breakdown(
    trades: List[TradeRecord],
    equity_df: pd.DataFrame,
    initial_capital: float,
    bm_col_label: str = "0050報酬(%)",
) -> pd.DataFrame:
    """
    從連續不中斷的資金曲線計算逐年績效拆解表（零冷啟動空窗、不強行切斷跨年波段持倉）：
    - 嚴格滿足年度複利守恆：∏(1 + 年度策略報酬) = (1 + 全區間總報酬)。
    - 明確區分兩種回撤定義（避免解讀混淆）：
      1. 「年內獨立MDD(%)」：僅衡量該曆年內（以前一年底收盤淨值為起點）從年內高點回落的最深幅度。
      2. 「跨年峰值DD(%)」：該曆年內相對「歷史全期最高峰（含跨年前高）」所處的水下最深回撤幅度。
    """
    if equity_df is None or equity_df.empty or "date" not in equity_df.columns:
        return pd.DataFrame()

    df_eq = equity_df.copy()
    df_eq["year"] = df_eq["date"].astype(str).str[:4]
    has_bm = "benchmark_equity" in df_eq.columns
    has_exp = "exposure_pct" in df_eq.columns

    trades_by_year: Dict[str, List[TradeRecord]] = {}
    for tr in trades:
        yr_k = str(tr.entry_date)[:4]
        trades_by_year.setdefault(yr_k, []).append(tr)

    prev_eq = float(initial_capital) if initial_capital > 0 else float(df_eq["equity"].iloc[0])
    prev_bm = float(df_eq["benchmark_equity"].iloc[0]) if has_bm else 1.0
    global_peak = prev_eq

    rows: List[Dict[str, Any]] = []
    for yr, grp in df_eq.groupby("year", sort=True):
        eq_vals = pd.to_numeric(grp["equity"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(eq_vals) == 0:
            continue
        end_eq = float(eq_vals[-1])
        yr_ret = ((end_eq - prev_eq) / prev_eq * 100.0) if prev_eq > 0 else 0.0

        # 1. 年內獨立 MDD（以前一年底淨值 prev_eq 為基準起點，衡量純該年度內的高低落差）
        intra_track = np.concatenate(([prev_eq], eq_vals))
        intra_peak = np.maximum.accumulate(intra_track)
        intra_mdd = float(((intra_track - intra_peak) / intra_peak * 100.0).min())

        # 2. 跨年歷史峰值回撤（衡量該年水下最深點，全區間極值與組合總 MDD 100% 對齊）
        global_dds = []
        for v in eq_vals:
            if v > global_peak:
                global_peak = v
            global_dds.append((v - global_peak) / global_peak * 100.0 if global_peak > 0 else 0.0)
        global_yr_dd = float(min(global_dds)) if global_dds else 0.0

        bm_ret = 0.0
        if has_bm:
            bm_vals = pd.to_numeric(grp["benchmark_equity"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(bm_vals) > 0 and prev_bm > 0:
                end_bm = float(bm_vals[-1])
                bm_ret = (end_bm - prev_bm) / prev_bm * 100.0
                prev_bm = end_bm

        yr_trades = trades_by_year.get(str(yr), [])
        n_tr = len(yr_trades)
        if n_tr > 0:
            has_dlr = any(abs(t.net_pnl_twd) > 1e-6 for t in yr_trades)
            if has_dlr:
                wins_n = sum(1 for t in yr_trades if t.net_pnl_twd > 0)
                gp = sum(t.net_pnl_twd for t in yr_trades if t.net_pnl_twd > 0)
                gl = abs(sum(t.net_pnl_twd for t in yr_trades if t.net_pnl_twd <= 0))
            else:
                wins_n = sum(1 for t in yr_trades if t.net_return_pct > 0)
                gp = sum(t.net_return_pct for t in yr_trades if t.net_return_pct > 0)
                gl = abs(sum(t.net_return_pct for t in yr_trades if t.net_return_pct <= 0))
            wr = round(wins_n / n_tr * 100.0, 1)
            pf_yr = round(gp / gl, 2) if gl > 0 else (99.99 if gp > 0 else 0.0)
        else:
            wr = 0.0
            pf_yr = 0.0

        avg_exp = (
            round(float(pd.to_numeric(grp["exposure_pct"], errors="coerce").fillna(0.0).mean()), 1)
            if has_exp
            else 0.0
        )

        row_item: Dict[str, Any] = {
            "年度": str(yr),
            "策略報酬(%)": round(yr_ret, 1),
        }
        if has_bm:
            row_item[bm_col_label] = round(bm_ret, 1)
            row_item["超額(%)"] = round(yr_ret - bm_ret, 1)
        row_item["年內獨立MDD(%)"] = round(intra_mdd, 1)
        row_item["跨年峰值DD(%)"] = round(global_yr_dd, 1)
        row_item["新進筆數"] = n_tr
        row_item["勝率(%)"] = wr
        row_item["Dollar PF"] = pf_yr
        if has_exp:
            row_item["平均水位(%)"] = avg_exp
        row_item["期末淨值"] = int(round(end_eq))
        rows.append(row_item)

        prev_eq = end_eq

    return pd.DataFrame(rows)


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
    market_ret60_map: Optional[Dict[str, float]] = None,
    compute_equity: bool = True,
    precomputed_base_ind: Optional[pd.DataFrame] = None,
    eval_start_date: Optional[str] = None,
) -> Dict:
    """
    對單一檔台股執行指定純做多策略（順勢突破 或 W底突破）回測。
    若傳入 eval_start_date（搭配含 200 日預暖機之 df），所有技術指標（MA60/RS60/箱型/W底）將於完整 df 上完成因果暖機，
    並僅允許 signal_date >= eval_start_date 之訊號進場與計入資金曲線，徹底消滅回測期初冷啟動空手失真。
    """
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
        ind_df = compute_trend_indicators(df, t_cfg, base_ind=precomputed_base_ind)
        exit_channel_arr = ind_df["exit_channel"].to_numpy(dtype=float)
        atr_arr = ind_df["atr14"].to_numpy(dtype=float)
        triggered_trend, near_trend = detect_trend_breakouts(
            df,
            t_cfg,
            market_ret60_map=market_ret60_map,
            precomputed_ind=ind_df,
        )

        for sig in triggered_trend:
            sig_idx = sig.signal_idx
            if eval_start_date and str(sig.signal_date) < eval_start_date:
                continue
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

            highest_close = max(raw_entry, float(closes[entry_idx]))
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
            if eval_start_date and str(sig_d) < eval_start_date:
                continue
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
            highest_close = max(raw_entry, float(closes[entry_idx]))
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

    if not compute_equity:
        empty_eq = pd.DataFrame()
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
            "equity_df": empty_eq,
            "metrics": {},
            "split_metrics": {},
        }

    # 計算逐日淨值與回撤曲線（若設定 eval_start_date 則僅在正式評估區間內計入淨值與買進持有基準）
    eval_start_idx = 0
    if eval_start_date:
        ge_indices = np.where(dates >= str(eval_start_date))[0]
        if len(ge_indices) == 0:
            empty_eq = pd.DataFrame()
            return {
                "code": clean_code,
                "name": name,
                "strategy_type": bt_config.strategy_type,
                "trades": [],
                "patterns": triggered_w,
                "forming_patterns": forming_w,
                "trend_signals": triggered_trend,
                "near_trend_signal": near_trend,
                "indicator_df": ind_df,
                "pending_latest_signals": pending_latest_signals,
                "skipped_limit_up": skipped_limit_up,
                "skipped_chase": skipped_chase,
                "skipped_bear_market": skipped_bear_market,
                "equity_df": empty_eq,
                "annual_df": pd.DataFrame(),
                "metrics": _compute_summary_metrics([], empty_eq, bt_config.initial_capital),
                "split_metrics": compute_period_split_metrics(
                    [], empty_eq, bt_config.initial_capital, split_date=oos_split_date
                ),
            }
        eval_start_idx = int(ge_indices[0])

    n_eval = n - eval_start_idx
    equity = np.full(n_eval, bt_config.initial_capital, dtype=float)
    cash = bt_config.initial_capital
    pos_frac = min(max(bt_config.position_pct / 100.0, 0.01), 1.0)
    etf_flag = is_etf(clean_code)

    trade_map = {tr.entry_idx: idx_t for idx_t, tr in enumerate(trades) if tr.entry_idx >= eval_start_idx}
    active_tr_pos: Optional[int] = None
    active_shares: int = 0
    allocated_capital = 0.0
    unit_entry_cost = 1.0

    for rel_i in range(n_eval):
        i = eval_start_idx + rel_i
        if active_tr_pos is None and i in trade_map:
            t_pos = trade_map[i]
            cur_tr = trades[t_pos]
            budget_twd = cash * pos_frac
            exec_buy_px = cur_tr.entry_price * (1.0 + slip)
            cand_shares = int(max(0.0, budget_twd - max(0.0, bt_config.min_fee_twd)) // exec_buy_px) if exec_buy_px > 0 else 0
            if cand_shares >= 1:
                cf = compute_tw_trade_cashflows(
                    cand_shares,
                    cur_tr.entry_price,
                    cur_tr.exit_price,
                    fee_discount=bt_config.fee_discount,
                    min_fee_twd=bt_config.min_fee_twd,
                    slippage_pct=bt_config.slippage_pct,
                    is_etf_flag=etf_flag,
                )
                while cand_shares > 1 and cf["buy_cost_twd"] > cash + 1e-6:
                    cand_shares -= 1
                    cf = compute_tw_trade_cashflows(
                        cand_shares,
                        cur_tr.entry_price,
                        cur_tr.exit_price,
                        fee_discount=bt_config.fee_discount,
                        min_fee_twd=bt_config.min_fee_twd,
                        slippage_pct=bt_config.slippage_pct,
                        is_etf_flag=etf_flag,
                    )
                if cf["buy_cost_twd"] <= cash + 1e-6:
                    active_shares = cand_shares
                    allocated_capital = cf["buy_cost_twd"]
                    eq_before = max(cash, 1.0)
                    cash -= allocated_capital
                    trades[t_pos] = replace(
                        cur_tr,
                        shares=cand_shares,
                        alloc_capital=round(allocated_capital, 0),
                        alloc_pct=round(allocated_capital / eq_before * 100.0, 1),
                        net_return_pct=round(cf["net_return_pct"], 2),
                        net_pnl_twd=round(cf["net_pnl_twd"], 0),
                        total_friction_twd=round(cf["total_friction_twd"], 0),
                        equity_impact_pct=round(cf["net_pnl_twd"] / eq_before * 100.0, 2),
                    )
                    active_tr_pos = t_pos
                else:
                    active_shares = 0
            if active_tr_pos is None:
                # 極小資金測試向下相容比例模式
                active_tr_pos = t_pos
                active_shares = 0
                allocated_capital = budget_twd
                cash -= allocated_capital
                unit_entry_cost = exec_buy_px * (1.0 + buy_fee_rate)

        if active_tr_pos is not None:
            active_tr = trades[active_tr_pos]
            if i == active_tr.exit_idx:
                if active_shares >= 1:
                    settled_value = allocated_capital + active_tr.net_pnl_twd
                else:
                    settled_value = allocated_capital * (1.0 + active_tr.net_return_pct / 100.0)
                if not active_tr.is_open:
                    cash += settled_value
                    equity[rel_i] = cash
                    active_tr_pos = None
                    active_shares = 0
                    allocated_capital = 0.0
                else:
                    equity[rel_i] = cash + settled_value
            else:
                if active_shares >= 1:
                    mtm_cf = compute_tw_trade_cashflows(
                        active_shares,
                        active_tr.entry_price,
                        float(closes[i]),
                        fee_discount=bt_config.fee_discount,
                        min_fee_twd=bt_config.min_fee_twd,
                        slippage_pct=bt_config.slippage_pct,
                        is_etf_flag=etf_flag,
                    )
                    equity[rel_i] = cash + mtm_cf["sell_proceeds_twd"]
                else:
                    mtm_sell = closes[i] * (1.0 - slip) * (1.0 - sell_fee_rate - tax_rate)
                    mtm_value = allocated_capital * (mtm_sell / unit_entry_cost)
                    equity[rel_i] = cash + mtm_value
        else:
            equity[rel_i] = cash

    dates_eval = dates[eval_start_idx:]
    closes_eval = closes[eval_start_idx:]
    running_peak = np.maximum.accumulate(equity)
    drawdown_pct = (equity - running_peak) / running_peak * 100.0
    benchmark_equity = bt_config.initial_capital * (closes_eval / closes_eval[0])

    equity_df = pd.DataFrame(
        {
            "date": dates_eval,
            "equity": np.round(equity, 0),
            "drawdown_pct": np.round(drawdown_pct, 2),
            "benchmark_equity": np.round(benchmark_equity, 0),
        }
    )

    metrics = _compute_summary_metrics(trades, equity_df, bt_config.initial_capital)
    split_metrics = compute_period_split_metrics(
        trades, equity_df, bt_config.initial_capital, split_date=oos_split_date
    )
    annual_df = compute_annual_breakdown(
        trades, equity_df, bt_config.initial_capital, bm_col_label=f"{clean_code} B&H(%)"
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
        "annual_df": annual_df,
        "metrics": metrics,
        "split_metrics": split_metrics,
    }


def trades_to_dataframe(trades: List[TradeRecord], compact_mobile: bool = False) -> pd.DataFrame:
    """將交易紀錄轉為 DataFrame；compact_mobile=True 時精簡欄位讓手機螢幕不需左右狂滑。"""
    if not trades:
        return pd.DataFrame()

    has_sizing = any(t.shares > 0 for t in trades)
    has_pnl = any(abs(t.net_pnl_twd) > 1e-6 for t in trades)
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
            if has_pnl:
                row_c["淨損益(元)"] = f"{int(round(t.net_pnl_twd)):+,}"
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
            if has_pnl:
                row["淨損益(TWD)"] = int(round(t.net_pnl_twd))
                row["摩擦稅費滑價(TWD)"] = int(round(t.total_friction_twd))
                row["對總淨值貢獻(%)"] = t.equity_impact_pct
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
    market_ret60_map: Optional[Dict[str, float]] = None,
    include_per_stock_table: bool = True,
    precomputed_base_map: Optional[Dict[str, pd.DataFrame]] = None,
    precomputed_close_lookup: Optional[Dict[str, Dict[str, float]]] = None,
    precomputed_sorted_dates: Optional[List[str]] = None,
    eval_start_date: Optional[str] = None,
    precomputed_all_trades: Optional[List[TradeRecord]] = None,
) -> Dict:
    """
    多檔股票池實盤級組合回測：
    - 支援 eval_start_date 預暖機無空窗回測（技術指標先以回測前 200 日暖機，僅於 eval_start_date 起進場與計價）。
    - 支援真實台股最低手續費低消（1 元零股優惠 / 20 元一般低消）、證交稅與單邊滑價之台幣現金流精算與 Dollar PF。
    - 支援「固定風險反推股數」與「等權空位」、「最多同時持倉 N 檔」、「單檔最高倉位 %」與「同產業集中度上限」。
    """
    all_trades: List[TradeRecord] = []
    per_stock_rows = []
    all_dates_set = set()

    if precomputed_all_trades is not None:
        all_trades = [
            tr
            for tr in precomputed_all_trades
            if (not eval_start_date or str(tr.signal_date) >= eval_start_date)
        ]
        if precomputed_sorted_dates is None:
            for df in stock_dfs.values():
                if df is not None and not df.empty:
                    all_dates_set.update(df["date"].astype(str).tolist())
    else:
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
                market_ret60_map=market_ret60_map,
                compute_equity=include_per_stock_table,
                precomputed_base_ind=(
                    precomputed_base_map.get(code) if precomputed_base_map is not None else None
                ),
                eval_start_date=eval_start_date,
            )
            st_trades: List[TradeRecord] = res["trades"]
            all_trades.extend(st_trades)
            if precomputed_sorted_dates is None:
                all_dates_set.update(df["date"].astype(str).tolist())

            if include_per_stock_table:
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
                        "賺賠比(Dollar PF)": m["profit_factor"],
                        "均持天數": m["avg_hold_days"],
                    }
                )

        # 同一進場日若有多檔訊號，優先挑選「量比最強、箱幅最緊密、RS領先」的標的，不再依股票代碼數字順序盲挑
        all_trades.sort(key=lambda x: (x.entry_date, -x.priority_score(), x.code))

    raw_sorted_dates = (
        precomputed_sorted_dates if precomputed_sorted_dates is not None else sorted(all_dates_set)
    )
    sorted_dates = (
        [d for d in raw_sorted_dates if str(d) >= eval_start_date]
        if eval_start_date
        else list(raw_sorted_dates)
    )

    empty_sizing_summary = {
        "sizing_mode": sizing_mode,
        "risk_per_trade_pct": risk_per_trade_pct,
        "max_position_pct": max_position_pct,
        "max_per_sector": max_per_sector,
        "min_fee_twd": bt_config.min_fee_twd,
        "slippage_pct": bt_config.slippage_pct,
        "avg_exposure_pct": 0.0,
        "avg_alloc_pct": 0.0,
        "avg_alloc_twd": 0.0,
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
            "annual_df": pd.DataFrame(),
            "benchmark_label": benchmark_label,
            "all_sample_metrics": _compute_summary_metrics([], empty_eq, bt_config.initial_capital),
            "portfolio_metrics": _compute_summary_metrics([], empty_eq, bt_config.initial_capital),
            "split_metrics": empty_split,
            "all_sample_split_metrics": empty_split,
            "sizing_summary": empty_sizing_summary,
        }

    if precomputed_close_lookup is not None:
        close_lookup = precomputed_close_lookup
    else:
        close_lookup = {}
        for code, df in stock_dfs.items():
            if df is not None and not df.empty:
                c_clean = normalize_code(code)
                close_lookup[c_clean] = dict(zip(df["date"].astype(str), df["close"].astype(float)))

    entries_by_date: Dict[str, List[TradeRecord]] = {}
    for tr in all_trades:
        if not eval_start_date or str(tr.entry_date) >= eval_start_date:
            entries_by_date.setdefault(tr.entry_date, []).append(tr)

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
                cash += slot["sell_proceeds"]
            else:
                remaining_slots.append(slot)
        active_slots = remaining_slots

        if cur_date in entries_by_date:
            # 以開盤前已知之昨日收盤淨清算市值估算當下總淨值（零盤中未來函數）
            prior_open_val = 0.0
            for s in active_slots:
                prior_open_val += _fast_mtm_sell_proceeds(
                    s["shares"],
                    s["last_close"],
                    bt_config.fee_discount,
                    bt_config.min_fee_twd,
                    bt_config.slippage_pct,
                    s["is_etf"],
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

                etf_flag = is_etf(tr.code)
                stop_px = tr.initial_stop_price if tr.initial_stop_price > 0 else tr.entry_price * 0.93
                shares, alloc, actual_risk_twd = compute_risk_sized_shares(
                    account_equity=cur_equity,
                    available_cash=cash,
                    entry_price=tr.entry_price,
                    stop_price=stop_px,
                    risk_per_trade_pct=risk_per_trade_pct,
                    max_position_pct=max_position_pct,
                    fee_discount=bt_config.fee_discount,
                    min_fee_twd=bt_config.min_fee_twd,
                    slippage_pct=bt_config.slippage_pct,
                    is_etf_flag=etf_flag,
                    sizing_mode=sizing_mode,
                    free_slots=max_slots - len(active_slots),
                )

                if shares < 1 or alloc < min_order_twd or alloc > cash + 1e-6:
                    skipped_cash += 1
                    continue

                trade_cf = compute_tw_trade_cashflows(
                    shares=shares,
                    entry_price=tr.entry_price,
                    exit_price=tr.exit_price,
                    fee_discount=bt_config.fee_discount,
                    min_fee_twd=bt_config.min_fee_twd,
                    slippage_pct=bt_config.slippage_pct,
                    is_etf_flag=etf_flag,
                )
                alloc = trade_cf["buy_cost_twd"]
                if alloc > cash + 1e-6:
                    skipped_cash += 1
                    continue

                actual_risk_pct = round(actual_risk_twd / cur_equity * 100.0, 2)
                actual_alloc_pct = round(alloc / cur_equity * 100.0, 1)
                net_pnl_twd = trade_cf["net_pnl_twd"]
                eq_impact_pct = round(net_pnl_twd / cur_equity * 100.0, 2)

                sized_tr = replace(
                    tr,
                    shares=shares,
                    alloc_capital=round(alloc, 0),
                    alloc_pct=actual_alloc_pct,
                    risk_budget_pct=actual_risk_pct,
                    sector=sec,
                    net_return_pct=round(trade_cf["net_return_pct"], 2),
                    net_pnl_twd=round(net_pnl_twd, 0),
                    total_friction_twd=round(trade_cf["total_friction_twd"], 0),
                    equity_impact_pct=eq_impact_pct,
                )

                cash -= alloc
                active_slots.append(
                    {
                        "trade": sized_tr,
                        "shares": shares,
                        "alloc": alloc,
                        "sell_proceeds": trade_cf["sell_proceeds_twd"],
                        "last_close": sized_tr.entry_price,
                        "sector": sec,
                        "is_etf": etf_flag,
                    }
                )
                executed_portfolio_trades.append(sized_tr)

        open_val = 0.0
        raw_mkt_val = 0.0
        for slot in active_slots:
            tr = slot["trade"]
            c_map = close_lookup.get(tr.code, {})
            if cur_date in c_map:
                slot["last_close"] = c_map[cur_date]
            raw_mkt_val += slot["shares"] * slot["last_close"]
            if cur_date == tr.exit_date and tr.is_open:
                open_val += slot["sell_proceeds"]
            else:
                open_val += _fast_mtm_sell_proceeds(
                    slot["shares"],
                    slot["last_close"],
                    bt_config.fee_discount,
                    bt_config.min_fee_twd,
                    bt_config.slippage_pct,
                    slot["is_etf"],
                )

        tot_eq_today = cash + open_val
        equity_series[idx] = tot_eq_today
        exposure_series[idx] = (raw_mkt_val / tot_eq_today * 100.0) if tot_eq_today > 0 else 0.0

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
    bm_short_col = "0050報酬(%)" if "0050" in eff_bm_label else "大盤報酬(%)"
    annual_df = compute_annual_breakdown(
        executed_portfolio_trades,
        equity_df,
        bt_config.initial_capital,
        bm_col_label=bm_short_col,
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
        "min_fee_twd": bt_config.min_fee_twd,
        "slippage_pct": bt_config.slippage_pct,
        "avg_exposure_pct": round(float(np.mean(exposure_series)), 1) if len(exposure_series) > 0 else 0.0,
        "avg_alloc_pct": (
            round(float(np.mean([t.alloc_pct for t in executed_portfolio_trades])), 1)
            if executed_portfolio_trades
            else 0.0
        ),
        "avg_alloc_twd": (
            round(float(np.mean([t.alloc_capital for t in executed_portfolio_trades])), 0)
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
        "annual_df": annual_df,
        "benchmark_label": eff_bm_label,
        "all_sample_metrics": all_sample_metrics,
        "portfolio_metrics": portfolio_metrics,
        "split_metrics": split_metrics,
        "all_sample_split_metrics": all_sample_split_metrics,
        "sizing_summary": sizing_summary,
    }


def _build_5pt_grid(
    center: float,
    step: float,
    lo: float,
    hi: float,
    is_int: bool = False,
) -> List[float]:
    """以當前參數 center 為中心產生 5 個嚴格遞增且不重複的鄰近刻度，確保當前參數必定在網格中。"""
    c = max(lo, min(hi, float(center)))
    start = c - 2.0 * step
    if start < lo:
        start = lo
    if start + 4.0 * step > hi:
        start = max(lo, hi - 4.0 * step)

    pts = [start + i * step for i in range(5)]
    nearest_idx = int(np.argmin([abs(p - c) for p in pts]))
    pts[nearest_idx] = c

    if is_int:
        c_int = int(round(c))
        step_i = max(1, int(round(step)))
        uniq = sorted({int(round(p)) for p in pts} | {c_int})
        cur_r = uniq[-1] + step_i
        while len(uniq) < 5 and cur_r <= int(round(hi)):
            uniq.append(cur_r)
            cur_r += step_i
        cur_l = uniq[0] - step_i
        while len(uniq) < 5 and cur_l >= int(round(lo)):
            uniq.insert(0, cur_l)
            cur_l -= step_i
        return [float(x) for x in uniq[:5]]

    c_r = round(c, 2)
    uniq_f = sorted({round(p, 2) for p in pts} | {c_r})
    return uniq_f[:5]


def run_parameter_heatmap(
    stock_dfs: Dict[str, pd.DataFrame],
    w_config: WBottomConfig,
    bt_config: BacktestConfig,
    trend_config: Optional[TrendBreakoutConfig] = None,
    axis_preset: str = "entry_x_exit",  # "entry_x_exit" | "box_x_vol" | "w_depth_x_target"
    max_positions: int = 5,
    market_bull_map: Optional[Dict[str, bool]] = None,
    market_ret60_map: Optional[Dict[str, float]] = None,
    benchmark_df: Optional[pd.DataFrame] = None,
    oos_split_date: str = DEFAULT_OOS_SPLIT_DATE,
    sizing_mode: str = "risk",
    risk_per_trade_pct: float = 1.0,
    max_position_pct: float = 25.0,
    max_per_sector: int = 2,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    eval_start_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    計算 5x5 二維鄰近參數穩健度熱力圖（預設檢驗樣本外 OOS 是否為穩健高原或單點過擬合孤峰）。
    所有網格皆以完全相同的組合風險倉位與產業上限口徑回測。
    """
    t_base = trend_config or TrendBreakoutConfig()

    if bt_config.strategy_type == "w_bottom" or axis_preset == "w_depth_x_target":
        eff_preset = "w_depth_x_target"
        row_label = "頸線最小深度 (%)"
        row_vals = _build_5pt_grid(w_config.min_depth_pct, 2.0, 4.0, 20.0, is_int=False)
        active_r_val = round(float(w_config.min_depth_pct), 2)
        col_label = "等幅停利倍數 (x)"
        col_vals = _build_5pt_grid(bt_config.target_multiplier, 0.25, 0.8, 2.5, is_int=False)
        active_c_val = round(float(bt_config.target_multiplier), 2)
    elif axis_preset == "box_x_vol":
        eff_preset = "box_x_vol"
        if t_base.box_height_mode == "atr":
            row_label = "箱高上限 (×ATR14)"
            row_vals = _build_5pt_grid(t_base.max_box_atr, 0.75, 4.0, 11.0, is_int=False)
            active_r_val = round(float(t_base.max_box_atr), 2)
        else:
            row_label = "箱型最大振幅 (%)"
            row_vals = _build_5pt_grid(t_base.max_box_height_pct, 3.0, 8.0, 35.0, is_int=False)
            active_r_val = round(float(t_base.max_box_height_pct), 2)
        col_label = "突破量能倍數 (x)"
        col_vals = _build_5pt_grid(t_base.vol_multiplier, 0.25, 1.0, 3.0, is_int=False)
        active_c_val = round(float(t_base.vol_multiplier), 2)
    else:
        eff_preset = "entry_x_exit"
        row_label = "箱型整理天數 (日)"
        row_vals = _build_5pt_grid(t_base.entry_lookback, 10.0, 10.0, 70.0, is_int=True)
        active_r_val = float(int(t_base.entry_lookback))
        if bt_config.main_exit_mode == "atr_trail":
            col_label = "ATR 吊燈停利 (×ATR)"
            col_vals = _build_5pt_grid(bt_config.atr_trail_multiplier, 0.5, 2.0, 5.0, is_int=False)
            active_c_val = round(float(bt_config.atr_trail_multiplier), 2)
        else:
            col_label = "跌破通道出場 (日)"
            col_vals = _build_5pt_grid(t_base.exit_lookback, 5.0, 5.0, 35.0, is_int=True)
            active_c_val = float(int(t_base.exit_lookback))

    active_r_idx = int(np.argmin([abs(v - active_r_val) for v in row_vals]))
    active_c_idx = int(np.argmin([abs(v - active_c_val) for v in col_vals]))

    # 預先計算一次全池共用基礎指標 (ATR14、均線、均量、RS60) 與收盤價快取，避免 25 次重複滾動計算
    shared_base_map: Optional[Dict[str, pd.DataFrame]] = None
    if bt_config.strategy_type == "trend" and eff_preset != "w_depth_x_target":
        shared_base_map = {
            code: compute_trend_indicators(df, t_base)
            for code, df in stock_dfs.items()
            if df is not None and not df.empty
        }

    shared_close_lookup: Dict[str, Dict[str, float]] = {}
    shared_dates_set = set()
    for code, df in stock_dfs.items():
        if df is not None and not df.empty:
            c_clean = normalize_code(code)
            d_list = df["date"].astype(str).tolist()
            shared_dates_set.update(d_list)
            shared_close_lookup[c_clean] = dict(zip(d_list, df["close"].astype(float)))
    shared_sorted_dates = sorted(shared_dates_set)

    total_runs = len(row_vals) * len(col_vals)
    done = 0
    grid: List[List[Dict[str, Any]]] = []

    for r_idx, r_val in enumerate(row_vals):
        row_cells: List[Dict[str, Any]] = []
        for c_idx, c_val in enumerate(col_vals):
            done += 1
            if progress_callback:
                progress_callback(
                    done / max(1, total_runs),
                    f"計算鄰近參數網格 ({done}/{total_runs})...",
                )

            w_sub = w_config
            t_sub = t_base
            bt_sub = bt_config

            if eff_preset == "w_depth_x_target":
                w_sub = replace(w_config, min_depth_pct=float(r_val))
                bt_sub = replace(bt_config, use_target_tp=True, target_multiplier=float(c_val))
            elif eff_preset == "box_x_vol":
                v_mult = float(c_val)
                if t_base.box_height_mode == "atr":
                    t_sub = replace(
                        t_base,
                        max_box_atr=float(r_val),
                        vol_multiplier=v_mult,
                        use_vol_filter=(v_mult > 1.0),
                    )
                else:
                    t_sub = replace(
                        t_base,
                        max_box_height_pct=float(r_val),
                        vol_multiplier=v_mult,
                        use_vol_filter=(v_mult > 1.0),
                    )
            else:
                if bt_config.main_exit_mode == "atr_trail":
                    t_sub = replace(t_base, entry_lookback=int(round(r_val)))
                    bt_sub = replace(bt_config, atr_trail_multiplier=float(c_val))
                else:
                    t_sub = replace(
                        t_base,
                        entry_lookback=int(round(r_val)),
                        exit_lookback=int(round(c_val)),
                    )

            sub_res = run_portfolio_backtest(
                stock_dfs,
                w_sub,
                bt_sub,
                trend_config=t_sub,
                max_positions=max_positions,
                market_bull_map=market_bull_map,
                benchmark_df=benchmark_df,
                oos_split_date=oos_split_date,
                sizing_mode=sizing_mode,
                risk_per_trade_pct=risk_per_trade_pct,
                max_position_pct=max_position_pct,
                max_per_sector=max_per_sector,
                market_ret60_map=market_ret60_map,
                include_per_stock_table=False,
                precomputed_base_map=shared_base_map,
                precomputed_close_lookup=shared_close_lookup,
                precomputed_sorted_dates=shared_sorted_dates,
                eval_start_date=eval_start_date,
            )
            sp = sub_res["split_metrics"]
            row_cells.append(
                {
                    "r_idx": r_idx,
                    "c_idx": c_idx,
                    "r_val": r_val,
                    "c_val": c_val,
                    "is_active": (r_idx == active_r_idx and c_idx == active_c_idx),
                    "oos": sp["oos"],
                    "is": sp["is"],
                    "full": sp["full"],
                }
            )
        grid.append(row_cells)

    # 計算當前參數周邊 3x3 鄰域的高原穩健度診斷（以樣本外 OOS PF >= 1.3 為合格標準）
    neighbors: List[Dict[str, Any]] = []
    all_cells: List[Dict[str, Any]] = []
    for r_idx, row_cells in enumerate(grid):
        for c_idx, cell in enumerate(row_cells):
            all_cells.append(cell)
            if abs(r_idx - active_r_idx) <= 1 and abs(c_idx - active_c_idx) <= 1:
                neighbors.append(cell)

    def _pass_oos(cell_obj: Dict[str, Any]) -> bool:
        o = cell_obj["oos"]
        return bool(o.get("total_trades", 0) > 0 and float(o.get("profit_factor", 0.0)) >= 1.3)

    nb_pass = sum(1 for c in neighbors if _pass_oos(c))
    nb_tot = max(1, len(neighbors))
    grid_pass = sum(1 for c in all_cells if _pass_oos(c))
    grid_pos = sum(1 for c in all_cells if float(c["oos"].get("total_return_pct", 0.0)) > 0)
    low_sample_cnt = sum(
        1 for c in all_cells if int(c["oos"].get("total_trades", 0)) < MIN_RELIABLE_SAMPLE_SIZE
    )
    active_oos_trades = int(grid[active_r_idx][active_c_idx]["oos"].get("total_trades", 0))

    nb_ratio = nb_pass / nb_tot
    if nb_ratio >= 0.75:
        status = "plateau"
    elif nb_ratio >= 0.45:
        status = "moderate"
    else:
        status = "isolated_peak"

    return {
        "axis_preset": eff_preset,
        "row_label": row_label,
        "col_label": col_label,
        "row_vals": row_vals,
        "col_vals": col_vals,
        "active_r_idx": active_r_idx,
        "active_c_idx": active_c_idx,
        "grid": grid,
        "oos_split_date": oos_split_date,
        "min_reliable_sample": MIN_RELIABLE_SAMPLE_SIZE,
        "diagnosis": {
            "status": status,
            "neighbor_pass": nb_pass,
            "neighbor_total": len(neighbors),
            "grid_pass": grid_pass,
            "grid_positive_oos": grid_pos,
            "grid_total": len(all_cells),
            "low_sample_cells": low_sample_cnt,
            "active_oos_trades": active_oos_trades,
        },
    }


def _extract_year_ret(annual_df: pd.DataFrame, target_year: str) -> Optional[float]:
    if annual_df is None or annual_df.empty or "年度" not in annual_df.columns:
        return None
    sub = annual_df[annual_df["年度"].astype(str) == str(target_year)]
    if sub.empty:
        return None
    return float(sub["策略報酬(%)"].iloc[0])


def run_exit_mode_comparison(
    stock_dfs: Dict[str, pd.DataFrame],
    w_config: WBottomConfig,
    bt_config: BacktestConfig,
    trend_config: Optional[TrendBreakoutConfig] = None,
    max_positions: int = 5,
    market_bull_map: Optional[Dict[str, bool]] = None,
    market_ret60_map: Optional[Dict[str, float]] = None,
    benchmark_df: Optional[pd.DataFrame] = None,
    oos_split_date: str = DEFAULT_OOS_SPLIT_DATE,
    sizing_mode: str = "risk",
    risk_per_trade_pct: float = 1.0,
    max_position_pct: float = 25.0,
    max_per_sector: int = 2,
    eval_start_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    針對同一組進場與風控設定，並排對決「M 日低點通道出場（15/20/25日）」與「ATR 吊燈移動停損（3.0/3.5/4.0×ATR）」：
    特別檢視 2022 空頭年、2024 震盪輪動年、OOS 樣本外、Calmar 與最長水下天數。
    """
    t_base = trend_config or TrendBreakoutConfig()
    shared_base_map: Optional[Dict[str, pd.DataFrame]] = None
    if bt_config.strategy_type == "trend":
        shared_base_map = {
            code: compute_trend_indicators(df, t_base)
            for code, df in stock_dfs.items()
            if df is not None and not df.empty
        }

    shared_close_lookup: Dict[str, Dict[str, float]] = {}
    shared_dates_set = set()
    for code, df in stock_dfs.items():
        if df is not None and not df.empty:
            c_clean = normalize_code(code)
            d_list = df["date"].astype(str).tolist()
            shared_dates_set.update(d_list)
            shared_close_lookup[c_clean] = dict(zip(d_list, df["close"].astype(float)))
    shared_sorted_dates = sorted(shared_dates_set)

    variants = [
        ("📉 15日低點通道", replace(t_base, exit_lookback=15), replace(bt_config, main_exit_mode="channel", use_channel_exit=True)),
        ("📉 20日低點通道", replace(t_base, exit_lookback=20), replace(bt_config, main_exit_mode="channel", use_channel_exit=True)),
        ("📉 25日低點通道", replace(t_base, exit_lookback=25), replace(bt_config, main_exit_mode="channel", use_channel_exit=True)),
        ("🕯️ ATR吊燈 3.0×", t_base, replace(bt_config, main_exit_mode="atr_trail", atr_trail_multiplier=3.0)),
        ("🕯️ ATR吊燈 3.5×", t_base, replace(bt_config, main_exit_mode="atr_trail", atr_trail_multiplier=3.5)),
        ("🕯️ ATR吊燈 4.0×", t_base, replace(bt_config, main_exit_mode="atr_trail", atr_trail_multiplier=4.0)),
    ]

    rows: List[Dict[str, Any]] = []
    for label, t_sub, bt_sub in variants:
        is_cur = (
            (bt_config.main_exit_mode == "channel" and bt_sub.main_exit_mode == "channel" and t_base.exit_lookback == t_sub.exit_lookback)
            or (bt_config.main_exit_mode == "atr_trail" and bt_sub.main_exit_mode == "atr_trail" and abs(bt_config.atr_trail_multiplier - bt_sub.atr_trail_multiplier) < 1e-6)
        )
        res = run_portfolio_backtest(
            stock_dfs,
            w_config,
            bt_sub,
            trend_config=t_sub,
            max_positions=max_positions,
            market_bull_map=market_bull_map,
            benchmark_df=benchmark_df,
            oos_split_date=oos_split_date,
            sizing_mode=sizing_mode,
            risk_per_trade_pct=risk_per_trade_pct,
            max_position_pct=max_position_pct,
            max_per_sector=max_per_sector,
            market_ret60_map=market_ret60_map,
            include_per_stock_table=False,
            precomputed_base_map=shared_base_map,
            precomputed_close_lookup=shared_close_lookup,
            precomputed_sorted_dates=shared_sorted_dates,
            eval_start_date=eval_start_date,
        )
        pm = res["portfolio_metrics"]
        oos = res["split_metrics"]["oos"]
        ann = res["annual_df"]
        sz = res["sizing_summary"]
        r22 = _extract_year_ret(ann, "2022")
        r24 = _extract_year_ret(ann, "2024")
        rows.append(
            {
                "波段主出場": f"★ {label}" if is_cur else label,
                "Calmar": pm["calmar_ratio"],
                "年化(%)": pm["cagr_pct"],
                "全期MDD(%)": pm["mdd_pct"],
                "Dollar PF": pm["profit_factor"],
                "勝率(%)": pm["win_rate_pct"],
                "實買筆數": pm["total_trades"],
                "2022空頭(%)": round(r22, 1) if r22 is not None else 0.0,
                "2024震盪(%)": round(r24, 1) if r24 is not None else 0.0,
                "OOS報酬(%)": oos.get("total_return_pct", 0.0),
                "最長水下(日)": pm["max_underwater_days"],
                "平均水位(%)": sz["avg_exposure_pct"],
            }
        )
    return pd.DataFrame(rows)


def run_pre_registered_showdown(
    stock_dfs: Dict[str, pd.DataFrame],
    w_config: WBottomConfig,
    bt_config: BacktestConfig,
    trend_config: Optional[TrendBreakoutConfig] = None,
    market_bull_map: Optional[Dict[str, bool]] = None,
    market_ret60_map: Optional[Dict[str, float]] = None,
    benchmark_df: Optional[pd.DataFrame] = None,
    oos_split_date: str = DEFAULT_OOS_SPLIT_DATE,
    max_position_pct: float = 25.0,
    max_per_sector: int = 2,
    eval_start_date: Optional[str] = None,
    core_42_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> pd.DataFrame:
    """
    執行預註冊 24 組候選參數 × 3 種摩擦成本情境 × 雙選股池存活者偏誤壓力對決：
    - 候選網格：單筆風險 (0.75/1.0/1.25%) × 突破量比 (1.5/1.8x) × 最多持倉 (4/5檔) × 箱型天數 (40/50日) = 24 組。
    - 三種成本情境：
      1. 樂觀情境：最低手續費 1 元 + 單邊滑價 0.10%
      2. 實務情境（主排名基準）：最低手續費 20 元 + 單邊滑價 0.15%
      3. 壓力情境（淘汰檢驗）：最低手續費 20 元 + 單邊滑價 0.20%
    - 預註冊硬性淘汰線（不事後修改標準）：
      1. 實務全期 MDD < -20.0%（回撤逾 20%）
      2. 實務 2022 空頭年報酬 < -8.0%（空頭虧逾 8%）
      3. 實務或壓力情境 Dollar PF < 1.50
      4. 實務平均資金曝險水位 < 35.0%（資金過度閒置）
    - 演算法加速：全池僅需計算 4 組唯一訊號集 (40/50日 × 1.5/1.8x)，其餘 72~96 組倉位與摩擦變體直接複用訊號集秒算！
    """
    t_base = trend_config or TrendBreakoutConfig()
    bt_base = replace(bt_config, strategy_type="trend")

    shared_base_map = {
        code: compute_trend_indicators(df, t_base)
        for code, df in stock_dfs.items()
        if df is not None and not df.empty
    }
    shared_close_lookup: Dict[str, Dict[str, float]] = {}
    shared_dates_set = set()
    for code, df in stock_dfs.items():
        if df is not None and not df.empty:
            c_clean = normalize_code(code)
            d_list = df["date"].astype(str).tolist()
            shared_dates_set.update(d_list)
            shared_close_lookup[c_clean] = dict(zip(d_list, df["close"].astype(float)))
    shared_sorted_dates = sorted(shared_dates_set)

    core_base_map: Optional[Dict[str, pd.DataFrame]] = None
    core_close_lookup: Dict[str, Dict[str, float]] = {}
    core_sorted_dates: List[str] = []
    has_core = bool(core_42_dfs and len(core_42_dfs) >= 10)
    if has_core and core_42_dfs is not None:
        core_base_map = {
            code: compute_trend_indicators(df, t_base)
            for code, df in core_42_dfs.items()
            if df is not None and not df.empty
        }
        c_dates_set = set()
        for code, df in core_42_dfs.items():
            if df is not None and not df.empty:
                c_clean = normalize_code(code)
                d_list = df["date"].astype(str).tolist()
                c_dates_set.update(d_list)
                core_close_lookup[c_clean] = dict(zip(d_list, df["close"].astype(float)))
        core_sorted_dates = sorted(c_dates_set)

    lookbacks = [40, 50]
    vol_mults = [1.5, 1.8]
    risks = [0.75, 1.0, 1.25]
    pos_caps = [4, 5]

    # 預先計算 4 組 (lookback, vol_mult) 的全池原始訊號，大幅節省 18 倍重複掃描時間
    signal_cache_main: Dict[Tuple[int, float], List[TradeRecord]] = {}
    signal_cache_core: Dict[Tuple[int, float], List[TradeRecord]] = {}
    sig_pairs = [(lb, vm) for lb in lookbacks for vm in vol_mults]
    for idx_s, (lb, vm) in enumerate(sig_pairs):
        if progress_callback:
            progress_callback(0.08 + 0.32 * ((idx_s + 1) / len(sig_pairs)), f"產生候選訊號集 ({lb}日/{vm}x)...")
        t_sig = replace(
            t_base,
            entry_lookback=lb,
            vol_multiplier=vm,
            use_vol_filter=(vm > 1.0),
        )
        all_tr_main: List[TradeRecord] = []
        for code, df in stock_dfs.items():
            if df is None or df.empty:
                continue
            r_one = simulate_stock_trades(
                code,
                df,
                w_config,
                bt_base,
                trend_config=t_sig,
                market_bull_map=market_bull_map,
                oos_split_date=oos_split_date,
                market_ret60_map=market_ret60_map,
                compute_equity=False,
                precomputed_base_ind=shared_base_map.get(code),
                eval_start_date=eval_start_date,
            )
            all_tr_main.extend(r_one["trades"])
        all_tr_main.sort(key=lambda x: (x.entry_date, -x.priority_score(), x.code))
        signal_cache_main[(lb, vm)] = all_tr_main

        if has_core and core_42_dfs is not None and core_base_map is not None:
            all_tr_core: List[TradeRecord] = []
            for code, df in core_42_dfs.items():
                if df is None or df.empty:
                    continue
                r_c = simulate_stock_trades(
                    code,
                    df,
                    w_config,
                    bt_base,
                    trend_config=t_sig,
                    market_bull_map=market_bull_map,
                    oos_split_date=oos_split_date,
                    market_ret60_map=market_ret60_map,
                    compute_equity=False,
                    precomputed_base_ind=core_base_map.get(code),
                    eval_start_date=eval_start_date,
                )
                all_tr_core.extend(r_c["trades"])
            all_tr_core.sort(key=lambda x: (x.entry_date, -x.priority_score(), x.code))
            signal_cache_core[(lb, vm)] = all_tr_core

    bt_opt = replace(bt_base, min_fee_twd=1.0, slippage_pct=0.10)
    bt_prac = replace(bt_base, min_fee_twd=20.0, slippage_pct=0.15)
    bt_stress = replace(bt_base, min_fee_twd=20.0, slippage_pct=0.20)

    combos = [
        (lb, vm, rk, mp)
        for lb in lookbacks
        for vm in vol_mults
        for rk in risks
        for mp in pos_caps
    ]
    rows: List[Dict[str, Any]] = []
    tot_c = len(combos)

    for idx_c, (lb, vm, rk, mp) in enumerate(combos):
        if progress_callback:
            progress_callback(0.42 + 0.56 * ((idx_c + 1) / tot_c), f"壓力測試組別 ({idx_c + 1}/{tot_c})...")
        t_sub = replace(t_base, entry_lookback=lb, vol_multiplier=vm, use_vol_filter=(vm > 1.0))
        cached_tr = signal_cache_main[(lb, vm)]

        res_prac = run_portfolio_backtest(
            stock_dfs,
            w_config,
            bt_prac,
            trend_config=t_sub,
            max_positions=mp,
            market_bull_map=market_bull_map,
            benchmark_df=benchmark_df,
            oos_split_date=oos_split_date,
            sizing_mode="risk",
            risk_per_trade_pct=rk,
            max_position_pct=max_position_pct,
            max_per_sector=max_per_sector,
            market_ret60_map=market_ret60_map,
            include_per_stock_table=False,
            precomputed_close_lookup=shared_close_lookup,
            precomputed_sorted_dates=shared_sorted_dates,
            eval_start_date=eval_start_date,
            precomputed_all_trades=cached_tr,
        )
        res_opt = run_portfolio_backtest(
            stock_dfs,
            w_config,
            bt_opt,
            trend_config=t_sub,
            max_positions=mp,
            market_bull_map=market_bull_map,
            benchmark_df=benchmark_df,
            oos_split_date=oos_split_date,
            sizing_mode="risk",
            risk_per_trade_pct=rk,
            max_position_pct=max_position_pct,
            max_per_sector=max_per_sector,
            market_ret60_map=market_ret60_map,
            include_per_stock_table=False,
            precomputed_close_lookup=shared_close_lookup,
            precomputed_sorted_dates=shared_sorted_dates,
            eval_start_date=eval_start_date,
            precomputed_all_trades=cached_tr,
        )
        res_stress = run_portfolio_backtest(
            stock_dfs,
            w_config,
            bt_stress,
            trend_config=t_sub,
            max_positions=mp,
            market_bull_map=market_bull_map,
            benchmark_df=benchmark_df,
            oos_split_date=oos_split_date,
            sizing_mode="risk",
            risk_per_trade_pct=rk,
            max_position_pct=max_position_pct,
            max_per_sector=max_per_sector,
            market_ret60_map=market_ret60_map,
            include_per_stock_table=False,
            precomputed_close_lookup=shared_close_lookup,
            precomputed_sorted_dates=shared_sorted_dates,
            eval_start_date=eval_start_date,
            precomputed_all_trades=cached_tr,
        )

        pm_p = res_prac["portfolio_metrics"]
        pm_o = res_opt["portfolio_metrics"]
        pm_s = res_stress["portfolio_metrics"]
        sz_p = res_prac["sizing_summary"]
        ann_p = res_prac["annual_df"]
        oos_p = res_prac["split_metrics"]["oos"]

        yr_rets = (
            ann_p["策略報酬(%)"].to_numpy(dtype=float)
            if (ann_p is not None and not ann_p.empty)
            else np.array([0.0])
        )
        worst_yr = float(np.min(yr_rets)) if len(yr_rets) > 0 else 0.0
        r_2022 = _extract_year_ret(ann_p, "2022")
        r_2022_val = float(r_2022) if r_2022 is not None else 0.0

        core_cagr = 0.0
        bias_gap = 0.0
        if has_core and core_42_dfs is not None:
            res_core = run_portfolio_backtest(
                core_42_dfs,
                w_config,
                bt_prac,
                trend_config=t_sub,
                max_positions=mp,
                market_bull_map=market_bull_map,
                benchmark_df=benchmark_df,
                oos_split_date=oos_split_date,
                sizing_mode="risk",
                risk_per_trade_pct=rk,
                max_position_pct=max_position_pct,
                max_per_sector=max_per_sector,
                market_ret60_map=market_ret60_map,
                include_per_stock_table=False,
                precomputed_close_lookup=core_close_lookup,
                precomputed_sorted_dates=core_sorted_dates,
                eval_start_date=eval_start_date,
                precomputed_all_trades=signal_cache_core[(lb, vm)],
            )
            core_cagr = float(res_core["portfolio_metrics"]["cagr_pct"])
            bias_gap = round(float(pm_p["cagr_pct"]) - core_cagr, 1)

        fail_reasons: List[str] = []
        if float(pm_p["mdd_pct"]) < -20.0:
            fail_reasons.append("MDD>20%")
        if r_2022_val < -8.0:
            fail_reasons.append("22年虧>8%")
        if float(pm_p["profit_factor"]) < 1.5 or float(pm_s["profit_factor"]) < 1.5:
            fail_reasons.append("PF<1.5")
        if float(sz_p["avg_exposure_pct"]) < 35.0:
            fail_reasons.append("水位<35%")

        passed = len(fail_reasons) == 0
        verdict = "✅ 合格" if passed else ("❌ " + "/".join(fail_reasons))

        row_d: Dict[str, Any] = {
            "_pass": 1 if passed else 0,
            "參數組 (箱型/量比/風險/檔數)": f"{lb}日 / {vm:.1f}x / 風險{rk:g}% / {mp}檔",
            "預註冊檢驗": verdict,
            "實務Calmar": pm_p["calmar_ratio"],
            "實務年化(%)": pm_p["cagr_pct"],
            "實務MDD(%)": pm_p["mdd_pct"],
            "實務Dollar PF": pm_p["profit_factor"],
            "壓力PF(20元+0.2%)": pm_s["profit_factor"],
            "樂觀年化(1元+0.1%)": pm_o["cagr_pct"],
            "平均水位(%)": sz_p["avg_exposure_pct"],
            "均筆金額(元)": int(round(sz_p["avg_alloc_twd"])),
            "2022空頭(%)": round(r_2022_val, 1),
            "最差單年(%)": round(worst_yr, 1),
            "OOS年化(%)": oos_p.get("cagr_pct", 0.0),
            "最長水下(日)": pm_p["max_underwater_days"],
            "最大連虧(筆)": pm_p["max_consecutive_losses"],
        }
        if has_core:
            row_d["42檔年化(%)"] = round(core_cagr, 1)
            row_d["偏誤落差(%)"] = bias_gap
        rows.append(row_d)

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = (
            out_df.sort_values(
                by=["_pass", "實務Calmar", "平均水位(%)"],
                ascending=[False, False, False],
            )
            .drop(columns=["_pass"])
            .reset_index(drop=True)
        )
        out_df.insert(0, "排名", range(1, len(out_df) + 1))
    return out_df
