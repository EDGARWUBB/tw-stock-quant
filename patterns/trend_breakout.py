"""
無未來函數（No Look-ahead Bias）的「順勢突破追蹤（純做多 Long-Only）」策略引擎。

結合經典海龜交易法則（Donchian Channel 唐奇安通道突破）、均線多頭濾網與「當下 20 日均量／成交值」流動性濾網：
- 絕不做空：空頭或弱勢跌破均線的股票自動過濾觀望。
- 當下流動性濾網（防歷史回測買到無量期）：
  突破當下過去 20 日均量 >= min_avg_lots_20d（預設 1,000 張）
  或 過去 20 日平均成交金額 >= min_avg_turnover_m_20d（預設 50 百萬 = 5,000 萬，保留高價千金股）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class TrendBreakoutConfig:
    entry_lookback: int = 40               # 突破過去 N 日最高價進場（網格驗證跨期穩定預設 40 日）
    exit_lookback: int = 20                # 跌破過去 M 日最低價平倉出場（跨期穩定預設 20 日）
    use_ma_filter: bool = True             # 是否啟用季線／長均線多頭濾網
    trend_ma_period: int = 60              # 多頭趨勢均線週期（預設 60 日季線）
    require_ma_alignment: bool = True      # 是否要求 MA20 >= 長均線（多頭排列）
    use_vol_filter: bool = True            # 是否啟用突破量能放大濾網
    vol_ma_period: int = 20                # 均量週期
    vol_multiplier: float = 1.5            # 突破當日量 / 過去20日均量 倍數門檻（預設 1.5x）
    # 真箱型收斂與橫盤度濾網（排除暴衝假箱型與「每天漲1%連漲N天」的單邊斜坡股）
    use_box_tightness_filter: bool = True
    max_box_height_pct: float = 15.0       # (箱頂 - 箱底) / 箱底 上限 (%)，預設 15%
    use_horizontal_filter: bool = True     # 檢查真橫盤（箱頂需提前熟成 + 前後段均價不得為單邊斜坡）
    max_box_drift_ratio: float = 0.60      # 箱內前後 1/3 均價位移佔箱高上限（斜坡股約 0.75~0.95 會被剔除）
    # 當下歷史流動性濾網（排除過去無量冷門期）
    use_liquidity_filter: bool = True
    min_avg_lots_20d: float = 1000.0       # 過去 20 日均量門檻（張，1 張 = 1,000 股）
    min_avg_turnover_m_20d: float = 50.0   # 或過去 20 日均成交值門檻（百萬 TWD，50 = 5,000 萬）


@dataclass
class TrendSignal:
    signal_idx: int
    signal_date: str
    signal_close: float
    breakout_level: float
    box_low: float
    defense_low: float
    trend_ma_val: float
    vol_ratio: float
    lookback_start_idx: int
    lookback_start_date: str
    box_height_pct: float = 0.0
    avg_lots_20d: float = 0.0
    atr_at_signal: float = 0.0
    status: str = "triggered"              # "triggered" | "near_breakout"


def compute_causal_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """計算無未來函數（Causal）的真實波動幅度均值 ATR（僅使用截至當根收盤為止的歷史價格）。"""
    if df is None or df.empty:
        return pd.Series(dtype=float)

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    prev_closes = np.roll(closes, 1)
    prev_closes[0] = closes[0]

    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_closes), np.abs(lows - prev_closes)),
    )
    atr_p = max(2, int(period))
    return pd.Series(tr, index=df.index).rolling(
        window=atr_p, min_periods=min(5, atr_p)
    ).mean()


def compute_trend_indicators(
    df: pd.DataFrame, config: TrendBreakoutConfig
) -> pd.DataFrame:
    """計算純向後看（Causal）的唐奇安通道、均線、ATR14 與 20 日流動性指標。"""
    out = df.copy()
    n_in = max(5, int(config.entry_lookback))
    m_out = max(3, int(config.exit_lookback))
    ma_p = max(10, int(config.trend_ma_period))

    out["upper_channel"] = out["high"].shift(1).rolling(window=n_in, min_periods=n_in).max()
    out["box_low"] = out["low"].shift(1).rolling(window=n_in, min_periods=n_in).min()
    out["exit_channel"] = out["low"].shift(1).rolling(window=m_out, min_periods=m_out).min()
    out["ma20"] = out["close"].rolling(window=20, min_periods=20).mean()
    out["ma_trend"] = out["close"].rolling(window=ma_p, min_periods=ma_p).mean()
    out["atr14"] = compute_causal_atr(out, period=14)
    # shift(1) 比較「截至昨日為止的過去 20 日均量」，避免突破當日爆量把自己稀釋
    out["vol_ma"] = (
        out["volume"]
        .shift(1)
        .rolling(window=config.vol_ma_period, min_periods=min(5, config.vol_ma_period))
        .mean()
    )
    out["vol_ma20"] = out["volume"].rolling(window=20, min_periods=5).mean()
    out["turnover_ma20"] = (out["close"] * out["volume"]).rolling(window=20, min_periods=5).mean()
    return out


def _passes_liquidity(
    vol_ma20_val: float, turnover_ma20_val: float, config: TrendBreakoutConfig
) -> bool:
    if not config.use_liquidity_filter:
        return True
    avg_lots = (vol_ma20_val / 1000.0) if not np.isnan(vol_ma20_val) else 0.0
    avg_val_m = (turnover_ma20_val / 1_000_000.0) if not np.isnan(turnover_ma20_val) else 0.0
    lots_ok = avg_lots >= config.min_avg_lots_20d
    val_ok = (config.min_avg_turnover_m_20d > 0) and (avg_val_m >= config.min_avg_turnover_m_20d)
    return lots_ok or val_ok


def _is_true_horizontal_box(
    box_highs: np.ndarray,
    box_closes: np.ndarray,
    b_low: float,
    b_high: float,
    max_drift_ratio: float = 0.60,
) -> bool:
    """
    判斷區間是否為「真橫盤整理箱型」，排除「每天漲 1% 連漲 10 天」的單邊緩漲斜坡：
    1. 箱頂熟成檢查：扣掉最後 3 天的前段區間，最高價必須已觸及箱高 75% 以上位置（代表壓力區早已建立並經過壓回整理，不是一路天天創高）。
    2. 橫盤無斜坡檢查：箱型前 1/3 收盤均價與後 1/3 收盤均價的淨位移，佔總箱高比例 <= max_drift_ratio（預設 60%）。
    """
    m = len(box_closes)
    box_range = b_high - b_low
    if m < 6 or box_range <= 0:
        return False

    # 1. 前段（至少 4 個交易日以前）必須已經測試過箱頂附近壓力區
    early_high = float(np.max(box_highs[:-3]))
    if early_high < (b_low + box_range * 0.75):
        return False

    # 2. 前 1/3 與後 1/3 的收盤中心不得呈現單邊大斜率爬升或崩跌
    third = max(2, m // 3)
    first_mean = float(np.mean(box_closes[:third]))
    last_mean = float(np.mean(box_closes[-third:]))
    drift_ratio = abs(last_mean - first_mean) / box_range
    if drift_ratio > max_drift_ratio:
        return False

    return True


def detect_trend_breakouts(
    df: pd.DataFrame, config: TrendBreakoutConfig
) -> Tuple[List[TrendSignal], Optional[TrendSignal]]:
    """偵測歷史上所有純做多「順勢箱型／通道突破」訊號與最新多頭蓄勢狀態。"""
    min_bars_needed = max(
        config.entry_lookback + 2, config.trend_ma_period if config.use_ma_filter else 20
    )
    if df is None or len(df) < min_bars_needed:
        return [], None

    ind = compute_trend_indicators(df, config)
    dates = ind["date"].astype(str).to_numpy()
    highs = ind["high"].to_numpy(dtype=float)
    closes = ind["close"].to_numpy(dtype=float)
    volumes = ind["volume"].to_numpy(dtype=float)
    upper = ind["upper_channel"].to_numpy(dtype=float)
    box_lows = ind["box_low"].to_numpy(dtype=float)
    defense = ind["exit_channel"].to_numpy(dtype=float)
    ma20 = ind["ma20"].to_numpy(dtype=float)
    ma_trend = ind["ma_trend"].to_numpy(dtype=float)
    atr14 = ind["atr14"].to_numpy(dtype=float)
    vol_ma = ind["vol_ma"].to_numpy(dtype=float)
    vol_ma20 = ind["vol_ma20"].to_numpy(dtype=float)
    turnover_ma20 = ind["turnover_ma20"].to_numpy(dtype=float)

    n = len(ind)
    lookback = max(5, int(config.entry_lookback))
    triggered: List[TrendSignal] = []

    for t in range(1, n):
        if np.isnan(upper[t]) or np.isnan(defense[t]):
            continue

        # 當下 20 日均量 / 均成交值流動性檢查（過濾歷史無量冷門期）
        if not _passes_liquidity(vol_ma20[t], turnover_ma20[t], config):
            continue

        if config.use_ma_filter:
            if np.isnan(ma_trend[t]) or closes[t] <= ma_trend[t]:
                continue
            if config.require_ma_alignment and (np.isnan(ma20[t]) or ma20[t] < ma_trend[t]):
                continue

        was_above_prev = (not np.isnan(upper[t - 1])) and (closes[t - 1] > upper[t - 1])
        is_breakout_today = (closes[t] > upper[t]) and (not was_above_prev)
        if not is_breakout_today:
            continue

        # 真箱型振幅上限檢查：(箱頂 - 箱底) / 箱底 <= max_box_height_pct
        b_low = float(box_lows[t]) if not np.isnan(box_lows[t]) else float(defense[t])
        b_high = float(upper[t])
        box_h_pct = ((b_high - b_low) / b_low * 100.0) if b_low > 0 else 999.0
        if config.use_box_tightness_filter and box_h_pct > config.max_box_height_pct:
            continue

        start_idx = max(0, t - lookback)
        if config.use_horizontal_filter:
            if not _is_true_horizontal_box(
                highs[start_idx:t],
                closes[start_idx:t],
                b_low,
                b_high,
                config.max_box_drift_ratio,
            ):
                continue

        vol_ratio = (
            float(volumes[t] / vol_ma[t])
            if (not np.isnan(vol_ma[t]) and vol_ma[t] > 0)
            else 1.0
        )
        if config.use_vol_filter and vol_ratio < config.vol_multiplier:
            continue

        lots_now = round(float(vol_ma20[t]) / 1000.0, 0) if not np.isnan(vol_ma20[t]) else 0.0
        atr_now = round(float(atr14[t]), 4) if not np.isnan(atr14[t]) else 0.0
        triggered.append(
            TrendSignal(
                signal_idx=t,
                signal_date=str(dates[t]),
                signal_close=float(closes[t]),
                breakout_level=b_high,
                box_low=b_low,
                defense_low=float(defense[t]),
                trend_ma_val=float(ma_trend[t]) if not np.isnan(ma_trend[t]) else float(closes[t]),
                vol_ratio=round(vol_ratio, 2),
                lookback_start_idx=start_idx,
                lookback_start_date=str(dates[start_idx]),
                box_height_pct=round(box_h_pct, 1),
                avg_lots_20d=lots_now,
                atr_at_signal=atr_now,
                status="triggered",
            )
        )

    # 檢查最新一根 K 線 (n - 1) 是否屬於「有量多頭蓄勢接近突破」
    latest_near: Optional[TrendSignal] = None
    last = n - 1
    recent_slice_start = max(0, last - lookback + 1)
    next_breakout_level = float(df["high"].iloc[recent_slice_start : last + 1].max())
    recent_box_low = float(df["low"].iloc[recent_slice_start : last + 1].min())
    exit_m = max(3, int(config.exit_lookback))
    next_defense_low = float(df["low"].iloc[max(0, last - exit_m + 1) : last + 1].min())

    liq_ok = _passes_liquidity(vol_ma20[last], turnover_ma20[last], config)
    ma_ok = True
    if config.use_ma_filter:
        if np.isnan(ma_trend[last]) or closes[last] <= ma_trend[last]:
            ma_ok = False
        elif config.require_ma_alignment and (np.isnan(ma20[last]) or ma20[last] < ma_trend[last]):
            ma_ok = False

    already_triggered_last = any(s.signal_idx == last for s in triggered)
    near_box_h_pct = (
        ((next_breakout_level - recent_box_low) / recent_box_low * 100.0)
        if recent_box_low > 0
        else 999.0
    )
    box_tight_ok = (not config.use_box_tightness_filter) or (near_box_h_pct <= config.max_box_height_pct)
    horiz_ok = (not config.use_horizontal_filter) or _is_true_horizontal_box(
        highs[recent_slice_start : last + 1],
        closes[recent_slice_start : last + 1],
        recent_box_low,
        next_breakout_level,
        config.max_box_drift_ratio,
    )
    if (
        liq_ok
        and ma_ok
        and box_tight_ok
        and horiz_ok
        and (not already_triggered_last)
        and next_breakout_level > 0
        and closes[last] <= next_breakout_level
    ):
        vol_r_last = (
            float(volumes[last] / vol_ma[last])
            if (not np.isnan(vol_ma[last]) and vol_ma[last] > 0)
            else 1.0
        )
        lots_last = round(float(vol_ma20[last]) / 1000.0, 0) if not np.isnan(vol_ma20[last]) else 0.0
        latest_near = TrendSignal(
            signal_idx=last,
            signal_date=str(dates[last]),
            signal_close=float(closes[last]),
            breakout_level=next_breakout_level,
            box_low=recent_box_low,
            defense_low=next_defense_low,
            trend_ma_val=float(ma_trend[last]) if not np.isnan(ma_trend[last]) else float(closes[last]),
            vol_ratio=round(vol_r_last, 2),
            lookback_start_idx=recent_slice_start,
            lookback_start_date=str(dates[recent_slice_start]),
            box_height_pct=round(near_box_h_pct, 1),
            avg_lots_20d=lots_last,
            status="near_breakout",
        )

    return triggered, latest_near
