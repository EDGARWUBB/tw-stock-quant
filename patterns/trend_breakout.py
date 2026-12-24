"""
無未來函數（No Look-ahead Bias）的「順勢突破追蹤（純做多 Long-Only）」策略引擎。

結合經典海龜交易法則（Donchian Channel 唐奇安通道突破）與台股均線多頭濾網：
- 絕不做空：空頭或弱勢跌破均線的股票自動過濾觀望，只把資金集中在逆勢創高或順勢突破的多頭標的。
- 進場訊號（第 t 日收盤確認，隔日開盤買進）：
  1. 收盤價 Close[t] > 過去 N 日（t-N .. t-1，不含當日）的最高價（創 N 日箱型突破）。
  2. 前一日尚未處於突破狀態（Close[t-1] <= 前一日的過去 N 日最高價），或剛重新站回突破線，避免同一波連續每天重複發訊號。
  3. 趨勢濾網（可開關）：Close[t] > 長期均線 MA(trend_ma_period，預設 60 季線)，且短均線 MA20 >= 長均線（可選）。
  4. 量能濾網（可開關）：成交量 Volume[t] >= 20 日均量 * vol_multiplier。
- 出場與防守參考線：
  - 過去 M 日（預設 10 日）最低價作為唐奇安通道防守線（跌破即平倉出場，讓強勢波段能一路抱牢）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class TrendBreakoutConfig:
    entry_lookback: int = 20          # 突破過去 N 日最高價進場（海龜經典 20 日）
    exit_lookback: int = 10           # 跌破過去 M 日最低價平倉出場（海龜經典 10 日）
    use_ma_filter: bool = True        # 是否啟用季線／長均線多頭濾網（避開空頭弱勢股）
    trend_ma_period: int = 60         # 多頭趨勢均線週期（預設 60 日季線）
    require_ma_alignment: bool = True # 是否要求 MA20 >= 長均線（多頭排列）
    use_vol_filter: bool = True       # 是否啟用突破量能放大濾網
    vol_ma_period: int = 20           # 均量週期
    vol_multiplier: float = 1.3       # 突破當日量 / 均量 倍數門檻


@dataclass
class TrendSignal:
    signal_idx: int
    signal_date: str
    signal_close: float
    breakout_level: float             # 突破的過去 N 日箱型最高價
    box_low: float                    # 過去 N 日箱型最低價（整理區下緣）
    defense_low: float                # 當下過去 M 日防守最低價
    trend_ma_val: float               # 當下趨勢均線價格
    vol_ratio: float                  # 當日量比
    lookback_start_idx: int           # 箱型起算 index（用於 K 線圖畫出整理箱型頂部線）
    lookback_start_date: str
    status: str = "triggered"         # "triggered" | "near_breakout"


def compute_trend_indicators(
    df: pd.DataFrame, config: TrendBreakoutConfig
) -> pd.DataFrame:
    """
    計算純向後看（Causal）的唐奇安通道與均線指標，供回測與圖表繪製共用：
    - upper_channel[t] = max(High[t - N : t])  (不含當日 t，無未來函數)
    - exit_channel[t]  = min(Low[t - M : t])   (不含當日 t，無未來函數)
    - ma_short[t]      = Close 的 20 日均線
    - ma_trend[t]      = Close 的 trend_ma_period 日均線
    """
    out = df.copy()
    n_in = max(5, int(config.entry_lookback))
    m_out = max(3, int(config.exit_lookback))
    ma_p = max(10, int(config.trend_ma_period))

    # shift(1) 確保第 t 天比較的突破線是「截至 t-1 為止過去 N 天的最高價」
    out["upper_channel"] = out["high"].shift(1).rolling(window=n_in, min_periods=n_in).max()
    out["box_low"] = out["low"].shift(1).rolling(window=n_in, min_periods=n_in).min()
    out["exit_channel"] = out["low"].shift(1).rolling(window=m_out, min_periods=m_out).min()
    out["ma20"] = out["close"].rolling(window=20, min_periods=20).mean()
    out["ma_trend"] = out["close"].rolling(window=ma_p, min_periods=ma_p).mean()
    out["vol_ma"] = (
        out["volume"]
        .rolling(window=config.vol_ma_period, min_periods=min(5, config.vol_ma_period))
        .mean()
    )
    return out


def detect_trend_breakouts(
    df: pd.DataFrame, config: TrendBreakoutConfig
) -> Tuple[List[TrendSignal], Optional[TrendSignal]]:
    """
    偵測歷史上所有純做多「順勢箱型／通道突破」訊號，以及截至最新一日是否處於「多頭蓄勢接近突破」。

    回傳:
        (triggered_signals, latest_near_breakout)
    """
    min_bars_needed = max(config.entry_lookback + 2, config.trend_ma_period if config.use_ma_filter else 20)
    if df is None or len(df) < min_bars_needed:
        return [], None

    ind = compute_trend_indicators(df, config)
    dates = ind["date"].astype(str).to_numpy()
    closes = ind["close"].to_numpy(dtype=float)
    volumes = ind["volume"].to_numpy(dtype=float)
    upper = ind["upper_channel"].to_numpy(dtype=float)
    box_lows = ind["box_low"].to_numpy(dtype=float)
    defense = ind["exit_channel"].to_numpy(dtype=float)
    ma20 = ind["ma20"].to_numpy(dtype=float)
    ma_trend = ind["ma_trend"].to_numpy(dtype=float)
    vol_ma = ind["vol_ma"].to_numpy(dtype=float)

    n = len(ind)
    lookback = max(5, int(config.entry_lookback))
    triggered: List[TrendSignal] = []

    for t in range(1, n):
        if np.isnan(upper[t]) or np.isnan(defense[t]):
            continue

        # 多頭趨勢濾網：只做多頭排列或站上長均線的強勢股
        if config.use_ma_filter:
            if np.isnan(ma_trend[t]) or closes[t] <= ma_trend[t]:
                continue
            if config.require_ma_alignment and (np.isnan(ma20[t]) or ma20[t] < ma_trend[t]):
                continue

        # 檢查當日收盤是否「剛突破」過去 N 日最高價（前一日收盤尚未站上前一日通道上軌）
        was_above_prev = (not np.isnan(upper[t - 1])) and (closes[t - 1] > upper[t - 1])
        is_breakout_today = (closes[t] > upper[t]) and (not was_above_prev)

        if not is_breakout_today:
            continue

        vol_ratio = (
            float(volumes[t] / vol_ma[t])
            if (not np.isnan(vol_ma[t]) and vol_ma[t] > 0)
            else 1.0
        )
        if config.use_vol_filter and vol_ratio < config.vol_multiplier:
            continue

        start_idx = max(0, t - lookback)
        triggered.append(
            TrendSignal(
                signal_idx=t,
                signal_date=str(dates[t]),
                signal_close=float(closes[t]),
                breakout_level=float(upper[t]),
                box_low=float(box_lows[t]) if not np.isnan(box_lows[t]) else float(defense[t]),
                defense_low=float(defense[t]),
                trend_ma_val=float(ma_trend[t]) if not np.isnan(ma_trend[t]) else float(closes[t]),
                vol_ratio=round(vol_ratio, 2),
                lookback_start_idx=start_idx,
                lookback_start_date=str(dates[start_idx]),
                status="triggered",
            )
        )

    # 檢查最新一根 K 線 (n - 1) 是否屬於「多頭趨勢中、距離 N 日新高箱頂僅一步之遙」的觀察股
    latest_near: Optional[TrendSignal] = None
    last = n - 1
    # 最新一日的明日突破門檻 = 包含今日在內最近 N 日的最高價
    recent_slice_start = max(0, last - lookback + 1)
    next_breakout_level = float(df["high"].iloc[recent_slice_start : last + 1].max())
    recent_box_low = float(df["low"].iloc[recent_slice_start : last + 1].min())
    exit_m = max(3, int(config.exit_lookback))
    next_defense_low = float(df["low"].iloc[max(0, last - exit_m + 1) : last + 1].min())

    ma_ok = True
    if config.use_ma_filter:
        if np.isnan(ma_trend[last]) or closes[last] <= ma_trend[last]:
            ma_ok = False
        elif config.require_ma_alignment and (np.isnan(ma20[last]) or ma20[last] < ma_trend[last]):
            ma_ok = False

    # 若今日尚未觸發突破，但多頭趨勢成立且收盤價 <= 箱頂高點
    already_triggered_last = any(s.signal_idx == last for s in triggered)
    if ma_ok and (not already_triggered_last) and next_breakout_level > 0 and closes[last] <= next_breakout_level:
        vol_r_last = (
            float(volumes[last] / vol_ma[last])
            if (not np.isnan(vol_ma[last]) and vol_ma[last] > 0)
            else 1.0
        )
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
            status="near_breakout",
        )

    return triggered, latest_near
