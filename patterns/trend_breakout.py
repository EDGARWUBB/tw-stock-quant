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
import math
from typing import Dict, List, Optional, Tuple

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
    # P2 箱型收斂、ATR 波動正規化與橫盤度濾網
    use_box_tightness_filter: bool = True
    box_height_mode: str = "pct"           # "atr" (ATR波動正規化，推薦) | "pct" (固定百分比上限，向下相容預設)
    max_box_height_pct: float = 15.0       # 固定模式下 (箱頂 - 箱底) / 箱底 上限 (%)，預設 15%
    max_box_atr: float = 6.5               # ATR 模式下 40 日基準箱高上限（倍 ATR14，自動依 sqrt(N/40) 隨天數縮放）
    use_horizontal_filter: bool = True     # 檢查真橫盤（箱頂需提前熟成 + 前後段均價不得為單邊斜坡）
    max_box_drift_ratio: float = 0.60      # 箱內前後 1/3 均價位移佔箱高上限（斜坡股約 0.75~0.95 會被剔除）
    # P2 箱內量縮整理 + 相對大盤強弱 (RS) 濾網
    use_vol_contraction: bool = False      # 箱內量縮濾網：突破前 20日均量 / 60日均量 <= max_vol_contraction_ratio
    max_vol_contraction_ratio: float = 1.15
    use_rs_filter: bool = False            # 相對大盤強弱濾網：個股近 60 日報酬 - 大盤近 60 日報酬 >= min_rs_60d_pct
    min_rs_60d_pct: float = 0.0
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
    box_height_atr: float = 0.0
    box_vol_ratio_20_60: float = 1.0
    rs_60d_pct: float = 0.0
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
    df: pd.DataFrame,
    config: TrendBreakoutConfig,
    base_ind: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """計算純向後看（Causal）的唐奇安通道、均線、ATR14 與 20 日流動性指標（支援複用 base_ind 加速多參數熱力圖 15 倍）。"""
    n_in = max(5, int(config.entry_lookback))
    m_out = max(3, int(config.exit_lookback))
    ma_p = max(10, int(config.trend_ma_period))

    if base_ind is not None and not base_ind.empty:
        out = base_ind.copy(deep=False)
        out["upper_channel"] = out["high"].shift(1).rolling(window=n_in, min_periods=n_in).max()
        out["box_low"] = out["low"].shift(1).rolling(window=n_in, min_periods=n_in).min()
        out["exit_channel"] = out["low"].shift(1).rolling(window=m_out, min_periods=m_out).min()
        return out

    out = df.copy()
    out["upper_channel"] = out["high"].shift(1).rolling(window=n_in, min_periods=n_in).max()
    out["box_low"] = out["low"].shift(1).rolling(window=n_in, min_periods=n_in).min()
    out["exit_channel"] = out["low"].shift(1).rolling(window=m_out, min_periods=m_out).min()
    out["ma20"] = out["close"].rolling(window=20, min_periods=20).mean()
    out["ma_trend"] = out["close"].rolling(window=ma_p, min_periods=ma_p).mean()
    out["atr14"] = compute_causal_atr(out, period=14)
    out["atr14_prev"] = out["atr14"].shift(1)
    # shift(1) 比較「截至昨日為止的過去 20 日 / 60 日均量」，避免突破當日爆量把自己稀釋
    out["vol_ma"] = (
        out["volume"]
        .shift(1)
        .rolling(window=config.vol_ma_period, min_periods=min(5, config.vol_ma_period))
        .mean()
    )
    out["vol_ma60_prev"] = out["volume"].shift(1).rolling(window=60, min_periods=20).mean()
    out["ret60_pct"] = out["close"].pct_change(60) * 100.0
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
    df: pd.DataFrame,
    config: TrendBreakoutConfig,
    market_ret60_map: Optional[Dict[str, float]] = None,
    precomputed_ind: Optional[pd.DataFrame] = None,
) -> Tuple[List[TrendSignal], Optional[TrendSignal]]:
    """偵測歷史上所有純做多「順勢箱型／通道突破」訊號與最新多頭蓄勢狀態（支援 ATR 箱高正規化、箱內量縮與 RS 強弱濾網）。"""
    min_bars_needed = max(
        config.entry_lookback + 2, config.trend_ma_period if config.use_ma_filter else 20
    )
    if df is None or len(df) < min_bars_needed:
        return [], None

    ind = precomputed_ind if precomputed_ind is not None else compute_trend_indicators(df, config)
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
    atr14_prev = ind["atr14_prev"].to_numpy(dtype=float)
    vol_ma = ind["vol_ma"].to_numpy(dtype=float)
    vol_ma60_prev = ind["vol_ma60_prev"].to_numpy(dtype=float)
    ret60_pct = ind["ret60_pct"].to_numpy(dtype=float)
    vol_ma20 = ind["vol_ma20"].to_numpy(dtype=float)
    turnover_ma20 = ind["turnover_ma20"].to_numpy(dtype=float)

    n = len(ind)
    lookback = max(5, int(config.entry_lookback))
    # 依布朗運動尺度 sqrt(N / 40) 自動縮放 ATR 箱高門檻，讓 20 日與 60 日箱型物理意義一致
    eff_max_box_atr = float(config.max_box_atr) * math.sqrt(lookback / 40.0)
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

        b_low = float(box_lows[t]) if not np.isnan(box_lows[t]) else float(defense[t])
        b_high = float(upper[t])
        box_h_pct = ((b_high - b_low) / b_low * 100.0) if b_low > 0 else 999.0
        prev_atr_val = float(atr14_prev[t]) if (not np.isnan(atr14_prev[t]) and atr14_prev[t] > 0) else 0.0
        box_h_atr = ((b_high - b_low) / prev_atr_val) if prev_atr_val > 0 else 999.0

        if config.use_box_tightness_filter:
            if config.box_height_mode == "atr":
                if prev_atr_val <= 0 or box_h_atr > eff_max_box_atr:
                    continue
            else:
                if box_h_pct > config.max_box_height_pct:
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

        # 箱內量縮檢查（突破前 20 日均量 / 過去 60 日均量 <= 門檻，代表箱內籌碼沉澱未失控爆量）
        v20_60 = (
            float(vol_ma[t] / vol_ma60_prev[t])
            if (not np.isnan(vol_ma[t]) and not np.isnan(vol_ma60_prev[t]) and vol_ma60_prev[t] > 0)
            else 1.0
        )
        if config.use_vol_contraction and v20_60 > config.max_vol_contraction_ratio:
            continue

        # 突破日量能放大檢查
        vol_ratio = (
            float(volumes[t] / vol_ma[t])
            if (not np.isnan(vol_ma[t]) and vol_ma[t] > 0)
            else 1.0
        )
        if config.use_vol_filter and vol_ratio < config.vol_multiplier:
            continue

        # 相對大盤 60 日超額強弱 (RS60) 檢查：只做強於大盤的前段班領頭股
        d_str = str(dates[t])
        has_ret60 = not np.isnan(ret60_pct[t])
        mkt_r60 = float(market_ret60_map.get(d_str, 0.0)) if market_ret60_map is not None else 0.0
        rs_60_val = (float(ret60_pct[t]) - mkt_r60) if has_ret60 else 0.0
        if config.use_rs_filter:
            if (not has_ret60) or (rs_60_val < config.min_rs_60d_pct):
                continue

        lots_now = round(float(vol_ma20[t]) / 1000.0, 0) if not np.isnan(vol_ma20[t]) else 0.0
        atr_now = round(float(atr14[t]), 4) if not np.isnan(atr14[t]) else 0.0
        triggered.append(
            TrendSignal(
                signal_idx=t,
                signal_date=d_str,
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
                box_height_atr=round(box_h_atr, 2) if box_h_atr < 900 else 0.0,
                box_vol_ratio_20_60=round(v20_60, 2),
                rs_60d_pct=round(rs_60_val, 1),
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
    last_atr_val = float(atr14[last]) if (not np.isnan(atr14[last]) and atr14[last] > 0) else 0.0
    near_box_atr = (
        ((next_breakout_level - recent_box_low) / last_atr_val)
        if last_atr_val > 0
        else 999.0
    )
    if not config.use_box_tightness_filter:
        box_tight_ok = True
    elif config.box_height_mode == "atr":
        box_tight_ok = (last_atr_val > 0) and (near_box_atr <= eff_max_box_atr)
    else:
        box_tight_ok = near_box_h_pct <= config.max_box_height_pct

    near_v20_60 = (
        float(vol_ma20[last] / vol_ma60_prev[last])
        if (not np.isnan(vol_ma20[last]) and not np.isnan(vol_ma60_prev[last]) and vol_ma60_prev[last] > 0)
        else 1.0
    )
    vol_contract_ok = (not config.use_vol_contraction) or (near_v20_60 <= config.max_vol_contraction_ratio)

    last_d_str = str(dates[last])
    last_has_r60 = not np.isnan(ret60_pct[last])
    last_mkt_r60 = float(market_ret60_map.get(last_d_str, 0.0)) if market_ret60_map is not None else 0.0
    last_rs60 = (float(ret60_pct[last]) - last_mkt_r60) if last_has_r60 else 0.0
    rs_ok = (not config.use_rs_filter) or (last_has_r60 and last_rs60 >= config.min_rs_60d_pct)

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
        and vol_contract_ok
        and rs_ok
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
            signal_date=last_d_str,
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
            atr_at_signal=round(last_atr_val, 4),
            box_height_atr=round(near_box_atr, 2) if near_box_atr < 900 else 0.0,
            box_vol_ratio_20_60=round(near_v20_60, 2),
            rs_60d_pct=round(last_rs60, 1),
            status="near_breakout",
        )

    return triggered, latest_near
