"""
無未來函數（No Look-ahead Bias）的 W 底（Double Bottom）型態偵測引擎。

核心防未來函數與流動性原則：
- 局部低點 p（左右視窗 k 天）必須等到第 t = p + k 根 K 線收盤後才能被確認並加入候選清單。
- 突破當下需同步通過「過去 20 日均量 >= N 張（或 20 日均成交額 >= M 百萬）」動態流動性濾網，防止回測買進以前無量的冷門期。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class WBottomConfig:
    pivot_window: int = 5                  # 左右局部極值視窗 k 天
    min_bars: int = 10                     # 兩腳最小間隔交易日
    max_bars: int = 60                     # 兩腳最大間隔交易日
    min_foot_diff_pct: float = -3.0        # 右腳相對左腳最低容忍價差 (%)
    max_foot_diff_pct: float = 5.0         # 右腳相對左腳最高容忍價差 (%)
    min_depth_pct: float = 6.0             # 頸線相對雙腳的最小深度 (%)
    use_vol_filter: bool = True            # 是否啟用突破量能濾網
    vol_ma_period: int = 20                # 均量週期
    vol_multiplier: float = 1.3            # 突破量 / 均量 倍數門檻
    max_wait_after_l2: int = 35            # 右腳出現後最多等待幾根 K 線內需完成突破
    max_breakout_chase_pct: float = 7.0    # 確認當日若已突破頸線，超過頸線太多(%)則不追高
    # 當下歷史流動性濾網（排除過去無量冷門期）
    use_liquidity_filter: bool = True
    min_avg_lots_20d: float = 1000.0       # 過去 20 日均量門檻（張，1 張 = 1,000 股）
    min_avg_turnover_m_20d: float = 50.0   # 或過去 20 日均成交值門檻（百萬 TWD，50 = 5,000 萬）


@dataclass
class WBottomPattern:
    l1_idx: int
    l1_date: str
    l1_low: float
    peak_idx: int
    peak_date: str
    neckline: float
    l2_idx: int
    l2_date: str
    l2_low: float
    confirm_l2_idx: int
    depth_pct: float
    foot_diff_pct: float
    breakout_idx: Optional[int] = None
    breakout_date: Optional[str] = None
    breakout_close: Optional[float] = None
    breakout_vol_ratio: Optional[float] = None
    avg_lots_20d: float = 0.0
    status: str = "forming"                # "triggered" | "forming" | "invalidated" | "expired"

    def measured_target(self, multiplier: float = 1.0) -> float:
        """計算 W 底等幅滿足目標價。"""
        base_low = min(self.l1_low, self.l2_low)
        height = self.neckline - base_low
        return self.neckline + height * multiplier


def _passes_liquidity(
    vol_ma20_val: float, turnover_ma20_val: float, config: WBottomConfig
) -> bool:
    if not config.use_liquidity_filter:
        return True
    avg_lots = (vol_ma20_val / 1000.0) if not np.isnan(vol_ma20_val) else 0.0
    avg_val_m = (turnover_ma20_val / 1_000_000.0) if not np.isnan(turnover_ma20_val) else 0.0
    lots_ok = avg_lots >= config.min_avg_lots_20d
    val_ok = (config.min_avg_turnover_m_20d > 0) and (avg_val_m >= config.min_avg_turnover_m_20d)
    return lots_ok or val_ok


def detect_w_bottoms(
    df: pd.DataFrame, config: WBottomConfig
) -> Tuple[List[WBottomPattern], List[WBottomPattern]]:
    """依時間序列由左至右因果掃描（Causal Scan）偵測 W 底。"""
    if df is None or len(df) < config.pivot_window * 2 + config.min_bars + 2:
        return [], []

    dates = df["date"].astype(str).to_numpy()
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    volumes = df["volume"].to_numpy(dtype=float)

    vol_s = pd.Series(volumes)
    # shift(1) 比較截至昨日為止的過去 N 日均量，不將突破當日爆量算入分母
    vol_ma = (
        vol_s.shift(1)
        .rolling(window=config.vol_ma_period, min_periods=min(5, config.vol_ma_period))
        .mean()
        .to_numpy()
    )
    vol_ma20 = vol_s.rolling(window=20, min_periods=5).mean().to_numpy()
    turnover_ma20 = (
        pd.Series(closes * volumes).rolling(window=20, min_periods=5).mean().to_numpy()
    )

    k = max(2, int(config.pivot_window))
    n = len(df)

    confirmed_pivots: List[int] = []
    active_candidates: List[WBottomPattern] = []
    triggered_patterns: List[WBottomPattern] = []
    used_l2_indices = set()

    for t in range(2 * k, n):
        p = t - k
        window_slice = lows[p - k : t + 1]
        p_low = lows[p]

        is_min = p_low <= np.min(window_slice)
        right_slice = lows[p + 1 : t + 1]
        strictly_bounced = len(right_slice) > 0 and p_low < np.min(right_slice)

        if is_min and strictly_bounced:
            best_candidate_for_p: Optional[WBottomPattern] = None
            best_score = -1.0

            for l1 in confirmed_pivots:
                dist = p - l1
                if dist < config.min_bars or dist > config.max_bars:
                    continue

                l1_low = float(lows[l1])
                l2_low = float(p_low)
                if l1_low <= 0:
                    continue

                foot_diff_pct = (l2_low - l1_low) / l1_low * 100.0
                if not (config.min_foot_diff_pct <= foot_diff_pct <= config.max_foot_diff_pct):
                    continue

                mid_lows = lows[l1 + 1 : p]
                if len(mid_lows) == 0:
                    continue
                base_foot_min = min(l1_low, l2_low)
                if float(np.min(mid_lows)) < base_foot_min * 0.985:
                    continue

                mid_highs = highs[l1 + 1 : p]
                rel_peak = int(np.argmax(mid_highs))
                peak_idx = l1 + 1 + rel_peak
                neckline = float(highs[peak_idx])

                higher_foot = max(l1_low, l2_low)
                depth_pct = (neckline - higher_foot) / higher_foot * 100.0
                if depth_pct < config.min_depth_pct:
                    continue

                confirm_lows = lows[p + 1 : t + 1]
                if float(np.min(confirm_lows)) < base_foot_min * 0.98:
                    continue

                if t > p + 1:
                    prior_closes = closes[p + 1 : t]
                    if float(np.max(prior_closes)) > neckline and closes[t] <= neckline:
                        continue

                symmetry_score = max(0.0, 10.0 - abs(foot_diff_pct))
                score = symmetry_score + min(depth_pct, 25.0) * 0.3
                if score > best_score:
                    best_score = score
                    best_candidate_for_p = WBottomPattern(
                        l1_idx=l1,
                        l1_date=str(dates[l1]),
                        l1_low=l1_low,
                        peak_idx=peak_idx,
                        peak_date=str(dates[peak_idx]),
                        neckline=neckline,
                        l2_idx=p,
                        l2_date=str(dates[p]),
                        l2_low=l2_low,
                        confirm_l2_idx=t,
                        depth_pct=round(depth_pct, 2),
                        foot_diff_pct=round(foot_diff_pct, 2),
                        status="forming",
                    )

            confirmed_pivots.append(p)
            if best_candidate_for_p is not None:
                active_candidates.append(best_candidate_for_p)

        still_active: List[WBottomPattern] = []
        triggered_today = False

        for pat in active_candidates:
            if pat.l2_idx in used_l2_indices:
                continue

            base_foot_min = min(pat.l1_low, pat.l2_low)
            if lows[t] < base_foot_min * 0.98:
                pat.status = "invalidated"
                continue

            if (t - pat.l2_idx) > config.max_wait_after_l2:
                pat.status = "expired"
                continue

            if closes[t] > pat.neckline:
                chase_pct = (closes[t] - pat.neckline) / pat.neckline * 100.0
                if t == pat.confirm_l2_idx and chase_pct > config.max_breakout_chase_pct:
                    pat.status = "expired"
                    continue

                # 檢查突破當下的過去 20 日流動性（均量張數 或 均成交金額）
                if not _passes_liquidity(vol_ma20[t], turnover_ma20[t], config):
                    if chase_pct > 5.0:
                        pat.status = "expired"
                        continue
                    still_active.append(pat)
                    continue

                vol_ratio = (
                    float(volumes[t] / vol_ma[t])
                    if (not np.isnan(vol_ma[t]) and vol_ma[t] > 0)
                    else 1.0
                )

                if (not config.use_vol_filter) or (vol_ratio >= config.vol_multiplier):
                    if not triggered_today:
                        pat.breakout_idx = t
                        pat.breakout_date = str(dates[t])
                        pat.breakout_close = float(closes[t])
                        pat.breakout_vol_ratio = round(vol_ratio, 2)
                        pat.avg_lots_20d = (
                            round(float(vol_ma20[t]) / 1000.0, 0)
                            if not np.isnan(vol_ma20[t])
                            else 0.0
                        )
                        pat.status = "triggered"
                        triggered_patterns.append(pat)
                        used_l2_indices.add(pat.l2_idx)
                        triggered_today = True
                    continue
                else:
                    if chase_pct > 5.0:
                        pat.status = "expired"
                        continue

            still_active.append(pat)

        active_candidates = still_active

    # 最後一日觀察名單亦須符合當下流動性門檻
    last_idx = n - 1
    liquid_forming: List[WBottomPattern] = []
    if _passes_liquidity(vol_ma20[last_idx], turnover_ma20[last_idx], config):
        lots_end = (
            round(float(vol_ma20[last_idx]) / 1000.0, 0)
            if not np.isnan(vol_ma20[last_idx])
            else 0.0
        )
        for pat in active_candidates:
            pat.avg_lots_20d = lots_end
            liquid_forming.append(pat)

    return triggered_patterns, liquid_forming
