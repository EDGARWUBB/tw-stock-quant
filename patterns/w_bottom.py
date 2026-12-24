"""
無未來函數（No Look-ahead Bias）的 W 底（Double Bottom）型態偵測引擎。

核心防未來函數原則：
- 局部低點 p（左右視窗 k 天）必須等到第 t = p + k 根 K 線收盤後才能被確認並加入候選清單。
- 任何突破訊號與觀察狀態僅使用截至當根 K 線 t（含）為止的歷史資料，絕不讀取 t+1 之後的價格。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class WBottomConfig:
    pivot_window: int = 5              # 左右局部極值視窗 k 天
    min_bars: int = 10                 # 兩腳最小間隔交易日
    max_bars: int = 60                 # 兩腳最大間隔交易日
    min_foot_diff_pct: float = -3.0    # 右腳相對左腳最低容忍價差 (%)
    max_foot_diff_pct: float = 5.0     # 右腳相對左腳最高容忍價差 (%)
    min_depth_pct: float = 6.0         # 頸線相對雙腳的最小深度 (%)
    use_vol_filter: bool = True        # 是否啟用突破量能濾網
    vol_ma_period: int = 20            # 均量週期
    vol_multiplier: float = 1.3        # 突破量 / 均量 倍數門檻
    max_wait_after_l2: int = 35        # 右腳出現後最多等待幾根 K 線內需完成突破
    max_breakout_chase_pct: float = 7.0  # 確認當日若已突破頸線，超過頸線太多(%)則不追高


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
    # 若已突破，填入突破當日資訊；若尚未突破（觀察名單），為 None
    breakout_idx: Optional[int] = None
    breakout_date: Optional[str] = None
    breakout_close: Optional[float] = None
    breakout_vol_ratio: Optional[float] = None
    status: str = "forming"  # "triggered" | "forming" | "invalidated" | "expired"

    def measured_target(self, multiplier: float = 1.0) -> float:
        """計算 W 底等幅滿足目標價。"""
        base_low = min(self.l1_low, self.l2_low)
        height = self.neckline - base_low
        return self.neckline + height * multiplier


def detect_w_bottoms(
    df: pd.DataFrame, config: WBottomConfig
) -> Tuple[List[WBottomPattern], List[WBottomPattern]]:
    """
    依時間序列由左至右因果掃描（Causal Scan）偵測 W 底。

    回傳:
        (triggered_patterns, forming_patterns_at_end)
        - triggered_patterns: 歷史上所有確認突破頸線的 W 底訊號（嚴格無未來函數）
        - forming_patterns_at_end: 截至最後一根 K 線已確認右腳、尚未失效且尚未突破的準訊號型態
    """
    if df is None or len(df) < config.pivot_window * 2 + config.min_bars + 2:
        return [], []

    dates = df["date"].astype(str).to_numpy()
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    volumes = df["volume"].to_numpy(dtype=float)

    # 計算截至當日（含）的過去 N 日均量（純向後看 rolling，無未來函數）
    vol_ma = (
        pd.Series(volumes)
        .rolling(window=config.vol_ma_period, min_periods=min(5, config.vol_ma_period))
        .mean()
        .to_numpy()
    )

    k = max(2, int(config.pivot_window))
    n = len(df)

    confirmed_pivots: List[int] = []
    active_candidates: List[WBottomPattern] = []
    triggered_patterns: List[WBottomPattern] = []
    used_l2_indices = set()

    for t in range(2 * k, n):
        # 1. 在第 t 根 K 線收盤時，檢查 p = t - k 是否為局部低點
        # 只存取 lows[p - k : t + 1]（注意 t == p + k，完全不讀取 t 之後的資料）
        p = t - k
        window_slice = lows[p - k : t + 1]
        p_low = lows[p]

        is_min = p_low <= np.min(window_slice)
        # 若視窗內有相同最低價，取右側反彈前的最後一個低點，確保單一底部只觸發一次
        right_slice = lows[p + 1 : t + 1]
        strictly_bounced = len(right_slice) > 0 and p_low < np.min(right_slice)

        if is_min and strictly_bounced:
            # p 被確認為局部低點，嘗試與先前已確認的左腳 L1 配對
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

                # L1 與 L2 中間區間不得有明顯低於雙腳的破底
                mid_lows = lows[l1 + 1 : p]
                if len(mid_lows) == 0:
                    continue
                base_foot_min = min(l1_low, l2_low)
                if float(np.min(mid_lows)) < base_foot_min * 0.985:
                    continue

                # 找 L1 與 L2 之間的最高點作為頸線
                mid_highs = highs[l1 + 1 : p]
                rel_peak = int(np.argmax(mid_highs))
                peak_idx = l1 + 1 + rel_peak
                neckline = float(highs[peak_idx])

                higher_foot = max(l1_low, l2_low)
                depth_pct = (neckline - higher_foot) / higher_foot * 100.0
                if depth_pct < config.min_depth_pct:
                    continue

                # 檢查在 L2 (p) 到確認日 t 之間是否已跌破底部失效
                confirm_lows = lows[p + 1 : t + 1]
                if float(np.min(confirm_lows)) < base_foot_min * 0.98:
                    continue

                # 若在確認日前（p+1 .. t-1）早就收盤突破頸線且後來又跌回或已噴出太遠，則跳過
                if t > p + 1:
                    prior_closes = closes[p + 1 : t]
                    if float(np.max(prior_closes)) > neckline and closes[t] <= neckline:
                        continue

                # 評分選出該右腳 p 最標準的左腳 L1（偏好雙腳對稱且結構深度適中）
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

        # 2. 更新所有觀察中的 W 底候選型態（檢查失效、過期、或今日突破頸線）
        still_active: List[WBottomPattern] = []
        triggered_today = False

        for pat in active_candidates:
            if pat.l2_idx in used_l2_indices:
                continue

            base_foot_min = min(pat.l1_low, pat.l2_low)
            # 跌破雙腳下緣 2% 視為型態破壞失效
            if lows[t] < base_foot_min * 0.98:
                pat.status = "invalidated"
                continue

            # 右腳出現太久仍未突破視為結構鈍化過期
            if (t - pat.l2_idx) > config.max_wait_after_l2:
                pat.status = "expired"
                continue

            # 檢查第 t 日收盤是否突破頸線
            if closes[t] > pat.neckline:
                chase_pct = (closes[t] - pat.neckline) / pat.neckline * 100.0
                # 若在右腳確認當日已離頸線過遠，視為追高風險過大不觸發
                if t == pat.confirm_l2_idx and chase_pct > config.max_breakout_chase_pct:
                    pat.status = "expired"
                    continue

                vol_ratio = (
                    float(volumes[t] / vol_ma[t])
                    if (not np.isnan(vol_ma[t]) and vol_ma[t] > 0)
                    else 1.0
                )

                if (not config.use_vol_filter) or (vol_ratio >= config.vol_multiplier):
                    # 同一天最多只觸發一個最明確的 W 底訊號，避免重複下單
                    if not triggered_today:
                        pat.breakout_idx = t
                        pat.breakout_date = str(dates[t])
                        pat.breakout_close = float(closes[t])
                        pat.breakout_vol_ratio = round(vol_ratio, 2)
                        pat.status = "triggered"
                        triggered_patterns.append(pat)
                        used_l2_indices.add(pat.l2_idx)
                        triggered_today = True
                    continue
                else:
                    # 價突破但量不足：若隔日仍站穩且補量可再觀察，但若已漲超過頸線 5% 則放棄追價
                    if chase_pct > 5.0:
                        pat.status = "expired"
                        continue

            still_active.append(pat)

        active_candidates = still_active

    return triggered_patterns, active_candidates
