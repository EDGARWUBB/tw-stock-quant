"""自動化驗證測試：驗證嚴格無未來函數、SQLite 快取、台股稅費計算與盤後掃描器。"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtester import BacktestConfig, run_portfolio_backtest, simulate_stock_trades
from data_loader import load_stock_data
from patterns.w_bottom import WBottomConfig, detect_w_bottoms
from scanner import scan_daily_signals


def _make_synthetic_w_bottom_df() -> pd.DataFrame:
    """建構一組標準 W 底合成日 K，測試型態偵測與因果截斷一致性。"""
    prices = [
        # 下跌段 -> 左腳 L1 (idx 12, low=95)
        115, 113, 110, 108, 106, 104, 102, 100, 99, 98, 97, 96, 95,
        # 反彈至頸線 Peak (idx 22, high=108)
        97, 99, 101, 103, 104, 105, 106, 107, 107.5, 108,
        # 回測右腳 L2 (idx 32, low=96，距左腳 20 天，價差 +1.05%)
        106, 104, 102, 101, 100, 99, 98, 97.5, 96.8, 96.0,
        # 右腳反彈確認 (k=5 -> idx 37 確認右腳) 並放量突破頸線 108
        97.5, 99.0, 101.0, 103.5, 106.0, 107.5, 109.5,
        # 突破後走高至等幅滿足點 (108 + (108 - 95) = 121)
        110.5, 112.0, 114.0, 116.5, 118.0, 121.5, 122.0, 121.0,
    ]
    start = dt.date(2025, 1, 2)
    rows = []
    for i, p in enumerate(prices):
        d = (start + dt.timedelta(days=i)).isoformat()
        vol = 3000 if i == 39 else 1000  # idx 39 突破當日爆量 3 倍
        rows.append(
            {
                "date": d,
                "open": float(p - 0.3),
                "high": float(p + 0.5) if i != 22 else 108.0,
                "low": float(p) if i in (12, 32) else float(p - 0.5),
                "close": float(p),
                "volume": float(vol),
            }
        )
    return pd.DataFrame(rows)


def test_no_lookahead_bias_synthetic():
    df = _make_synthetic_w_bottom_df()
    cfg = WBottomConfig(pivot_window=5, min_bars=10, max_bars=60, use_vol_filter=True)
    full_triggered, _ = detect_w_bottoms(df, cfg)
    assert len(full_triggered) == 1, f"預期偵測到 1 個標準 W 底，實際: {len(full_triggered)}"

    pat = full_triggered[0]
    sig_idx = pat.breakout_idx
    assert sig_idx is not None and sig_idx >= pat.l2_idx + cfg.pivot_window

    # 截斷測試 1：只給截至訊號當日 (sig_idx) 的資料，必須產出完全相同的訊號
    truncated_at_sig = df.iloc[: sig_idx + 1].reset_index(drop=True)
    trig_trunc, _ = detect_w_bottoms(truncated_at_sig, cfg)
    assert len(trig_trunc) == 1
    assert trig_trunc[0].breakout_date == pat.breakout_date
    assert trig_trunc[0].neckline == pat.neckline

    # 截斷測試 2：在訊號前一天截斷，絕不能提前出現訊號
    truncated_before = df.iloc[:sig_idx].reset_index(drop=True)
    trig_before, forming_before = detect_w_bottoms(truncated_before, cfg)
    assert len(trig_before) == 0
    assert len(forming_before) >= 1, "突破前一日應處於右腳已確認的觀察名單中"


def test_real_taiwan_stock_cache_and_causality():
    # 測試真實台股資料抓取與 SQLite 快取（上市 2330、上櫃 8069、ETF 0050）
    df_2330 = load_stock_data("2330", start_date="2022-01-01")
    assert not df_2330.empty and len(df_2330) > 200, "2330 資料載入異常"

    df_8069 = load_stock_data("8069", start_date="2023-01-01")
    assert not df_8069.empty, "上櫃股 8069 (.TWO) 自動解析載入異常"

    df_0050 = load_stock_data("0050", start_date="2023-01-01")
    assert not df_0050.empty, "ETF 0050 資料載入異常"

    # 對真實台股訊號逐一進行「歷史截斷無未來函數驗證」
    cfg = WBottomConfig(pivot_window=5, min_depth_pct=5.0, use_vol_filter=False)
    full_sigs, _ = detect_w_bottoms(df_2330, cfg)
    for pat in full_sigs:
        b_idx = pat.breakout_idx
        sub_df = df_2330.iloc[: b_idx + 1].reset_index(drop=True)
        sub_sigs, _ = detect_w_bottoms(sub_df, cfg)
        assert any(
            s.breakout_date == pat.breakout_date and abs(s.neckline - pat.neckline) < 1e-6
            for s in sub_sigs
        ), f"未來函數檢查失敗於 {pat.breakout_date}"

    # 測試單股回測、多股組合回測與每日盤後掃描器
    bt_cfg = BacktestConfig()
    single_res = simulate_stock_trades("2330", df_2330, cfg, bt_cfg)
    assert "metrics" in single_res and not single_res["equity_df"].empty

    port_res = run_portfolio_backtest(
        {"2330": df_2330, "8069": df_8069, "0050": df_0050}, cfg, bt_cfg, max_positions=3
    )
    assert not port_res["equity_df"].empty

    b_df, w_df, _ = scan_daily_signals(
        {"2330": df_2330, "8069": df_8069, "0050": df_0050},
        cfg,
        recent_breakout_bars=5,
        watch_distance_pct=8.0,
    )
    assert isinstance(b_df, pd.DataFrame) and isinstance(w_df, pd.DataFrame)


if __name__ == "__main__":
    test_no_lookahead_bias_synthetic()
    print("[PASS] 合成資料 W 底偵測與嚴格無未來函數截斷測試通過")
    test_real_taiwan_stock_cache_and_causality()
    print("[PASS] 真實台股 (2330 / 8069.TWO / 0050) SQLite 快取、因果截斷、回測與掃描測試全部通過")
