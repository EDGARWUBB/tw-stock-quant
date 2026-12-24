"""自動化驗證測試：驗證雙策略嚴格無未來函數、TradingView Lightweight Charts HTML 產出與盤後掃描器。"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtester import BacktestConfig, run_portfolio_backtest, simulate_stock_trades
from charts import build_equity_html, build_kline_html
from data_loader import load_stock_data
from patterns.trend_breakout import (
    TrendBreakoutConfig,
    compute_trend_indicators,
    detect_trend_breakouts,
)
from patterns.w_bottom import WBottomConfig, detect_w_bottoms
from scanner import scan_daily_signals


def _make_synthetic_w_bottom_df() -> pd.DataFrame:
    prices = [
        115, 113, 110, 108, 106, 104, 102, 100, 99, 98, 97, 96, 95,
        97, 99, 101, 103, 104, 105, 106, 107, 107.5, 108,
        106, 104, 102, 101, 100, 99, 98, 97.5, 96.8, 96.0,
        97.5, 99.0, 101.0, 103.5, 106.0, 107.5, 109.5,
        110.5, 112.0, 114.0, 116.5, 118.0, 121.5, 122.0, 121.0,
    ]
    start = dt.date(2025, 1, 2)
    rows = []
    for i, p in enumerate(prices):
        d = (start + dt.timedelta(days=i)).isoformat()
        vol = 3000 if i == 39 else 1000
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


def test_w_bottom_causality():
    df = _make_synthetic_w_bottom_df()
    cfg = WBottomConfig(pivot_window=5, min_bars=10, max_bars=60, use_vol_filter=True)
    full_triggered, _ = detect_w_bottoms(df, cfg)
    assert len(full_triggered) == 1

    pat = full_triggered[0]
    sig_idx = pat.breakout_idx
    assert sig_idx is not None and sig_idx >= pat.l2_idx + cfg.pivot_window

    trig_trunc, _ = detect_w_bottoms(df.iloc[: sig_idx + 1].reset_index(drop=True), cfg)
    assert len(trig_trunc) == 1 and trig_trunc[0].breakout_date == pat.breakout_date

    trig_before, _ = detect_w_bottoms(df.iloc[:sig_idx].reset_index(drop=True), cfg)
    assert len(trig_before) == 0


def test_dual_strategies_and_charts_on_real_stocks():
    df_2454 = load_stock_data("2454", start_date="2022-01-01")
    df_2412 = load_stock_data("2412", start_date="2022-01-01")
    df_0050 = load_stock_data("0050", start_date="2022-01-01")
    assert not df_2454.empty and not df_2412.empty and not df_0050.empty

    t_cfg = TrendBreakoutConfig(entry_lookback=20, exit_lookback=10, use_ma_filter=True)
    t_sigs, _ = detect_trend_breakouts(df_2454, t_cfg)
    assert len(t_sigs) > 0
    for sig in t_sigs[:5]:
        sub_df = df_2454.iloc[: sig.signal_idx + 1].reset_index(drop=True)
        sub_sigs, _ = detect_trend_breakouts(sub_df, t_cfg)
        assert any(
            s.signal_date == sig.signal_date and abs(s.breakout_level - sig.breakout_level) < 1e-6
            for s in sub_sigs
        ), f"順勢突破未來函數檢查失敗於 {sig.signal_date}"

    w_cfg = WBottomConfig()
    ind_full = compute_trend_indicators(df_2454, t_cfg)
    for stype in ("trend", "w_bottom"):
        bt_cfg = BacktestConfig(strategy_type=stype)
        res = simulate_stock_trades("2454", df_2454, w_cfg, bt_cfg, trend_config=t_cfg)
        assert not res["equity_df"].empty

        eq_html = build_equity_html(res["equity_df"], title="Test Equity")
        assert "LightweightCharts" in eq_html and "eq-wrap" in eq_html

        if res["trades"]:
            tr = res["trades"][-1]
            s_i, e_i = tr.focus_slice_bounds(len(df_2454))
            k_html = build_kline_html(
                df_full=df_2454,
                title="2454 聯發科",
                strategy_type=stype,
                highlight_w=tr.w_pattern,
                trend_ind_full=ind_full,
                highlight_trend=tr.trend_signal,
                focus_trade=tr,
                initial_range_idx=(s_i, e_i),
            )
            assert "LightweightCharts" in k_html and "focusRange" in k_html
            assert "setMarkers" in k_html and "createPriceLine" in k_html
            assert "vertTouchDrag: false" in k_html

        port = run_portfolio_backtest(
            {"2454": df_2454, "2412": df_2412, "0050": df_0050},
            w_cfg,
            bt_cfg,
            trend_config=t_cfg,
            max_positions=3,
        )
        assert not port["equity_df"].empty

        b_df, w_df, _ = scan_daily_signals(
            {"2454": df_2454, "2412": df_2412, "0050": df_0050},
            w_cfg,
            strategy_type=stype,
            trend_config=t_cfg,
            recent_breakout_bars=5,
            watch_distance_pct=6.0,
        )
        assert isinstance(b_df, pd.DataFrame) and isinstance(w_df, pd.DataFrame)


if __name__ == "__main__":
    test_w_bottom_causality()
    print("[PASS] W 底嚴格無未來函數截斷測試通過")
    test_dual_strategies_and_charts_on_real_stocks()
    print("[PASS] TradingView Lightweight Charts HTML、雙策略回測與掃描測試全部通過")
