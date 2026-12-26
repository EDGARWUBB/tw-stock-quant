"""自動化驗證測試：驗證全市場選股池、批次快取、20 日均量歷史流動性濾網、無未來函數與圖表產出。"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtester import (
    MIN_RELIABLE_SAMPLE_SIZE,
    BacktestConfig,
    TradeRecord,
    _fast_mtm_sell_proceeds,
    compute_annual_breakdown,
    compute_period_split_metrics,
    compute_risk_sized_shares,
    compute_tw_trade_cashflows,
    run_exit_mode_comparison,
    run_parameter_heatmap,
    run_portfolio_backtest,
    run_pre_registered_showdown,
    simulate_stock_trades,
)
from charts import build_equity_html, build_kline_html, build_parameter_heatmap_html
from data_loader import (
    _is_cached_min_sufficient,
    _save_df_to_sqlite,
    batch_load_stock_data,
    load_market_regime,
    load_stock_data,
)
from line_bot_notify import (
    BOX_REENTRY_STOP_PCT,
    LINE_MAX_TEXT_LEN,
    STREAMLIT_APP_URL,
    _filter_to_latest_trading_date,
    build_fixed_trend_config,
    format_line_message,
)
from patterns.trend_breakout import (
    TrendBreakoutConfig,
    compute_trend_indicators,
    detect_trend_breakouts,
)
from patterns.w_bottom import WBottomConfig, detect_w_bottoms
from scanner import evaluate_held_positions, parse_holdings_text, scan_daily_signals
from stock_universe import (
    get_liquid_market_funnel,
    get_liquid_market_tickers,
    get_stock_name,
    get_stock_sector,
)


def _make_synthetic_w_bottom_df(base_shares: float = 1_500_000.0) -> pd.DataFrame:
    """建構標準 W 底合成日 K（預設日均 1,500 張 = 1,500,000 股）。"""
    prices = [
        25, 24.5, 24, 23.5, 23, 22.5, 22, 21.5, 21.2, 21.0, 20.6, 20.3, 20.0,
        20.5, 21.0, 21.5, 22.0, 22.3, 22.6, 22.9, 23.1, 23.3, 23.5,
        23.0, 22.5, 22.0, 21.6, 21.3, 21.0, 20.8, 20.6, 20.4, 20.2,
        20.6, 21.0, 21.5, 22.2, 22.8, 23.3, 24.0,
        24.3, 24.8, 25.2, 25.8, 26.3, 27.2, 27.5, 27.1,
    ]
    start = dt.date(2025, 1, 2)
    rows = []
    for i, p in enumerate(prices):
        d = (start + dt.timedelta(days=i)).isoformat()
        vol = base_shares * 2.5 if i == 39 else base_shares
        rows.append(
            {
                "date": d,
                "open": float(p - 0.1),
                "high": float(p + 0.2) if i != 22 else 23.5,
                "low": float(p) if i in (12, 32) else float(p - 0.2),
                "close": float(p),
                "volume": float(vol),
            }
        )
    return pd.DataFrame(rows)


def test_w_bottom_causality_and_liquidity_filter():
    cfg = WBottomConfig(
        pivot_window=5,
        min_bars=10,
        max_bars=60,
        use_vol_filter=True,
        use_liquidity_filter=True,
        min_avg_lots_20d=1000.0,
        min_avg_turnover_m_20d=50.0,
    )

    # 1. 無量殭屍股（日均僅 50 張 = 50,000 股，成交值僅約 110 萬）必須被 20 日均量濾網擋掉
    illiquid_df = _make_synthetic_w_bottom_df(base_shares=50_000.0)
    trig_illiquid, form_illiquid = detect_w_bottoms(illiquid_df, cfg)
    assert len(trig_illiquid) == 0 and len(form_illiquid) == 0, "無量冷門期不應觸發訊號"

    # 2. 有量活躍股（日均 1,500 張 >= 1,000 張）正常觸發且通過無未來函數截斷驗證
    df = _make_synthetic_w_bottom_df(base_shares=1_500_000.0)
    full_triggered, _ = detect_w_bottoms(df, cfg)
    assert len(full_triggered) == 1

    pat = full_triggered[0]
    assert pat.avg_lots_20d >= 1000
    sig_idx = pat.breakout_idx
    assert sig_idx is not None and sig_idx >= pat.l2_idx + cfg.pivot_window

    trig_trunc, _ = detect_w_bottoms(df.iloc[: sig_idx + 1].reset_index(drop=True), cfg)
    assert len(trig_trunc) == 1 and trig_trunc[0].breakout_date == pat.breakout_date

    trig_before, _ = detect_w_bottoms(df.iloc[:sig_idx].reset_index(drop=True), cfg)
    assert len(trig_before) == 0


def test_full_market_universe_and_batch_loader():
    # 驗證全市場篩選（單日 >= 1000 張 或 >= 50 百萬）能抓出數百檔活躍股且自動帶出全市場股名
    liquid_codes, total_univ = get_liquid_market_tickers(
        min_lots=1000.0, min_turnover_m=50.0, include_etf=False
    )
    assert total_univ > 1500, f"全市場普通股母體異常: {total_univ}"
    assert len(liquid_codes) >= 200, f"活躍股數量異常: {len(liquid_codes)}"
    assert get_stock_name("3661") != "3661", "應能自動查出全市場非預設清單個股中文名稱 (如 3661 世芯-KY)"

    # 驗證多執行緒批次載入（混合上市 .TW 與上櫃 .TWO）
    sample_batch = ["2330", "2454", "8069", "5274", "3661", "2412"]
    batch_dfs = batch_load_stock_data(sample_batch, start_date="2025-01-01")
    assert len(batch_dfs) >= 5, f"批次載入成功檔數不足: {list(batch_dfs.keys())}"

    t_cfg = TrendBreakoutConfig(
        entry_lookback=20,
        exit_lookback=10,
        use_ma_filter=True,
        use_liquidity_filter=True,
        min_avg_lots_20d=1000.0,
        min_avg_turnover_m_20d=50.0,
    )
    w_cfg = WBottomConfig(
        use_liquidity_filter=True,
        min_avg_lots_20d=1000.0,
        min_avg_turnover_m_20d=50.0,
    )

    df_2454 = batch_dfs["2454"]
    ind_full = compute_trend_indicators(df_2454, t_cfg)
    for stype in ("trend", "w_bottom"):
        bt_cfg = BacktestConfig(strategy_type=stype)
        res = simulate_stock_trades("2454", df_2454, w_cfg, bt_cfg, trend_config=t_cfg)
        assert not res["equity_df"].empty
        eq_html = build_equity_html(res["equity_df"])
        assert "LightweightCharts" in eq_html

        if res["trades"]:
            tr = res["trades"][-1]
            k_html = build_kline_html(
                df_full=df_2454,
                title="2454 聯發科",
                strategy_type=stype,
                highlight_w=tr.w_pattern,
                trend_ind_full=ind_full,
                highlight_trend=tr.trend_signal,
                focus_trade=tr,
                initial_range_idx=tr.focus_slice_bounds(len(df_2454)),
            )
            assert "LightweightCharts" in k_html and "overlay-canvas" in k_html
            if stype == "trend":
                assert "strokeRect" in k_html and '"boxes": [{' in k_html

        port = run_portfolio_backtest(
            batch_dfs, w_cfg, bt_cfg, trend_config=t_cfg, max_positions=3
        )
        assert not port["equity_df"].empty

        b_df, w_df, _ = scan_daily_signals(
            batch_dfs,
            w_cfg,
            strategy_type=stype,
            trend_config=t_cfg,
            recent_breakout_bars=5,
            watch_distance_pct=5.0,
        )
        assert isinstance(b_df, pd.DataFrame) and isinstance(w_df, pd.DataFrame)


def test_failed_breakout_box_reentry_stop():
    """驗證突破箱頂後若跌回箱頂下方 X% (預設 2.5%) 會立即觸發假突破停損出場。"""
    rows = []
    d0 = dt.date(2025, 1, 1)
    for i in range(72):
        if i < 45:
            c, h, l_px = 90.0 + i * 0.15, 91.0 + i * 0.15, 89.0 + i * 0.15
        elif i < 66:
            c, h, l_px = 98.0, 100.0, 95.0  # 20日箱型區間: 95 ~ 100
        elif i == 66:
            c, h, l_px = 101.5, 102.0, 99.5  # 收盤突破箱頂 100
        elif i == 67:
            c, h, l_px = 99.0, 101.5, 98.5   # 隔日開盤買進，小拉回尚未跌破 97.5 (-2.5%)
        elif i == 68:
            c, h, l_px = 97.2, 99.0, 97.0    # 收盤跌回箱頂下 2.8% (<= 97.5) -> 觸發假突破停損
        else:
            c, h, l_px = 94.0, 96.5, 93.0
        vol = 3_000_000 if i == 66 else 1_500_000
        rows.append(
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": c,
                "high": h,
                "low": l_px,
                "close": c,
                "volume": float(vol),
            }
        )

    df = pd.DataFrame(rows)
    tc = TrendBreakoutConfig(
        entry_lookback=20,
        exit_lookback=10,
        max_box_height_pct=20.0,
        vol_multiplier=1.5,
        use_ma_filter=True,
        trend_ma_period=60,
    )
    bc = BacktestConfig(
        strategy_type="trend",
        use_box_reentry_stop=True,
        box_reentry_stop_pct=2.5,
        stop_loss_pct=7.0,
    )
    res = simulate_stock_trades("2330", df, WBottomConfig(), bc, trend_config=tc)
    assert len(res["trades"]) == 1
    # 驗證 .shift(1) 量比精準度：過去 20 日均量 1,500,000，突破日 3,000,000 -> 精準 2.00 倍！
    assert abs(res["trades"][0].trend_signal.vol_ratio - 2.00) < 1e-6
    assert "跌回箱型停損" in res["trades"][0].exit_reason

    # 測試一字跌停鎖死延後出場：第 68 天觸發停損後，將第 69 天設為 -10% 一字跌停鎖死，必須延後至第 70 天才賣出！
    df_ld = df.copy()
    ld_px = round(float(df_ld.loc[68, "close"]) * 0.90, 2)
    df_ld.loc[69, ["open", "high", "low", "close"]] = ld_px
    res_ld = simulate_stock_trades("2330", df_ld, WBottomConfig(), bc, trend_config=tc)
    assert len(res_ld["trades"]) == 1
    assert res_ld["trades"][0].exit_idx == 70
    assert "跌停延1日" in res_ld["trades"][0].exit_reason

    # 測試投資組合同日多檔訊號強弱排序：max_positions=1 時，代碼較大的強勢爆量股 (9901, 量比 4.0x) 必須優先於代碼較小的普通股 (1101, 量比 2.0x)
    df_strong = df.copy()
    df_strong.loc[66, "volume"] = 6_000_000.0  # 量比 4.0x > 2.0x
    port_rank = run_portfolio_backtest(
        {"1101": df, "9901": df_strong},
        WBottomConfig(),
        bc,
        trend_config=tc,
        max_positions=1,
    )
    assert len(port_rank["portfolio_trades"]) >= 1
    assert port_rank["portfolio_trades"][0].code == "9901", "同日訊號應優先買進量比最強／箱型最緊標的，而非代碼較小者"

    # 測試 2：暴衝假箱型（箱底 100 -> 箱頂 200，箱幅 +100% > 25%）必須被真箱型濾網踢掉
    rocket_rows = []
    for i in range(70):
        px = 100.0 + max(0, i - 45) * 5.0
        rocket_rows.append(
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": px,
                "high": px + 1.0,
                "low": px - 1.0,
                "close": px,
                "volume": 3_000_000.0,
            }
        )
    rocket_df = pd.DataFrame(rocket_rows)
    tc_tight = TrendBreakoutConfig(
        entry_lookback=20, use_box_tightness_filter=True, max_box_height_pct=25.0
    )
    sigs_rocket, _ = detect_trend_breakouts(rocket_df, tc_tight)
    assert all(s.box_height_pct <= 25.0 for s in sigs_rocket)

    # 測試 3：隔日開盤跳空過高（箱頂 100，隔日開 112 -> +12% > 5%）必須跳過不追買
    df_gap = df.copy()
    df_gap.loc[67, "open"] = 112.0
    df_gap.loc[67, "high"] = 113.0
    df_gap.loc[67, "low"] = 110.0
    bc_chase = BacktestConfig(
        strategy_type="trend", use_chase_filter=True, max_entry_chase_pct=5.0
    )
    res_gap = simulate_stock_trades("2330", df_gap, WBottomConfig(), bc_chase, trend_config=tc)
    assert res_gap["skipped_chase"] == 1 and len(res_gap["trades"]) == 0

    # 測試 4：每天緩漲 0.8%~1.0% 連漲 10~20 天的單邊斜坡股（即使總箱幅 <= 12%），必須被真橫盤濾網完全剔除！
    ramp_rows = []
    px = 100.0
    for i in range(80):
        px = px * 1.008  # 每天穩定緩漲 +0.8%（10日漲幅約 8.3% < 10% 箱幅上限）
        vol = 3_000_000.0 if i == 75 else 1_500_000.0
        ramp_rows.append(
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": px * 0.998,
                "high": px * 1.002,
                "low": px * 0.996,
                "close": px,
                "volume": vol,
            }
        )
    ramp_df = pd.DataFrame(ramp_rows)
    tc_ramp = TrendBreakoutConfig(
        entry_lookback=10,
        max_box_height_pct=15.0,
        use_horizontal_filter=True,
    )
    sigs_ramp, near_ramp = detect_trend_breakouts(ramp_df, tc_ramp)
    assert len(sigs_ramp) == 0 and near_ramp is None, "每天漲 ~1% 的連漲斜坡股不應被誤判為橫盤箱型！"


def test_line_bot_notify_formatting_and_config():
    """驗證 LINE 盤後推播固定參數（10萬實戰凍結組）、最新日期過濾與訊息組裝（含空訊號必傳）。"""
    cfg = build_fixed_trend_config()
    assert cfg.entry_lookback == 50
    assert cfg.exit_lookback == 20
    assert cfg.box_height_mode == "atr" and cfg.max_box_atr == 6.5
    assert cfg.vol_multiplier == 1.8
    assert cfg.use_vol_contraction and cfg.use_rs_filter
    assert cfg.use_ma_filter and cfg.trend_ma_period == 60
    assert cfg.use_horizontal_filter
    assert cfg.min_avg_lots_20d == 1000.0 and cfg.min_avg_turnover_m_20d == 50.0
    assert BOX_REENTRY_STOP_PCT == 5.0

    # 1. 有突破與觀察標的 + 排除舊日期停牌股
    b_df = pd.DataFrame(
        [
            {
                "代碼": "2330",
                "名稱": "台積電",
                "突破日": "2026-12-24",
                "最新收盤": 1080.0,
                "箱頂突破價": 1060.0,
                "箱幅(%)": 8.5,
                "突破量比": 1.85,
                "假突破停損價": 1007.0,
            },
            {
                "代碼": "9999",
                "名稱": "舊資料停牌股",
                "突破日": "2026-12-10",
                "最新收盤": 50.0,
                "箱頂突破價": 49.0,
                "箱幅(%)": 7.0,
                "突破量比": 2.0,
                "假突破停損價": 46.55,
            },
        ]
    )
    w_df = pd.DataFrame(
        [
            {
                "代碼": "2454",
                "名稱": "聯發科",
                "最新收盤": 1390.0,
                "箱頂突破價": 1410.0,
                "距突破(%)": 1.42,
                "箱幅(%)": 9.8,
                "最新日期": "2026-12-24",
            }
        ]
    )
    mock_dfs = {
        "2330": pd.DataFrame({"date": ["2026-12-24"]}),
        "2454": pd.DataFrame({"date": ["2026-12-24"]}),
        "9999": pd.DataFrame({"date": ["2026-12-10"]}),
    }
    fb, fw, eff_d = _filter_to_latest_trading_date(mock_dfs, b_df, w_df, "2026-12-24")
    assert eff_d == "2026-12-24"
    assert len(fb) == 1 and fb.iloc[0]["代碼"] == "2330"
    assert len(fw) == 1 and fw.iloc[0]["代碼"] == "2454"

    mkt_bull = {"symbol": "加權指數 ^TWII", "date": "2026-12-24", "close": 23120.5, "ma": 22850.0, "is_bull": True}
    msg = format_line_message("2026-12-24", mkt_bull, fb, fw, total_universe=1950, scanned_count=420)
    assert "2330 台積電" in msg and "假突破停損 1007" in msg
    assert "2454 聯發科" in msg and "差 1.42%" in msg
    assert "多頭可操作" in msg
    assert STREAMLIT_APP_URL in msg
    assert len(msg) <= LINE_MAX_TEXT_LEN

    # 2. 無任何標的時仍必傳大盤狀態與「今日無符合標的」
    mkt_bear = {"symbol": "加權指數 ^TWII", "date": "2026-12-24", "close": 21800.0, "ma": 22500.0, "is_bull": False}
    empty_msg = format_line_message("2026-12-24", mkt_bear, pd.DataFrame(), pd.DataFrame())
    assert "跌破季線" in empty_msg
    assert "今日無符合標的" in empty_msg
    assert STREAMLIT_APP_URL in empty_msg


def test_p0_benchmark_and_is_oos_split_invariants():
    """驗證 P0 核心邏輯：買進持有對照、0050 對齊、IS/OOS 複利守恆與分段獨立回撤、低樣本警示與圖表標記。"""
    # 1. 構造跨 2024 (IS) -> 2025 (OOS) 的淨值曲線：
    #    IS: 1,000,000 -> 先漲到 1,500,000 再回檔到 1,200,000 (IS MDD = -20%, IS 報酬 = +20%)
    #    OOS: 從 1,200,000 一路漲到 1,500,000 (OOS 報酬 = +25%, OOS 區間內無回撤 MDD = 0.0%，絕不能被 IS 的 1,500,000 高點汙染！)
    #    全區間報酬: (1 + 0.20) * (1 + 0.25) - 1 = +50.0%
    eq_df = pd.DataFrame(
        {
            "date": ["2024-06-03", "2024-09-02", "2024-12-31", "2025-01-02", "2025-06-02"],
            "equity": [1_000_000.0, 1_500_000.0, 1_200_000.0, 1_320_000.0, 1_500_000.0],
            "drawdown_pct": [0.0, 0.0, -20.0, -12.0, 0.0],
            "benchmark_equity": [1_000_000.0, 1_100_000.0, 1_250_000.0, 1_200_000.0, 1_500_000.0],
        }
    )
    t_is = TradeRecord(
        strategy_type="trend",
        code="2330",
        name="台積電",
        signal_date="2024-06-03",
        signal_idx=0,
        entry_date="2024-06-04",
        entry_idx=1,
        entry_price=800.0,
        exit_date="2024-12-31",
        exit_idx=2,
        exit_price=960.0,
        hold_days=120,
        gross_return_pct=20.5,
        net_return_pct=20.0,
        exit_reason="跌破20日低點出場",
        is_open=False,
        breakout_price=795.0,
        support_price=750.0,
    )
    t_oos = TradeRecord(
        strategy_type="trend",
        code="2330",
        name="台積電",
        signal_date="2025-01-02",
        signal_idx=3,
        entry_date="2025-01-03",
        entry_idx=4,
        entry_price=1000.0,
        exit_date="2025-06-02",
        exit_idx=4,
        exit_price=1250.0,
        hold_days=95,
        gross_return_pct=25.5,
        net_return_pct=25.0,
        exit_reason="跌破20日低點出場",
        is_open=False,
        breakout_price=995.0,
        support_price=940.0,
    )

    sp = compute_period_split_metrics([t_is, t_oos], eq_df, initial_capital=1_000_000.0, split_date="2025-01-01")
    m_is, m_oos, m_full = sp["is"], sp["oos"], sp["full"]

    # 交易筆數守恆 + 低樣本標記 (< 30 筆)
    assert m_is["total_trades"] == 1 and m_oos["total_trades"] == 1 and m_full["total_trades"] == 2
    assert m_full["low_sample"] is True and MIN_RELIABLE_SAMPLE_SIZE == 30

    # 複利報酬守恆: (1 + 20%) * (1 + 25%) = 1.50 (+50%)
    assert abs(m_is["total_return_pct"] - 20.0) < 1e-6
    assert abs(m_oos["total_return_pct"] - 25.0) < 1e-6
    assert abs(m_full["total_return_pct"] - 50.0) < 1e-6

    # 基準買進持有報酬與超額報酬守恆: IS +25%, OOS 1,250,000 -> 1,500,000 (+20%), Full +50%
    assert m_full["has_benchmark"] is True
    assert abs(m_is["benchmark_return_pct"] - 25.0) < 1e-6
    assert abs(m_oos["benchmark_return_pct"] - 20.0) < 1e-6
    assert abs(m_full["benchmark_return_pct"] - 50.0) < 1e-6
    assert abs(m_is["excess_return_pct"] - (-5.0)) < 1e-6
    assert abs(m_oos["excess_return_pct"] - 5.0) < 1e-6

    # OOS 區間內獨立回撤檢驗：策略在 OOS 由 1.2M -> 1.32M -> 1.5M 單調上升，OOS MDD 必須為 0.0%！
    # 而基準在 OOS 第一天由前日 1.25M 跌到 1.20M (-4.0%)，OOS 基準 MDD 必須精準抓到 -4.0%！
    assert abs(m_is["mdd_pct"] - (-20.0)) < 1e-6
    assert abs(m_oos["mdd_pct"] - 0.0) < 1e-6
    assert abs(m_oos["benchmark_mdd_pct"] - (-4.0)) < 1e-6

    # 資金曲線圖 HTML 需正確輸出自訂基準名稱與 OOS 切分標記
    eq_html = build_equity_html(eq_df, benchmark_label="0050 買進持有", oos_split_date="2025-01-01")
    assert "0050 買進持有" in eq_html
    assert "OOS 樣本外" in eq_html and "2025-01-02" in eq_html

    # 組合回測傳入 0050 benchmark_df 對齊與欄位檢驗
    bm_0050 = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-03-15"],
            "close": [100.0, 102.0, 105.0, 120.0],
        }
    )
    d0 = dt.date(2025, 1, 1)
    synth_stock = pd.DataFrame(
        [
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": 100.0 + i * 0.2,
                "high": 101.0 + i * 0.2,
                "low": 99.0 + i * 0.2,
                "close": 100.0 + i * 0.2,
                "volume": 2_000_000.0,
            }
            for i in range(75)
        ]
    )
    port_res = run_portfolio_backtest(
        {"2330": synth_stock},
        WBottomConfig(),
        BacktestConfig(strategy_type="trend"),
        trend_config=TrendBreakoutConfig(entry_lookback=20, exit_lookback=10),
        max_positions=3,
        benchmark_df=bm_0050,
        benchmark_label="0050 買進持有",
        oos_split_date="2025-02-01",
    )
    assert "benchmark_equity" in port_res["equity_df"].columns
    assert port_res["portfolio_metrics"]["has_benchmark"] is True
    assert abs(port_res["portfolio_metrics"]["benchmark_return_pct"] - 20.0) < 1e-6
    assert "split_metrics" in port_res
    assert "買進持有(%)" in port_res["per_stock_df"].columns and "策略報酬(%)" in port_res["per_stock_df"].columns


def test_p1_simplified_exits_and_risk_sizing():
    """驗證 P1 簡化出場（關閉冗餘固定 -7%/-12%、支援 ATR 初始停損與 ATR 吊燈停利）、固定風險反推股數與同產業上限。"""
    default_bc = BacktestConfig()
    assert default_bc.use_pct_stop is False and default_bc.use_trailing_stop is False
    assert default_bc.use_atr_stop is True and default_bc.main_exit_mode == "channel"

    # 1. 驗證 ATR 吊燈移動停損模式（main_exit_mode="atr_trail"）：大漲創高後回落 >= K * ATR14 觸發出場
    d0 = dt.date(2025, 1, 1)
    rows = []
    for i in range(78):
        if i < 45:
            c, h, l_px = 90.0 + i * 0.15, 91.0 + i * 0.15, 89.0 + i * 0.15
        elif i < 66:
            c, h, l_px = 98.0, 100.0, 96.0  # 箱型 96~100, TR 約 4.0 -> ATR14 約 4.0
        elif i == 66:
            c, h, l_px = 101.5, 102.0, 99.5  # 突破箱頂 100
        elif i == 67:
            c, h, l_px = 102.0, 103.0, 101.0  # 隔日開盤買進 102.0
        elif i < 73:
            c = 104.0 + (i - 67) * 4.0       # 波段一路漲到 124.0
            h, l_px = c + 2.0, c - 2.0
        elif i == 73:
            c, h, l_px = 108.0, 118.0, 107.0  # 從最高收盤 124 回落 16 元 (>= 3.0 * ATR) 但仍高於箱頂 100 與 20日低點 96！
        else:
            c, h, l_px = 107.0, 108.0, 106.0
        vol = 3_500_000.0 if i == 66 else 1_500_000.0
        rows.append(
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": c,
                "high": h,
                "low": l_px,
                "close": c,
                "volume": vol,
            }
        )
    df_trend = pd.DataFrame(rows)
    tc = TrendBreakoutConfig(entry_lookback=20, exit_lookback=20, max_box_height_pct=15.0, vol_multiplier=1.5)

    # 切到 ATR 吊燈主出場 (3.0x ATR) 必須在第 73 天觸發、第 74 天開盤出場
    bc_atr_trail = BacktestConfig(
        strategy_type="trend",
        main_exit_mode="atr_trail",
        atr_trail_multiplier=3.0,
    )
    res_atr = simulate_stock_trades("2330", df_trend, WBottomConfig(), bc_atr_trail, trend_config=tc)
    assert len(res_atr["trades"]) == 1
    assert "ATR吊燈停利" in res_atr["trades"][0].exit_reason

    # 2. 驗證固定風險反推整數股數：高波動寬停損股 vs 低波動窄停損股，寬停損股買進金額與股數必須自動縮小
    rows_wide = []
    for i in range(78):
        if i < 45:
            c, h, l_px = 90.0 + i * 0.15, 92.0 + i * 0.15, 88.0 + i * 0.15
        elif i < 66:
            c, h, l_px = 96.0, 100.0, 88.0  # 較寬箱型與波動 (ATR 約 12 -> 停損距離較寬)
        elif i == 66:
            c, h, l_px = 102.0, 103.0, 99.0
        elif i == 67:
            c, h, l_px = 105.0, 106.0, 104.0  # 開盤跳高到 105 (離跌回箱頂 95 達 ~9.5% 停損距離)
        else:
            c, h, l_px = 106.0, 107.0, 105.0
        vol = 3_500_000.0 if i == 66 else 1_500_000.0
        rows_wide.append(
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": c,
                "high": h,
                "low": l_px,
                "close": c,
                "volume": vol,
            }
        )
    df_wide = pd.DataFrame(rows_wide)
    tc_wide = TrendBreakoutConfig(entry_lookback=20, exit_lookback=20, max_box_height_pct=20.0, vol_multiplier=1.5)
    bc_box_only = BacktestConfig(strategy_type="trend", use_atr_stop=False, box_reentry_stop_pct=5.0)

    # 2330 (窄停損: 進場 102 -> 停損 96, 距離約 6%) vs 2881 (寬停損: 進場 105 -> 停損 95, 距離約 9.5%)
    port_risk = run_portfolio_backtest(
        {"2330": df_trend, "2881": df_wide},
        WBottomConfig(),
        bc_box_only,
        trend_config=tc_wide,
        max_positions=5,
        sizing_mode="risk",
        risk_per_trade_pct=1.0,
        max_position_pct=40.0,
        max_per_sector=2,
    )
    tr_by_code = {t.code: t for t in port_risk["portfolio_trades"]}
    assert "2330" in tr_by_code and "2881" in tr_by_code
    assert isinstance(tr_by_code["2330"].shares, int) and tr_by_code["2330"].shares > tr_by_code["2881"].shares
    assert tr_by_code["2330"].alloc_capital > tr_by_code["2881"].alloc_capital
    assert tr_by_code["2881"].risk_budget_pct <= 1.05

    # 3. 驗證同產業集中度上限（max_per_sector=2）：3 檔半導體同日突破時只買前 2 檔，第 3 檔計入 skipped_sector_cap
    assert get_stock_sector("2330") == "半導體" and get_stock_sector("2454") == "半導體" and get_stock_sector("2303") == "半導體"
    port_sec = run_portfolio_backtest(
        {"2330": df_trend, "2454": df_trend.copy(), "2303": df_trend.copy()},
        WBottomConfig(),
        bc_box_only,
        trend_config=tc_wide,
        max_positions=5,
        sizing_mode="risk",
        risk_per_trade_pct=1.0,
        max_position_pct=25.0,
        max_per_sector=2,
    )
    assert len(port_sec["portfolio_trades"]) == 2
    assert port_sec["sizing_summary"]["skipped_sector_cap"] == 1


def test_p2_atr_box_rs_vol_contraction_and_heatmap():
    """驗證 P2 核心升級：ATR 波動正規化箱高（自動區分高/低波動股）、箱內量縮濾網、RS60 相對大盤強弱與 5x5 熱力圖。"""
    d0 = dt.date(2025, 1, 1)

    # 1. 高波動強勢股：日振幅約 4.5 元 (ATR14 ~ 4.5)，20 日箱型 85 ~ 100 (箱高 15 元 = +17.6% > 15%，但僅 3.33x ATR <= 6.5*sqrt(20/40)=4.60x ATR)
    hi_vol_rows = []
    for i in range(80):
        if i < 50:
            c = 80.0 + i * 0.35  # 60日漲幅由 ~80 漲到 >101 (+26%)
            h, l_px = c + 2.25, c - 2.25
            vol = 2_200_000.0
        elif i < 70:
            # 20日真橫盤箱型 85 ~ 100，且箱內均量縮至 1,600,000 (20d/60d < 1.0 量縮沉澱)
            c = 95.0 if i % 2 == 0 else 92.0
            h = 100.0 if i in (52, 61) else 97.5
            l_px = 85.0 if i in (55, 64) else 90.5
            vol = 1_600_000.0
        elif i == 70:
            c, h, l_px = 102.0, 103.0, 99.0  # 帶量突破箱頂 100
            vol = 3_600_000.0
        else:
            c, h, l_px = 104.0, 106.0, 102.0
            vol = 2_000_000.0
        hi_vol_rows.append(
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": c,
                "high": h,
                "low": l_px,
                "close": c,
                "volume": vol,
            }
        )
    df_hi_vol = pd.DataFrame(hi_vol_rows)

    # 舊固定 15% 箱高會誤殺這檔高波動健康整理股 (+17.6% > 15%)
    tc_fixed_15 = TrendBreakoutConfig(
        entry_lookback=20, box_height_mode="pct", max_box_height_pct=15.0, vol_multiplier=1.5
    )
    sigs_fixed, _ = detect_trend_breakouts(df_hi_vol, tc_fixed_15)
    assert len(sigs_fixed) == 0, "固定 15% 會擋掉箱幅 17.6% 的高波動股"

    # P2 改用 ATR 正規化 (max_box_atr=6.5 -> 20日等效 4.60x ATR)，3.33x ATR 順利通過！
    tc_atr = TrendBreakoutConfig(
        entry_lookback=20,
        box_height_mode="atr",
        max_box_atr=6.5,
        vol_multiplier=1.5,
        use_vol_contraction=True,
        max_vol_contraction_ratio=1.15,
        use_rs_filter=True,
        min_rs_60d_pct=0.0,
    )
    brk_date = (d0 + dt.timedelta(days=70)).isoformat()
    # 當大盤同期漲 +10%，個股漲 ~+27% -> RS60 約 +17% >= 0% 通過！
    sigs_atr_ok, _ = detect_trend_breakouts(df_hi_vol, tc_atr, market_ret60_map={brk_date: 10.0})
    assert len(sigs_atr_ok) == 1
    assert 0 < sigs_atr_ok[0].box_height_atr <= 4.6
    assert sigs_atr_ok[0].box_vol_ratio_20_60 < 1.0
    assert sigs_atr_ok[0].rs_60d_pct > 10.0

    # 若大盤同期暴漲 +45%（個股落後大盤 RS60 < 0%），則 RS 濾網必須精準淘汰！
    sigs_rs_fail, _ = detect_trend_breakouts(df_hi_vol, tc_atr, market_ret60_map={brk_date: 45.0})
    assert len(sigs_rs_fail) == 0, "落後大盤的弱勢股應被 RS60 >= 0% 濾網剔除"

    # 若箱內 20 日均量失控放大為前段 2.5 倍（箱內未量縮），則箱內量縮濾網必須剔除！
    df_noisy_vol = df_hi_vol.copy()
    df_noisy_vol.loc[50:69, "volume"] = 6_000_000.0
    df_noisy_vol.loc[70, "volume"] = 12_000_000.0
    sigs_vol_fail, _ = detect_trend_breakouts(df_noisy_vol, tc_atr, market_ret60_map={brk_date: 10.0})
    assert len(sigs_vol_fail) == 0, "箱內連續爆量失控標的應被箱內量縮濾網剔除"

    # 2. 驗證 5x5 二維參數穩健度熱力圖引擎與 HTML 渲染
    hm = run_parameter_heatmap(
        {"2330": df_hi_vol},
        WBottomConfig(),
        BacktestConfig(strategy_type="trend"),
        trend_config=tc_atr,
        axis_preset="entry_x_exit",
        max_positions=3,
        market_ret60_map={brk_date: 10.0},
        oos_split_date=(d0 + dt.timedelta(days=40)).isoformat(),
    )
    assert len(hm["grid"]) == 5 and all(len(r) == 5 for r in hm["grid"])
    active_cells = [c for r in hm["grid"] for c in r if c["is_active"]]
    assert len(active_cells) == 1
    assert hm["diagnosis"]["status"] in ("plateau", "moderate", "isolated_peak")

    hm_html = build_parameter_heatmap_html(hm, segment="oos")
    assert "鄰近參數穩健度熱力圖" in hm_html and "★目前" in hm_html


def test_qa_consistency_dual_axis_and_low_sample_regressions():
    """
    針對實測 QA 回報之五大關鍵回歸測試：
    1. 元旦休市快取命中 (`2018-01-02` vs `2018-01-01`) 與短區間掃描禁止覆寫長區間歷史快取（確保重載數字 100% 恆定）。
    2. 雙圖分離資金與獨立回撤百分比副圖（消滅共用右軸外推 `-2,000,000%` 錯位刻度）。
    3. K 線圖聚焦歷史交易時表頭自動標示「📍歷史交易特寫」區間，與最新收盤價明確區分。
    4. 熱力圖樣本數 < 30 筆之網格強制灰階虛線淡化（即使 PF 20.57 亦不顯示深綠誘人色）。
    5. 全市場三階段母體漏斗 (`get_liquid_market_funnel`) 一致性驗證。
    """
    import sqlite3

    # 1. 快取起點容錯與防短區間截斷保護
    assert _is_cached_min_sufficient("2018-01-02", "2018-01-01") is True
    assert _is_cached_min_sufficient("2018-01-05", "2018-01-01") is True
    assert _is_cached_min_sufficient("2025-01-02", "2018-01-01") is False

    mem_conn = sqlite3.connect(":memory:")
    mem_conn.execute(
        "CREATE TABLE daily_ohlcv (code TEXT, source TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, PRIMARY KEY (code, source, date))"
    )
    mem_conn.execute(
        "CREATE TABLE cache_meta (code TEXT, source TEXT, resolved_symbol TEXT, last_updated TEXT, min_date TEXT, max_date TEXT, PRIMARY KEY (code, source))"
    )
    long_df = pd.DataFrame(
        {
            "date": ["2018-01-02", "2022-06-01", "2026-12-24"],
            "open": [186.0, 500.0, 2100.0],
            "high": [188.0, 505.0, 2140.0],
            "low": [185.0, 495.0, 2095.0],
            "close": [187.0, 502.0, 2120.0],
            "volume": [20_000_000.0, 25_000_000.0, 15_000_000.0],
        }
    )
    short_scan_df = pd.DataFrame(
        {
            "date": ["2025-12-31", "2026-12-24"],
            "open": [1500.0, 2100.0],
            "high": [1520.0, 2140.0],
            "low": [1490.0, 2095.0],
            "close": [1510.0, 2120.0],
            "volume": [18_000_000.0, 15_000_000.0],
        }
    )
    _save_df_to_sqlite(mem_conn, "2330", "yfinance", "2330.TW", "2026-12-26-eod", long_df)
    _save_df_to_sqlite(mem_conn, "2330", "yfinance", "2330.TW", "2026-12-26-eod", short_scan_df)
    cnt_after = mem_conn.execute("SELECT COUNT(*) FROM daily_ohlcv WHERE code='2330'").fetchone()[0]
    min_after = mem_conn.execute("SELECT min_date FROM cache_meta WHERE code='2330'").fetchone()[0]
    assert cnt_after == 3 and min_after == "2018-01-02", "短區間盤後掃描絕不可刪除 2018 長歷史快取！"
    mem_conn.close()

    # 驗證真實 2330 經歷盤後短區間 batch_load 後再讀長區間，回測指標 100% 恆定不漂移
    m_bull, m_lat = load_market_regime("2018-01-01", "2026-12-26", 60)
    tc_frozen = TrendBreakoutConfig(
        entry_lookback=40,
        exit_lookback=20,
        box_height_mode="atr",
        max_box_atr=6.5,
        use_vol_contraction=True,
        use_rs_filter=True,
    )
    bc_frozen = BacktestConfig(strategy_type="trend")
    df_a = load_stock_data("2330", start_date="2018-01-01", end_date="2026-12-26")
    res_a = simulate_stock_trades(
        "2330", df_a, WBottomConfig(), bc_frozen, trend_config=tc_frozen, market_bull_map=m_bull, market_ret60_map=m_lat["ret60_map"]
    )
    _ = batch_load_stock_data(["2330"], start_date="2025-12-01", end_date="2026-12-26")
    df_b = load_stock_data("2330", start_date="2018-01-01", end_date="2026-12-26")
    res_b = simulate_stock_trades(
        "2330", df_b, WBottomConfig(), bc_frozen, trend_config=tc_frozen, market_bull_map=m_bull, market_ret60_map=m_lat["ret60_map"]
    )
    assert res_a["metrics"] == res_b["metrics"], "跨掃描後重載回測指標必須 100% 完全一致！"
    assert res_a["split_metrics"]["oos"] == res_b["split_metrics"]["oos"]

    # 2. 雙圖分離資金與獨立回撤副圖檢驗
    eq_html = build_equity_html(res_a["equity_df"], benchmark_label="2330 買進持有", oos_split_date="2025-01-01")
    assert 'id="eq-main"' in eq_html and 'id="eq-dd"' in eq_html
    assert "獨立回撤副圖" in eq_html and "對數淨值" in eq_html and "僅看策略" in eq_html

    # 3. K 線圖聚焦舊交易區間時自動輸出歷史特寫提示
    if len(df_a) > 100:
        k_hist_html = build_kline_html(
            df_full=df_a,
            title="2330 台積電",
            strategy_type="trend",
            initial_range_idx=(10, 50),
            initial_zoom_mode="focus",
        )
        assert "📍歷史交易特寫" in k_hist_html and '"isHistoricalFocus": true' in k_hist_html

    # 4. 熱力圖 < 30 筆低樣本強制灰階虛線淡化（模擬 PF 20.57 但僅 23 筆）
    fake_hm = {
        "row_label": "箱型天數",
        "col_label": "出場天數",
        "row_vals": [40.0],
        "col_vals": [20.0, 30.0],
        "oos_split_date": "2025-01-01",
        "min_reliable_sample": 30,
        "grid": [
            [
                {
                    "is_active": True,
                    "oos": {"total_trades": 37, "profit_factor": 5.40, "total_return_pct": 115.0},
                },
                {
                    "is_active": False,
                    "oos": {"total_trades": 23, "profit_factor": 20.57, "total_return_pct": 88.0},
                },
            ]
        ],
        "diagnosis": {"status": "plateau", "neighbor_pass": 2, "neighbor_total": 2, "grid_pass": 2, "grid_total": 2},
    }
    hm_low_html = build_parameter_heatmap_html(fake_hm, segment="oos")
    assert "23筆(低樣本)" in hm_low_html and "dashed" in hm_low_html

    # 5. 全市場三階段漏斗一致性
    sel_250, tot_u, tot_q = get_liquid_market_funnel(min_lots=1000.0, min_turnover_m=50.0, max_stocks=250)
    assert tot_u >= tot_q >= len(sel_250) == 250


def test_v2_warmup_dollar_pf_min_fee_annual_and_position_monitor():
    """
    驗證 v2.0 實戰量化升級五大不變量：
    1. 20 元低消 vs 1 元低消真實現金流差異，且 _fast_mtm_sell_proceeds 100% 恆等於 compute_tw_trade_cashflows。
    2. Dollar PF 修正：小倉位大賺 % + 大倉位虧損 % 時，Dollar PF 精準反映實際台幣總虧損 (< 1.0)，不被未加權 % PF (> 1.0) 欺騙。
    3. eval_start_date 預暖機：回測起始日第 1 週即能觸發需 60 日均線/RS60 的突破訊號，且絕不混入起始日前舊交易。
    4. compute_annual_breakdown 年度複利守恆與「年內獨立 MDD vs 跨年峰值 DD」雙口徑分離。
    5. 掃描器與回測股數 100% 同口徑、大盤破季線自動歸零新倉股數、處置股標記與既有持倉出場健檢。
    """
    # 1. 低消與高速 MTM 恆等檢驗（8,000 元小額零股單）
    cf_1 = compute_tw_trade_cashflows(80, 100.0, 105.0, fee_discount=0.28, min_fee_twd=1.0, slippage_pct=0.15)
    cf_20 = compute_tw_trade_cashflows(80, 100.0, 105.0, fee_discount=0.28, min_fee_twd=20.0, slippage_pct=0.15)
    assert cf_1["buy_fee_twd"] == 3.0 and cf_20["buy_fee_twd"] == 20.0
    assert cf_20["net_pnl_twd"] < cf_1["net_pnl_twd"] - 30.0
    fast_p = _fast_mtm_sell_proceeds(80, 105.0, 0.28, 20.0, 0.15, False)
    assert abs(fast_p - cf_20["sell_proceeds_twd"]) < 1e-9

    # 2. Dollar PF vs 未加權 % PF 差異檢驗
    t_small_win = TradeRecord(
        strategy_type="trend", code="1101", name="台泥", signal_date="2024-03-01", signal_idx=1,
        entry_date="2024-03-04", entry_idx=2, entry_price=40.0, exit_date="2024-04-01", exit_idx=20,
        exit_price=52.0, hold_days=20, gross_return_pct=30.0, net_return_pct=29.0,
        exit_reason="通道出場", is_open=False, breakout_price=39.5, support_price=36.0,
        shares=200, alloc_capital=8_000.0, alloc_pct=8.0, net_pnl_twd=2_320.0, equity_impact_pct=2.32,
    )
    t_big_loss = TradeRecord(
        strategy_type="trend", code="2330", name="台積電", signal_date="2024-05-01", signal_idx=25,
        entry_date="2024-05-02", entry_idx=26, entry_price=800.0, exit_date="2024-05-15", exit_idx=35,
        exit_price=680.0, hold_days=10, gross_return_pct=-15.0, net_return_pct=-15.5,
        exit_reason="跌回箱型停損", is_open=False, breakout_price=795.0, support_price=755.0,
        shares=37, alloc_capital=29_600.0, alloc_pct=29.6, net_pnl_twd=-4_588.0, equity_impact_pct=-4.59,
    )
    eq_two = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-04-01", "2024-12-31", "2025-06-30"],
            "equity": [100_000.0, 102_320.0, 97_732.0, 99_000.0],
            "drawdown_pct": [0.0, 0.0, -4.48, -3.24],
            "exposure_pct": [0.0, 8.0, 29.6, 0.0],
            "benchmark_equity": [100_000.0, 105_000.0, 120_000.0, 132_000.0],
        }
    )
    sp_dlr = compute_period_split_metrics([t_small_win, t_big_loss], eq_two, initial_capital=100_000.0)
    full_dlr = sp_dlr["full"]
    assert full_dlr["pct_profit_factor"] > 1.8, "舊未加權 % PF 會誤判為 >1.8 大賺"
    assert full_dlr["profit_factor"] < 0.6, f"真實 Dollar PF 必須精準反映台幣虧損 (<0.6)，實得 {full_dlr['profit_factor']}"

    # 3. 逐年連續拆解表：複利守恆 + 年內獨立 MDD vs 跨年峰值 DD 分離
    ann = compute_annual_breakdown([t_small_win, t_big_loss], eq_two, initial_capital=100_000.0)
    assert len(ann) == 2
    r24 = float(ann.loc[ann["年度"] == "2024", "策略報酬(%)"].iloc[0])
    r25 = float(ann.loc[ann["年度"] == "2025", "策略報酬(%)"].iloc[0])
    compounded = ((1.0 + r24 / 100.0) * (1.0 + r25 / 100.0) - 1.0) * 100.0
    assert abs(compounded - full_dlr["total_return_pct"]) < 0.25
    # 2025 年淨值由 97,732 單調升至 99,000：年內獨立 MDD 必為 0.0%，但跨年峰值 DD 仍在 2024 高點 102,320 水下 (-3.2%)！
    intra_25 = float(ann.loc[ann["年度"] == "2025", "年內獨立MDD(%)"].iloc[0])
    glob_25 = float(ann.loc[ann["年度"] == "2025", "跨年峰值DD(%)"].iloc[0])
    assert abs(intra_25 - 0.0) < 1e-6 and glob_25 < -3.0

    # 4. eval_start_date 預暖機測試：第 71 根 K 線即為 eval_start_date 次日，因前 70 根已完成 MA60 與箱型暖機，必須能順利進場！
    d0 = dt.date(2017, 10, 1)
    warm_rows = []
    for i in range(82):
        if i < 50:
            c, h, l_px = 90.0 + i * 0.15, 91.0 + i * 0.15, 89.0 + i * 0.15
        elif i < 70:
            c, h, l_px = 98.0, 100.0, 96.0
        elif i == 70:
            c, h, l_px = 102.0, 103.0, 99.5  # 剛進入 eval_start_date 首日即帶量突破！
        else:
            c = 103.0 + (i - 70) * 0.6
            h, l_px = c + 1.0, c - 1.0
        vol = 3_500_000.0 if i == 70 else 1_500_000.0
        warm_rows.append(
            {
                "date": (d0 + dt.timedelta(days=i)).isoformat(),
                "open": c,
                "high": h,
                "low": l_px,
                "close": c,
                "volume": vol,
            }
        )
    df_warm = pd.DataFrame(warm_rows)
    eval_d = (d0 + dt.timedelta(days=70)).isoformat()
    tc_w = TrendBreakoutConfig(entry_lookback=20, exit_lookback=10, use_ma_filter=True, trend_ma_period=60)
    bc_w = BacktestConfig(strategy_type="trend", initial_capital=100_000.0, min_fee_twd=20.0, slippage_pct=0.15)
    # 若無預暖機（直接切 eval_d 起點），因長度不足 MA60 必為 0 筆交易；有預暖機則精準抓到第 1 筆且 equity_df 起點 == eval_d！
    res_cold = simulate_stock_trades("2330", df_warm[df_warm["date"] >= eval_d].reset_index(drop=True), WBottomConfig(), bc_w, trend_config=tc_w)
    res_warm = simulate_stock_trades("2330", df_warm, WBottomConfig(), bc_w, trend_config=tc_w, eval_start_date=eval_d)
    assert len(res_cold["trades"]) == 0 and len(res_warm["trades"]) == 1
    assert str(res_warm["equity_df"]["date"].iloc[0]) == eval_d

    # 5. 盤後掃描器與回測倉位 100% 同口徑、空頭保護傘歸零、處置股標記與既有持倉出場健檢
    df_brk_today = df_warm.iloc[:71].reset_index(drop=True)
    b_bull, _, _ = scan_daily_signals(
        {"2330": df_brk_today},
        WBottomConfig(),
        strategy_type="trend",
        trend_config=tc_w,
        recent_breakout_bars=1,
        risk_per_trade_pct=0.75,
        account_capital=100_000.0,
        max_position_pct=25.0,
        fee_discount=0.28,
        min_fee_twd=20.0,
        slippage_pct=0.15,
        use_market_filter=True,
        market_is_bull=True,
        disposal_map={},
        official_close_map={"2330": 102.0},
    )
    assert len(b_bull) == 1
    exp_sh, _, _ = compute_risk_sized_shares(
        100_000.0, 100_000.0, 102.0, float(b_bull.iloc[0]["參考停損價"]),
        risk_per_trade_pct=0.75, max_position_pct=25.0, fee_discount=0.28, min_fee_twd=20.0, slippage_pct=0.15
    )
    assert int(b_bull.iloc[0]["建議股數(0.75%風險)"]) == exp_sh > 0
    assert "明日T+1開盤可買" in str(b_bull.iloc[0]["操作建議"])

    # 大盤跌破季線時，建議股數必須自動歸零並標示暫停新倉
    b_bear, _, _ = scan_daily_signals(
        {"2330": df_brk_today},
        WBottomConfig(),
        strategy_type="trend",
        trend_config=tc_w,
        recent_breakout_bars=1,
        use_market_filter=True,
        market_is_bull=False,
        disposal_map={},
        official_close_map={"2330": 102.0},
    )
    assert int(b_bear.iloc[0]["建議股數(1%風險)"]) == 0
    assert "大盤破季線暫停新倉" in str(b_bear.iloc[0]["操作建議"])

    # 既有持倉出場健檢：一檔高於防守價應顯示「順勢續抱」，一檔跌回箱頂下 -5% 應顯示「明日開盤賣出」
    parsed_h = parse_holdings_text("2330 101.0 100.0 150\n2454 120.0 118.0 100")
    df_broken = df_warm.copy()
    df_broken.loc[len(df_broken) - 1, "close"] = 90.0  # 跌破箱頂 118*0.95 與 10日低點
    diag_df = evaluate_held_positions(
        parsed_h,
        {"2330": df_warm, "2454": df_broken},
        trend_config=tc_w,
    )
    assert len(diag_df) == 2
    assert "順勢續抱" in str(diag_df.iloc[0]["動作診斷"])
    assert "明日開盤賣出" in str(diag_df.iloc[1]["動作診斷"])


if __name__ == "__main__":
    test_w_bottom_causality_and_liquidity_filter()
    print("[PASS] 20日均量流動性過濾（排除無量期）與無未來函數截斷測試通過")
    test_failed_breakout_box_reentry_stop()
    print("[PASS] 假突破跌回箱型停損 (-2.5%) 觸發邏輯測試通過")
    test_p0_benchmark_and_is_oos_split_invariants()
    print("[PASS] P0 買進持有/0050 對照、IS/OOS 複利與獨立回撤守恆測試通過")
    test_p1_simplified_exits_and_risk_sizing()
    print("[PASS] P1 簡化出場、ATR吊燈停利、固定風險反推整數股數與同產業上限測試通過")
    test_p2_atr_box_rs_vol_contraction_and_heatmap()
    print("[PASS] P2 ATR箱高正規化、箱內量縮、RS60相對強弱與 5x5 參數穩健度熱力圖測試通過")
    test_qa_consistency_dual_axis_and_low_sample_regressions()
    print("[PASS] QA 跨重載一致性、獨立回撤雙座標軸、K線歷史聚焦標籤與低樣本灰階測試通過")
    test_full_market_universe_and_batch_loader()
    print("[PASS] 全市場上市+上櫃動態篩選、實線箱型方框圖表與雙策略回測全部通過")
    test_line_bot_notify_formatting_and_config()
    print("[PASS] LINE 盤後推播固定參數、最新日過濾與訊息格式測試通過")
    test_v2_warmup_dollar_pf_min_fee_annual_and_position_monitor()
    print("[PASS] v2.0 預暖機、20元低消現金流、真實 Dollar PF、逐年拆解雙回撤與持倉出場健檢全部通過")
