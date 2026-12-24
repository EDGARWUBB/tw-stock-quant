"""
台股純做多（Long-Only）量化回測 & 全市場盤後訊號系統（Mobile-First + TradingView 圖表版）。
支援：
1. 兩大純做多策略：🚀 順勢突破追蹤（N日新高 + 季線多頭）｜📐 W 底（雙重底）頸線突破
2. 全市場（上市 TWSE + 上櫃 TPEX 1,900+ 檔）動態選股池 + 自動排除無量股（單日預篩 + 突破當下 20 日均量雙重把關）
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List

import pandas as pd
import streamlit as st

from backtester import (
    BacktestConfig,
    TradeRecord,
    run_portfolio_backtest,
    simulate_stock_trades,
    trades_to_dataframe,
)
from charts import render_equity_chart, render_kline_chart
from data_loader import batch_load_stock_data, load_stock_data
from patterns.trend_breakout import TrendBreakoutConfig, compute_trend_indicators
from patterns.w_bottom import WBottomConfig
from scanner import scan_daily_signals
from stock_universe import (
    DEFAULT_STOCK_POOL,
    get_display_label,
    get_liquid_market_tickers,
    normalize_code,
    parse_ticker_list,
)

st.set_page_config(
    page_title="台股量化回測 & 全市場盤後訊號",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin: 8px 0 12px 0;
    }
    @media (min-width: 900px) {
        .kpi-grid {
            grid-template-columns: repeat(6, 1fr);
            gap: 12px;
        }
    }
    .kpi-card {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 9px 10px;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.76rem;
        opacity: 0.78;
        margin-bottom: 2px;
        white-space: nowrap;
    }
    .kpi-val {
        font-size: 1.08rem;
        font-weight: 700;
        line-height: 1.25;
    }
    .pos-val { color: #ef4444; }
    .neg-val { color: #10b981; }
    .spot-banner {
        background: rgba(37, 99, 235, 0.09);
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 9px 12px;
        font-size: 0.88rem;
        line-height: 1.55;
        margin: 6px 0 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_grid(items: List[tuple]):
    cards_html = []
    for label, val_str, tone in items:
        cls = "pos-val" if tone == "pos" else ("neg-val" if tone == "neg" else "")
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-val {cls}">{val_str}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


st.markdown("### 📈 台股純做多量化回測 & 全市場盤後訊號")

# ---------------- 頂部一鍵策略切換 ----------------
strategy_choice = st.radio(
    "選擇純做多量化策略（絕不做空，弱勢空頭股自動觀望避開）",
    options=[
        "🚀 順勢突破追蹤（N日新高 + 季線多頭）",
        "📐 W 底突破（雙重底頸線突破）",
    ],
    horizontal=True,
)
strategy_type = "trend" if strategy_choice.startswith("🚀") else "w_bottom"

# ---------------- 手機友善折疊參數面板 ----------------
with st.expander("⚙️ 點此調整策略參數、流動性門檻（預設千張）、停損停利與回測區間", expanded=False):
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        start_date_val = st.date_input(
            "回測起始日", value=dt.date(2021, 1, 1), min_value=dt.date(2012, 1, 1)
        )
    with p_col2:
        end_date_val = st.date_input("回測結束日", value=dt.date.today())

    st.markdown("**💧 流動性濾網（排除無量殭屍股 — 盤後預篩與回測「突破當下 20 日均量」同步把關）**")
    lq1, lq2, lq3 = st.columns([1, 1.3, 1.3])
    with lq1:
        use_liquidity_filter = st.checkbox("啟用無量股排除濾網", value=True)
    with lq2:
        min_lots_filter = st.slider(
            "最低成交量門檻 (張)",
            min_value=100,
            max_value=5000,
            value=1000,
            step=100,
            disabled=not use_liquidity_filter,
            help="全市場預篩看最新單日張數，回測與訊號觸發則嚴格檢查「突破當下的過去 20 日均量 ≥ 此張數」。",
        )
    with lq3:
        min_turnover_m_filter = st.slider(
            "或高價股最低成交值 (百萬)",
            min_value=0,
            max_value=300,
            value=50,
            step=10,
            disabled=not use_liquidity_filter,
            help="預設 50 百萬（= 5,000 萬台幣），避免千金股因張數不到 1,000 張被誤殺；若設為 0 則嚴格只看張數。",
        )

    if strategy_type == "trend":
        st.markdown("**🚀 順勢突破追蹤參數（海龜通道 + 均線多頭濾網）**")
        tc1, tc2 = st.columns(2)
        with tc1:
            entry_lookback = st.slider("突破過去 N 日最高價買進", 10, 60, 20, step=5)
            use_ma_filter = st.checkbox("只做站上長期均線的多頭股", value=True)
            trend_ma_period = st.select_slider(
                "多頭趨勢均線週期",
                options=[20, 60, 120, 200],
                value=60,
                disabled=not use_ma_filter,
            )
        with tc2:
            exit_lookback = st.slider("跌破過去 M 日最低價出場", 5, 30, 10, step=1)
            require_ma_align = st.checkbox(
                f"要求 MA20 >= MA{trend_ma_period} 多頭排列",
                value=True,
                disabled=not use_ma_filter,
            )
            use_vol_filter = st.checkbox("啟用突破量能放大濾網", value=True)
            vol_multiplier = st.slider(
                "突破當日量 / 20日均量 倍數", 1.0, 3.0, 1.3, 0.1, disabled=not use_vol_filter
            )
        use_channel_exit = st.checkbox(
            f"啟用跌破 {exit_lookback} 日低點平倉出場（讓大波段獲利奔跑）", value=True
        )
        bt1, bt2 = st.columns([1.2, 1.5])
        with bt1:
            use_box_tightness_filter = st.checkbox(
                "限制真箱型最大振幅（踢掉暴衝股）",
                value=True,
                help="規定 (箱頂 - 箱底) / 箱底 <= 上限%，避免把連漲一倍的噴出股誤當成橫盤箱型。",
            )
        with bt2:
            max_box_height_pct = st.slider(
                "箱型振幅上限 (%)",
                min_value=10.0,
                max_value=50.0,
                value=25.0,
                step=1.0,
                disabled=not use_box_tightness_filter,
            )
        fb1, fb2 = st.columns([1.2, 1.5])
        with fb1:
            use_box_reentry_stop = st.checkbox(
                "啟用「假突破跌回箱型」停損",
                value=True,
                help="突破箱頂買進後，若收盤價跌回箱頂下方超過 X% 進入整理區，視為突破失敗提早止血出場。",
            )
        with fb2:
            box_reentry_stop_pct = st.slider(
                "跌回箱頂下方幅度 (%)",
                min_value=1.0,
                max_value=6.0,
                value=2.5,
                step=0.5,
                disabled=not use_box_reentry_stop,
            )
        pivot_window, min_bars, max_bars = 5, 10, 60
        min_foot_diff, max_foot_diff, min_depth_pct = -3.0, 5.0, 6.0
        use_foot_stop, use_target_tp, target_multiplier = True, False, 1.2
    else:
        st.markdown("**📐 W 底（雙重底）型態參數（無未來函數）**")
        wc1, wc2 = st.columns(2)
        with wc1:
            pivot_window = st.slider("左右腳確認視窗 k (天)", 3, 12, 5)
            min_bars, max_bars = st.slider("兩腳間隔交易日範圍", 8, 90, (10, 60))
            min_depth_pct = st.slider("頸線相對雙腳最小深度 (%)", 3.0, 20.0, 6.0, 0.5)
        with wc2:
            min_foot_diff, max_foot_diff = st.slider(
                "右腳相對左腳價差容忍 (%)", -8.0, 12.0, (-3.0, 5.0), 0.5
            )
            use_vol_filter = st.checkbox("啟用突破量能放大濾網", value=True)
            vol_multiplier = st.slider(
                "突破當日量 / 20日均量 倍數", 1.0, 3.0, 1.3, 0.1, disabled=not use_vol_filter
            )
        use_foot_stop = st.checkbox("跌破右腳低點 L2 立即停損", value=True)
        use_target_tp = st.checkbox("啟用 W 底等幅滿足點停利", value=True)
        target_multiplier = st.slider(
            "等幅目標倍數", 0.6, 2.5, 1.2, 0.1, disabled=not use_target_tp
        )
        entry_lookback, exit_lookback, use_ma_filter = 20, 10, True
        trend_ma_period, require_ma_align, use_channel_exit = 60, True, True
        use_box_tightness_filter, max_box_height_pct = True, 25.0
        use_box_reentry_stop, box_reentry_stop_pct = True, 2.5

    st.markdown("**🛡️ 通用風控與台股交易成本**")
    ch1, ch2 = st.columns([1.2, 1.5])
    with ch1:
        use_chase_filter = st.checkbox(
            "隔日開盤跳空過高不追買",
            value=True,
            help="若隔日開盤價已高於箱頂／頸線超過設定 %，代表成本拉太遠，自動放棄不追高。",
        )
    with ch2:
        max_entry_chase_pct = st.slider(
            "開盤高於箱頂／頸線容忍上限 (%)",
            min_value=2.0,
            max_value=12.0,
            value=5.0,
            step=0.5,
            disabled=not use_chase_filter,
        )
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        use_pct_stop = st.checkbox("啟用固定百分比停損", value=True)
        stop_loss_pct = st.slider("固定停損 (%)", 3.0, 15.0, 7.0, 0.5, disabled=not use_pct_stop)
    with rc2:
        use_trailing_stop = st.checkbox("啟用最高價回落移動停損", value=True)
        default_trail = 12.0 if strategy_type == "trend" else 10.0
        trailing_stop_pct = st.slider(
            "移動停損回落 (%)", 5.0, 25.0, default_trail, 0.5, disabled=not use_trailing_stop
        )
    with rc3:
        use_time_stop = st.checkbox("啟用持有天數上限", value=(strategy_type == "w_bottom"))
        max_hold_days = st.slider("最長持有日數", 15, 120, 45, 5, disabled=not use_time_stop)

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        initial_capital = st.number_input("初始總資金 (TWD)", 100_000, 100_000_000, 1_000_000, 100_000)
    with fc2:
        fee_discount = st.number_input("手續費折數 (2.8折=0.28)", 0.10, 1.00, 0.28, 0.02)
    with fc3:
        slippage_pct = st.number_input("單邊滑價 (%)", 0.0, 1.0, 0.10, 0.05)

w_cfg = WBottomConfig(
    pivot_window=pivot_window,
    min_bars=min_bars,
    max_bars=max_bars,
    min_foot_diff_pct=min_foot_diff,
    max_foot_diff_pct=max_foot_diff,
    min_depth_pct=min_depth_pct,
    use_vol_filter=use_vol_filter,
    vol_multiplier=vol_multiplier,
    use_liquidity_filter=use_liquidity_filter,
    min_avg_lots_20d=float(min_lots_filter),
    min_avg_turnover_m_20d=float(min_turnover_m_filter),
)

trend_cfg = TrendBreakoutConfig(
    entry_lookback=entry_lookback,
    exit_lookback=exit_lookback,
    use_ma_filter=use_ma_filter,
    trend_ma_period=trend_ma_period,
    require_ma_alignment=require_ma_align,
    use_vol_filter=use_vol_filter,
    vol_multiplier=vol_multiplier,
    use_box_tightness_filter=use_box_tightness_filter,
    max_box_height_pct=float(max_box_height_pct),
    use_liquidity_filter=use_liquidity_filter,
    min_avg_lots_20d=float(min_lots_filter),
    min_avg_turnover_m_20d=float(min_turnover_m_filter),
)

bt_cfg = BacktestConfig(
    strategy_type=strategy_type,
    initial_capital=float(initial_capital),
    position_pct=100.0,
    fee_discount=float(fee_discount),
    slippage_pct=float(slippage_pct),
    use_chase_filter=use_chase_filter,
    max_entry_chase_pct=float(max_entry_chase_pct),
    use_pct_stop=use_pct_stop,
    stop_loss_pct=float(stop_loss_pct),
    use_trailing_stop=use_trailing_stop,
    trailing_stop_pct=float(trailing_stop_pct),
    use_time_stop=use_time_stop,
    max_hold_days=int(max_hold_days),
    use_box_reentry_stop=use_box_reentry_stop,
    box_reentry_stop_pct=float(box_reentry_stop_pct),
    use_channel_exit=use_channel_exit,
    use_foot_stop=use_foot_stop,
    use_target_tp=use_target_tp,
    target_multiplier=float(target_multiplier),
)

start_str = start_date_val.isoformat()
end_str = end_date_val.isoformat()
default_pool_str = ", ".join(DEFAULT_STOCK_POOL.keys())

# ---------------- 主畫面三大分頁 ----------------
tab1, tab2, tab3 = st.tabs(
    [
        "📊 單股特寫回測",
        "🔍 盤後找標的",
        "🗂️ 股票池統計",
    ]
)

# ==============================================================================
# Tab 1: 單股特寫回測（支援全市場 1,900+ 檔上市櫃代碼與股名自動顯示）
# ==============================================================================
with tab1:
    col_s1, col_s2 = st.columns([1.5, 1])
    with col_s1:
        preset_list = [f"{c} {v[0]}" for c, v in DEFAULT_STOCK_POOL.items()] + ["✏️ 輸入任意上市櫃代碼"]
        picked_stock = st.selectbox("快速選擇常見標的", options=preset_list, index=0)
    with col_s2:
        if picked_stock == "✏️ 輸入任意上市櫃代碼":
            raw_code_in = st.text_input("輸入全市場任意代碼 (如 3661 / 8069)", value="3661")
        else:
            raw_code_in = st.text_input("或直接改代碼查全市場個股", value=picked_stock.split()[0])

    target_code = normalize_code(raw_code_in)
    if target_code:
        with st.spinner(f"載入 {get_display_label(target_code)} 還原日 K..."):
            df_single = load_stock_data(
                target_code, start_date=start_str, end_date=end_str
            )

        if df_single.empty:
            st.error(f"查無 `{target_code}` 資料，請確認台股代碼是否正確。")
        else:
            res = simulate_stock_trades(
                target_code, df_single, w_cfg, bt_cfg, trend_config=trend_cfg
            )
            m = res["metrics"]
            trades_list: List[TradeRecord] = res["trades"]

            render_kpi_grid(
                [
                    ("總報酬率", f"{m['total_return_pct']:+.1f}%", "pos" if m["total_return_pct"] > 0 else ("neg" if m["total_return_pct"] < 0 else "")),
                    ("年化 CAGR", f"{m['cagr_pct']:+.1f}%", "pos" if m["cagr_pct"] > 0 else ("neg" if m["cagr_pct"] < 0 else "")),
                    ("勝率", f"{m['win_rate_pct']:.1f}%", ""),
                    ("賺賠比 PF", f"{m['profit_factor']:.2f}", ""),
                    ("最大回撤 MDD", f"{m['mdd_pct']:.1f}%", "neg" if m["mdd_pct"] < -15 else ""),
                    ("次數 / 均持", f"{m['total_trades']}筆 / {m['avg_hold_days']:.0f}天", ""),
                ]
            )

            focus_options: List[str] = []
            focus_map: Dict[str, tuple] = {}

            if strategy_type == "w_bottom" and res["forming_patterns"]:
                fp = res["forming_patterns"][-1]
                key_f = f"👀 目前成形中右腳觀察 (頸線 {fp.neckline:.1f})"
                focus_options.append(key_f)
                focus_map[key_f] = ("forming_w", fp)
            elif strategy_type == "trend" and res["near_trend_signal"] is not None:
                ns = res["near_trend_signal"]
                dist_now = (ns.breakout_level - ns.signal_close) / ns.breakout_level * 100.0
                if dist_now <= 5.0:
                    key_n = f"👀 目前蓄勢接近箱頂 ({ns.breakout_level:.1f})"
                    focus_options.append(key_n)
                    focus_map[key_n] = ("near_trend", ns)

            for idx_rev in range(len(trades_list) - 1, -1, -1):
                tr = trades_list[idx_rev]
                sign_icon = "🟢" if tr.net_return_pct > 0 else "🔴"
                opt_lbl = f"🎯 特寫第 {idx_rev + 1} 筆：{tr.entry_date} ({sign_icon} {tr.net_return_pct:+.1f}%)"
                focus_options.append(opt_lbl)
                focus_map[opt_lbl] = ("trade", tr)

            for lbl, bars_cnt in [
                ("📅 最近 3 個月 (約 60 根 K 線)", 62),
                ("📅 最近 6 個月 (約 120 根 K 線)", 125),
                ("📅 最近 1 年", 250),
                ("🌐 全部回測區間 (總覽)", len(df_single)),
            ]:
                focus_options.append(lbl)
                focus_map[lbl] = ("bars", bars_cnt)

            default_focus_idx = 0
            for i_opt, opt_name in enumerate(focus_options):
                if opt_name.startswith("🎯"):
                    default_focus_idx = i_opt
                    break

            chosen_focus = st.selectbox(
                "🔍 預設放大焦點（開啟後仍可直接雙指縮放、左右滑動看全部歷史）",
                options=focus_options,
                index=default_focus_idx,
            )

            mode_type, mode_payload = focus_map[chosen_focus]
            n_total = len(df_single)
            ind_full = (
                res["indicator_df"]
                if (strategy_type == "trend" and not res["indicator_df"].empty)
                else compute_trend_indicators(df_single, trend_cfg)
            )

            focus_tr_obj = None
            hi_w_obj = None
            hi_trend_obj = None
            init_range: tuple[int, int] = (max(0, n_total - 75), n_total - 1)

            if mode_type == "trade":
                focus_tr_obj = mode_payload
                s_i, e_i = focus_tr_obj.focus_slice_bounds(n_total)
                init_range = (s_i, e_i)

                if focus_tr_obj.w_pattern is not None:
                    hi_w_obj = focus_tr_obj.w_pattern
                    st.markdown(
                        f'<div class="spot-banner">'
                        f"<b>📐 W 底特寫</b>｜"
                        f"L1 <b>{hi_w_obj.l1_date} ({hi_w_obj.l1_low:.1f})</b> → "
                        f"頸線 <b>{hi_w_obj.neckline:.1f}</b> → "
                        f"L2 <b>{hi_w_obj.l2_date} ({hi_w_obj.l2_low:.1f})</b><br>"
                        f"買進 <b>{focus_tr_obj.entry_date} ({focus_tr_obj.entry_price})</b> → "
                        f"出場 <b>{focus_tr_obj.exit_date} ({focus_tr_obj.exit_price})</b>｜"
                        f"淨報酬 <b>{focus_tr_obj.net_return_pct:+.2f}%</b>（{focus_tr_obj.exit_reason}）"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                elif focus_tr_obj.trend_signal is not None:
                    hi_trend_obj = focus_tr_obj.trend_signal
                    fb_txt = (
                        f"｜假突破停損 <b>{hi_trend_obj.breakout_level * (1.0 - bt_cfg.box_reentry_stop_pct / 100.0):.1f}</b> (-{bt_cfg.box_reentry_stop_pct:.1f}%)"
                        if bt_cfg.use_box_reentry_stop
                        else ""
                    )
                    st.markdown(
                        f'<div class="spot-banner">'
                        f"<b>🚀 箱型突破特寫</b>｜"
                        f"箱頂 <b>{hi_trend_obj.breakout_level:.1f}</b> ～ 箱底 <b>{hi_trend_obj.box_low:.1f}</b>"
                        f"（箱幅 {hi_trend_obj.box_height_pct:.1f}% / 量比 {hi_trend_obj.vol_ratio}x）{fb_txt}<br>"
                        f"買進 <b>{focus_tr_obj.entry_date} ({focus_tr_obj.entry_price})</b> → "
                        f"出場 <b>{focus_tr_obj.exit_date} ({focus_tr_obj.exit_price})</b>｜"
                        f"淨報酬 <b>{focus_tr_obj.net_return_pct:+.2f}%</b>（{focus_tr_obj.exit_reason}）"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            elif mode_type == "forming_w":
                hi_w_obj = mode_payload
                init_range = (max(0, hi_w_obj.l1_idx - 10), n_total - 1)
                st.markdown(
                    f'<div class="spot-banner">'
                    f"<b>👀 成形中 W 底</b>｜L1 <b>{hi_w_obj.l1_date} ({hi_w_obj.l1_low:.1f})</b> ｜ "
                    f"L2 <b>{hi_w_obj.l2_date} ({hi_w_obj.l2_low:.1f})</b> ｜ "
                    f"待突破頸線 <b>{hi_w_obj.neckline:.1f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            elif mode_type == "near_trend":
                hi_trend_obj = mode_payload
                init_range = (max(0, hi_trend_obj.lookback_start_idx - 10), n_total - 1)
                st.markdown(
                    f'<div class="spot-banner">'
                    f"<b>👀 多頭蓄勢</b>｜收盤 <b>{hi_trend_obj.signal_close:.1f}</b> ｜ "
                    f"待突破箱頂 <b>{hi_trend_obj.breakout_level:.1f}</b> ｜ "
                    f"防守 <b>{hi_trend_obj.defense_low:.1f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            else:
                bars_n = int(mode_payload)
                init_range = (max(0, n_total - bars_n), n_total - 1)

            render_kline_chart(
                df_full=df_single,
                title=get_display_label(target_code),
                strategy_type=strategy_type,
                w_patterns=res["patterns"] if hi_w_obj is None else None,
                highlight_w=hi_w_obj,
                trend_ind_full=ind_full,
                highlight_trend=hi_trend_obj,
                trades=trades_list if focus_tr_obj is None else None,
                focus_trade=focus_tr_obj,
                initial_range_idx=init_range,
                trend_ma_label=f"MA{trend_cfg.trend_ma_period}",
                exit_lookback_label=trend_cfg.exit_lookback,
                chart_height=390,
            )
            st.caption("👆 手機單指左右滑動看歷史、雙指縮放、長按看單日價量；點圖表上方按鈕可一鍵切換視野。")

            with st.expander("📈 查看完整期間資金曲線 vs. 買進持有", expanded=False):
                render_equity_chart(
                    res["equity_df"],
                    title=f"{get_display_label(target_code)} 資金淨值與回撤",
                )

            st.markdown("#### 📋 歷史交易明細")
            if not trades_list:
                st.info("此區間無符合條件（含 20 日均量流動性門檻）的交易，可點上方「⚙️」微調參數。")
            else:
                show_full_cols = st.checkbox("顯示完整詳細欄位", value=False)
                t_df = trades_to_dataframe(trades_list, compact_mobile=not show_full_cols)
                st.dataframe(t_df, use_container_width=True, hide_index=True)

# ==============================================================================
# Tab 2: 每日盤後找標的（支援全市場 1,900+ 檔上市櫃動態篩選有量股！）
# ==============================================================================
with tab2:
    pool_mode_scan = st.radio(
        "選股池範圍",
        options=[
            "🌐 全市場上市＋上櫃（自動排除無量股）",
            "⭐ 精選 42 檔跨產業龍頭（極速）",
            "✏️ 自訂代碼清單",
        ],
        horizontal=True,
        key="pool_mode_scan",
    )

    include_etf_scan = False
    max_scan_stocks = 650
    custom_scan_str = default_pool_str

    if pool_mode_scan.startswith("🌐"):
        liq_desc = (
            f"≥ {min_lots_filter} 張"
            + (f" 或成交額 ≥ {min_turnover_m_filter} 百萬" if min_turnover_m_filter > 0 else "")
            if use_liquidity_filter
            else "未限制（可在上方 ⚙️ 開啟）"
        )
        mc1, mc2 = st.columns([2, 1])
        with mc1:
            max_scan_stocks = st.slider(
                "掃描活躍股上限檔數（依成交額由大到小排序）",
                min_value=100,
                max_value=800,
                value=550,
                step=50,
                help="全市場符合單日千張的上市櫃股票約 500~600 檔；首次批次下載約需 15~25 秒，當日第二次起快取秒讀！",
            )
        with mc2:
            include_etf_scan = st.checkbox("一併納入 ETF (00開頭)", value=False, key="inc_etf_scan")
        st.caption(f"💧 目前流動性過濾條件：**單日 {liq_desc}，且突破當下 20 日均量同步達標**。")
    elif pool_mode_scan.startswith("✏️"):
        custom_scan_str = st.text_area(
            "輸入自訂代碼清單（逗號或空白分隔）",
            value=default_pool_str,
            height=80,
            key="custom_scan_in",
        )

    sc_col1, sc_col2, sc_col3 = st.columns([1.3, 1.3, 1])
    with sc_col1:
        recent_bars_scan = st.slider("篩選最近 N 日內剛突破", 1, 10, 3)
    with sc_col2:
        watch_dist_scan = st.slider("觀察名單：距突破價上限 (%)", 1.0, 8.0, 3.0, 0.5)
    with sc_col3:
        force_scan_refresh = st.checkbox("強制重抓最新日K", value=False)

    scan_btn = st.button(
        f"🔍 立即掃描【{'全市場活躍股' if pool_mode_scan.startswith('🌐') else ('精選42檔' if pool_mode_scan.startswith('⭐') else '自訂清單')}】",
        type="primary",
        use_container_width=True,
    )

    if scan_btn:
        prog_s = st.progress(0.02, text="正在準備選股池清單...")
        if pool_mode_scan.startswith("🌐"):
            eff_lots = float(min_lots_filter) if use_liquidity_filter else 100.0
            eff_val = float(min_turnover_m_filter) if use_liquidity_filter else 10.0
            scan_tickers, total_univ = get_liquid_market_tickers(
                min_lots=eff_lots,
                min_turnover_m=eff_val,
                include_etf=include_etf_scan,
                max_stocks=max_scan_stocks,
                force_refresh=force_scan_refresh,
            )
            st.toast(f"已從全市場 {total_univ} 檔篩出 {len(scan_tickers)} 檔有量活躍股！")
        elif pool_mode_scan.startswith("⭐"):
            scan_tickers = list(DEFAULT_STOCK_POOL.keys())
            total_univ = len(scan_tickers)
        else:
            scan_tickers = parse_ticker_list(custom_scan_str)
            total_univ = len(scan_tickers)

        # 盤後掃描抓取近 360 天（約 240+ 根交易日 K，足夠計算 MA200 與 W 底，且全市場極速省記憶體）
        need_days = max(360, int(trend_cfg.trend_ma_period * 2))
        scan_start = (dt.date.today() - dt.timedelta(days=need_days)).isoformat()
        today_iso = dt.date.today().isoformat()

        scan_dfs = batch_load_stock_data(
            scan_tickers,
            start_date=scan_start,
            end_date=today_iso,
            force_refresh=force_scan_refresh,
            chunk_size=80,
            progress_callback=lambda p, msg: prog_s.progress(min(max(p, 0.02), 0.95), text=msg),
        )
        prog_s.progress(0.97, text=f"正在對 {len(scan_dfs)} 檔有量股計算型態與突破訊號...")

        df_b, df_w, sig_lookup = scan_daily_signals(
            scan_dfs,
            w_cfg,
            strategy_type=strategy_type,
            trend_config=trend_cfg,
            recent_breakout_bars=recent_bars_scan,
            watch_distance_pct=watch_dist_scan,
            stop_loss_pct=bt_cfg.stop_loss_pct,
            use_box_reentry_stop=bt_cfg.use_box_reentry_stop,
            box_reentry_stop_pct=bt_cfg.box_reentry_stop_pct,
            target_multiplier=bt_cfg.target_multiplier,
        )
        prog_s.empty()

        st.session_state["scan_strategy"] = strategy_type
        st.session_state["scan_summary"] = (total_univ, len(scan_dfs))
        st.session_state["scan_dfs"] = scan_dfs
        st.session_state["scan_breakout"] = df_b
        st.session_state["scan_watch"] = df_w
        st.session_state["scan_lookup"] = sig_lookup

    if (
        "scan_breakout" in st.session_state
        and st.session_state.get("scan_strategy") == strategy_type
    ):
        df_b = st.session_state["scan_breakout"]
        df_w = st.session_state["scan_watch"]
        scan_dfs_cached = st.session_state["scan_dfs"]
        sig_lookup_cached = st.session_state["scan_lookup"]
        univ_cnt, loaded_cnt = st.session_state.get("scan_summary", (0, len(scan_dfs_cached)))

        st.success(
            f"✅ 掃描完成：從母體 **{univ_cnt}** 檔過濾無量股後，實際檢測 **{loaded_cnt}** 檔活躍標的｜"
            f"已突破 **{len(df_b)}** 檔、蓄勢觀察 **{len(df_w)}** 檔"
        )

        st.markdown(f"#### 🔥 清單 A：近 {recent_bars_scan} 日已突破買進訊號（{len(df_b)} 檔）")
        if df_b.empty:
            st.info("近期無符合條件的剛突破標的，可參考下方蓄勢觀察名單或微調天數。")
        else:
            st.dataframe(df_b, use_container_width=True, hide_index=True)

        st.markdown(f"#### 👀 清單 B：多頭蓄勢接近突破 {watch_dist_scan:.1f}% 內（{len(df_w)} 檔）")
        if df_w.empty:
            st.info("目前無接近突破價的觀察標的。")
        else:
            st.dataframe(df_w, use_container_width=True, hide_index=True)

        preview_opts = []
        for _, r in df_b.iterrows():
            preview_opts.append(f"🔥 [已突破] {r['代碼']} {r['名稱']} (均量 {r['20日均量(張)']}張)")
        for _, r in df_w.iterrows():
            preview_opts.append(f"👀 [觀察中] {r['代碼']} {r['名稱']} (差 {r['距突破(%)']}%)")

        if preview_opts:
            st.divider()
            chosen_prev = st.selectbox("🖼️ 點選標的查看互動 K 線圖", options=preview_opts)
            is_brk = "[已突破]" in chosen_prev
            p_code = chosen_prev.split()[2]
            lookup_key = f"{'A' if is_brk else 'B'}:{p_code}"

            full_prev_df = scan_dfs_cached.get(p_code, pd.DataFrame())
            sig_obj = sig_lookup_cached.get(lookup_key)

            if not full_prev_df.empty and sig_obj is not None:
                n_prev = len(full_prev_df)
                if strategy_type == "w_bottom":
                    s_idx = max(0, sig_obj.l1_idx - 10)
                    render_kline_chart(
                        df_full=full_prev_df,
                        title=f"{get_display_label(p_code)}（頸線 {sig_obj.neckline:.1f}）",
                        strategy_type="w_bottom",
                        highlight_w=sig_obj,
                        initial_range_idx=(s_idx, n_prev - 1),
                        chart_height=380,
                    )
                else:
                    ind_p = compute_trend_indicators(full_prev_df, trend_cfg)
                    s_idx = max(0, sig_obj.lookback_start_idx - 12)
                    render_kline_chart(
                        df_full=full_prev_df,
                        title=f"{get_display_label(p_code)}（箱頂 {sig_obj.breakout_level:.1f}）",
                        strategy_type="trend",
                        trend_ind_full=ind_p,
                        highlight_trend=sig_obj,
                        initial_range_idx=(s_idx, n_prev - 1),
                        trend_ma_label=f"MA{trend_cfg.trend_ma_period}",
                        exit_lookback_label=trend_cfg.exit_lookback,
                        chart_height=380,
                    )
                st.caption("👆 手機可單指左右滑動、雙指縮放、長按看單日價量。")

# ==============================================================================
# Tab 3: 多股股票池統計回測（支援全市場活躍股 + 當下 20 日均量嚴格把關）
# ==============================================================================
with tab3:
    pool_mode_bt = st.radio(
        "回測選股池範圍",
        options=[
            "⭐ 精選 42 檔跨產業龍頭（極速）",
            "🌐 全市場上市＋上櫃活躍股（排除無量股）",
            "✏️ 自訂代碼清單",
        ],
        horizontal=True,
        key="pool_mode_bt",
    )

    max_bt_stocks = 250
    custom_bt_str = default_pool_str
    if pool_mode_bt.startswith("🌐"):
        max_bt_stocks = st.slider(
            "納入全市場成交額前 N 檔活躍股回測（進場時同步檢查突破當下 20 日均量達標）",
            min_value=50,
            max_value=600,
            value=250,
            step=50,
        )
    elif pool_mode_bt.startswith("✏️"):
        custom_bt_str = st.text_area(
            "回測股票池清單", value=default_pool_str, height=85, key="pool_bt_in"
        )

    max_positions = st.slider("投資組合最多同時持倉檔數（等分資金、不開槓桿）", 1, 20, 5)

    run_pool_btn = st.button(
        f"🚀 執行【{'全市場前 ' + str(max_bt_stocks) + ' 檔活躍股' if pool_mode_bt.startswith('🌐') else ('精選 42 檔' if pool_mode_bt.startswith('⭐') else '自訂股票池')}】歷史回測",
        type="primary",
        use_container_width=True,
    )

    if run_pool_btn:
        prog = st.progress(0.02, text="準備回測標的清單...")
        if pool_mode_bt.startswith("🌐"):
            eff_lots = float(min_lots_filter) if use_liquidity_filter else 100.0
            eff_val = float(min_turnover_m_filter) if use_liquidity_filter else 10.0
            tickers, _ = get_liquid_market_tickers(
                min_lots=eff_lots,
                min_turnover_m=eff_val,
                include_etf=False,
                max_stocks=max_bt_stocks,
            )
        elif pool_mode_bt.startswith("⭐"):
            tickers = list(DEFAULT_STOCK_POOL.keys())
        else:
            tickers = parse_ticker_list(custom_bt_str)

        stock_dfs_bt = batch_load_stock_data(
            tickers,
            start_date=start_str,
            end_date=end_str,
            chunk_size=75,
            progress_callback=lambda p, msg: prog.progress(min(max(p, 0.02), 0.94), text=msg),
        )
        prog.progress(0.96, text=f"正在模擬 {len(stock_dfs_bt)} 檔歷史交易與組合資金曲線...")

        st.session_state["port_res"] = run_portfolio_backtest(
            stock_dfs_bt,
            w_cfg,
            bt_cfg,
            trend_config=trend_cfg,
            max_positions=max_positions,
        )
        prog.empty()
        st.session_state["port_strat"] = strategy_type
        st.session_state["port_cnt"] = len(stock_dfs_bt)

    if "port_res" in st.session_state and st.session_state.get("port_strat") == strategy_type:
        pres = st.session_state["port_res"]
        sm = pres["all_sample_metrics"]
        pm = pres["portfolio_metrics"]

        st.markdown(
            f"**📊 全股票池總樣本統計（共檢測 {st.session_state.get('port_cnt', 0)} 檔｜已套用突破當下 20 日均量門檻）**"
        )
        render_kpi_grid(
            [
                ("組合總報酬", f"{pm['total_return_pct']:+.1f}%", "pos" if pm["total_return_pct"] > 0 else "neg"),
                ("組合年化", f"{pm['cagr_pct']:+.1f}%", "pos" if pm["cagr_pct"] > 0 else "neg"),
                ("組合 MDD", f"{pm['mdd_pct']:.1f}%", "neg" if pm["mdd_pct"] < -15 else ""),
                ("全樣本總筆數", f"{sm['total_trades']} 筆", ""),
                ("全樣本勝率", f"{sm['win_rate_pct']:.1f}%", ""),
                ("賺賠比 / 期望值", f"{sm['profit_factor']:.2f} / {sm['expectancy_pct']:+.1f}%", ""),
            ]
        )

        if not pres["equity_df"].empty:
            render_equity_chart(
                pres["equity_df"], title=f"投資組合淨值曲線（最多同時持倉 {max_positions} 檔）"
            )

        st.markdown("#### 🏆 各檔標的表現排行")
        st.dataframe(pres["per_stock_df"], use_container_width=True, hide_index=True)

        all_tr_df = trades_to_dataframe(pres["all_trades"], compact_mobile=True)
        if not all_tr_df.empty:
            with st.expander(f"📜 查看全部 {len(all_tr_df)} 筆歷史交易明細與匯出 CSV"):
                st.dataframe(all_tr_df, use_container_width=True, hide_index=True)
                full_csv = (
                    trades_to_dataframe(pres["all_trades"], compact_mobile=False)
                    .to_csv(index=False)
                    .encode("utf-8-sig")
                )
                st.download_button(
                    "📥 匯出完整交易紀錄 CSV",
                    data=full_csv,
                    file_name=f"tw_quant_{strategy_type}_{start_str}_{end_str}.csv",
                    mime="text/csv",
                )
