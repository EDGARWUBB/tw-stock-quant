"""
台股純做多量化回測 & 全市場盤後訊號（極簡手機 App 風格 UI）。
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
    page_title="台股量化",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.0rem !important;
        padding-bottom: 1.8rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        max-width: 1080px;
    }
    header[data-testid="stHeader"] { height: 2.2rem; }
    div[data-testid="stVerticalBlock"] > div { gap: 0.45rem; }
    .app-brand {
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 2.2rem;
        margin: 0;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        margin: 4px 0 6px 0;
    }
    @media (min-width: 860px) {
        .kpi-grid {
            grid-template-columns: repeat(6, 1fr);
            gap: 10px;
        }
    }
    .kpi-card {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.16);
        border-radius: 9px;
        padding: 7px 6px;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.72rem;
        opacity: 0.72;
        margin-bottom: 1px;
        white-space: nowrap;
    }
    .kpi-val {
        font-size: 0.98rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .pos-val { color: #ef4444; }
    .neg-val { color: #10b981; }
    .trade-pill {
        background: rgba(79, 70, 229, 0.07);
        border-left: 3px solid #4f46e5;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.82rem;
        line-height: 1.45;
        margin: 2px 0 4px 0;
    }
    .scan-pill {
        background: rgba(16, 185, 129, 0.09);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 0.82rem;
        margin: 4px 0;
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


# ---------------- 頂部極簡導覽列：品牌 + 策略切換 + 浮動設定鈕 ----------------
h_c1, h_c2, h_c3 = st.columns([1.1, 1.8, 0.9], vertical_alignment="center")
with h_c1:
    st.markdown('<div class="app-brand">📈 台股量化</div>', unsafe_allow_html=True)
with h_c2:
    strategy_choice = st.radio(
        "策略",
        options=["🚀 箱型突破", "📐 W 底"],
        horizontal=True,
        label_visibility="collapsed",
    )
    strategy_type = "trend" if strategy_choice.startswith("🚀") else "w_bottom"
with h_c3:
    with st.popover("⚙️ 參數", use_container_width=True):
        st.markdown("**回測區間**")
        dc1, dc2 = st.columns(2)
        with dc1:
            start_date_val = st.date_input("起始", value=dt.date(2021, 1, 1), min_value=dt.date(2012, 1, 1))
        with dc2:
            end_date_val = st.date_input("結束", value=dt.date.today())

        st.divider()
        st.markdown("**💧 無量股過濾（當日 & 20日均量）**")
        use_liquidity_filter = st.checkbox("啟用流動性濾網", value=True)
        min_lots_filter = st.slider("最低張數 (張)", 100, 5000, 1000, 100, disabled=not use_liquidity_filter)
        min_turnover_m_filter = st.slider(
            "或高價股最低成交值 (百萬)", 0, 300, 50, 10, disabled=not use_liquidity_filter
        )

        st.divider()
        if strategy_type == "trend":
            st.markdown("**🚀 箱型突破設定**")
            entry_lookback = st.slider("箱型天數 N (日)", 10, 60, 20, 5)
            exit_lookback = st.slider("防守出場 M (日低點)", 5, 30, 10, 1)
            use_box_tightness_filter = st.checkbox("限制真箱型振幅上限", value=True)
            max_box_height_pct = st.slider(
                "箱幅上限 (%)", 10.0, 50.0, 25.0, 1.0, disabled=not use_box_tightness_filter
            )
            use_box_reentry_stop = st.checkbox("假突破跌回箱型停損", value=True)
            box_reentry_stop_pct = st.slider(
                "跌回箱頂下方 (%)", 1.0, 6.0, 2.5, 0.5, disabled=not use_box_reentry_stop
            )
            use_ma_filter = st.checkbox("季線多頭濾網", value=True)
            trend_ma_period = st.select_slider(
                "趨勢均線", options=[20, 60, 120, 200], value=60, disabled=not use_ma_filter
            )
            require_ma_align = st.checkbox("MA20 ≥ 趨勢均線", value=True, disabled=not use_ma_filter)
            use_vol_filter = st.checkbox("量能放大濾網", value=True)
            vol_multiplier = st.slider("量比倍數", 1.0, 3.0, 1.3, 0.1, disabled=not use_vol_filter)
            use_channel_exit = st.checkbox(f"跌破 {exit_lookback} 日低點出場", value=True)

            pivot_window, min_bars, max_bars = 5, 10, 60
            min_foot_diff, max_foot_diff, min_depth_pct = -3.0, 5.0, 6.0
            use_foot_stop, use_target_tp, target_multiplier = True, False, 1.2
        else:
            st.markdown("**📐 W 底設定**")
            pivot_window = st.slider("轉折確認 k (天)", 3, 12, 5)
            min_bars, max_bars = st.slider("兩腳間隔 (日)", 8, 90, (10, 60))
            min_depth_pct = st.slider("頸線深度 (%)", 3.0, 20.0, 6.0, 0.5)
            min_foot_diff, max_foot_diff = st.slider("兩腳價差 (%)", -8.0, 12.0, (-3.0, 5.0), 0.5)
            use_vol_filter = st.checkbox("量能放大濾網", value=True)
            vol_multiplier = st.slider("量比倍數", 1.0, 3.0, 1.3, 0.1, disabled=not use_vol_filter)
            use_foot_stop = st.checkbox("跌破右腳停損", value=True)
            use_target_tp = st.checkbox("等幅目標停利", value=True)
            target_multiplier = st.slider("等幅倍數", 0.6, 2.5, 1.2, 0.1, disabled=not use_target_tp)

            entry_lookback, exit_lookback, use_ma_filter = 20, 10, True
            trend_ma_period, require_ma_align, use_channel_exit = 60, True, True
            use_box_tightness_filter, max_box_height_pct = True, 25.0
            use_box_reentry_stop, box_reentry_stop_pct = True, 2.5

        st.divider()
        st.markdown("**🛡️ 風控與成本**")
        use_chase_filter = st.checkbox("隔日開盤跳空過高不追買", value=True)
        max_entry_chase_pct = st.slider("跳空上限 (%)", 2.0, 12.0, 5.0, 0.5, disabled=not use_chase_filter)
        use_pct_stop = st.checkbox("固定停損", value=True)
        stop_loss_pct = st.slider("停損 (%)", 3.0, 15.0, 7.0, 0.5, disabled=not use_pct_stop)
        use_trailing_stop = st.checkbox("移動停損", value=True)
        trailing_stop_pct = st.slider(
            "高點回落 (%)",
            5.0,
            25.0,
            12.0 if strategy_type == "trend" else 10.0,
            0.5,
            disabled=not use_trailing_stop,
        )
        use_time_stop = st.checkbox("持有天數上限", value=(strategy_type == "w_bottom"))
        max_hold_days = st.slider("最長天數", 15, 120, 45, 5, disabled=not use_time_stop)
        initial_capital = st.number_input("初始資金", 100_000, 100_000_000, 1_000_000, 100_000)
        fee_discount = st.number_input("手續費折數", 0.10, 1.00, 0.28, 0.02)
        slippage_pct = st.number_input("滑價 (%)", 0.0, 1.0, 0.10, 0.05)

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

# ---------------- 精簡 3 分頁 ----------------
tab1, tab2, tab3 = st.tabs(["📊 看圖", "🔍 找標的", "🗂️ 統計"])

# ==============================================================================
# Tab 1: 極簡單股看圖回測（首屏即 K 線圖！）
# ==============================================================================
with tab1:
    if "active_ticker" not in st.session_state:
        st.session_state["active_ticker"] = "2330"

    c_in, c_hot = st.columns([2.2, 1.0], vertical_alignment="bottom")
    with c_in:
        raw_code_in = st.text_input(
            "台股代碼",
            value=st.session_state["active_ticker"],
            placeholder="輸入代碼如 2330、2454、8069",
            label_visibility="collapsed",
        )
        if raw_code_in.strip():
            st.session_state["active_ticker"] = normalize_code(raw_code_in)
    with c_hot:
        with st.popover("⭐ 熱門股", use_container_width=True):
            hot_pick = st.selectbox(
                "快速切換",
                options=[f"{c} {v[0]}" for c, v in DEFAULT_STOCK_POOL.items()],
                index=0,
                label_visibility="collapsed",
            )
            if st.button("套用", use_container_width=True):
                st.session_state["active_ticker"] = hot_pick.split()[0]
                st.rerun()

    target_code = st.session_state["active_ticker"]
    if target_code:
        with st.spinner(f"載入 {get_display_label(target_code)}..."):
            df_single = load_stock_data(target_code, start_date=start_str, end_date=end_str)

        if df_single.empty:
            st.error(f"查無 `{target_code}` 資料")
        else:
            res = simulate_stock_trades(
                target_code, df_single, w_cfg, bt_cfg, trend_config=trend_cfg
            )
            m = res["metrics"]
            trades_list: List[TradeRecord] = res["trades"]

            # 精簡焦點選單
            focus_options: List[str] = []
            focus_map: Dict[str, tuple] = {}

            if strategy_type == "w_bottom" and res["forming_patterns"]:
                fp = res["forming_patterns"][-1]
                k_f = f"👀 觀察中 (頸線 {fp.neckline:g})"
                focus_options.append(k_f)
                focus_map[k_f] = ("forming_w", fp)
            elif strategy_type == "trend" and res["near_trend_signal"] is not None:
                ns = res["near_trend_signal"]
                dist_now = (ns.breakout_level - ns.signal_close) / ns.breakout_level * 100.0
                if dist_now <= 5.0:
                    k_n = f"👀 蓄勢中 (箱頂 {ns.breakout_level:g})"
                    focus_options.append(k_n)
                    focus_map[k_n] = ("near_trend", ns)

            for idx_rev in range(len(trades_list) - 1, -1, -1):
                tr = trades_list[idx_rev]
                dot = "🟢" if tr.net_return_pct > 0 else "🔴"
                lbl = f"#{idx_rev + 1} {tr.entry_date} ({dot} {tr.net_return_pct:+.1f}%)"
                focus_options.append(lbl)
                focus_map[lbl] = ("trade", tr)

            for lbl, bars_cnt in [("近 3 月", 62), ("近 6 月", 125), ("近 1 年", 250), ("全部", len(df_single))]:
                focus_options.append(lbl)
                focus_map[lbl] = ("bars", bars_cnt)

            default_idx = 0
            for i_opt, o_name in enumerate(focus_options):
                if o_name.startswith("#"):
                    default_idx = i_opt
                    break

            chosen_focus = st.selectbox(
                "焦點",
                options=focus_options,
                index=default_idx,
                label_visibility="collapsed",
            )

            mode_type, mode_payload = focus_map[chosen_focus]
            n_total = len(df_single)
            ind_full = (
                res["indicator_df"]
                if (strategy_type == "trend" and not res["indicator_df"].empty)
                else compute_trend_indicators(df_single, trend_cfg)
            )

            focus_tr_obj, hi_w_obj, hi_trend_obj = None, None, None
            init_range = (max(0, n_total - 75), n_total - 1)
            pill_html = ""

            if mode_type == "trade":
                focus_tr_obj = mode_payload
                init_range = focus_tr_obj.focus_slice_bounds(n_total)
                if focus_tr_obj.w_pattern is not None:
                    hi_w_obj = focus_tr_obj.w_pattern
                    pill_html = (
                        f"L1 <b>{hi_w_obj.l1_low:g}</b> · 頸 <b>{hi_w_obj.neckline:g}</b> · L2 <b>{hi_w_obj.l2_low:g}</b> ｜ "
                        f"買 <b>{focus_tr_obj.entry_price:g}</b> → 出 <b>{focus_tr_obj.exit_price:g}</b> "
                        f"(<b>{focus_tr_obj.net_return_pct:+.1f}%</b> {focus_tr_obj.exit_reason})"
                    )
                elif focus_tr_obj.trend_signal is not None:
                    hi_trend_obj = focus_tr_obj.trend_signal
                    pill_html = (
                        f"箱 <b>{hi_trend_obj.box_low:g}~{hi_trend_obj.breakout_level:g}</b> ({hi_trend_obj.box_height_pct:.0f}%) ｜ "
                        f"買 <b>{focus_tr_obj.entry_price:g}</b> → 出 <b>{focus_tr_obj.exit_price:g}</b> "
                        f"(<b>{focus_tr_obj.net_return_pct:+.1f}%</b> {focus_tr_obj.exit_reason})"
                    )
            elif mode_type == "forming_w":
                hi_w_obj = mode_payload
                init_range = (max(0, hi_w_obj.l1_idx - 10), n_total - 1)
                pill_html = f"👀 L1 <b>{hi_w_obj.l1_low:g}</b> · L2 <b>{hi_w_obj.l2_low:g}</b> · 待破頸線 <b>{hi_w_obj.neckline:g}</b>"
            elif mode_type == "near_trend":
                hi_trend_obj = mode_payload
                init_range = (max(0, hi_trend_obj.lookback_start_idx - 10), n_total - 1)
                pill_html = f"👀 收盤 <b>{hi_trend_obj.signal_close:g}</b> · 箱頂 <b>{hi_trend_obj.breakout_level:g}</b> ({hi_trend_obj.box_height_pct:.0f}%)"
            else:
                init_range = (max(0, n_total - int(mode_payload)), n_total - 1)

            # K 線圖放在最顯眼的首屏位置！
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
                chart_height=360,
            )

            if pill_html:
                st.markdown(f'<div class="trade-pill">{pill_html}</div>', unsafe_allow_html=True)

            # 緊湊 3x2 KPI 卡片
            render_kpi_grid(
                [
                    ("總報酬", f"{m['total_return_pct']:+.1f}%", "pos" if m["total_return_pct"] > 0 else ("neg" if m["total_return_pct"] < 0 else "")),
                    ("年化", f"{m['cagr_pct']:+.1f}%", "pos" if m["cagr_pct"] > 0 else ("neg" if m["cagr_pct"] < 0 else "")),
                    ("勝率", f"{m['win_rate_pct']:.0f}%", ""),
                    ("賺賠比", f"{m['profit_factor']:.2f}", ""),
                    ("MDD", f"{m['mdd_pct']:.1f}%", "neg" if m["mdd_pct"] < -15 else ""),
                    ("筆數", f"{m['total_trades']}筆", ""),
                ]
            )

            # 次要資訊全部預設收合，不再拉長頁面
            with st.expander("📈 資金曲線", expanded=False):
                render_equity_chart(res["equity_df"], title=f"{get_display_label(target_code)} 資金淨值")

            with st.expander(f"📋 交易明細 ({len(trades_list)} 筆)", expanded=False):
                if not trades_list:
                    st.caption("目前條件下無交易紀錄，可點右上角「⚙️ 參數」放寬條件。")
                else:
                    st.dataframe(
                        trades_to_dataframe(trades_list, compact_mobile=True),
                        use_container_width=True,
                        hide_index=True,
                    )

# ==============================================================================
# Tab 2: 極簡盤後找標的
# ==============================================================================
with tab2:
    s_c1, s_c2 = st.columns([2.2, 1.0], vertical_alignment="center")
    with s_c1:
        pool_mode_scan = st.radio(
            "範圍",
            options=["🌐 全市場", "⭐ 精選42檔", "✏️ 自訂"],
            horizontal=True,
            label_visibility="collapsed",
            key="pool_mode_scan",
        )
    with s_c2:
        with st.popover("篩選條件", use_container_width=True):
            recent_bars_scan = st.slider("近 N 日內突破", 1, 10, 3)
            watch_dist_scan = st.slider("觀察名單距突破 (%)", 1.0, 8.0, 3.0, 0.5)
            max_scan_stocks = st.slider("全市場上限檔數", 100, 800, 550, 50)
            include_etf_scan = st.checkbox("納入 ETF", value=False)
            force_scan_refresh = st.checkbox("強制重抓日K", value=False)

    custom_scan_str = default_pool_str
    if pool_mode_scan == "✏️ 自訂":
        custom_scan_str = st.text_area(
            "自訂代碼", value=default_pool_str, height=70, label_visibility="collapsed", key="custom_scan_in"
        )

    if st.button("🔍 開始掃描", type="primary", use_container_width=True):
        prog_s = st.progress(0.02, text="準備股票清單...")
        if pool_mode_scan == "🌐 全市場":
            eff_lots = float(min_lots_filter) if use_liquidity_filter else 100.0
            eff_val = float(min_turnover_m_filter) if use_liquidity_filter else 10.0
            scan_tickers, total_univ = get_liquid_market_tickers(
                min_lots=eff_lots,
                min_turnover_m=eff_val,
                include_etf=include_etf_scan,
                max_stocks=max_scan_stocks,
                force_refresh=force_scan_refresh,
            )
        elif pool_mode_scan == "⭐ 精選42檔":
            scan_tickers = list(DEFAULT_STOCK_POOL.keys())
            total_univ = len(scan_tickers)
        else:
            scan_tickers = parse_ticker_list(custom_scan_str)
            total_univ = len(scan_tickers)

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
        prog_s.progress(0.97, text="計算突破訊號...")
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

    if "scan_breakout" in st.session_state and st.session_state.get("scan_strategy") == strategy_type:
        df_b = st.session_state["scan_breakout"]
        df_w = st.session_state["scan_watch"]
        scan_dfs_cached = st.session_state["scan_dfs"]
        sig_lookup_cached = st.session_state["scan_lookup"]
        univ_cnt, loaded_cnt = st.session_state.get("scan_summary", (0, len(scan_dfs_cached)))

        st.markdown(
            f'<div class="scan-pill">母體 <b>{univ_cnt}</b> 檔 → 有量 <b>{loaded_cnt}</b> 檔 ｜ '
            f"突破 <b>{len(df_b)}</b> ｜ 觀察 <b>{len(df_w)}</b></div>",
            unsafe_allow_html=True,
        )

        # 用子分頁切換，避免上下兩張長表把頁面拉太長
        st_a, st_b = st.tabs([f"🔥 已突破 ({len(df_b)})", f"👀 觀察中 ({len(df_w)})"])
        with st_a:
            if df_b.empty:
                st.caption("無符合標的")
            else:
                st.dataframe(df_b, use_container_width=True, hide_index=True, height=240)
        with st_b:
            if df_w.empty:
                st.caption("無符合標的")
            else:
                st.dataframe(df_w, use_container_width=True, hide_index=True, height=240)

        preview_opts = [f"🔥 {r['代碼']} {r['名稱']}" for _, r in df_b.iterrows()] + [
            f"👀 {r['代碼']} {r['名稱']} (差{r['距突破(%)']}%)" for _, r in df_w.iterrows()
        ]
        if preview_opts:
            chosen_prev = st.selectbox("點選看圖", options=preview_opts, label_visibility="collapsed")
            is_brk = chosen_prev.startswith("🔥")
            p_code = chosen_prev.split()[1]
            sig_obj = sig_lookup_cached.get(f"{'A' if is_brk else 'B'}:{p_code}")
            full_prev_df = scan_dfs_cached.get(p_code, pd.DataFrame())

            if not full_prev_df.empty and sig_obj is not None:
                n_prev = len(full_prev_df)
                if strategy_type == "w_bottom":
                    render_kline_chart(
                        df_full=full_prev_df,
                        title=f"{get_display_label(p_code)} (頸 {sig_obj.neckline:g})",
                        strategy_type="w_bottom",
                        highlight_w=sig_obj,
                        initial_range_idx=(max(0, sig_obj.l1_idx - 10), n_prev - 1),
                        chart_height=350,
                    )
                else:
                    ind_p = compute_trend_indicators(full_prev_df, trend_cfg)
                    render_kline_chart(
                        df_full=full_prev_df,
                        title=f"{get_display_label(p_code)} (箱幅 {sig_obj.box_height_pct:.0f}%)",
                        strategy_type="trend",
                        trend_ind_full=ind_p,
                        highlight_trend=sig_obj,
                        initial_range_idx=(max(0, sig_obj.lookback_start_idx - 10), n_prev - 1),
                        trend_ma_label=f"MA{trend_cfg.trend_ma_period}",
                        exit_lookback_label=trend_cfg.exit_lookback,
                        chart_height=350,
                    )

# ==============================================================================
# Tab 3: 極簡組合統計回測
# ==============================================================================
with tab3:
    b_c1, b_c2 = st.columns([2.2, 1.0], vertical_alignment="center")
    with b_c1:
        pool_mode_bt = st.radio(
            "回測池",
            options=["⭐ 精選42檔", "🌐 全市場", "✏️ 自訂"],
            horizontal=True,
            label_visibility="collapsed",
            key="pool_mode_bt",
        )
    with b_c2:
        with st.popover("組合設定", use_container_width=True):
            max_bt_stocks = st.slider("全市場前 N 檔", 50, 600, 250, 50)
            max_positions = st.slider("最多同時持倉", 1, 20, 5)

    custom_bt_str = default_pool_str
    if pool_mode_bt == "✏️ 自訂":
        custom_bt_str = st.text_area(
            "自訂回測代碼", value=default_pool_str, height=70, label_visibility="collapsed", key="pool_bt_in"
        )

    if st.button("🚀 執行組合回測", type="primary", use_container_width=True):
        prog = st.progress(0.02, text="載入標的...")
        if pool_mode_bt == "🌐 全市場":
            eff_lots = float(min_lots_filter) if use_liquidity_filter else 100.0
            eff_val = float(min_turnover_m_filter) if use_liquidity_filter else 10.0
            tickers, _ = get_liquid_market_tickers(
                min_lots=eff_lots, min_turnover_m=eff_val, include_etf=False, max_stocks=max_bt_stocks
            )
        elif pool_mode_bt == "⭐ 精選42檔":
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
        prog.progress(0.96, text="模擬交易中...")
        st.session_state["port_res"] = run_portfolio_backtest(
            stock_dfs_bt, w_cfg, bt_cfg, trend_config=trend_cfg, max_positions=max_positions
        )
        prog.empty()
        st.session_state["port_strat"] = strategy_type
        st.session_state["port_cnt"] = len(stock_dfs_bt)

    if "port_res" in st.session_state and st.session_state.get("port_strat") == strategy_type:
        pres = st.session_state["port_res"]
        sm = pres["all_sample_metrics"]
        pm = pres["portfolio_metrics"]

        render_kpi_grid(
            [
                ("組合報酬", f"{pm['total_return_pct']:+.1f}%", "pos" if pm["total_return_pct"] > 0 else "neg"),
                ("年化", f"{pm['cagr_pct']:+.1f}%", "pos" if pm["cagr_pct"] > 0 else "neg"),
                ("MDD", f"{pm['mdd_pct']:.1f}%", "neg" if pm["mdd_pct"] < -15 else ""),
                ("總樣本", f"{sm['total_trades']}筆", ""),
                ("平均勝率", f"{sm['win_rate_pct']:.0f}%", ""),
                ("PF / 期望", f"{sm['profit_factor']:.2f} / {sm['expectancy_pct']:+.1f}%", ""),
            ]
        )

        if not pres["equity_df"].empty:
            render_equity_chart(
                pres["equity_df"],
                title=f"組合淨值 ({st.session_state.get('port_cnt', 0)} 檔 / 上限 {max_positions} 檔)",
                chart_height=270,
            )

        with st.expander("🏆 個股表現排行", expanded=False):
            st.dataframe(pres["per_stock_df"], use_container_width=True, hide_index=True)

        all_tr_df = trades_to_dataframe(pres["all_trades"], compact_mobile=True)
        if not all_tr_df.empty:
            with st.expander(f"📜 全部交易明細 ({len(all_tr_df)} 筆) & 匯出 CSV", expanded=False):
                st.dataframe(all_tr_df, use_container_width=True, hide_index=True)
                full_csv = (
                    trades_to_dataframe(pres["all_trades"], compact_mobile=False)
                    .to_csv(index=False)
                    .encode("utf-8-sig")
                )
                st.download_button(
                    "📥 匯出 CSV",
                    data=full_csv,
                    file_name=f"tw_quant_{strategy_type}_{start_str}_{end_str}.csv",
                    mime="text/csv",
                )
