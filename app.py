"""
台股純做多（Long-Only）量化回測 & 每日盤後訊號系統（Mobile-First 手機友善版）。
支援兩大純做多策略一鍵切換：
1. 🚀 順勢突破追蹤（海龜 N 日新高突破 + 均線多頭濾網 + M 日低點通道出場）
2. 📐 W 底（雙重底）頸線突破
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
from charts import plot_equity_and_drawdown, plot_kline_chart
from data_loader import load_stock_data
from patterns.trend_breakout import TrendBreakoutConfig, compute_trend_indicators
from patterns.w_bottom import WBottomConfig
from scanner import scan_daily_signals
from stock_universe import (
    DEFAULT_STOCK_POOL,
    get_display_label,
    normalize_code,
    parse_ticker_list,
)

st.set_page_config(
    page_title="台股量化回測 & 盤後訊號",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- 手機優先響應式 CSS 樣式 ----------------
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
    """以手機 3x2 / 電腦 6x1 網格渲染績效指標，避免手機垂直無限拉長。"""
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


st.markdown("### 📈 台股純做多量化回測 & 盤後訊號")

# ---------------- 頂部一鍵策略切換（手機不用點開側邊欄也能秒切） ----------------
strategy_choice = st.radio(
    "選擇純做多量化策略（絕不做空，弱勢空頭股自動觀望避開）",
    options=[
        "🚀 順勢突破追蹤（N日新高 + 季線多頭）",
        "📐 W 底突破（雙重底頸線突破）",
    ],
    horizontal=True,
)
strategy_type = "trend" if strategy_choice.startswith("🚀") else "w_bottom"

# ---------------- 手機友善折疊參數面板（就地展開，免找左上角小箭頭） ----------------
with st.expander("⚙️ 點此調整策略參數、停損停利與回測區間", expanded=False):
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        start_date_val = st.date_input(
            "回測起始日", value=dt.date(2021, 1, 1), min_value=dt.date(2012, 1, 1)
        )
    with p_col2:
        end_date_val = st.date_input("回測結束日", value=dt.date.today())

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
        # W 底預設值佔位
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
        # 順勢預設值佔位
        entry_lookback, exit_lookback, use_ma_filter = 20, 10, True
        trend_ma_period, require_ma_align, use_channel_exit = 60, True, True

    st.markdown("**🛡️ 通用風控與台股交易成本**")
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
)

trend_cfg = TrendBreakoutConfig(
    entry_lookback=entry_lookback,
    exit_lookback=exit_lookback,
    use_ma_filter=use_ma_filter,
    trend_ma_period=trend_ma_period,
    require_ma_alignment=require_ma_align,
    use_vol_filter=use_vol_filter,
    vol_multiplier=vol_multiplier,
)

bt_cfg = BacktestConfig(
    strategy_type=strategy_type,
    initial_capital=float(initial_capital),
    position_pct=100.0,
    fee_discount=float(fee_discount),
    slippage_pct=float(slippage_pct),
    use_pct_stop=use_pct_stop,
    stop_loss_pct=float(stop_loss_pct),
    use_trailing_stop=use_trailing_stop,
    trailing_stop_pct=float(trailing_stop_pct),
    use_time_stop=use_time_stop,
    max_hold_days=int(max_hold_days),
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
# Tab 1: 單股特寫回測（預設自動放大最新一筆訊號，手機一眼看清腳位與突破線）
# ==============================================================================
with tab1:
    col_s1, col_s2 = st.columns([1.5, 1])
    with col_s1:
        preset_list = [f"{c} {v[0]}" for c, v in DEFAULT_STOCK_POOL.items()] + ["✏️ 自訂代碼"]
        picked_stock = st.selectbox("選擇台股標的", options=preset_list, index=0)
    with col_s2:
        if picked_stock == "✏️ 自訂代碼":
            raw_code_in = st.text_input("輸入代碼 (如 2330 / 8069)", value="2330")
        else:
            raw_code_in = st.text_input("或直接輸入任意台股代碼", value=picked_stock.split()[0])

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

            # 手機友善 3x2 緊湊 KPI 卡片網格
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

            # ---- 建立「單筆交易特寫 / 近期視窗」選單（解決全部擠成一坨的問題！） ----
            focus_options: List[str] = []
            focus_map: Dict[str, tuple] = {}

            # 若有最新尚未過期的成形中觀察訊號，放最前面方便看最新狀態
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

            # 每一筆歷史交易獨立特寫（由新到舊排列，預設看最新一筆！）
            for idx_rev in range(len(trades_list) - 1, -1, -1):
                tr = trades_list[idx_rev]
                sign_icon = "🟢" if tr.net_return_pct > 0 else "🔴"
                opt_lbl = f"🎯 特寫第 {idx_rev + 1} 筆：{tr.entry_date} ({sign_icon} {tr.net_return_pct:+.1f}%)"
                focus_options.append(opt_lbl)
                focus_map[opt_lbl] = ("trade", tr)

            # 固定時間跨度選項
            for lbl, bars_cnt in [
                ("📅 最近 3 個月 (約 60 根 K 線)", 62),
                ("📅 最近 6 個月 (約 120 根 K 線)", 125),
                ("📅 最近 1 年", 250),
                ("🌐 全部回測區間 (總覽)", len(df_single)),
            ]:
                focus_options.append(lbl)
                focus_map[lbl] = ("bars", bars_cnt)

            # 預設選第一個特寫（若有交易則預設選最新一筆交易特寫！）
            default_focus_idx = 0
            for i_opt, opt_name in enumerate(focus_options):
                if opt_name.startswith("🎯"):
                    default_focus_idx = i_opt
                    break

            c_f1, c_f2 = st.columns([2.3, 1])
            with c_f1:
                chosen_focus = st.selectbox(
                    "🔍 K 線放大檢視焦點（切換單筆交易可看清完整轉折與突破線）",
                    options=focus_options,
                    index=default_focus_idx,
                )
            with c_f2:
                enable_zoom = st.checkbox(
                    "🖐️ 開啟圖表拖曳縮放",
                    value=False,
                    help="手機瀏覽預設鎖定圖表避免上下滑網頁時卡住；勾選後即可自由雙指縮放與左右拖曳。",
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

            if mode_type == "trade":
                focus_tr_obj = mode_payload
                s_i, e_i = focus_tr_obj.focus_slice_bounds(n_total)
                df_slice = df_single.iloc[s_i:e_i].reset_index(drop=True)
                ind_slice = ind_full.iloc[s_i:e_i].reset_index(drop=True)

                if focus_tr_obj.w_pattern is not None:
                    hi_w_obj = focus_tr_obj.w_pattern
                    st.markdown(
                        f'<div class="spot-banner">'
                        f"<b>📐 W 底結構特寫</b>｜"
                        f"左腳 L1：<b>{hi_w_obj.l1_date} ({hi_w_obj.l1_low:.1f})</b> → "
                        f"頸線：<b>{hi_w_obj.neckline:.1f}</b> → "
                        f"右腳 L2：<b>{hi_w_obj.l2_date} ({hi_w_obj.l2_low:.1f})</b><br>"
                        f"🚀 隔日買進：<b>{focus_tr_obj.entry_date} ({focus_tr_obj.entry_price})</b> → "
                        f"出場：<b>{focus_tr_obj.exit_date} ({focus_tr_obj.exit_price})</b>｜"
                        f"含稅費淨報酬：<b>{focus_tr_obj.net_return_pct:+.2f}%</b>（{focus_tr_obj.exit_reason}）"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                elif focus_tr_obj.trend_signal is not None:
                    hi_trend_obj = focus_tr_obj.trend_signal
                    st.markdown(
                        f'<div class="spot-banner">'
                        f"<b>🚀 順勢突破特寫</b>｜"
                        f"突破 {trend_cfg.entry_lookback} 日箱頂價：<b>{hi_trend_obj.breakout_level:.1f}</b>（量比 {hi_trend_obj.vol_ratio}x）｜"
                        f"進場時 {trend_cfg.exit_lookback} 日防守價：<b>{hi_trend_obj.defense_low:.1f}</b><br>"
                        f"▲ 隔日買進：<b>{focus_tr_obj.entry_date} ({focus_tr_obj.entry_price})</b> → "
                        f"▼ 出場：<b>{focus_tr_obj.exit_date} ({focus_tr_obj.exit_price})</b>｜"
                        f"含稅費淨報酬：<b>{focus_tr_obj.net_return_pct:+.2f}%</b>（{focus_tr_obj.exit_reason}）"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            elif mode_type == "forming_w":
                hi_w_obj = mode_payload
                s_i = max(0, hi_w_obj.l1_idx - 10)
                df_slice = df_single.iloc[s_i:].reset_index(drop=True)
                ind_slice = ind_full.iloc[s_i:].reset_index(drop=True)
                st.markdown(
                    f'<div class="spot-banner">'
                    f"<b>👀 成形中 W 底觀察</b>｜左腳 L1：<b>{hi_w_obj.l1_date} ({hi_w_obj.l1_low:.1f})</b> ｜ "
                    f"右腳 L2：<b>{hi_w_obj.l2_date} ({hi_w_obj.l2_low:.1f})</b> ｜ "
                    f"待突破頸線：<b>{hi_w_obj.neckline:.1f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            elif mode_type == "near_trend":
                hi_trend_obj = mode_payload
                s_i = max(0, hi_trend_obj.lookback_start_idx - 10)
                df_slice = df_single.iloc[s_i:].reset_index(drop=True)
                ind_slice = ind_full.iloc[s_i:].reset_index(drop=True)
                st.markdown(
                    f'<div class="spot-banner">'
                    f"<b>👀 多頭蓄勢觀察</b>｜最新收盤：<b>{hi_trend_obj.signal_close:.1f}</b> ｜ "
                    f"待突破 {trend_cfg.entry_lookback} 日箱頂：<b>{hi_trend_obj.breakout_level:.1f}</b> ｜ "
                    f"防守支撐：<b>{hi_trend_obj.defense_low:.1f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            else:
                bars_n = int(mode_payload)
                df_slice = df_single.tail(bars_n).reset_index(drop=True)
                ind_slice = ind_full.tail(bars_n).reset_index(drop=True)

            fig_k = plot_kline_chart(
                df_view=df_slice,
                title=f"{get_display_label(target_code)}（顯示 {len(df_slice)} 根日K）",
                strategy_type=strategy_type,
                w_patterns=res["patterns"] if hi_w_obj is None else None,
                highlight_w=hi_w_obj,
                trend_ind_view=ind_slice,
                highlight_trend=hi_trend_obj,
                trades=trades_list if focus_tr_obj is None else None,
                focus_trade=focus_tr_obj,
                enable_touch_zoom=enable_zoom,
                trend_ma_label=f"MA{trend_cfg.trend_ma_period}",
                exit_lookback_label=trend_cfg.exit_lookback,
            )
            st.plotly_chart(
                fig_k,
                use_container_width=True,
                config={"displayModeBar": enable_zoom, "scrollZoom": enable_zoom},
            )

            with st.expander("📈 查看完整期間資金曲線 vs. 買進持有", expanded=False):
                fig_eq = plot_equity_and_drawdown(
                    res["equity_df"],
                    title=f"{get_display_label(target_code)} 資金淨值與水下回撤",
                    enable_touch_zoom=enable_zoom,
                )
                st.plotly_chart(
                    fig_eq,
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

            st.markdown("#### 📋 歷史交易明細")
            if not trades_list:
                st.info("此區間無觸發交易，可點開上方「⚙️ 調整策略參數」放寬條件或切換標的。")
            else:
                show_full_cols = st.checkbox("顯示完整詳細欄位", value=False)
                t_df = trades_to_dataframe(trades_list, compact_mobile=not show_full_cols)
                st.dataframe(t_df, use_container_width=True, hide_index=True)

# ==============================================================================
# Tab 2: 每日盤後找標的（放第二格方便手機每天收盤點開直接掃描看特寫圖！）
# ==============================================================================
with tab2:
    st.caption(
        "已內建 42 檔橫跨半導體、AI、金融、電信防禦、內需食品、重電、航運與高股息/債券 ETF 的標的池，多頭或空頭資金輪動時皆能篩出多頭強勢突破股。"
    )
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        recent_bars_scan = st.slider("篩選最近 N 個交易日內剛突破", 1, 10, 3)
    with sc_col2:
        watch_dist_scan = st.slider("觀察名單：距突破價差距上限 (%)", 1.0, 8.0, 3.5, 0.5)

    with st.expander("📝 編輯掃描股票池清單（預設 42 檔多產業龍頭）", expanded=False):
        pool_text_scan = st.text_area(
            "代碼清單（逗號或空白分隔）", value=default_pool_str, height=90, key="pool_scan_in"
        )
        force_scan_refresh = st.checkbox("強制重新連線抓取最新收盤價", value=False)

    scan_btn = st.button(
        f"🔍 立即掃描最新【{'順勢突破' if strategy_type == 'trend' else 'W底突破'}】標的",
        type="primary",
        use_container_width=True,
    )

    if scan_btn:
        scan_tickers = parse_ticker_list(pool_text_scan)
        scan_dfs: Dict[str, pd.DataFrame] = {}
        scan_start = (dt.date.today() - dt.timedelta(days=450)).isoformat()
        today_iso = dt.date.today().isoformat()

        prog_s = st.progress(0.0, text="正在掃描多產業台股池...")
        for idx, code in enumerate(scan_tickers):
            prog_s.progress(
                (idx + 1) / len(scan_tickers),
                text=f"掃描中 ({idx + 1}/{len(scan_tickers)})：{get_display_label(code)}",
            )
            df_s = load_stock_data(
                code,
                start_date=scan_start,
                end_date=today_iso,
                force_refresh=force_scan_refresh,
            )
            if not df_s.empty:
                scan_dfs[code] = df_s
        prog_s.empty()

        df_b, df_w, sig_lookup = scan_daily_signals(
            scan_dfs,
            w_cfg,
            strategy_type=strategy_type,
            trend_config=trend_cfg,
            recent_breakout_bars=recent_bars_scan,
            watch_distance_pct=watch_dist_scan,
            stop_loss_pct=bt_cfg.stop_loss_pct,
            target_multiplier=bt_cfg.target_multiplier,
        )
        st.session_state["scan_strategy"] = strategy_type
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
            preview_opts.append(f"🔥 [已突破] {r['代碼']} {r['名稱']}")
        for _, r in df_w.iterrows():
            preview_opts.append(f"👀 [觀察中] {r['代碼']} {r['名稱']} (差 {r['距突破(%)']}%)")

        if preview_opts:
            st.divider()
            chosen_prev = st.selectbox("🖼️ 點選標的查看放大特寫 K 線圖", options=preview_opts)
            is_brk = "[已突破]" in chosen_prev
            p_code = chosen_prev.split()[2]
            lookup_key = f"{'A' if is_brk else 'B'}:{p_code}"

            full_prev_df = scan_dfs_cached.get(p_code, pd.DataFrame())
            sig_obj = sig_lookup_cached.get(lookup_key)

            if not full_prev_df.empty and sig_obj is not None:
                if strategy_type == "w_bottom":
                    s_idx = max(0, sig_obj.l1_idx - 10)
                    sub_df = full_prev_df.iloc[s_idx:].reset_index(drop=True)
                    fig_p = plot_kline_chart(
                        df_view=sub_df,
                        title=f"{get_display_label(p_code)} — W 底特寫（頸線 {sig_obj.neckline:.1f}）",
                        strategy_type="w_bottom",
                        highlight_w=sig_obj,
                    )
                else:
                    ind_p = compute_trend_indicators(full_prev_df, trend_cfg)
                    s_idx = max(0, sig_obj.lookback_start_idx - 12)
                    sub_df = full_prev_df.iloc[s_idx:].reset_index(drop=True)
                    sub_ind = ind_p.iloc[s_idx:].reset_index(drop=True)
                    fig_p = plot_kline_chart(
                        df_view=sub_df,
                        title=f"{get_display_label(p_code)} — 順勢突破特寫（箱頂 {sig_obj.breakout_level:.1f}）",
                        strategy_type="trend",
                        trend_ind_view=sub_ind,
                        highlight_trend=sig_obj,
                        trend_ma_label=f"MA{trend_cfg.trend_ma_period}",
                        exit_lookback_label=trend_cfg.exit_lookback,
                    )
                st.plotly_chart(
                    fig_p, use_container_width=True, config={"displayModeBar": False}
                )

# ==============================================================================
# Tab 3: 多股股票池統計回測
# ==============================================================================
with tab3:
    st.caption("一次對 42 檔跨產業股票池跑完整歷史回測，驗證策略在多空循環下的整體勝率、賺賠比與資金曲線。")
    with st.expander("📝 編輯回測股票池與持倉上限", expanded=False):
        pool_text_bt = st.text_area(
            "回測股票池清單", value=default_pool_str, height=85, key="pool_bt_in"
        )
        max_positions = st.slider("最多同時持倉檔數（等分資金、不開槓桿）", 1, 15, 5)

    run_pool_btn = st.button(
        f"🚀 執行全股票池【{'順勢突破' if strategy_type == 'trend' else 'W底突破'}】回測",
        type="primary",
        use_container_width=True,
    )

    if run_pool_btn:
        tickers = parse_ticker_list(pool_text_bt)
        stock_dfs_bt: Dict[str, pd.DataFrame] = {}
        prog = st.progress(0.0, text="載入股票池歷史資料...")
        for idx, code in enumerate(tickers):
            prog.progress(
                (idx + 1) / len(tickers),
                text=f"載入中 ({idx + 1}/{len(tickers)})：{get_display_label(code)}",
            )
            df_item = load_stock_data(code, start_date=start_str, end_date=end_str)
            if not df_item.empty:
                stock_dfs_bt[code] = df_item
        prog.empty()

        st.session_state["port_res"] = run_portfolio_backtest(
            stock_dfs_bt,
            w_cfg,
            bt_cfg,
            trend_config=trend_cfg,
            max_positions=max_positions,
        )
        st.session_state["port_strat"] = strategy_type
        st.session_state["port_cnt"] = len(stock_dfs_bt)

    if "port_res" in st.session_state and st.session_state.get("port_strat") == strategy_type:
        pres = st.session_state["port_res"]
        sm = pres["all_sample_metrics"]
        pm = pres["portfolio_metrics"]

        st.markdown(f"**📊 全股票池總樣本統計（共 {st.session_state.get('port_cnt', 0)} 檔）**")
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
            fig_port = plot_equity_and_drawdown(
                pres["equity_df"], title=f"投資組合淨值曲線（最多同時持倉 {max_positions} 檔）"
            )
            st.plotly_chart(
                fig_port, use_container_width=True, config={"displayModeBar": False}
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
