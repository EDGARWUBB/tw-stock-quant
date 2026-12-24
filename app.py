"""台股 W 底型態量化回測 & 每日盤後訊號系統（Streamlit Web UI）。"""

from __future__ import annotations

import datetime as dt
from typing import Dict

import pandas as pd
import streamlit as st

from backtester import (
    BacktestConfig,
    run_portfolio_backtest,
    simulate_stock_trades,
    trades_to_dataframe,
)
from charts import plot_candlestick_with_w_patterns, plot_equity_and_drawdown
from data_loader import load_stock_data
from patterns.w_bottom import WBottomConfig
from scanner import scan_daily_signals
from stock_universe import (
    DEFAULT_STOCK_POOL,
    get_display_label,
    normalize_code,
    parse_ticker_list,
)

st.set_page_config(
    page_title="台股 W 底量化回測 & 盤後訊號系統",
    page_icon="📈",
    layout="wide",
)

st.title("📈 台股 W 底（雙重底）量化回測 & 每日盤後訊號系統")
st.caption(
    "嚴格排除未來函數（局部低點需滿右側確認視窗才成立、突破訊號於隔日開盤進場）｜採用還原權息日 K｜內建台股手續費與證交稅（股票 0.3% / ETF 0.1%）"
)

# ---------------- 左側邊欄：全域策略與回測參數 ----------------
with st.sidebar:
    st.header("⚙️ 參數設定面板")

    with st.expander("📅 資料來源與回測區間", expanded=True):
        data_source_label = st.selectbox(
            "行情資料來源",
            options=["yfinance (免金鑰還原日K)", "FinMind API (台股資料庫)"],
            index=0,
        )
        source_key = "finmind" if data_source_label.startswith("FinMind") else "yfinance"
        finmind_token = ""
        if source_key == "finmind":
            finmind_token = st.text_input(
                "FinMind API Token（選填，有填額度較高）", type="password"
            )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            start_date_val = st.date_input(
                "回測起始日", value=dt.date(2020, 1, 1), min_value=dt.date(2010, 1, 1)
            )
        with col_d2:
            end_date_val = st.date_input("回測結束日", value=dt.date.today())

    with st.expander("📐 W 底型態定義（防未來函數）", expanded=True):
        pivot_window = st.slider(
            "局部低點確認視窗 k (天)",
            min_value=3,
            max_value=15,
            value=5,
            help="左腳與右腳皆須為前後 k 天最低點，且程式會在低點過後第 k 天收盤才確認該轉折。",
        )
        min_bars, max_bars = st.slider(
            "兩腳間隔交易日範圍",
            min_value=6,
            max_value=120,
            value=(10, 60),
        )
        min_foot_diff, max_foot_diff = st.slider(
            "右腳相對左腳價差容忍 (%)",
            min_value=-10.0,
            max_value=15.0,
            value=(-3.0, 5.0),
            step=0.5,
            help="例如 -3% ~ +5% 代表允許右腳微幅假跌破洗盤，或右腳高於左腳（底底高）。",
        )
        min_depth_pct = st.slider(
            "頸線相對雙腳最小深度 (%)",
            min_value=3.0,
            max_value=25.0,
            value=6.0,
            step=0.5,
            help="過濾橫盤小幅震盪雜訊，頸線高點至少需高於較高腳位此百分比。",
        )
        use_vol_filter = st.checkbox("啟用突破量能濾網", value=True)
        vol_multiplier = st.slider(
            "突破當日量 / 20日均量 倍數",
            min_value=1.0,
            max_value=3.5,
            value=1.3,
            step=0.1,
            disabled=not use_vol_filter,
        )

    with st.expander("🛡️ 停損、停利與出場規則", expanded=True):
        use_foot_stop = st.checkbox("跌破右腳低點 L2 停損", value=True)
        use_pct_stop = st.checkbox("啟用固定百分比停損", value=True)
        stop_loss_pct = st.slider(
            "固定停損幅度 (%)",
            min_value=2.0,
            max_value=20.0,
            value=7.0,
            step=0.5,
            disabled=not use_pct_stop,
        )
        use_target_tp = st.checkbox("啟用 W 底等幅滿足停利", value=True)
        target_multiplier = st.slider(
            "等幅目標倍數",
            min_value=0.5,
            max_value=3.0,
            value=1.2,
            step=0.1,
            disabled=not use_target_tp,
            help="目標價 = 頸線 + (頸線 - 最低腳) × 倍數。",
        )
        use_trailing_stop = st.checkbox("啟用移動停損（最高收盤回落）", value=True)
        trailing_stop_pct = st.slider(
            "移動停損回落幅度 (%)",
            min_value=4.0,
            max_value=25.0,
            value=10.0,
            step=0.5,
            disabled=not use_trailing_stop,
        )
        use_time_stop = st.checkbox("啟用時間停損（資金效率保護）", value=True)
        max_hold_days = st.slider(
            "最長持有交易日數",
            min_value=10,
            max_value=120,
            value=40,
            step=5,
            disabled=not use_time_stop,
        )

    with st.expander("💰 資金管理與台股交易成本", expanded=False):
        initial_capital = st.number_input(
            "初始總資金 (TWD)",
            min_value=100_000,
            max_value=100_000_000,
            value=1_000_000,
            step=100_000,
        )
        position_pct = st.slider(
            "單股回測單筆投入比例 (%)",
            min_value=10,
            max_value=100,
            value=100,
            step=10,
        )
        fee_discount = st.number_input(
            "券商手續費折數（例：2.8 折填 0.28）",
            min_value=0.10,
            max_value=1.00,
            value=0.28,
            step=0.02,
        )
        slippage_pct = st.number_input(
            "單邊滑價估計 (%)",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.05,
        )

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

bt_cfg = BacktestConfig(
    initial_capital=float(initial_capital),
    position_pct=float(position_pct),
    fee_discount=float(fee_discount),
    slippage_pct=float(slippage_pct),
    use_foot_stop=use_foot_stop,
    use_pct_stop=use_pct_stop,
    stop_loss_pct=float(stop_loss_pct),
    use_target_tp=use_target_tp,
    target_multiplier=float(target_multiplier),
    use_trailing_stop=use_trailing_stop,
    trailing_stop_pct=float(trailing_stop_pct),
    use_time_stop=use_time_stop,
    max_hold_days=int(max_hold_days),
)

start_str = start_date_val.isoformat()
end_str = end_date_val.isoformat()

default_pool_str = ", ".join(DEFAULT_STOCK_POOL.keys())

# ---------------- 主畫面三分頁 ----------------
tab1, tab2, tab3 = st.tabs(
    [
        "📊 Tab 1：單股回測 & 型態視覺化",
        "🗂️ Tab 2：多股股票池量化回測",
        "🔍 Tab 3：每日盤後訊號掃描器",
    ]
)

# ==============================================================================
# Tab 1: 單股回測 & 型態視覺化驗證
# ==============================================================================
with tab1:
    c_in1, c_in2, c_in3 = st.columns([2, 2, 1.2])
    with c_in1:
        preset_options = ["自訂輸入"] + [
            f"{code} {info[0]}" for code, info in DEFAULT_STOCK_POOL.items()
        ]
        selected_preset = st.selectbox(
            "快速選擇常見台股", options=preset_options, index=1
        )
    with c_in2:
        default_code = (
            "2330" if selected_preset == "自訂輸入" else selected_preset.split()[0]
        )
        single_code_input = st.text_input(
            "輸入台股代碼（上市如 2330、上櫃如 8069、ETF 如 0050）",
            value=default_code,
        )
    with c_in3:
        st.write("")
        force_single_refresh = st.button("🔄 強制重抓最新日K", use_container_width=True)

    target_code = normalize_code(single_code_input)
    if target_code:
        with st.spinner(f"正在載入 {get_display_label(target_code)} 還原日 K 與計算 W 底..."):
            df_single = load_stock_data(
                target_code,
                start_date=start_str,
                end_date=end_str,
                source=source_key,
                finmind_token=finmind_token,
                force_refresh=force_single_refresh,
            )

        if df_single.empty:
            st.error(
                f"查無股票代碼 `{target_code}` 的歷史資料，請確認代碼是否正確，或稍後再試。"
            )
        else:
            res = simulate_stock_trades(target_code, df_single, w_cfg, bt_cfg)
            m = res["metrics"]

            # 核心 KPI 指標卡
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("策略總報酬率", f"{m['total_return_pct']:+.2f}%")
            k2.metric("年化報酬 (CAGR)", f"{m['cagr_pct']:+.2f}%")
            k3.metric("勝率 (Win Rate)", f"{m['win_rate_pct']:.1f}%")
            k4.metric("賺賠比 (PF)", f"{m['profit_factor']:.2f}")
            k5.metric("最大回撤 (MDD)", f"{m['mdd_pct']:.2f}%")
            k6.metric(
                "交易次數 / 均持天數",
                f"{m['total_trades']} 筆 / {m['avg_hold_days']} 天",
            )

            if res["pending_latest_signals"]:
                latest_p = res["pending_latest_signals"][-1]
                st.success(
                    f"🔥 最新交易日（{latest_p.breakout_date}）剛觸發 W 底頸線突破訊號！頸線價：{latest_p.neckline:.2f}，待隔一交易日開盤確認。"
                )

            show_forming_chk = False
            forming_to_plot = None
            if res["forming_patterns"]:
                show_forming_chk = st.checkbox(
                    f"在圖上同時標示目前正在成形的右腳結構（最新頸線：{res['forming_patterns'][-1].neckline:.2f}）",
                    value=True,
                )
                if show_forming_chk:
                    forming_to_plot = res["forming_patterns"][-1]

            # K 線圖與 W 底標記
            fig_k = plot_candlestick_with_w_patterns(
                df_single,
                title=f"{get_display_label(target_code)} 還原日 K 線與 W 底突破回測標記（{df_single['date'].iloc[0]} ~ {df_single['date'].iloc[-1]}）",
                patterns=res["patterns"],
                trades=res["trades"],
                highlight_forming=forming_to_plot,
                target_multiplier=bt_cfg.target_multiplier,
            )
            st.plotly_chart(fig_k, use_container_width=True)

            # 資金曲線與回撤圖
            fig_eq = plot_equity_and_drawdown(
                res["equity_df"],
                title=f"{get_display_label(target_code)} 策略淨值 vs. 買進持有 (Buy & Hold)",
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            # 逐筆交易明細與匯出 CSV
            st.subheader("📋 逐筆交易明細")
            trades_df = trades_to_dataframe(res["trades"])
            if trades_df.empty:
                st.info(
                    "在此區間與參數條件下未觸發任何已進場交易。可嘗試放寬左側「頸線最小深度」、「突破量能倍數」或拉長回測區間。"
                )
            else:
                st.dataframe(trades_df, use_container_width=True, hide_index=True)
                csv_bytes = trades_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 匯出交易明細 CSV",
                    data=csv_bytes,
                    file_name=f"w_bottom_trades_{target_code}_{start_str}_{end_str}.csv",
                    mime="text/csv",
                )

# ==============================================================================
# Tab 2: 多股股票池量化回測
# ==============================================================================
with tab2:
    st.markdown(
        "單一股票幾年間出現標準 W 底的次數有限；透過**多檔高流動性台股批次回測**，才能累積足夠樣本數驗證勝率與期望值是否具備統計意義。"
    )
    pool_text_bt = st.text_area(
        "回測股票池代碼清單（以逗號或空白分隔，可自由增減）",
        value=default_pool_str,
        height=85,
        key="pool_text_bt",
    )
    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        max_positions = st.slider(
            "投資組合最多同時持倉檔數（將資金等分，不開槓桿）",
            min_value=1,
            max_value=15,
            value=5,
        )
    with col_p2:
        st.write("")
        run_pool_btn = st.button(
            "🚀 執行股票池批次回測", type="primary", use_container_width=True
        )

    if run_pool_btn:
        tickers = parse_ticker_list(pool_text_bt)
        if not tickers:
            st.warning("請至少輸入一檔股票代碼。")
        else:
            stock_dfs: Dict[str, pd.DataFrame] = {}
            prog = st.progress(0.0, text="準備載入股票池歷史資料...")
            for idx, code in enumerate(tickers):
                prog.progress(
                    (idx + 1) / len(tickers),
                    text=f"載入中 ({idx + 1}/{len(tickers)})：{get_display_label(code)}",
                )
                df_item = load_stock_data(
                    code,
                    start_date=start_str,
                    end_date=end_str,
                    source=source_key,
                    finmind_token=finmind_token,
                )
                if not df_item.empty:
                    stock_dfs[code] = df_item
            prog.empty()

            st.session_state["portfolio_result"] = run_portfolio_backtest(
                stock_dfs, w_cfg, bt_cfg, max_positions=max_positions
            )
            st.session_state["portfolio_loaded_count"] = len(stock_dfs)

    if "portfolio_result" in st.session_state:
        pres = st.session_state["portfolio_result"]
        loaded_cnt = st.session_state.get("portfolio_loaded_count", 0)
        sm = pres["all_sample_metrics"]
        pm = pres["portfolio_metrics"]

        st.subheader(f"📊 全樣本訊號統計（成功載入 {loaded_cnt} 檔台股）")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("總觸發交易樣本數", f"{sm['total_trades']} 筆")
        s2.metric("全樣本平均勝率", f"{sm['win_rate_pct']:.1f}%")
        s3.metric("單筆平均淨期望值", f"{sm['expectancy_pct']:+.2f}%")
        s4.metric("全樣本賺賠比 (PF)", f"{sm['profit_factor']:.2f}")
        s5.metric("平均持有天數", f"{sm['avg_hold_days']} 天")

        st.subheader(f"💼 投資組合帳戶模擬（最多同時持有 {max_positions} 檔）")
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("組合總報酬率", f"{pm['total_return_pct']:+.2f}%")
        p2.metric("年化報酬 (CAGR)", f"{pm['cagr_pct']:+.2f}%")
        p3.metric("組合最大回撤 (MDD)", f"{pm['mdd_pct']:.2f}%")
        p4.metric("實際成交筆數", f"{pm['total_trades']} 筆")
        p5.metric("期末總資產 (TWD)", f"{int(pm['final_equity']):,}")

        if not pres["equity_df"].empty:
            fig_port = plot_equity_and_drawdown(
                pres["equity_df"], title="多股投資組合資金曲線與水下回撤"
            )
            st.plotly_chart(fig_port, use_container_width=True)

        col_t1, col_t2 = st.columns([1, 1.4])
        with col_t1:
            st.markdown("#### 🏆 各檔標的表現排行")
            st.dataframe(
                pres["per_stock_df"], use_container_width=True, hide_index=True
            )
        with col_t2:
            st.markdown("#### 📜 全部歷史交易紀錄")
            all_tr_df = trades_to_dataframe(pres["all_trades"])
            if not all_tr_df.empty:
                st.dataframe(all_tr_df, use_container_width=True, hide_index=True)
                csv_all = all_tr_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 匯出全股票池交易紀錄 CSV",
                    data=csv_all,
                    file_name=f"portfolio_w_bottom_trades_{start_str}_{end_str}.csv",
                    mime="text/csv",
                )
            else:
                st.info("目前參數下無觸發紀錄。")

# ==============================================================================
# Tab 3: 每日盤後訊號掃描器
# ==============================================================================
with tab3:
    st.markdown(
        "收盤後一鍵掃描觀察股票池，自動篩選出**「剛突破 W 底頸線」**與**「右腳已確認、距離頸線只差臨門一腳」**的觀察名單。"
    )
    pool_text_scan = st.text_area(
        "盤後掃描股票池清單",
        value=default_pool_str,
        height=80,
        key="pool_text_scan",
    )

    sc1, sc2, sc3, sc4 = st.columns([1.4, 1.4, 1.2, 1.2])
    with sc1:
        recent_bars_scan = st.slider(
            "近期突破篩選範圍 (最近 N 個交易日)",
            min_value=1,
            max_value=10,
            value=3,
            help="設為 1 代表只看最新一個收盤日剛突破的股票；設為 3~5 可一併檢視本週剛突破的標的。",
        )
    with sc2:
        watch_dist_scan = st.slider(
            "觀察名單距頸線差距上限 (%)",
            min_value=1.0,
            max_value=10.0,
            value=4.0,
            step=0.5,
        )
    with sc3:
        force_scan_refresh = st.checkbox("強制連線更新最新收盤價", value=False)
    with sc4:
        scan_btn = st.button(
            "🔍 更新並掃描最新訊號", type="primary", use_container_width=True
        )

    if scan_btn:
        scan_tickers = parse_ticker_list(pool_text_scan)
        scan_dfs: Dict[str, pd.DataFrame] = {}
        # 盤後掃描只需近 1.5 年日 K 即綽綽有餘，載入速度極快
        scan_start = (dt.date.today() - dt.timedelta(days=500)).isoformat()
        today_iso = dt.date.today().isoformat()

        prog_s = st.progress(0.0, text="正在更新盤後行情並掃描 W 底結構...")
        for idx, code in enumerate(scan_tickers):
            prog_s.progress(
                (idx + 1) / len(scan_tickers),
                text=f"掃描中 ({idx + 1}/{len(scan_tickers)})：{get_display_label(code)}",
            )
            df_s = load_stock_data(
                code,
                start_date=scan_start,
                end_date=today_iso,
                source=source_key,
                finmind_token=finmind_token,
                force_refresh=force_scan_refresh,
            )
            if not df_s.empty:
                scan_dfs[code] = df_s
        prog_s.empty()

        df_breakout, df_watch, pat_lookup = scan_daily_signals(
            scan_dfs,
            w_cfg,
            recent_breakout_bars=recent_bars_scan,
            watch_distance_pct=watch_dist_scan,
            stop_loss_pct=bt_cfg.stop_loss_pct,
            target_multiplier=bt_cfg.target_multiplier,
        )
        st.session_state["scan_dfs"] = scan_dfs
        st.session_state["scan_breakout"] = df_breakout
        st.session_state["scan_watch"] = df_watch
        st.session_state["scan_pat_lookup"] = pat_lookup

    if "scan_breakout" in st.session_state:
        df_b: pd.DataFrame = st.session_state["scan_breakout"]
        df_w: pd.DataFrame = st.session_state["scan_watch"]
        scan_dfs_cached: Dict[str, pd.DataFrame] = st.session_state["scan_dfs"]
        pat_lookup_cached = st.session_state["scan_pat_lookup"]

        st.subheader(f"🔥 清單 A：近期突破頸線訊號（共 {len(df_b)} 檔）")
        if df_b.empty:
            st.info(
                f"最近 {recent_bars_scan} 個交易日內無股票觸發突破訊號（可調寬上方「最近 N 個交易日」或左側型態條件）。"
            )
        else:
            st.dataframe(df_b, use_container_width=True, hide_index=True)

        st.subheader(
            f"👀 清單 B：右腳已確認、接近頸線 {watch_dist_scan:.1f}% 內觀察名單（共 {len(df_w)} 檔）"
        )
        if df_w.empty:
            st.info("目前無距離頸線範圍內的觀察標的（可適度調高「距頸線差距上限 %」查看成形中右腳）。")
        else:
            st.dataframe(df_w, use_container_width=True, hide_index=True)

        # 互動預覽圖表
        preview_options = []
        for _, row in df_b.iterrows():
            preview_options.append(f"[突破] {row['代碼']} {row['名稱']}")
        for _, row in df_w.iterrows():
            preview_options.append(f"[觀察] {row['代碼']} {row['名稱']}")

        if preview_options:
            st.divider()
            st.subheader("🖼️ 點選訊號標的預覽近半年 W 底結構圖")
            chosen_preview = st.selectbox("選擇要檢視 K 線圖的股票", options=preview_options)
            is_break = chosen_preview.startswith("[突破]")
            chosen_code = chosen_preview.split()[1]
            key_id = f"{'A' if is_break else 'B'}:{chosen_code}"

            df_prev = scan_dfs_cached.get(chosen_code, pd.DataFrame()).tail(160).reset_index(drop=True)
            pat_prev = pat_lookup_cached.get(key_id)

            if not df_prev.empty and pat_prev is not None:
                if is_break:
                    fig_prev = plot_candlestick_with_w_patterns(
                        df_prev,
                        title=f"{get_display_label(chosen_code)} — 近期 W 底頸線突破結構圖",
                        patterns=[pat_prev],
                        target_multiplier=bt_cfg.target_multiplier,
                    )
                else:
                    fig_prev = plot_candlestick_with_w_patterns(
                        df_prev,
                        title=f"{get_display_label(chosen_code)} — 右腳成形觀察結構圖（頸線 {pat_prev.neckline:.2f}）",
                        highlight_forming=pat_prev,
                        target_multiplier=bt_cfg.target_multiplier,
                    )
                st.plotly_chart(fig_prev, use_container_width=True)
