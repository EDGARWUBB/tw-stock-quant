"""
台股純做多量化回測 & 全市場盤後訊號（極簡手機 App 風格 UI — 凍結參數嚴格驗證版）。
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from backtester import (
    DEFAULT_OOS_SPLIT_DATE,
    MIN_RELIABLE_SAMPLE_SIZE,
    BacktestConfig,
    TradeRecord,
    run_parameter_heatmap,
    run_portfolio_backtest,
    simulate_stock_trades,
    trades_to_dataframe,
)
from charts import build_parameter_heatmap_html, render_equity_chart, render_kline_chart
from data_loader import (
    CANONICAL_BACKTEST_START,
    batch_load_stock_data,
    get_cache_stamp,
    get_tw_today,
    load_market_regime,
    load_stock_data,
)
from patterns.trend_breakout import TrendBreakoutConfig, compute_trend_indicators
from patterns.w_bottom import WBottomConfig
from scanner import scan_daily_signals
from stock_universe import (
    DEFAULT_STOCK_POOL,
    get_display_label,
    get_liquid_market_funnel,
    normalize_code,
    parse_ticker_list,
)

# 參數定版凍結基準日（此日之後未參與任何選參，屬純未知未來盲測 True Forward OOS）
FROZEN_PARAM_DATE = "2026-12-26"

st.set_page_config(
    page_title="台股量化",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* 預留充足頂部安全間距，避免 Streamlit Cloud 固定頂欄 (stHeader) 遮擋策略切換列 */
    .block-container {
        padding-top: 3.5rem !important;
        padding-bottom: 2.0rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        max-width: 1080px;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-top: 3.85rem !important;
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
        }
    }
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
    .kpi-sub {
        font-size: 0.68rem;
        opacity: 0.72;
        margin-top: 2px;
        line-height: 1.15;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    /* 績效損益統一採用國際量化報表色系：獲利翠綠、虧損與大回撤警示紅（與交易清單🟢/🔴、熱力圖一致；K線蠟燭維持台股紅漲綠跌並於圖例標明） */
    .pos-val { color: #059669; }
    .neg-val { color: #dc2626; }
    .trade-pill {
        background: rgba(79, 70, 229, 0.07);
        border-left: 3px solid #4f46e5;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.82rem;
        line-height: 1.45;
        margin: 2px 0 4px 0;
    }
    .oos-pill {
        background: rgba(124, 58, 237, 0.06);
        border-left: 3px solid #7c3aed;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.78rem;
        line-height: 1.5;
        margin: 4px 0;
    }
    .warn-pill {
        background: rgba(245, 158, 11, 0.09);
        border-left: 3px solid #f59e0b;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.76rem;
        line-height: 1.48;
        margin: 4px 0;
    }
    .info-pill {
        background: rgba(37, 99, 235, 0.06);
        border-left: 3px solid #2563eb;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.76rem;
        line-height: 1.48;
        margin: 4px 0;
    }
    .scan-pill {
        background: rgba(16, 185, 129, 0.09);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 0.80rem;
        line-height: 1.45;
        margin: 4px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- 凍結穩健預設參數表（支援一鍵還原預設，防誤觸滑桿回不去） ----------------
def _get_frozen_defaults() -> Dict[str, Any]:
    return {
        "p_use_market_filter": True,
        "p_min_lots": 1000,
        # 箱型突破預設（凍結穩健組）
        "p_entry_lookback": 40,
        "p_box_mode_ui": "📐 ATR 波動正規化 (推薦)",
        "p_max_box_atr": 6.5,
        "p_max_box_pct": 15,
        "p_vol_mult_trend": 1.5,
        "p_use_vol_contraction": True,
        "p_use_rs_filter": True,
        "p_exit_mode_ui": "📉 M日低點通道 (預設)",
        "p_exit_lookback": 20,
        "p_atr_trail_mult": 3.5,
        "p_box_reentry_stop": 5.0,
        "p_atr_stop_mult_trend": 2.0,
        # W 底預設
        "p_w_bars_range": (10, 55),
        "p_w_min_depth": 6.0,
        "p_vol_mult_w": 1.3,
        "p_w_use_target_tp": True,
        "p_w_target_mult": 1.2,
        "p_atr_stop_mult_w": 2.0,
        # 回測區間與帳務
        "p_start_date": dt.date.fromisoformat(CANONICAL_BACKTEST_START),
        "p_end_date": get_tw_today(),
        "p_oos_split_date": dt.date.fromisoformat(DEFAULT_OOS_SPLIT_DATE),
        "p_initial_capital": 1_000_000,
        "p_fee_discount": 0.28,
        # 組合風控預設
        "p_sizing_ui": "🎯 固定風險反推股數 (推薦)",
        "p_risk_per_trade": 1.00,
        "p_max_positions": 5,
        "p_max_position_pct": 25,
        "p_max_per_sector": 2,
        "p_max_bt_stocks": 250,
    }


def _ensure_param_session_defaults() -> None:
    defaults = _get_frozen_defaults()
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_all_params_callback() -> None:
    for k, v in _get_frozen_defaults().items():
        st.session_state[k] = v


def _is_using_frozen_defaults(strategy_type: str) -> bool:
    d = _get_frozen_defaults()
    common_keys = [
        "p_use_market_filter",
        "p_min_lots",
        "p_start_date",
        "p_oos_split_date",
        "p_initial_capital",
        "p_fee_discount",
    ]
    strat_keys = (
        [
            "p_entry_lookback",
            "p_box_mode_ui",
            "p_max_box_atr",
            "p_max_box_pct",
            "p_vol_mult_trend",
            "p_use_vol_contraction",
            "p_use_rs_filter",
            "p_exit_mode_ui",
            "p_exit_lookback",
            "p_atr_trail_mult",
            "p_box_reentry_stop",
            "p_atr_stop_mult_trend",
        ]
        if strategy_type == "trend"
        else [
            "p_w_bars_range",
            "p_w_min_depth",
            "p_vol_mult_w",
            "p_w_use_target_tp",
            "p_w_target_mult",
            "p_atr_stop_mult_w",
        ]
    )
    for k in common_keys + strat_keys:
        if st.session_state.get(k) != d[k]:
            return False
    return True


_ensure_param_session_defaults()


# ---------------- 同日快取鎖定層（確保重整頁面 F5 與跨分頁切換數字 100% 恆定不跳動） ----------------
@st.cache_data(ttl=3600, show_spinner=False)
def cached_load_stock_data(code: str, start_date: str, end_date: str, stamp: str) -> pd.DataFrame:
    _ = stamp
    return load_stock_data(code, start_date=start_date, end_date=end_date)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_load_market_regime(
    start_date: str, end_date: str, ma_period: int, stamp: str
) -> Tuple[Dict[str, bool], Dict[str, object]]:
    _ = stamp
    return load_market_regime(start_date=start_date, end_date=end_date, ma_period=ma_period)


def render_kpi_grid(items: List[tuple]) -> None:
    cards_html = []
    for item in items:
        label, val_str, tone = item[0], item[1], item[2]
        sub_str = item[3] if len(item) > 3 else ""
        cls = "pos-val" if tone == "pos" else ("neg-val" if tone == "neg" else "")
        sub_html = f'<div class="kpi-sub">{sub_str}</div>' if sub_str else ""
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-val {cls}">{val_str}</div>'
            f"{sub_html}"
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def _tone_sign(val: float) -> str:
    return "pos" if val > 0 else ("neg" if val < 0 else "")


def build_split_comparison_df(
    split_metrics: Dict[str, Dict],
    bm_col_name: str = "買進持有",
) -> pd.DataFrame:
    """將樣本外 (OOS)、樣本內 (IS) 與全區間績效整理為直觀對照表（預設樣本外置頂）。"""
    rows = []
    segments = [
        ("🔬 樣本外 (OOS)", split_metrics.get("oos", {})),
        ("🧪 樣本內 (IS)", split_metrics.get("is", {})),
        ("📊 全區間合計", split_metrics.get("full", {})),
    ]
    for seg_label, seg in segments:
        if not seg:
            continue
        has_data = bool(seg.get("has_data", True))
        n_tr = int(seg.get("total_trades", 0))
        sample_flag = " ⚠️" if (0 <= n_tr < MIN_RELIABLE_SAMPLE_SIZE) else ""
        has_bm = bool(seg.get("has_benchmark", False)) and has_data
        rows.append(
            {
                "分段": seg_label,
                "期間": seg.get("date_range", "—"),
                "筆數": f"{n_tr}筆{sample_flag}" if has_data else "0筆",
                "策略報酬": f"{seg.get('total_return_pct', 0.0):+.1f}%" if has_data else "—",
                bm_col_name: f"{seg.get('benchmark_return_pct', 0.0):+.1f}%" if has_bm else "—",
                "超額報酬": f"{seg.get('excess_return_pct', 0.0):+.1f}%" if has_bm else "—",
                "年化": f"{seg.get('cagr_pct', 0.0):+.1f}%" if has_data else "—",
                "MDD": f"{seg.get('mdd_pct', 0.0):.1f}%" if has_data else "—",
                "勝率": f"{seg.get('win_rate_pct', 0.0):.1f}%" if n_tr > 0 else "—",
                "賺賠比(PF)": f"{seg.get('profit_factor', 0.0):.2f}" if n_tr > 0 else "—",
                "單筆期望": f"{seg.get('expectancy_pct', 0.0):+.2f}%" if n_tr > 0 else "—",
            }
        )
    return pd.DataFrame(rows)


def render_methodology_disclosure(fee_discount: float, slippage_pct: float, market_sym: str) -> None:
    """公開透明交代所有回測成交時點、漲跌停鎖死、還原權息來源、交易成本拆解與參數凍結基準。"""
    one_way_fee_pct = 0.1425 * fee_discount
    round_trip_fee_pct = one_way_fee_pct * 2.0
    round_trip_slip_pct = slippage_pct * 2.0
    total_stock_cost = round_trip_fee_pct + 0.30 + round_trip_slip_pct
    total_etf_cost = round_trip_fee_pct + 0.10 + round_trip_slip_pct

    with st.expander("📖 回測假設、交易成本拆解與參數凍結說明（專業決策必讀）", expanded=False):
        st.markdown(
            f"""
- **成交時點（零未來函數）**：所有指標（箱頂、MA60、ATR14、量比、RS60）僅使用截至 `T` 日收盤已知歷史計算；`T` 日收盤確認突破後，一律以 **`T+1` 隔日開盤價** 執行買進與賣出。
- **漲跌停鎖死與不追高模擬**：
  - **買不進過濾**：`T+1` 開盤一字漲停鎖死（漲幅 ≥ `9.5%` 且全日 `最高 == 最低`）自動放棄；隔日開盤跳空 `> 5%` 或距箱頂／頸線累計 `> 10%` 啟動不追高保護。
  - **賣不掉順延**：出場訊號觸發後，若 `T+1` 遇開盤一字跌停鎖死（跌幅 ≤ `-9.5%` 且全日 `最高 == 最低`），自動順延至打開跌停之首個交易日開盤平倉。
- **交易摩擦成本明細（單筆來回合計：普通股約 `{total_stock_cost:.2f}%` ／ ETF 約 `{total_etf_cost:.2f}%`）**：
  - **券商手續費**：買賣雙邊各 `0.1425% × {fee_discount:.2f} 折 = {one_way_fee_pct:.4f}%`（雙邊合計 **`{round_trip_fee_pct:.2f}%`**）。
  - **證券交易稅**：僅賣出課徵，普通股 **`0.30%`**、ETF **`0.10%`**。
  - **價差與衝擊滑價**：買進價加計 **`+{slippage_pct:.2f}%`**、賣出價扣減 **`-{slippage_pct:.2f}%`**（雙邊合計 **`{round_trip_slip_pct:.2f}%`**）。
- **還原權息與母體資料源**：
  - 歷史日 K 預設採用 Yahoo Finance `auto_adjust=True` 還原除權息價格（策略與同股／0050 買進持有皆採完全同一套還原序列對齊）；目前大盤濾網與 RS60 基準指數為 **`{market_sym}`**。
  - 全市場母體名單串接 **證交所（TWSE）** 與 **櫃買中心（TPEX）** 官方盤後收盤 OpenAPI（排除權證與無價停牌股，離線時以本地快照備援）。
- **參數凍結與樣本外驗證聲明（Frozen Date: `{FROZEN_PARAM_DATE}`）**：
  - 目前預設參數係檢視 `2018–2026` 表現後定版凍結，故 `2025–2026` 已屬「**選參後驗證期（Post-selection OOS）**」；真正的純未知未來盲測（True Forward OOS）以 **`{FROZEN_PARAM_DATE}` 凍結後（2027 年起）** 的市場表現為準。
            """.strip()
        )


# ---------------- 頂部極簡導覽列：品牌 + 策略切換 + 浮動設定鈕 ----------------
h_c1, h_c2, h_c3 = st.columns([1.05, 1.85, 1.0], vertical_alignment="center")
with h_c1:
    st.markdown('<div class="app-brand">📈 台股量化</div>', unsafe_allow_html=True)
with h_c2:
    strategy_choice = st.radio(
        "策略",
        options=["🚀 箱型突破", "📐 W 底"],
        horizontal=True,
        label_visibility="collapsed",
        key="strategy_choice_radio",
    )
    strategy_type = "trend" if strategy_choice.startswith("🚀") else "w_bottom"

is_frozen_now = _is_using_frozen_defaults(strategy_type)
param_btn_lbl = "⚙️ 參數" if is_frozen_now else "⚙️ 參數 (已修改)"

with h_c3:
    with st.popover(param_btn_lbl, use_container_width=True):
        r_c1, r_c2 = st.columns([1.35, 1.0], vertical_alignment="center")
        with r_c1:
            if is_frozen_now:
                st.caption(f"🔒 凍結穩健預設 ({FROZEN_PARAM_DATE})")
            else:
                st.caption("✏️ 目前為自訂參數（非預設）")
        with r_c2:
            st.button(
                "🔄 重設預設",
                on_click=_reset_all_params_callback,
                use_container_width=True,
                help="一鍵將所有策略參數、回測區間與組合風控還原為凍結穩健預設值。",
            )

        use_market_filter = st.checkbox(
            "☂️ 大盤季線保護傘（加權 ^TWII ≥ MA60 才開新倉）",
            key="p_use_market_filter",
            help="台股加權指數 (^TWII) 跌破季線時暫停開新倉，躲過系統性空頭假突破；既有持倉照常走停損停利。",
        )
        min_lots_filter = st.slider("💧 最低均量門檻 (張)", 200, 5000, step=100, key="p_min_lots")
        use_liquidity_filter = True
        min_turnover_m_filter = 50  # 自動保留成交值 >= 5,000 萬高價股

        if strategy_type == "trend":
            entry_lookback = st.slider("📦 箱型整理天數 (日)", 10, 60, step=5, key="p_entry_lookback")
            box_mode_ui = st.radio(
                "📏 箱型高度定義",
                options=["📐 ATR 波動正規化 (推薦)", "📏 固定振幅百分比 (%)"],
                horizontal=True,
                key="p_box_mode_ui",
            )
            if box_mode_ui.startswith("📐"):
                box_height_mode = "atr"
                max_box_atr = float(
                    st.slider(
                        "📐 箱高上限 (倍 ATR14，依√N自動縮放)",
                        4.0,
                        10.0,
                        step=0.25,
                        key="p_max_box_atr",
                        help="依個股真實波動度 ATR14 正規化箱高：高波動股給合理整理空間、低波動股收緊標準，並依 √(天數/40) 自動縮放。",
                    )
                )
                max_box_height_pct = float(st.session_state.get("p_max_box_pct", 15))
            else:
                box_height_mode = "pct"
                max_box_height_pct = float(
                    st.slider("📏 箱型最大振幅 (%)", 8, 35, step=1, key="p_max_box_pct")
                )
                max_box_atr = float(st.session_state.get("p_max_box_atr", 6.5))

            vol_multiplier = st.slider(
                "🔥 突破日量能倍數 (1.0=不限)", 1.0, 3.0, step=0.1, key="p_vol_mult_trend"
            )
            use_vol_contraction = st.checkbox(
                "📉 箱內量縮整理（突破前 20日均量 ≤ 1.15×60日均量）",
                key="p_use_vol_contraction",
                help="要求箱內整理期間量能沉澱未失控爆量，搭配突破日爆量形成「箱內量縮＋突破量增」。",
            )
            use_rs_filter = st.checkbox(
                "🏆 相對大盤強弱 RS ≥ 0%（只做近 60 日強於大盤領頭股）",
                key="p_use_rs_filter",
                help="個股近 60 日報酬需不遜於加權指數同期表現，過濾弱勢落後補漲股的假突破。",
            )
            exit_mode_ui = st.radio(
                "💰 波段主出場（二選一，不疊加干擾）",
                options=["📉 M日低點通道 (預設)", "🕯️ ATR 吊燈移動停損"],
                horizontal=True,
                key="p_exit_mode_ui",
            )
            if exit_mode_ui.startswith("📉"):
                main_exit_mode = "channel"
                exit_lookback = st.slider(
                    "📉 波段停利：跌破近 M 日低點", 5, 35, step=1, key="p_exit_lookback"
                )
                atr_trail_multiplier = float(st.session_state.get("p_atr_trail_mult", 3.5))
            else:
                main_exit_mode = "atr_trail"
                atr_trail_multiplier = float(
                    st.slider(
                        "🕯️ 最高收盤回落 K × ATR14 出場", 2.0, 5.0, step=0.25, key="p_atr_trail_mult"
                    )
                )
                exit_lookback = int(st.session_state.get("p_exit_lookback", 20))

            box_reentry_stop_pct = st.slider(
                "🛡️ 結構停損：跌回箱頂 (%)", 2.0, 7.0, step=0.5, key="p_box_reentry_stop"
            )
            atr_stop_multiplier = st.slider(
                "📐 波動停損上限 (K × ATR14)", 1.5, 4.0, step=0.25, key="p_atr_stop_mult_trend"
            )
            st.caption(
                "🔒 已內建：ATR 波動正規化箱型、箱內量縮＋突破量增、RS60 強勢排名、單一主出場（已移除固定 -7% / -12% 重疊干擾）。"
            )

            use_vol_filter = vol_multiplier > 1.0
            use_box_tightness_filter = True
            max_vol_contraction_ratio = 1.15
            min_rs_60d_pct = 0.0
            use_box_reentry_stop = True
            use_atr_stop = True
            use_ma_filter, trend_ma_period, require_ma_align = True, 60, True
            use_channel_exit = main_exit_mode == "channel"
            trailing_stop_pct = 12.0
            use_time_stop = False
            pivot_window, min_bars, max_bars = 5, 10, 55
            min_foot_diff, max_foot_diff, min_depth_pct = -3.0, 5.0, 6.0
            use_foot_stop, use_target_tp, target_multiplier = True, False, 1.2
        else:
            min_bars, max_bars = st.slider("📐 兩腳間隔範圍 (日)", 8, 80, key="p_w_bars_range")
            min_depth_pct = st.slider("📏 頸線最小深度 (%)", 4.0, 20.0, step=0.5, key="p_w_min_depth")
            vol_multiplier = st.slider(
                "🔥 突破量能倍數 (1.0=不限)", 1.0, 3.0, step=0.1, key="p_vol_mult_w"
            )
            use_target_tp = st.checkbox(
                "🎯 啟用等幅滿足停利（關閉則改走順勢追蹤）", key="p_w_use_target_tp"
            )
            target_multiplier = (
                st.slider("💰 等幅停利倍數", 0.8, 2.5, step=0.1, key="p_w_target_mult")
                if use_target_tp
                else float(st.session_state.get("p_w_target_mult", 1.2))
            )
            atr_stop_multiplier = st.slider(
                "📐 波動停損上限 (K × ATR14)", 1.5, 4.0, step=0.25, key="p_atr_stop_mult_w"
            )
            st.caption("🔒 已內建：5日轉折無未來函數、跌破右腳 / ATR 停損、20日低點防守、隔日跳空 >5% 不追高。")

            pivot_window = 5
            min_foot_diff, max_foot_diff = -3.0, 5.0
            use_vol_filter = vol_multiplier > 1.0
            use_foot_stop = True
            use_atr_stop = True
            main_exit_mode = "channel"
            atr_trail_multiplier = 3.5
            trailing_stop_pct = 10.0
            use_time_stop = False
            entry_lookback, exit_lookback, use_ma_filter = 40, 20, True
            trend_ma_period, require_ma_align, use_channel_exit = 60, True, True
            use_box_tightness_filter, box_height_mode, max_box_height_pct, max_box_atr = True, "atr", 15.0, 6.5
            use_vol_contraction, max_vol_contraction_ratio = False, 1.15
            use_rs_filter, min_rs_60d_pct = False, 0.0
            use_box_reentry_stop, box_reentry_stop_pct = True, 5.0

        with st.expander("📅 回測區間 & 帳務設定", expanded=False):
            dc1, dc2 = st.columns(2)
            with dc1:
                start_date_val = st.date_input(
                    "起始（含2018/2020/2022空頭）",
                    min_value=dt.date(2012, 1, 1),
                    key="p_start_date",
                )
            with dc2:
                end_date_val = st.date_input("結束", key="p_end_date")
            oos_split_val = st.date_input(
                "🔬 樣本外 (OOS) 切分日",
                min_value=dt.date(2014, 1, 1),
                key="p_oos_split_date",
                help="切分日前為樣本內 (IS 參數開發期)，切分日(含)後為樣本外 (OOS 驗證期)。",
            )
            initial_capital = st.number_input(
                "初始資金", 100_000, 100_000_000, step=100_000, key="p_initial_capital"
            )
            fee_discount = st.number_input(
                "手續費折數", 0.10, 1.00, step=0.02, key="p_fee_discount"
            )

        use_chase_filter, max_next_open_gap_pct, max_entry_chase_pct = True, 5.0, 10.0
        use_pct_stop, stop_loss_pct = False, 7.0
        use_trailing_stop = False
        max_hold_days = 45
        slippage_pct = 0.10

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
    box_height_mode=box_height_mode,
    max_box_height_pct=float(max_box_height_pct),
    max_box_atr=float(max_box_atr),
    use_vol_contraction=use_vol_contraction,
    max_vol_contraction_ratio=float(max_vol_contraction_ratio),
    use_rs_filter=use_rs_filter,
    min_rs_60d_pct=float(min_rs_60d_pct),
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
    use_market_filter=use_market_filter,
    use_chase_filter=use_chase_filter,
    max_next_open_gap_pct=float(max_next_open_gap_pct),
    max_entry_chase_pct=float(max_entry_chase_pct),
    use_atr_stop=use_atr_stop,
    atr_stop_multiplier=float(atr_stop_multiplier),
    use_pct_stop=use_pct_stop,
    stop_loss_pct=float(stop_loss_pct),
    main_exit_mode=main_exit_mode,
    atr_trail_multiplier=float(atr_trail_multiplier),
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
oos_split_str = oos_split_val.isoformat()
default_pool_str = ", ".join(DEFAULT_STOCK_POOL.keys())
current_stamp = get_cache_stamp()

market_bull_map, market_latest = cached_load_market_regime(
    start_date=start_str, end_date=end_str, ma_period=60, stamp=current_stamp
)
market_ret60_map: Dict[str, float] = market_latest.get("ret60_map", {})  # type: ignore[assignment]
active_market_sym = str(market_latest.get("symbol", "加權指數 ^TWII"))

# ---------------- 精簡 3 分頁 ----------------
tab1, tab2, tab3 = st.tabs(["📊 看圖", "🔍 找標的", "🗂️ 統計"])

# ==============================================================================
# Tab 1: 極簡單股看圖回測（首屏即 K 線圖！）
# ==============================================================================
with tab1:
    if "active_ticker" not in st.session_state:
        st.session_state["active_ticker"] = "2330"
    if "ticker_input_box" not in st.session_state:
        st.session_state["ticker_input_box"] = st.session_state["active_ticker"]

    def _on_manual_ticker_change() -> None:
        raw_v = str(st.session_state.get("ticker_input_box", "")).strip()
        if raw_v:
            clean_v = normalize_code(raw_v)
            st.session_state["active_ticker"] = clean_v
            st.session_state["ticker_input_box"] = clean_v

    def _on_apply_hot_stock() -> None:
        picked_opt = str(st.session_state.get("hot_pick_select", "")).strip()
        if picked_opt:
            clean_v = normalize_code(picked_opt.split()[0])
            st.session_state["active_ticker"] = clean_v
            st.session_state["ticker_input_box"] = clean_v

    c_in, c_hot = st.columns([2.2, 1.0], vertical_alignment="bottom")
    with c_in:
        st.text_input(
            "台股代碼",
            key="ticker_input_box",
            on_change=_on_manual_ticker_change,
            placeholder="輸入代碼如 2330、2454、2317、8069",
            label_visibility="collapsed",
        )
    with c_hot:
        hot_options = [f"{c} {v[0]}" for c, v in DEFAULT_STOCK_POOL.items()]
        cur_hot_idx = next(
            (i for i, opt in enumerate(hot_options) if opt.startswith(f"{st.session_state['active_ticker']} ")),
            0,
        )
        with st.popover("⭐ 熱門股", use_container_width=True):
            st.selectbox(
                "快速切換",
                options=hot_options,
                index=cur_hot_idx,
                key="hot_pick_select",
                label_visibility="collapsed",
            )
            st.button(
                "套用",
                key="apply_hot_stock_btn",
                on_click=_on_apply_hot_stock,
                use_container_width=True,
            )

    target_code = st.session_state["active_ticker"]
    if target_code:
        with st.spinner(f"載入 {get_display_label(target_code)}..."):
            df_single = cached_load_stock_data(
                target_code, start_date=start_str, end_date=end_str, stamp=current_stamp
            )

        if df_single.empty:
            st.error(f"查無 `{target_code}` 資料")
        else:
            res = simulate_stock_trades(
                target_code,
                df_single,
                w_cfg,
                bt_cfg,
                trend_config=trend_cfg,
                market_bull_map=market_bull_map,
                oos_split_date=oos_split_str,
                market_ret60_map=market_ret60_map,
            )
            m = res["metrics"]
            sp_single = res["split_metrics"]
            m_oos = sp_single["oos"]
            m_is = sp_single["is"]
            trades_list: List[TradeRecord] = res["trades"]

            # 精簡焦點選單：預設顯示「最新行情（近 6 月）」讓表頭最新價與畫面 K 線一致不誤讀；
            # 若當下有正在成形／未平倉訊號則自動置頂，歷史舊交易亦可在下拉選單一鍵切換特寫！
            focus_options: List[str] = []
            focus_map: Dict[str, tuple] = {}

            has_live_focus = False
            if strategy_type == "w_bottom" and res["forming_patterns"]:
                fp = res["forming_patterns"][-1]
                k_f = f"👀 當下觀察中 (頸線 {fp.neckline:g})"
                focus_options.append(k_f)
                focus_map[k_f] = ("forming_w", fp)
                has_live_focus = True
            elif strategy_type == "trend" and res["near_trend_signal"] is not None:
                ns = res["near_trend_signal"]
                dist_now = (ns.breakout_level - ns.signal_close) / ns.breakout_level * 100.0
                if dist_now <= 5.0:
                    k_n = f"👀 當下蓄勢中 (箱頂 {ns.breakout_level:g})"
                    focus_options.append(k_n)
                    focus_map[k_n] = ("near_trend", ns)
                    has_live_focus = True

            if trades_list and trades_list[-1].is_open:
                tr_open = trades_list[-1]
                dot_o = "🟢" if tr_open.net_return_pct > 0 else "🔴"
                lbl_o = f"🔥 持倉中 #{len(trades_list)} {tr_open.entry_date} ({dot_o} {tr_open.net_return_pct:+.1f}%)"
                focus_options.append(lbl_o)
                focus_map[lbl_o] = ("trade", tr_open)
                has_live_focus = True

            for lbl, bars_cnt, z_mode in [
                ("📍 最新行情（近 6 月）", 130, "130"),
                ("近 3 月", 65, "65"),
                ("近 1 年", 250, "250"),
                ("全部歷史", len(df_single), "all"),
            ]:
                focus_options.append(lbl)
                focus_map[lbl] = ("bars", (bars_cnt, z_mode))

            for idx_rev in range(len(trades_list) - 1, -1, -1):
                tr = trades_list[idx_rev]
                if tr.is_open:
                    continue
                dot = "🟢" if tr.net_return_pct > 0 else "🔴"
                lbl = f"歷史交易 #{idx_rev + 1} {tr.entry_date} ({dot} {tr.net_return_pct:+.1f}%)"
                focus_options.append(lbl)
                focus_map[lbl] = ("trade", tr)

            default_idx = 0 if has_live_focus else focus_options.index("📍 最新行情（近 6 月）")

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
            init_range = (max(0, n_total - 130), n_total - 1)
            init_zoom_mode = "focus"
            pill_html = ""

            if mode_type == "trade":
                focus_tr_obj = mode_payload
                init_range = focus_tr_obj.focus_slice_bounds(n_total)
                init_zoom_mode = "focus"
                if focus_tr_obj.w_pattern is not None:
                    hi_w_obj = focus_tr_obj.w_pattern
                    pill_html = (
                        f"L1 <b>{hi_w_obj.l1_low:g}</b> · 頸 <b>{hi_w_obj.neckline:g}</b> · L2 <b>{hi_w_obj.l2_low:g}</b> ｜ "
                        f"買 <b>{focus_tr_obj.entry_price:g}</b> → 出 <b>{focus_tr_obj.exit_price:g}</b> "
                        f"(<b>{focus_tr_obj.net_return_pct:+.1f}%</b> {focus_tr_obj.exit_reason})"
                    )
                elif focus_tr_obj.trend_signal is not None:
                    hi_trend_obj = focus_tr_obj.trend_signal
                    atr_tag = f" / {hi_trend_obj.box_height_atr:.1f}ATR" if hi_trend_obj.box_height_atr > 0 else ""
                    rs_tag = f" · RS {hi_trend_obj.rs_60d_pct:+.0f}%"
                    pill_html = (
                        f"箱 <b>{hi_trend_obj.box_low:g}~{hi_trend_obj.breakout_level:g}</b> ({hi_trend_obj.box_height_pct:.0f}%{atr_tag}{rs_tag}) ｜ "
                        f"買 <b>{focus_tr_obj.entry_price:g}</b> → 出 <b>{focus_tr_obj.exit_price:g}</b> "
                        f"(<b>{focus_tr_obj.net_return_pct:+.1f}%</b> {focus_tr_obj.exit_reason})"
                    )
            elif mode_type == "forming_w":
                hi_w_obj = mode_payload
                init_range = (max(0, hi_w_obj.l1_idx - 10), n_total - 1)
                init_zoom_mode = "focus"
                pill_html = f"👀 L1 <b>{hi_w_obj.l1_low:g}</b> · L2 <b>{hi_w_obj.l2_low:g}</b> · 待破頸線 <b>{hi_w_obj.neckline:g}</b>"
            elif mode_type == "near_trend":
                hi_trend_obj = mode_payload
                init_range = (max(0, hi_trend_obj.lookback_start_idx - 10), n_total - 1)
                init_zoom_mode = "focus"
                atr_tag = f" / {hi_trend_obj.box_height_atr:.1f}ATR" if hi_trend_obj.box_height_atr > 0 else ""
                pill_html = (
                    f"👀 收盤 <b>{hi_trend_obj.signal_close:g}</b> · 箱頂 <b>{hi_trend_obj.breakout_level:g}</b> "
                    f"({hi_trend_obj.box_height_pct:.0f}%{atr_tag} · RS {hi_trend_obj.rs_60d_pct:+.0f}%)"
                )
            else:
                bars_cnt_sel, z_mode_sel = mode_payload
                init_range = (max(0, n_total - int(bars_cnt_sel)), n_total - 1)
                init_zoom_mode = str(z_mode_sel)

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
                initial_zoom_mode=init_zoom_mode,
            )

            if pill_html:
                st.markdown(f'<div class="trade-pill">{pill_html}</div>', unsafe_allow_html=True)

            oos_ret_str = f"{m_oos['total_return_pct']:+.1f}%" if m_oos.get("has_data") else "—"
            oos_sub_str = (
                f"PF {m_oos['profit_factor']:.2f} · {m_oos['total_trades']}筆"
                if m_oos.get("has_data")
                else "無OOS區間"
            )
            render_kpi_grid(
                [
                    (
                        "策略總報酬",
                        f"{m['total_return_pct']:+.1f}%",
                        _tone_sign(m["total_return_pct"]),
                        f"年化 {m['cagr_pct']:+.1f}%",
                    ),
                    (
                        "同股買進持有",
                        f"{m['benchmark_return_pct']:+.1f}%",
                        _tone_sign(m["benchmark_return_pct"]),
                        f"超額 {m['excess_return_pct']:+.1f}%",
                    ),
                    (
                        f"樣本外 ({oos_split_str[:4]}~)",
                        oos_ret_str,
                        _tone_sign(m_oos["total_return_pct"]) if m_oos.get("has_data") else "",
                        oos_sub_str,
                    ),
                    (
                        "勝率 / 總筆數",
                        f"{m['win_rate_pct']:.0f}%",
                        "",
                        f"OOS {m_oos['win_rate_pct']:.0f}% · 共{m['total_trades']}筆",
                    ),
                    (
                        "賺賠比 (PF)",
                        f"{m['profit_factor']:.2f}",
                        "pos" if m["profit_factor"] >= 1.3 else ("neg" if 0 < m["profit_factor"] < 1.0 else ""),
                        f"單筆期望 {m['expectancy_pct']:+.2f}%",
                    ),
                    (
                        "最大回撤 MDD",
                        f"{m['mdd_pct']:.1f}%",
                        "neg" if m["mdd_pct"] < -15 else "",
                        f"買進持有 {m['benchmark_mdd_pct']:.1f}%",
                    ),
                ]
            )

            oos_line = (
                f"🔬 <b>樣本外 OOS</b> ({oos_split_str}~)：<b>{m_oos['total_trades']} 筆</b> ｜ "
                f"策略 <b>{m_oos['total_return_pct']:+.1f}%</b> vs 買進持有 <b>{m_oos['benchmark_return_pct']:+.1f}%</b> ｜ "
                f"勝率 <b>{m_oos['win_rate_pct']:.0f}%</b> ｜ PF <b>{m_oos['profit_factor']:.2f}</b>"
                if m_oos.get("has_data")
                else f"🔬 <b>樣本外 OOS</b> ({oos_split_str}~)：目前回測區間未涵蓋此日期"
            )
            is_line = (
                f"🧪 <b>樣本內 IS</b> (~{oos_split_str})：<b>{m_is['total_trades']} 筆</b> ｜ "
                f"策略 <b>{m_is['total_return_pct']:+.1f}%</b> vs 買進持有 <b>{m_is['benchmark_return_pct']:+.1f}%</b> ｜ "
                f"勝率 <b>{m_is['win_rate_pct']:.0f}%</b> ｜ PF <b>{m_is['profit_factor']:.2f}</b>"
                if m_is.get("has_data")
                else f"🧪 <b>樣本內 IS</b> (~{oos_split_str})：目前回測區間未涵蓋此日期"
            )
            st.markdown(f'<div class="oos-pill">{oos_line}<br/>{is_line}</div>', unsafe_allow_html=True)

            if m["total_trades"] < MIN_RELIABLE_SAMPLE_SIZE or m_oos.get("total_trades", 0) < MIN_RELIABLE_SAMPLE_SIZE:
                st.markdown(
                    f'<div class="warn-pill">⚠️ <b>樣本數不足提醒</b>：單股總交易僅 <b>{m["total_trades"]} 筆</b>'
                    f'（樣本外 <b>{m_oos.get("total_trades", 0)} 筆</b>，低於 {MIN_RELIABLE_SAMPLE_SIZE} 筆統計門檻），'
                    f'不具獨立統計意義；評估策略真實邊際優勢請以「🗂️ 統計」多檔組合回測為準。</div>',
                    unsafe_allow_html=True,
                )

            with st.expander("📈 資金曲線（獨立雙圖同步：報酬率／對數淨值 + 獨立回撤%副圖 & IS/OOS 表）", expanded=False):
                render_equity_chart(
                    res["equity_df"],
                    title=f"{get_display_label(target_code)} 策略 vs 買進持有",
                    benchmark_label=f"{target_code} 買進持有",
                    oos_split_date=oos_split_str,
                )
                st.dataframe(
                    build_split_comparison_df(sp_single, bm_col_name=f"{target_code} B&H"),
                    use_container_width=True,
                    hide_index=True,
                )

            with st.expander(f"📋 交易明細 ({len(trades_list)} 筆)", expanded=False):
                if not trades_list:
                    st.caption("目前條件下無交易紀錄，可點右上角「⚙️ 參數」調整或重設預設條件。")
                else:
                    st.dataframe(
                        trades_to_dataframe(trades_list, compact_mobile=True),
                        use_container_width=True,
                        hide_index=True,
                    )

            render_methodology_disclosure(
                fee_discount=float(fee_discount),
                slippage_pct=float(slippage_pct),
                market_sym=active_market_sym,
            )

# ==============================================================================
# Tab 2: 極簡盤後找標的
# ==============================================================================
with tab2:
    s_c1, s_c2 = st.columns([2.2, 1.0], vertical_alignment="center")
    with s_c1:
        pool_mode_scan = st.radio(
            "範圍",
            options=["🌐 全市場活躍股", "⭐ 精選42檔", "✏️ 自訂"],
            horizontal=True,
            label_visibility="collapsed",
            key="pool_mode_scan",
        )
    with s_c2:
        with st.popover("篩選條件", use_container_width=True):
            recent_bars_scan = st.slider("近 N 日內突破", 1, 10, 3)
            watch_dist_scan = st.slider("觀察距箱頂 (%)", 1.0, 8.0, 3.0, 0.5)
            force_scan_refresh = st.checkbox("強制重抓今日日K", value=False)
        include_etf_scan = False

    if pool_mode_scan == "🌐 全市場活躍股":
        st.caption(
            f"📌 **全市場活躍股母體定義**：證交所上市（TWSE）＋櫃買上櫃（TPEX）全部普通股（排除 ETF／權證）"
            f" → 保留「單日成交量 ≥ `{min_lots_filter:,}` 張」或「單日成交值 ≥ `{min_turnover_m_filter:,} 百萬`（5,000萬）」之全數活躍股（不截斷檔數）。"
        )

    custom_scan_str = default_pool_str
    if pool_mode_scan == "✏️ 自訂":
        custom_scan_str = st.text_area(
            "自訂代碼", value=default_pool_str, height=70, label_visibility="collapsed", key="custom_scan_in"
        )

    if st.button("🔍 開始掃描", type="primary", use_container_width=True):
        if force_scan_refresh:
            st.cache_data.clear()
        prog_s = st.progress(0.02, text="準備股票清單...")
        if pool_mode_scan == "🌐 全市場活躍股":
            eff_lots = float(min_lots_filter) if use_liquidity_filter else 100.0
            eff_val = float(min_turnover_m_filter) if use_liquidity_filter else 10.0
            scan_tickers, total_univ, total_liq = get_liquid_market_funnel(
                min_lots=eff_lots,
                min_turnover_m=eff_val,
                include_etf=include_etf_scan,
                max_stocks=None,  # 不設隱藏上限，全數掃描所有流動性達標股
                force_refresh=force_scan_refresh,
            )
        elif pool_mode_scan == "⭐ 精選42檔":
            scan_tickers = list(DEFAULT_STOCK_POOL.keys())
            total_univ, total_liq = len(scan_tickers), len(scan_tickers)
        else:
            scan_tickers = parse_ticker_list(custom_scan_str)
            total_univ, total_liq = len(scan_tickers), len(scan_tickers)

        need_days = max(360, int(trend_cfg.trend_ma_period * 2))
        tw_today = get_tw_today()
        scan_start = (tw_today - dt.timedelta(days=need_days)).isoformat()
        today_iso = tw_today.isoformat()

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
            use_pct_stop=bt_cfg.use_pct_stop,
            use_atr_stop=bt_cfg.use_atr_stop,
            atr_stop_multiplier=bt_cfg.atr_stop_multiplier,
            use_box_reentry_stop=bt_cfg.use_box_reentry_stop,
            box_reentry_stop_pct=bt_cfg.box_reentry_stop_pct,
            target_multiplier=bt_cfg.target_multiplier,
            risk_per_trade_pct=1.0,
            account_capital=float(initial_capital),
            market_ret60_map=market_ret60_map,
        )
        prog_s.empty()

        st.session_state["scan_strategy"] = strategy_type
        st.session_state["scan_summary"] = (total_univ, total_liq, len(scan_dfs))
        st.session_state["scan_dfs"] = scan_dfs
        st.session_state["scan_breakout"] = df_b
        st.session_state["scan_watch"] = df_w
        st.session_state["scan_lookup"] = sig_lookup

    if "scan_breakout" in st.session_state and st.session_state.get("scan_strategy") == strategy_type:
        df_b = st.session_state["scan_breakout"]
        df_w = st.session_state["scan_watch"]
        scan_dfs_cached = st.session_state["scan_dfs"]
        sig_lookup_cached = st.session_state["scan_lookup"]
        scan_sum = st.session_state.get("scan_summary", (0, len(scan_dfs_cached), len(scan_dfs_cached)))
        univ_cnt = scan_sum[0]
        liq_cnt = scan_sum[1] if len(scan_sum) >= 3 else scan_sum[1]
        loaded_cnt = scan_sum[2] if len(scan_sum) >= 3 else len(scan_dfs_cached)

        if market_latest.get("close", 0) > 0:
            is_mkt_bull = bool(market_latest.get("is_bull", True))
            mkt_tag = (
                f"🟢 {market_latest['symbol']} {market_latest['close']:,.0f} ≥ 季線 {market_latest['ma']:,.0f}（多頭可操作）"
                if is_mkt_bull
                else f"🔴 {market_latest['symbol']} {market_latest['close']:,.0f} < 季線 {market_latest['ma']:,.0f}（保護傘啟動：建議觀望）"
            )
            st.caption(mkt_tag)

        st.markdown(
            f'<div class="scan-pill">上市櫃普通股母體 <b>{univ_cnt:,}</b> 檔 → 流動性達標 <b>{liq_cnt:,}</b> 檔 → 載入掃描 <b>{loaded_cnt:,}</b> 檔 ｜ '
            f"已突破 <b>{len(df_b)}</b> 檔 ｜ 觀察中 <b>{len(df_w)}</b> 檔</div>",
            unsafe_allow_html=True,
        )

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
            options=["⭐ 精選42檔", "🌐 全市場活躍股", "✏️ 自訂"],
            horizontal=True,
            label_visibility="collapsed",
            key="pool_mode_bt",
        )
    with b_c2:
        with st.popover("組合設定", use_container_width=True):
            sizing_ui = st.radio(
                "⚖️ 部位資金配置",
                options=["🎯 固定風險反推股數 (推薦)", "📦 等權空位均分"],
                key="p_sizing_ui",
            )
            sizing_mode = "risk" if sizing_ui.startswith("🎯") else "equal"
            if sizing_mode == "risk":
                risk_per_trade_pct = st.slider(
                    "🛡️ 單筆最大風險 (% 總資金)",
                    0.25,
                    2.50,
                    step=0.25,
                    key="p_risk_per_trade",
                    help="依『進場價 → 初始停損價（含台股稅費滑價）』距離反推買進整數股數：停損越寬買越少，控制每筆最大虧損於 0.5%~1.0% 總資金。",
                )
            else:
                risk_per_trade_pct = float(st.session_state.get("p_risk_per_trade", 1.00))
            max_positions = st.slider("🔢 最多同時持倉檔數", 1, 20, key="p_max_positions")
            max_position_pct = float(
                st.slider("🧱 單檔最高倉位上限 (%)", 10, 50, step=5, key="p_max_position_pct")
            )
            max_per_sector = st.slider(
                "🏭 同產業最多同時持倉 (0=不限)",
                0,
                10,
                key="p_max_per_sector",
                help="避免多頭時訊號同時擠在半導體或金融股導致高度相關曝險。",
            )
            max_bt_stocks = st.slider(
                "🌐 全市場活躍股取成交值前 N 檔 (調至 700=全數納入)",
                50,
                800,
                step=50,
                key="p_max_bt_stocks",
                help="因 9 年長歷史回測資料量較大，預設取成交值最高前 250 檔；拉至 700+ 即可與「找標的」一樣納入全數 ~550 檔流動性達標股。",
            )

    if pool_mode_bt == "🌐 全市場活躍股":
        cap_desc = f"依成交值排序取前 **{max_bt_stocks}** 檔（可於右側「組合設定」拉至 700+ 納入全數達標股）"
        st.caption(
            f"📌 **全市場回測母體漏斗**：上市櫃普通股（排除 ETF／權證）"
            f" → 流動性篩選（單日 ≥ `{min_lots_filter:,}` 張 或 成交值 ≥ `5,000 萬`）→ {cap_desc}。"
        )
    elif pool_mode_bt == "⭐ 精選42檔":
        st.caption(
            "📌 **精選 42 檔母體與策略定位**：涵蓋台灣 50 核心權值、中大型電子傳產金融與代表性 ETF。"
            " 本策略在此池定位為「**控回撤防禦型策略**」（空頭期大盤濾網空手避險、最大回撤約小於 0050 一半，但在台積電單邊長牛段總報酬會低於 0050 買進持有）。"
        )

    custom_bt_str = default_pool_str
    if pool_mode_bt == "✏️ 自訂":
        custom_bt_str = st.text_area(
            "自訂回測代碼", value=default_pool_str, height=70, label_visibility="collapsed", key="pool_bt_in"
        )

    if st.button("🚀 執行組合回測", type="primary", use_container_width=True):
        prog = st.progress(0.02, text="載入標的...")
        if pool_mode_bt == "🌐 全市場活躍股":
            eff_lots = float(min_lots_filter) if use_liquidity_filter else 100.0
            eff_val = float(min_turnover_m_filter) if use_liquidity_filter else 10.0
            eff_cap = None if max_bt_stocks >= 700 else int(max_bt_stocks)
            tickers, bt_univ_cnt, bt_liq_cnt = get_liquid_market_funnel(
                min_lots=eff_lots,
                min_turnover_m=eff_val,
                include_etf=False,
                max_stocks=eff_cap,
            )
            pool_funnel_desc = (
                f"上市櫃普通股母體 {bt_univ_cnt:,} 檔（排除 ETF）→ 流動性達標 {bt_liq_cnt:,} 檔 → 依成交值取前 {len(tickers):,} 檔"
            )
        elif pool_mode_bt == "⭐ 精選42檔":
            tickers = list(DEFAULT_STOCK_POOL.keys())
            pool_funnel_desc = f"內建精選 {len(tickers)} 檔跨產業高流動性龍頭與代表性 ETF"
        else:
            tickers = parse_ticker_list(custom_bt_str)
            pool_funnel_desc = f"使用者自訂代碼清單共 {len(tickers)} 檔"

        stock_dfs_bt = batch_load_stock_data(
            tickers,
            start_date=start_str,
            end_date=end_str,
            chunk_size=75,
            progress_callback=lambda p, msg: prog.progress(min(max(p, 0.02), 0.92), text=msg),
        )
        prog.progress(0.94, text="載入 0050 基準指數...")
        bm_df_bt = stock_dfs_bt.get("0050", pd.DataFrame())
        bm_label_bt = "0050 買進持有"
        if bm_df_bt is None or bm_df_bt.empty:
            bm_df_bt = cached_load_stock_data("0050", start_date=start_str, end_date=end_str, stamp=current_stamp)
        if bm_df_bt is None or bm_df_bt.empty:
            bm_df_bt = cached_load_stock_data("^TWII", start_date=start_str, end_date=end_str, stamp=current_stamp)
            bm_label_bt = "加權指數 B&H"

        prog.progress(0.95, text="模擬風險倉位組合交易與 IS/OOS 分段...")
        st.session_state["port_res"] = run_portfolio_backtest(
            stock_dfs_bt,
            w_cfg,
            bt_cfg,
            trend_config=trend_cfg,
            max_positions=max_positions,
            market_bull_map=market_bull_map,
            benchmark_df=bm_df_bt,
            benchmark_label=bm_label_bt,
            oos_split_date=oos_split_str,
            sizing_mode=sizing_mode,
            risk_per_trade_pct=float(risk_per_trade_pct),
            max_position_pct=float(max_position_pct),
            max_per_sector=int(max_per_sector),
            market_ret60_map=market_ret60_map,
        )
        st.session_state["port_dfs"] = stock_dfs_bt
        st.session_state["port_bm_df"] = bm_df_bt
        st.session_state["port_strat"] = strategy_type
        st.session_state["port_cnt"] = len(stock_dfs_bt)
        st.session_state["port_funnel_desc"] = f"{pool_funnel_desc}（成功載入歷史日K {len(stock_dfs_bt):,} 檔）"
        st.session_state["port_max_pos"] = max_positions
        st.session_state["port_sizing_args"] = {
            "sizing_mode": sizing_mode,
            "risk_per_trade_pct": float(risk_per_trade_pct),
            "max_position_pct": float(max_position_pct),
            "max_per_sector": int(max_per_sector),
        }

        default_hm_preset = "w_depth_x_target" if strategy_type == "w_bottom" else "entry_x_exit"
        if len(stock_dfs_bt) <= 60:
            prog.progress(0.97, text="計算 5×5 鄰近參數穩健度熱力圖...")
            st.session_state["port_heatmap"] = run_parameter_heatmap(
                stock_dfs_bt,
                w_cfg,
                bt_cfg,
                trend_config=trend_cfg,
                axis_preset=default_hm_preset,
                max_positions=max_positions,
                market_bull_map=market_bull_map,
                market_ret60_map=market_ret60_map,
                benchmark_df=bm_df_bt,
                oos_split_date=oos_split_str,
                sizing_mode=sizing_mode,
                risk_per_trade_pct=float(risk_per_trade_pct),
                max_position_pct=float(max_position_pct),
                max_per_sector=int(max_per_sector),
            )
            st.session_state["port_heatmap_preset"] = default_hm_preset
        else:
            st.session_state.pop("port_heatmap", None)
        prog.empty()

    if "port_res" in st.session_state and st.session_state.get("port_strat") == strategy_type:
        pres = st.session_state["port_res"]
        sm = pres["all_sample_metrics"]
        pm = pres["portfolio_metrics"]
        sp_port = pres["split_metrics"]
        pm_oos = sp_port["oos"]
        sz = pres.get("sizing_summary", {})
        bm_label_disp = pres.get("benchmark_label", "0050 買進持有")
        bm_short_col = "0050 B&H" if "0050" in bm_label_disp else "大盤 B&H"
        used_max_pos = st.session_state.get("port_max_pos", max_positions)
        split_used = sp_port.get("split_date", oos_split_str)
        funnel_used = st.session_state.get("port_funnel_desc", f"共 {st.session_state.get('port_cnt', 0)} 檔")

        oos_port_ret = f"{pm_oos['total_return_pct']:+.1f}%" if pm_oos.get("has_data") else "—"
        oos_port_sub = (
            f"OOS PF {pm_oos['profit_factor']:.2f} · {pm_oos['total_trades']}筆"
            if pm_oos.get("has_data")
            else "無OOS區間"
        )

        render_kpi_grid(
            [
                (
                    "組合總報酬",
                    f"{pm['total_return_pct']:+.1f}%",
                    _tone_sign(pm["total_return_pct"]),
                    f"年化 {pm['cagr_pct']:+.1f}%",
                ),
                (
                    bm_label_disp,
                    f"{pm['benchmark_return_pct']:+.1f}%",
                    _tone_sign(pm["benchmark_return_pct"]),
                    f"超額 {pm['excess_return_pct']:+.1f}%",
                ),
                (
                    f"樣本外 ({split_used[:4]}~)",
                    oos_port_ret,
                    _tone_sign(pm_oos["total_return_pct"]) if pm_oos.get("has_data") else "",
                    oos_port_sub,
                ),
                (
                    "組合 MDD",
                    f"{pm['mdd_pct']:.1f}%",
                    "neg" if pm["mdd_pct"] < -15 else "",
                    f"{bm_short_col} {pm['benchmark_mdd_pct']:.1f}%",
                ),
                (
                    "組合執行勝率",
                    f"{pm['win_rate_pct']:.0f}%",
                    "",
                    f"實買 {pm['total_trades']}/{sm['total_trades']} 筆",
                ),
                (
                    "組合 PF / 期望",
                    f"{pm['profit_factor']:.2f}",
                    "pos" if pm["profit_factor"] >= 1.3 else ("neg" if 0 < pm["profit_factor"] < 1.0 else ""),
                    f"期望 {pm['expectancy_pct']:+.2f}%",
                ),
            ]
        )

        # 誠實標示策略風險報酬定位（少賺回撤小 vs 超額報酬）
        if pm.get("has_benchmark") and pm["excess_return_pct"] < 0 and abs(pm["mdd_pct"]) < abs(pm["benchmark_mdd_pct"]) * 0.75:
            st.markdown(
                f'<div class="info-pill">🛡️ <b>策略風險報酬定位（防禦控回撤型）</b>：本次母體（{funnel_used}）組合總報酬 '
                f'<b>{pm["total_return_pct"]:+.1f}%</b> 低於 {bm_short_col} 的 <b>{pm["benchmark_return_pct"]:+.1f}%</b>，'
                f'但最大回撤由 <b>{pm["benchmark_mdd_pct"]:.1f}%</b> 大幅壓低至 <b>{pm["mdd_pct"]:.1f}%</b>（平均資金水位僅 <b>{sz.get("avg_exposure_pct", 0.0):.1f}%</b>）。'
                f'其核心價值在於「<b>空頭休兵與風險限倉讓回撤縮小約一半</b>」，而非在權值長牛中打敗 0050 買進持有。</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="info-pill">📊 <b>本次回測母體漏斗</b>：{funnel_used} ｜ 大盤濾網與 RS60 基準：<b>{active_market_sym}</b></div>',
                unsafe_allow_html=True,
            )

        st.dataframe(
            build_split_comparison_df(sp_port, bm_col_name=bm_short_col),
            use_container_width=True,
            hide_index=True,
        )

        sz_mode_used = sz.get("sizing_mode", "risk")
        sz_tag = (
            f"單筆風險 {sz.get('risk_per_trade_pct', 1.0):g}% / 單檔≤{sz.get('max_position_pct', 25):g}%"
            if sz_mode_used == "risk"
            else f"等權均分 / 單檔≤{sz.get('max_position_pct', 25):g}%"
        )
        sec_tag = (
            f" / 同產業≤{sz.get('max_per_sector', 2)}檔"
            if sz.get("max_per_sector", 0) > 0
            else ""
        )

        if not pres["equity_df"].empty:
            render_equity_chart(
                pres["equity_df"],
                title=f"組合淨值 vs {bm_label_disp} ({st.session_state.get('port_cnt', 0)}檔｜上限{used_max_pos}檔｜{sz_tag}{sec_tag})",
                chart_height=290,
                benchmark_label=bm_label_disp,
                oos_split_date=split_used,
            )

        sample_warn_part = (
            f"⚠️ <b>樣本外執行筆數僅 {pm_oos.get('total_trades', 0)} 筆（&lt;{MIN_RELIABLE_SAMPLE_SIZE} 筆）</b>，統計誤差仍大；"
            if pm_oos.get("total_trades", 0) < MIN_RELIABLE_SAMPLE_SIZE
            else f"✅ 樣本外已執行 <b>{pm_oos.get('total_trades', 0)} 筆</b>（≥{MIN_RELIABLE_SAMPLE_SIZE} 筆）；"
        )
        sizing_telemetry = (
            f"平均單筆倉位 <b>{sz.get('avg_alloc_pct', 0.0):.1f}%</b>（平均風險 <b>{sz.get('avg_risk_pct', 0.0):.2f}%</b>、平均總水位 <b>{sz.get('avg_exposure_pct', 0.0):.1f}%</b>）；"
            f"全池共觸發 {sm['total_trades']} 筆（滿倉略過 {sz.get('skipped_max_pos', 0)} 筆、"
            f"同產業上限略過 {sz.get('skipped_sector_cap', 0)} 筆、現金不足略過 {sz.get('skipped_cash', 0)} 筆；"
            f"全池未限倉 PF 為 {sm['profit_factor']:.2f}）。"
        )
        w_note_part = (
            "<br/>📐 <b>策略特性提醒</b>：W 底若開啟等幅滿足停利會截斷右尾大波段贏家，可於右上角「⚙️ 參數」關閉等幅停利改走順勢追蹤比較。"
            if strategy_type == "w_bottom"
            else ""
        )
        st.markdown(
            f'<div class="warn-pill">{sample_warn_part}'
            f'實盤倉位設定：<b>{sz_tag}{sec_tag}</b>，{sizing_telemetry}<br/>'
            f'📌 <b>存活者偏誤與參數凍結提醒</b>：股票池由當前在市名單篩選（不含歷史下市／剔除股，回測天生偏樂觀）；'
            f'且預設參數於 <b>{FROZEN_PARAM_DATE}</b> 檢視過 2025–2026 結果後定版凍結，故 2025–2026 已非純未碰過驗證集，<b>真正的未知未來盲測以 {FROZEN_PARAM_DATE} 凍結後（2027 年起）為準</b>。'
            f"{w_note_part}</div>",
            unsafe_allow_html=True,
        )

        # ---------------- P2: 5x5 二維鄰近參數穩健度熱力圖（低樣本自動灰階淡化） ----------------
        hm_c1, hm_c2, hm_c3 = st.columns([1.5, 1.2, 0.9], vertical_alignment="center")
        with hm_c1:
            if strategy_type == "trend":
                hm_axis_ui = st.radio(
                    "熱力圖維度",
                    options=["📦 箱型天數 × 出場參數", "📐 箱高上限 × 突破量比"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="hm_axis_radio",
                )
                target_hm_preset = "entry_x_exit" if hm_axis_ui.startswith("📦") else "box_x_vol"
            else:
                st.caption("🗺️ 熱力圖維度：頸線最小深度 (%) × 等幅停利倍數")
                target_hm_preset = "w_depth_x_target"
        with hm_c2:
            hm_seg_ui = st.radio(
                "熱力圖區間",
                options=["🔬 樣本外OOS", "🧪 樣本內IS", "📊 全區間"],
                horizontal=True,
                label_visibility="collapsed",
                key="hm_seg_radio",
            )
            hm_seg_key = "oos" if hm_seg_ui.startswith("🔬") else ("is" if hm_seg_ui.startswith("🧪") else "full")
        with hm_c3:
            recalc_hm = st.button("🗺️ 重算熱力圖", use_container_width=True)

        need_auto_switch = (
            "port_heatmap" in st.session_state
            and st.session_state.get("port_heatmap_preset") != target_hm_preset
            and st.session_state.get("port_cnt", 0) <= 60
        )
        if (recalc_hm or need_auto_switch) and "port_dfs" in st.session_state:
            hm_prog = st.progress(0.05, text="正在掃描 5×5 鄰近參數網格...")
            sz_args = st.session_state.get("port_sizing_args", {})
            st.session_state["port_heatmap"] = run_parameter_heatmap(
                st.session_state["port_dfs"],
                w_cfg,
                bt_cfg,
                trend_config=trend_cfg,
                axis_preset=target_hm_preset,
                max_positions=used_max_pos,
                market_bull_map=market_bull_map,
                market_ret60_map=market_ret60_map,
                benchmark_df=st.session_state.get("port_bm_df"),
                oos_split_date=split_used,
                sizing_mode=sz_args.get("sizing_mode", sizing_mode),
                risk_per_trade_pct=float(sz_args.get("risk_per_trade_pct", risk_per_trade_pct)),
                max_position_pct=float(sz_args.get("max_position_pct", max_position_pct)),
                max_per_sector=int(sz_args.get("max_per_sector", max_per_sector)),
                progress_callback=lambda p, msg: hm_prog.progress(min(max(p, 0.05), 0.99), text=msg),
            )
            st.session_state["port_heatmap_preset"] = target_hm_preset
            hm_prog.empty()

        if "port_heatmap" in st.session_state:
            hm_html = build_parameter_heatmap_html(
                st.session_state["port_heatmap"], segment=hm_seg_key
            )
            if hm_html:
                st.markdown(hm_html, unsafe_allow_html=True)
        else:
            st.caption("💡 全市場大樣本池可點擊右上「🗺️ 重算熱力圖」執行 5×5 鄰近參數穩健度檢驗。")

        with st.expander("🏆 個股表現排行（含個股買進持有對照）", expanded=False):
            st.dataframe(pres["per_stock_df"], use_container_width=True, hide_index=True)

        port_tr_df = trades_to_dataframe(pres["portfolio_trades"], compact_mobile=True)
        all_tr_df = trades_to_dataframe(pres["all_trades"], compact_mobile=True)
        if not all_tr_df.empty:
            with st.expander(
                f"📜 交易明細（組合實買 {len(port_tr_df)} 筆 / 全池訊號 {len(all_tr_df)} 筆）& 匯出 CSV",
                expanded=False,
            ):
                tr_tab1, tr_tab2 = st.tabs(
                    [f"💼 組合實際執行 ({len(port_tr_df)} 筆)", f"🌐 全池所有訊號 ({len(all_tr_df)} 筆)"]
                )
                with tr_tab1:
                    if port_tr_df.empty:
                        st.caption("無組合執行交易")
                    else:
                        st.dataframe(port_tr_df, use_container_width=True, hide_index=True)
                        port_csv = (
                            trades_to_dataframe(pres["portfolio_trades"], compact_mobile=False)
                            .to_csv(index=False)
                            .encode("utf-8-sig")
                        )
                        st.download_button(
                            "📥 匯出組合實買明細 CSV",
                            data=port_csv,
                            file_name=f"tw_quant_portfolio_{strategy_type}_{start_str}_{end_str}.csv",
                            mime="text/csv",
                            key="dl_port_csv",
                        )
                with tr_tab2:
                    st.dataframe(all_tr_df, use_container_width=True, hide_index=True)
                    full_csv = (
                        trades_to_dataframe(pres["all_trades"], compact_mobile=False)
                        .to_csv(index=False)
                        .encode("utf-8-sig")
                    )
                    st.download_button(
                        "📥 匯出全池訊號明細 CSV",
                        data=full_csv,
                        file_name=f"tw_quant_all_signals_{strategy_type}_{start_str}_{end_str}.csv",
                        mime="text/csv",
                        key="dl_all_csv",
                    )

    render_methodology_disclosure(
        fee_discount=float(fee_discount),
        slippage_pct=float(slippage_pct),
        market_sym=active_market_sym,
    )
