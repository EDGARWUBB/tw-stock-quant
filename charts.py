"""
手機友善（Mobile-First）Plotly K 線圖與資金曲線模組：
- 針對單筆特寫模式自動縮放 Y 軸上下邊界，並以高對比文字標籤（Annotation 方塊）直接指明：
  「左腳 L1」、「右腳 L2」、「頸線」、「箱頂突破線」、「防守線」、「買進」、「出場」。
- 價格軸置於右側（符合看盤 App 習慣）、極小化左右留白、支援觸控鎖定防誤觸滑動。
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtester import TradeRecord
from patterns.trend_breakout import TrendSignal
from patterns.w_bottom import WBottomPattern


def _short_date_ticks(dates_series: pd.Series, max_ticks: int = 5):
    """產生不重疊的精簡日期刻度（手機螢幕最多顯示 5~6 個刻度）。"""
    n = len(dates_series)
    if n == 0:
        return [], []
    idxs = np.linspace(0, n - 1, num=min(max_ticks, n), dtype=int)
    vals = [str(dates_series.iloc[i]) for i in idxs]
    # 若同年內顯示 YY/MM/DD 節省寬度
    texts = [v[2:].replace("-", "/") for v in vals]
    return vals, texts


def plot_kline_chart(
    df_view: pd.DataFrame,
    title: str,
    strategy_type: str = "trend",
    w_patterns: Optional[List[WBottomPattern]] = None,
    highlight_w: Optional[WBottomPattern] = None,
    trend_ind_view: Optional[pd.DataFrame] = None,
    highlight_trend: Optional[TrendSignal] = None,
    trades: Optional[List[TradeRecord]] = None,
    focus_trade: Optional[TradeRecord] = None,
    enable_touch_zoom: bool = False,
    trend_ma_label: str = "MA60",
    exit_lookback_label: int = 10,
) -> go.Figure:
    """
    繪製手機與電腦皆清晰易讀的 K 線 + 成交量圖。
    當傳入 focus_trade / highlight_w / highlight_trend（或 K 線根數 <= 130）時，自動開啟高對比文字標籤標註。
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.76, 0.24],
    )

    if df_view is None or df_view.empty:
        return fig

    dates = df_view["date"].astype(str).reset_index(drop=True)
    visible_date_set = set(dates.tolist())
    is_zoomed_view = len(df_view) <= 135

    # 1. 台股紅漲綠跌 K 線（加粗邊線讓手機螢幕更銳利）
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=df_view["open"],
            high=df_view["high"],
            low=df_view["low"],
            close=df_view["close"],
            name="日K",
            increasing_line_color="#ef4444",
            increasing_fillcolor="#ef4444",
            decreasing_line_color="#10b981",
            decreasing_fillcolor="#10b981",
            increasing_line_width=1.4,
            decreasing_line_width=1.4,
        ),
        row=1,
        col=1,
    )

    # 2. 依策略疊加均線與通道線
    if strategy_type == "trend" and trend_ind_view is not None and not trend_ind_view.empty:
        t_dates = trend_ind_view["date"].astype(str)
        if "upper_channel" in trend_ind_view.columns:
            fig.add_trace(
                go.Scatter(
                    x=t_dates,
                    y=trend_ind_view["upper_channel"],
                    mode="lines",
                    name="箱頂突破線",
                    line=dict(color="#9333ea", width=2.0, dash="dot", shape="hv"),
                ),
                row=1,
                col=1,
            )
        if "exit_channel" in trend_ind_view.columns:
            fig.add_trace(
                go.Scatter(
                    x=t_dates,
                    y=trend_ind_view["exit_channel"],
                    mode="lines",
                    name=f"{exit_lookback_label}日防守線",
                    line=dict(color="#0d9488", width=1.8, dash="dash", shape="hv"),
                ),
                row=1,
                col=1,
            )
        if "ma_trend" in trend_ind_view.columns:
            fig.add_trace(
                go.Scatter(
                    x=t_dates,
                    y=trend_ind_view["ma_trend"],
                    mode="lines",
                    name=trend_ma_label,
                    line=dict(color="#2563eb", width=1.7),
                    opacity=0.85,
                ),
                row=1,
                col=1,
            )
    else:
        ma20 = df_view["close"].rolling(20, min_periods=5).mean()
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=ma20,
                mode="lines",
                name="MA20",
                line=dict(color="#f59e0b", width=1.5),
                opacity=0.8,
            ),
            row=1,
            col=1,
        )

    # 3. 成交量柱狀圖
    vol_colors = [
        "#ef4444" if c >= o else "#10b981"
        for o, c in zip(df_view["open"], df_view["close"])
    ]
    fig.add_trace(
        go.Bar(
            x=dates,
            y=df_view["volume"],
            name="成交量",
            marker_color=vol_colors,
            opacity=0.65,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # 輔助收集需要完整包進 Y 軸視野的關鍵價位
    extra_y_points: List[float] = []

    # 4. W 底結構繪製與醒目文字標籤
    active_w_list: List[WBottomPattern] = []
    if highlight_w is not None:
        active_w_list = [highlight_w]
    elif w_patterns:
        active_w_list = [
            p
            for p in w_patterns
            if (p.l1_date in visible_date_set or p.l2_date in visible_date_set or (p.breakout_date in visible_date_set))
        ]

    for idx, pat in enumerate(active_w_list):
        show_leg = idx == 0
        end_date = (
            pat.breakout_date
            if (pat.breakout_date and pat.breakout_date in visible_date_set)
            else str(dates.iloc[-1])
        )
        end_price = (
            pat.breakout_close
            if (pat.breakout_date and pat.breakout_close and pat.breakout_date in visible_date_set)
            else float(df_view["close"].iloc[-1])
        )

        # W 底半透明底色區塊，讓整個雙底範圍一眼就能辨識
        x0_rect = pat.l1_date if pat.l1_date in visible_date_set else str(dates.iloc[0])
        fig.add_shape(
            type="rect",
            x0=x0_rect,
            x1=end_date,
            y0=min(pat.l1_low, pat.l2_low),
            y1=pat.neckline,
            fillcolor="rgba(147, 51, 234, 0.08)",
            line=dict(width=0),
            row=1,
            col=1,
        )

        # W 底粗折線 (左腳 -> 頸線高點 -> 右腳 -> 突破/目前)
        pts_x, pts_y = [], []
        for dx, dy in [
            (pat.l1_date, pat.l1_low),
            (pat.peak_date, pat.neckline),
            (pat.l2_date, pat.l2_low),
            (end_date, end_price),
        ]:
            if dx in visible_date_set:
                pts_x.append(dx)
                pts_y.append(dy)
                extra_y_points.append(dy)

        if len(pts_x) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=pts_x,
                    y=pts_y,
                    mode="lines+markers",
                    name="W底輪廓" if show_leg else f"W底#{idx+1}",
                    showlegend=show_leg,
                    line=dict(color="#2563eb", width=3.2),
                    marker=dict(
                        size=9,
                        color="#1d4ed8",
                        line=dict(width=1.8, color="#ffffff"),
                    ),
                ),
                row=1,
                col=1,
            )

        # 鮮明紫色水平頸線
        fig.add_trace(
            go.Scatter(
                x=[x0_rect, end_date],
                y=[pat.neckline, pat.neckline],
                mode="lines",
                name="頸線" if show_leg else f"頸線#{idx+1}",
                showlegend=show_leg,
                line=dict(color="#9333ea", width=2.5, dash="dash"),
            ),
            row=1,
            col=1,
        )
        extra_y_points.append(pat.neckline)

        # 特寫模式下（或只顯示 1~2 個型態時）加上超清楚文字標籤方塊！
        if highlight_w is not None or (is_zoomed_view and len(active_w_list) <= 2):
            if pat.l1_date in visible_date_set:
                fig.add_annotation(
                    x=pat.l1_date,
                    y=pat.l1_low,
                    text=f"<b>左腳 L1</b><br>{pat.l1_low:.1f}",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=1.8,
                    arrowcolor="#1d4ed8",
                    ax=0,
                    ay=36,
                    bgcolor="#1e40af",
                    bordercolor="#93c5fd",
                    borderwidth=1,
                    borderpad=3,
                    font=dict(color="#ffffff", size=11),
                    row=1,
                    col=1,
                )
            if pat.l2_date in visible_date_set:
                fig.add_annotation(
                    x=pat.l2_date,
                    y=pat.l2_low,
                    text=f"<b>右腳 L2</b><br>{pat.l2_low:.1f}",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=1.8,
                    arrowcolor="#1d4ed8",
                    ax=0,
                    ay=36,
                    bgcolor="#1e40af",
                    bordercolor="#93c5fd",
                    borderwidth=1,
                    borderpad=3,
                    font=dict(color="#ffffff", size=11),
                    row=1,
                    col=1,
                )
            if pat.peak_date in visible_date_set:
                fig.add_annotation(
                    x=pat.peak_date,
                    y=pat.neckline,
                    text=f"<b>頸線 {pat.neckline:.1f}</b>",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=1.8,
                    arrowcolor="#9333ea",
                    ax=0,
                    ay=-34,
                    bgcolor="#7e22ce",
                    bordercolor="#e9d5ff",
                    borderwidth=1,
                    borderpad=3,
                    font=dict(color="#ffffff", size=11),
                    row=1,
                    col=1,
                )

    # 5. 順勢突破箱型高亮與文字標籤（當檢視單筆順勢突破或盤後預覽時）
    active_trend_sig = highlight_trend or (
        focus_trade.trend_signal if (focus_trade and focus_trade.trend_signal) else None
    )
    if active_trend_sig is not None:
        bx0 = (
            active_trend_sig.lookback_start_date
            if active_trend_sig.lookback_start_date in visible_date_set
            else str(dates.iloc[0])
        )
        bx1 = (
            active_trend_sig.signal_date
            if active_trend_sig.signal_date in visible_date_set
            else str(dates.iloc[-1])
        )
        fig.add_shape(
            type="rect",
            x0=bx0,
            x1=bx1,
            y0=active_trend_sig.box_low,
            y1=active_trend_sig.breakout_level,
            fillcolor="rgba(147, 51, 234, 0.09)",
            line=dict(color="rgba(147, 51, 234, 0.45)", width=1.2, dash="dot"),
            row=1,
            col=1,
        )
        extra_y_points.extend([active_trend_sig.box_low, active_trend_sig.breakout_level])
        if active_trend_sig.signal_date in visible_date_set:
            lbl_prefix = "突破箱頂" if active_trend_sig.status == "triggered" else "箱頂壓力"
            fig.add_annotation(
                x=active_trend_sig.signal_date,
                y=active_trend_sig.breakout_level,
                text=f"<b>{lbl_prefix}</b><br>{active_trend_sig.breakout_level:.1f}",
                showarrow=True,
                arrowhead=2,
                arrowwidth=1.8,
                arrowcolor="#7e22ce",
                ax=-20,
                ay=-34,
                bgcolor="#7e22ce",
                bordercolor="#e9d5ff",
                borderwidth=1,
                borderpad=3,
                font=dict(color="#ffffff", size=11),
                row=1,
                col=1,
            )

    # 6. 買進與賣出點標記
    visible_trades: List[TradeRecord] = []
    if focus_trade is not None:
        visible_trades = [focus_trade]
    elif trades:
        visible_trades = [
            t
            for t in trades
            if (t.entry_date in visible_date_set or t.exit_date in visible_date_set)
        ]

    if visible_trades:
        buy_pts = [(t.entry_date, t.entry_price, t) for t in visible_trades if t.entry_date in visible_date_set]
        sell_pts = [(t.exit_date, t.exit_price, t) for t in visible_trades if t.exit_date in visible_date_set]

        if buy_pts:
            fig.add_trace(
                go.Scatter(
                    x=[p[0] for p in buy_pts],
                    y=[p[1] for p in buy_pts],
                    mode="markers",
                    name="買進",
                    marker=dict(
                        symbol="triangle-up",
                        size=14,
                        color="#f97316",
                        line=dict(width=1.5, color="#ffffff"),
                    ),
                    hovertemplate="買進日: %{x}<br>進場價: %{y:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if sell_pts:
            fig.add_trace(
                go.Scatter(
                    x=[p[0] for p in sell_pts],
                    y=[p[1] for p in sell_pts],
                    mode="markers",
                    name="出場",
                    marker=dict(
                        symbol="triangle-down",
                        size=14,
                        color="#06b6d4",
                        line=dict(width=1.5, color="#ffffff"),
                    ),
                    hovertemplate="出場日: %{x}<br>出場價: %{y:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        # 單筆交易特寫時，直接貼上「買進價」與「出場報酬%」膠囊標籤
        if focus_trade is not None:
            if focus_trade.entry_date in visible_date_set:
                fig.add_annotation(
                    x=focus_trade.entry_date,
                    y=focus_trade.entry_price,
                    text=f"<b>▲ 買進 {focus_trade.entry_price:.1f}</b>",
                    showarrow=True,
                    arrowhead=2,
                    arrowwidth=1.8,
                    arrowcolor="#ea580c",
                    ax=14,
                    ay=34,
                    bgcolor="#ea580c",
                    bordercolor="#fed7aa",
                    borderwidth=1,
                    borderpad=3,
                    font=dict(color="#ffffff", size=11),
                    row=1,
                    col=1,
                )
            if focus_trade.exit_date in visible_date_set:
                is_win = focus_trade.net_return_pct > 0
                bg_exit = "#059669" if is_win else "#dc2626"
                lbl_state = "持倉估值" if focus_trade.is_open else "▼ 出場"
                fig.add_annotation(
                    x=focus_trade.exit_date,
                    y=focus_trade.exit_price,
                    text=f"<b>{lbl_state} {focus_trade.exit_price:.1f}</b><br>({focus_trade.net_return_pct:+.1f}%)",
                    showarrow=True,
                    arrowhead=2,
                    arrowwidth=1.8,
                    arrowcolor=bg_exit,
                    ax=-12,
                    ay=-38,
                    bgcolor=bg_exit,
                    bordercolor="#ffffff",
                    borderwidth=1,
                    borderpad=3,
                    font=dict(color="#ffffff", size=11),
                    row=1,
                    col=1,
                )

    # 7. 自動緊貼可見區間 Y 軸並預留上下 16% 空間給文字標籤（避免壓縮或切邊）
    y_low = float(df_view["low"].min())
    y_high = float(df_view["high"].max())
    if extra_y_points:
        y_low = min(y_low, min(extra_y_points))
        y_high = max(y_high, max(extra_y_points))
    span = max(y_high - y_low, y_high * 0.04)
    y_range = [max(0.0, y_low - span * 0.17), y_high + span * 0.19]

    tick_vals, tick_texts = _short_date_ticks(dates, max_ticks=5)
    fixed_axis = not enable_touch_zoom

    fig.update_layout(
        title=dict(text=title, font=dict(size=14), x=0.01, y=0.98),
        height=470,
        margin=dict(l=6, r=52, t=52, b=26),
        xaxis_rangeslider_visible=False,
        dragmode="pan" if enable_touch_zoom else False,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
    )

    fig.update_xaxes(
        type="category",
        tickmode="array",
        tickvals=tick_vals,
        ticktext=tick_texts,
        tickangle=0,
        fixedrange=fixed_axis,
        row=1,
        col=1,
    )
    fig.update_xaxes(
        type="category",
        tickmode="array",
        tickvals=tick_vals,
        ticktext=tick_texts,
        tickangle=0,
        fixedrange=fixed_axis,
        row=2,
        col=1,
    )
    fig.update_yaxes(
        range=y_range,
        side="right",
        fixedrange=fixed_axis,
        tickfont=dict(size=11),
        row=1,
        col=1,
    )
    fig.update_yaxes(
        side="right",
        fixedrange=fixed_axis,
        showticklabels=False,
        row=2,
        col=1,
    )

    return fig


def plot_equity_and_drawdown(
    equity_df: pd.DataFrame,
    title: str = "策略資金曲線與回撤",
    enable_touch_zoom: bool = False,
) -> go.Figure:
    """手機友善緊湊版資金曲線與水下回撤圖（價格軸置右、支援防誤觸滾動）。"""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.66, 0.34],
    )

    if equity_df is None or equity_df.empty:
        return fig

    dates = pd.to_datetime(equity_df["date"])
    fixed_axis = not enable_touch_zoom

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=equity_df["equity"],
            mode="lines",
            name="策略淨值",
            line=dict(color="#2563eb", width=2.2),
        ),
        row=1,
        col=1,
    )

    if "benchmark_equity" in equity_df.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=equity_df["benchmark_equity"],
                mode="lines",
                name="買進持有",
                line=dict(color="#94a3b8", width=1.5, dash="dot"),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=equity_df["drawdown_pct"],
            mode="lines",
            name="回撤(%)",
            fill="tozeroy",
            line=dict(color="#ef4444", width=1.4),
            fillcolor="rgba(239, 68, 68, 0.22)",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14), x=0.01),
        height=370,
        margin=dict(l=8, r=54, t=48, b=26),
        dragmode="pan" if enable_touch_zoom else False,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
    )
    fig.update_xaxes(fixedrange=fixed_axis, row=1, col=1)
    fig.update_xaxes(fixedrange=fixed_axis, row=2, col=1)
    fig.update_yaxes(side="right", fixedrange=fixed_axis, tickfont=dict(size=11), row=1, col=1)
    fig.update_yaxes(side="right", fixedrange=fixed_axis, tickfont=dict(size=11), row=2, col=1)
    return fig
