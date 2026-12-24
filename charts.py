"""Plotly 互動式圖表繪製模組：K 線圖（自動隱藏非交易日空白）、W 底結構連線、買賣點標記與資金曲線。"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtester import TradeRecord
from patterns.w_bottom import WBottomPattern


def plot_candlestick_with_w_patterns(
    df: pd.DataFrame,
    title: str,
    patterns: Optional[List[WBottomPattern]] = None,
    trades: Optional[List[TradeRecord]] = None,
    highlight_forming: Optional[WBottomPattern] = None,
    target_multiplier: float = 1.0,
) -> go.Figure:
    """
    繪製台股互動式 K 線 + 成交量圖（台股慣例：紅漲綠跌），並標記 W 底折線、頸線與進出點。
    使用 category x-axis 自動消除週末與國定連假空白缺口，縮放更流暢。
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.74, 0.26],
    )

    dates = df["date"].astype(str)

    # 台股配色：紅漲 (#ef4444)、綠跌 (#10b981)
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="日K(還原)",
            increasing_line_color="#ef4444",
            increasing_fillcolor="#ef4444",
            decreasing_line_color="#10b981",
            decreasing_fillcolor="#10b981",
        ),
        row=1,
        col=1,
    )

    # 20 日均線輔助視覺
    ma20 = df["close"].rolling(20).mean()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=ma20,
            mode="lines",
            name="MA20",
            line=dict(color="#f59e0b", width=1.3),
            opacity=0.75,
        ),
        row=1,
        col=1,
    )

    # 成交量柱狀圖
    vol_colors = [
        "#ef4444" if c >= o else "#10b981"
        for o, c in zip(df["open"], df["close"])
    ]
    fig.add_trace(
        go.Bar(
            x=dates,
            y=df["volume"],
            name="成交量",
            marker_color=vol_colors,
            opacity=0.65,
        ),
        row=2,
        col=1,
    )

    # 繪製歷史已觸發的 W 底結構連線與水平頸線
    if patterns:
        for idx, pat in enumerate(patterns):
            show_leg = idx == 0
            w_x = [pat.l1_date, pat.peak_date, pat.l2_date]
            w_y = [pat.l1_low, pat.neckline, pat.l2_low]
            if pat.breakout_date and pat.breakout_close:
                w_x.append(pat.breakout_date)
                w_y.append(pat.breakout_close)

            fig.add_trace(
                go.Scatter(
                    x=w_x,
                    y=w_y,
                    mode="lines+markers",
                    name="W底結構" if show_leg else f"W底#{idx+1}",
                    showlegend=show_leg,
                    line=dict(color="#3b82f6", width=2.4),
                    marker=dict(size=7, color="#2563eb"),
                    hovertemplate="日期: %{x}<br>價格: %{y:.2f}<extra>W底轉折</extra>",
                ),
                row=1,
                col=1,
            )

            end_x = pat.breakout_date if pat.breakout_date else str(dates.iloc[-1])
            fig.add_trace(
                go.Scatter(
                    x=[pat.l1_date, end_x],
                    y=[pat.neckline, pat.neckline],
                    mode="lines",
                    name="頸線 (Neckline)" if show_leg else f"頸線#{idx+1}",
                    showlegend=show_leg,
                    line=dict(color="#a855f7", width=1.8, dash="dash"),
                    hovertemplate=f"頸線價: {pat.neckline:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # 繪製正在成形／觀察名單中的 W 底（含等幅目標線與右腳支撐線）
    if highlight_forming is not None:
        pat = highlight_forming
        last_date = str(dates.iloc[-1])
        last_close = float(df["close"].iloc[-1])

        w_x = [pat.l1_date, pat.peak_date, pat.l2_date, last_date]
        w_y = [pat.l1_low, pat.neckline, pat.l2_low, last_close]

        fig.add_trace(
            go.Scatter(
                x=w_x,
                y=w_y,
                mode="lines+markers+text",
                name="成形中W底",
                text=["左腳 L1", "頸線高點", "右腳 L2", "目前位置"],
                textposition=["bottom center", "top center", "bottom center", "top right"],
                line=dict(color="#38bdf8", width=2.8),
                marker=dict(size=8, color="#0284c7"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[pat.l1_date, last_date],
                y=[pat.neckline, pat.neckline],
                mode="lines",
                name=f"頸線 ({pat.neckline:.2f})",
                line=dict(color="#c084fc", width=2.0, dash="dash"),
            ),
            row=1,
            col=1,
        )
        target_p = pat.measured_target(target_multiplier)
        fig.add_trace(
            go.Scatter(
                x=[pat.l2_date, last_date],
                y=[target_p, target_p],
                mode="lines",
                name=f"等幅目標 ({target_p:.2f})",
                line=dict(color="#facc15", width=1.6, dash="dot"),
            ),
            row=1,
            col=1,
        )

    # 繪製買進與賣出點箭頭標記
    if trades:
        buy_x = [t.entry_date for t in trades]
        buy_y = [t.entry_price for t in trades]
        buy_hover = [
            f"進場日: {t.entry_date}<br>進場價: {t.entry_price}<br>突破日: {t.signal_date}<br>頸線: {t.neckline}"
            for t in trades
        ]
        fig.add_trace(
            go.Scatter(
                x=buy_x,
                y=buy_y,
                mode="markers",
                name="買進進場",
                marker=dict(
                    symbol="triangle-up",
                    size=13,
                    color="#f97316",
                    line=dict(width=1.2, color="#ffffff"),
                ),
                text=buy_hover,
                hovertemplate="%{text}<extra>買進</extra>",
            ),
            row=1,
            col=1,
        )

        sell_x = [t.exit_date for t in trades]
        sell_y = [t.exit_price for t in trades]
        sell_hover = [
            f"出場日: {t.exit_date}<br>出場價: {t.exit_price}<br>淨報酬: {t.net_return_pct:+.2f}%<br>原因: {t.exit_reason}"
            for t in trades
        ]
        fig.add_trace(
            go.Scatter(
                x=sell_x,
                y=sell_y,
                mode="markers",
                name="賣出出場",
                marker=dict(
                    symbol="triangle-down",
                    size=13,
                    color="#06b6d4",
                    line=dict(width=1.2, color="#ffffff"),
                ),
                text=sell_hover,
                hovertemplate="%{text}<extra>賣出</extra>",
            ),
            row=1,
            col=1,
        )

    # 控制 X 軸刻度密度，並隱藏週末空白
    total_bars = len(dates)
    step = max(1, total_bars // 12)
    tick_vals = dates.iloc[::step].tolist()

    fig.update_layout(
        title=title,
        height=620,
        margin=dict(l=45, r=25, t=50, b=35),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    fig.update_xaxes(type="category", tickmode="array", tickvals=tick_vals, row=1, col=1)
    fig.update_xaxes(type="category", tickmode="array", tickvals=tick_vals, row=2, col=1)
    fig.update_yaxes(title_text="股價 (TWD)", row=1, col=1)
    fig.update_yaxes(title_text="成交量", row=2, col=1)

    return fig


def plot_equity_and_drawdown(
    equity_df: pd.DataFrame, title: str = "策略資金曲線與最大回撤 (Drawdown)"
) -> go.Figure:
    """繪製策略資金曲線（含 Buy & Hold 對照）與水下回撤圖。"""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.68, 0.32],
    )

    if equity_df is None or equity_df.empty:
        return fig

    dates = pd.to_datetime(equity_df["date"])

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=equity_df["equity"],
            mode="lines",
            name="W底策略淨值",
            line=dict(color="#2563eb", width=2.3),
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
                name="Buy & Hold (買進持有)",
                line=dict(color="#94a3b8", width=1.6, dash="dot"),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=equity_df["drawdown_pct"],
            mode="lines",
            name="回撤 (%)",
            fill="tozeroy",
            line=dict(color="#ef4444", width=1.5),
            fillcolor="rgba(239, 68, 68, 0.22)",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=title,
        height=460,
        margin=dict(l=45, r=25, t=45, b=30),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    fig.update_yaxes(title_text="資產淨值 (TWD)", row=1, col=1)
    fig.update_yaxes(title_text="回撤 (%)", row=2, col=1)
    return fig
