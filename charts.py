"""
手機優先 TradingView Lightweight Charts（v4.2.1）互動圖表模組。

改用原生 Canvas 金融圖表引擎（免額外 pip 套件、免工具列遮擋）：
- 手機單指左右滑動歷史 K 線、雙指流暢縮放時間軸、Y 軸自動緊貼畫面高低價。
- 垂直滑動保留給網頁捲動（vertTouchDrag: false），滑動網頁不卡在圖表裡。
- 獨立 HTML 標題列 + 即時十字線 OHLC 數值列 + 精簡色點圖例，徹底解決標題/圖例/按鈕重疊。
- 精巧不遮蔽 K 棒的標記（L1 / 頸 / L2 / 突破 / 買 / 賣）與右側價軸水平虛線標籤。
"""

from __future__ import annotations

import html
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit.components.v1 as components

from backtester import TradeRecord
from patterns.trend_breakout import TrendSignal
from patterns.w_bottom import WBottomPattern


_LWC_PRIMARY_CDN = (
    "https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"
)
_LWC_FALLBACK_CDN = (
    "https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"
)


def _clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, 2)


def _short_date(d: str) -> str:
    s = str(d)
    if len(s) >= 10:
        return s[2:10].replace("-", "/")
    return s


def build_kline_html(
    df_full: pd.DataFrame,
    title: str,
    strategy_type: str = "trend",
    w_patterns: Optional[List[WBottomPattern]] = None,
    highlight_w: Optional[WBottomPattern] = None,
    trend_ind_full: Optional[pd.DataFrame] = None,
    highlight_trend: Optional[TrendSignal] = None,
    trades: Optional[List[TradeRecord]] = None,
    focus_trade: Optional[TradeRecord] = None,
    initial_range_idx: Optional[Tuple[int, int]] = None,
    trend_ma_label: str = "MA60",
    exit_lookback_label: int = 10,
    chart_height: int = 380,
) -> str:
    """
    建構自包含的 TradingView Lightweight Charts K 線圖 HTML。
    傳入完整歷史 df_full 與 initial_range_idx，開啟時自動放大到指定區間，
    使用者仍可隨時在手機上雙指縮放與左右滑動檢視全部歷史！
    """
    if df_full is None or df_full.empty:
        return "<div style='padding:24px;text-align:center;color:#64748b;'>無圖表資料</div>"

    df = df_full.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    n = len(df)
    dates_list = df["date"].astype(str).tolist()
    date_to_idx = {d: i for i, d in enumerate(dates_list)}

    candles = []
    volumes = []
    for row in df.itertuples(index=False):
        o = _clean_float(row.open)
        h = _clean_float(row.high)
        l_val = _clean_float(row.low)
        c = _clean_float(row.close)
        v = _clean_float(row.volume) or 0.0
        if None in (o, h, l_val, c):
            continue
        d = str(row.date)
        candles.append({"time": d, "open": o, "high": h, "low": l_val, "close": c})
        is_up = c >= o
        volumes.append(
            {
                "time": d,
                "value": v,
                "color": "rgba(239, 68, 68, 0.45)" if is_up else "rgba(16, 185, 129, 0.45)",
            }
        )

    # 指標線（趨勢通道 + MA 或 MA20）
    lines_payload: List[Dict[str, Any]] = []
    legend_items: List[Tuple[str, str, bool]] = []  # (color, label, dashed)

    if strategy_type == "trend" and trend_ind_full is not None and not trend_ind_full.empty:
        ind = trend_ind_full.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

        def _extract_line(col: str) -> List[Dict[str, Any]]:
            if col not in ind.columns:
                return []
            pts = []
            for d_str, val in zip(ind["date"].astype(str), ind[col]):
                fv = _clean_float(val)
                if fv is not None and d_str in date_to_idx:
                    pts.append({"time": d_str, "value": fv})
            return pts

        upper_pts = _extract_line("upper_channel")
        exit_pts = _extract_line("exit_channel")
        ma_pts = _extract_line("ma_trend")

        if upper_pts:
            lines_payload.append(
                {
                    "id": "upper",
                    "data": upper_pts,
                    "color": "#9333ea",
                    "lineWidth": 1.5,
                    "lineStyle": 2,  # Dashed
                    "lineType": 1,   # WithSteps (水平階梯線，符合突破箱頂定義)
                }
            )
            legend_items.append(("#9333ea", "箱頂線", True))
        if exit_pts:
            lines_payload.append(
                {
                    "id": "exit",
                    "data": exit_pts,
                    "color": "#0d9488",
                    "lineWidth": 1.5,
                    "lineStyle": 2,
                    "lineType": 1,
                }
            )
            legend_items.append(("#0d9488", f"{exit_lookback_label}日防守", True))
        if ma_pts:
            lines_payload.append(
                {
                    "id": "ma",
                    "data": ma_pts,
                    "color": "#2563eb",
                    "lineWidth": 1.6,
                    "lineStyle": 0,
                    "lineType": 0,
                }
            )
            legend_items.append(("#2563eb", trend_ma_label, False))
    else:
        ma20_series = df["close"].rolling(20, min_periods=5).mean()
        ma20_pts = []
        for d_str, val in zip(dates_list, ma20_series):
            fv = _clean_float(val)
            if fv is not None:
                ma20_pts.append({"time": d_str, "value": fv})
        if ma20_pts:
            lines_payload.append(
                {
                    "id": "ma20",
                    "data": ma20_pts,
                    "color": "#f59e0b",
                    "lineWidth": 1.6,
                    "lineStyle": 0,
                    "lineType": 0,
                }
            )
            legend_items.append(("#f59e0b", "MA20", False))

    # 水平參考線（PriceLines，標籤精巧停靠在右側價格軸，絕不遮擋 K 棒）
    price_lines: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []
    w_overlay_lines: List[Dict[str, Any]] = []

    # W 底折線與標記
    active_w_list: List[WBottomPattern] = []
    if highlight_w is not None:
        active_w_list = [highlight_w]
    elif w_patterns:
        active_w_list = w_patterns

    if active_w_list:
        legend_items.append(("#2563eb", "W底折線", False))

    for pat in active_w_list:
        pts_map: Dict[str, float] = {}
        for d_str, p_val in [
            (pat.l1_date, _clean_float(pat.l1_low)),
            (pat.peak_date, _clean_float(pat.neckline)),
            (pat.l2_date, _clean_float(pat.l2_low)),
        ]:
            if d_str in date_to_idx and p_val is not None:
                pts_map[d_str] = p_val
        if pat.breakout_date and pat.breakout_close and pat.breakout_date in date_to_idx:
            bc = _clean_float(pat.breakout_close)
            if bc is not None:
                pts_map[pat.breakout_date] = bc

        if len(pts_map) >= 2:
            sorted_pts = [
                {"time": k, "value": pts_map[k]}
                for k in sorted(pts_map.keys())
            ]
            w_overlay_lines.append(
                {
                    "data": sorted_pts,
                    "color": "#2563eb",
                    "lineWidth": 2.4 if highlight_w is not None else 1.8,
                }
            )

        # 精巧標記（只有 highlight_w 或數量少時顯示文字，避免擁擠）
        show_lbl = highlight_w is not None or len(active_w_list) <= 5
        if pat.l1_date in date_to_idx:
            markers.append(
                {
                    "time": pat.l1_date,
                    "position": "belowBar",
                    "color": "#2563eb",
                    "shape": "circle",
                    "text": f"L1 {pat.l1_low:.0f}" if highlight_w is not None else "L1",
                    "sortKey": (date_to_idx[pat.l1_date], 1),
                }
            )
        if pat.l2_date in date_to_idx:
            markers.append(
                {
                    "time": pat.l2_date,
                    "position": "belowBar",
                    "color": "#2563eb",
                    "shape": "circle",
                    "text": f"L2 {pat.l2_low:.0f}" if highlight_w is not None else "L2",
                    "sortKey": (date_to_idx[pat.l2_date], 2),
                }
            )
        if pat.peak_date in date_to_idx and show_lbl:
            markers.append(
                {
                    "time": pat.peak_date,
                    "position": "aboveBar",
                    "color": "#9333ea",
                    "shape": "circle",
                    "text": f"頸 {pat.neckline:.0f}" if highlight_w is not None else "頸",
                    "sortKey": (date_to_idx[pat.peak_date], 0),
                }
            )

    if highlight_w is not None:
        neck_v = _clean_float(highlight_w.neckline)
        l2_v = _clean_float(highlight_w.l2_low)
        if neck_v is not None:
            price_lines.append(
                {
                    "price": neck_v,
                    "color": "#9333ea",
                    "lineWidth": 1.5,
                    "lineStyle": 2,
                    "title": "頸線",
                }
            )
        if l2_v is not None:
            price_lines.append(
                {
                    "price": l2_v,
                    "color": "#2563eb",
                    "lineWidth": 1.2,
                    "lineStyle": 3,
                    "title": "右腳",
                }
            )

    # 順勢突破箱頂參考線與突破標記
    active_trend_sig = highlight_trend or (
        focus_trade.trend_signal if (focus_trade and focus_trade.trend_signal) else None
    )
    if active_trend_sig is not None:
        brk_v = _clean_float(active_trend_sig.breakout_level)
        def_v = _clean_float(active_trend_sig.defense_low)
        if brk_v is not None:
            price_lines.append(
                {
                    "price": brk_v,
                    "color": "#9333ea",
                    "lineWidth": 1.5,
                    "lineStyle": 2,
                    "title": "箱頂",
                }
            )
        if def_v is not None and focus_trade is None:
            price_lines.append(
                {
                    "price": def_v,
                    "color": "#0d9488",
                    "lineWidth": 1.2,
                    "lineStyle": 2,
                    "title": "防守",
                }
            )
        if active_trend_sig.signal_date in date_to_idx:
            is_trig = active_trend_sig.status == "triggered"
            markers.append(
                {
                    "time": active_trend_sig.signal_date,
                    "position": "aboveBar",
                    "color": "#9333ea",
                    "shape": "circle",
                    "text": "突破" if is_trig else "壓力",
                    "sortKey": (date_to_idx[active_trend_sig.signal_date], 0),
                }
            )

    # 買賣進出場標記（清爽小箭頭 + 簡短文字，不遮擋 K 棒本體）
    visible_trades: List[TradeRecord] = []
    if focus_trade is not None:
        visible_trades = [focus_trade]
    elif trades:
        visible_trades = trades

    if visible_trades:
        legend_items.append(("#f97316", "買進", False))
        legend_items.append(("#0ea5e9", "出場", False))

    for tr in visible_trades:
        if tr.entry_date in date_to_idx:
            markers.append(
                {
                    "time": tr.entry_date,
                    "position": "belowBar",
                    "color": "#f97316",
                    "shape": "arrowUp",
                    "text": "買" if focus_trade is None else f"買 {tr.entry_price:.0f}",
                    "sortKey": (date_to_idx[tr.entry_date], 3),
                }
            )
        if tr.exit_date in date_to_idx:
            exit_color = "#10b981" if tr.net_return_pct > 0 else "#dc2626"
            exit_txt = (
                f"{'持倉' if tr.is_open else '出'} {tr.net_return_pct:+.1f}%"
                if focus_trade is not None
                else "出"
            )
            markers.append(
                {
                    "time": tr.exit_date,
                    "position": "aboveBar",
                    "color": exit_color,
                    "shape": "arrowDown",
                    "text": exit_txt,
                    "sortKey": (date_to_idx[tr.exit_date], 4),
                }
            )

    # 若聚焦單筆交易，補上乾淨的右側價軸虛線（進場 / 出場價）
    if focus_trade is not None:
        en_v = _clean_float(focus_trade.entry_price)
        ex_v = _clean_float(focus_trade.exit_price)
        if en_v is not None:
            price_lines.append(
                {
                    "price": en_v,
                    "color": "#f97316",
                    "lineWidth": 1.0,
                    "lineStyle": 3,
                    "title": "買",
                }
            )
        if ex_v is not None and ex_v != en_v:
            price_lines.append(
                {
                    "price": ex_v,
                    "color": "#10b981" if focus_trade.net_return_pct > 0 else "#dc2626",
                    "lineWidth": 1.0,
                    "lineStyle": 3,
                    "title": "出",
                }
            )

    # Lightweight Charts 強制要求 markers 依時間遞增排序
    markers.sort(key=lambda m: m["sortKey"])
    clean_markers = [
        {k: v for k, v in m.items() if k != "sortKey"} for m in markers
    ]

    # 計算預設放大區間（Logical Range，讓使用者一打開就看到聚焦的圖形，同時可自由滑出看全部歷史）
    if initial_range_idx is not None:
        r_from = max(0, int(initial_range_idx[0]))
        r_to = min(n - 1, int(initial_range_idx[1]))
    else:
        r_from = max(0, n - 75)
        r_to = n - 1
    # 右側留 4 根空白緩衝讓最後標記與價軸不會貼死邊緣
    focus_range = {"from": r_from - 2, "to": r_to + 4}

    # 最新一日預設 OHLC 顯示
    last_bar = candles[-1]
    default_ohlc_text = (
        f"{_short_date(last_bar['time'])}  "
        f"開 {last_bar['open']:g}  高 {last_bar['high']:g}  低 {last_bar['low']:g}  收 {last_bar['close']:g}"
    )

    legend_html = "".join(
        f'<span class="lg-item">'
        f'<span class="lg-dot" style="background:{color};{"border-top:2px dashed " + color + ";background:transparent;height:0;border-radius:0;width:12px;" if dashed else ""}"></span>'
        f"{html.escape(label)}"
        f"</span>"
        for color, label, dashed in legend_items
    )

    payload = {
        "candles": candles,
        "volumes": volumes,
        "lines": lines_payload,
        "wLines": w_overlay_lines,
        "markers": clean_markers,
        "priceLines": price_lines,
        "focusRange": focus_range,
        "totalBars": n,
        "chartHeight": chart_height,
        "defaultOhlc": default_ohlc_text,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    safe_title = html.escape(title)

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang TC", "Microsoft JhengHei", sans-serif;
    background: transparent;
    color: #0f172a;
    overflow: hidden;
  }}
  .card {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
  }}
  .hdr {{
    padding: 8px 10px 6px 10px;
    border-bottom: 1px solid #f1f5f9;
    background: #f8fafc;
  }}
  .hdr-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .hdr-title {{
    font-size: 13px;
    font-weight: 700;
    color: #0f172a;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .btn-group {{
    display: flex;
    gap: 4px;
    flex-shrink: 0;
  }}
  .zbtn {{
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 7px;
    cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }}
  .zbtn:active, .zbtn.active {{
    background: #2563eb;
    color: #ffffff;
    border-color: #2563eb;
  }}
  .ohlc-bar {{
    font-size: 11px;
    color: #475569;
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-height: 16px;
  }}
  .lg-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px 10px;
    margin-top: 4px;
  }}
  .lg-item {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 10.5px;
    color: #475569;
  }}
  .lg-dot {{
    width: 8px;
    height: 8px;
    border-radius: 99px;
    display: inline-block;
  }}
  #chart-wrap {{
    position: relative;
    width: 100%;
    height: {chart_height}px;
    touch-action: pan-y;
  }}
  .fallback-msg {{
    display: flex;
    align-items: center;
    justify-content: center;
    height: {chart_height}px;
    color: #64748b;
    font-size: 13px;
    padding: 16px;
    text-align: center;
  }}
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div class="hdr-top">
      <div class="hdr-title">{safe_title}</div>
      <div class="btn-group">
        <button class="zbtn active" data-mode="focus">聚焦</button>
        <button class="zbtn" data-mode="65">3月</button>
        <button class="zbtn" data-mode="130">6月</button>
        <button class="zbtn" data-mode="250">1年</button>
        <button class="zbtn" data-mode="all">全覽</button>
      </div>
    </div>
    <div class="ohlc-bar" id="ohlc-bar">{html.escape(default_ohlc_text)}</div>
    <div class="lg-row">{legend_html}</div>
  </div>
  <div id="chart-wrap"></div>
</div>

<script>
(function() {{
  const DATA = {payload_json};

  function loadScript(src, onOk, onErr) {{
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.onload = onOk;
    s.onerror = onErr;
    document.head.appendChild(s);
  }}

  function init() {{
    const container = document.getElementById('chart-wrap');
    const ohlcBar = document.getElementById('ohlc-bar');
    if (!window.LightweightCharts) {{
      container.innerHTML = '<div class="fallback-msg">圖表套件載入失敗，請檢查網路連線後重新整理頁面。</div>';
      return;
    }}

    const chart = LightweightCharts.createChart(container, {{
      width: container.clientWidth,
      height: DATA.chartHeight,
      layout: {{
        background: {{ type: 'solid', color: '#ffffff' }},
        textColor: '#334155',
        fontSize: 11,
      }},
      grid: {{
        vertLines: {{ color: '#f1f5f9' }},
        horzLines: {{ color: '#f1f5f9' }},
      }},
      crosshair: {{
        mode: LightweightCharts.CrosshairMode.Normal,
        vertLine: {{ color: '#94a3b8', width: 1, style: 3, labelBackgroundColor: '#334155' }},
        horzLine: {{ color: '#94a3b8', width: 1, style: 3, labelBackgroundColor: '#334155' }},
      }},
      rightPriceScale: {{
        borderColor: '#e2e8f0',
        autoScale: true,
        scaleMargins: {{ top: 0.14, bottom: 0.25 }},
      }},
      timeScale: {{
        borderColor: '#e2e8f0',
        timeVisible: false,
        rightOffset: 4,
        barSpacing: 8,
        minBarSpacing: 1.5,
      }},
      handleScroll: {{
        mouseWheel: true,
        pressedMouseMove: true,
        horzTouchDrag: true,
        vertTouchDrag: false,
      }},
      handleScale: {{
        axisPressedMouseMove: true,
        mouseWheel: true,
        pinch: true,
      }},
    }});

    // 成交量放在底部 20% 獨立比例尺
    const volSeries = chart.addHistogramSeries({{
      priceFormat: {{ type: 'volume' }},
      priceScaleId: 'vol',
      lastValueVisible: false,
      priceLineVisible: false,
    }});
    chart.priceScale('vol').applyOptions({{
      scaleMargins: {{ top: 0.80, bottom: 0.0 }},
    }});
    volSeries.setData(DATA.volumes);

    // K 線本體（台股紅漲綠跌）
    const candleSeries = chart.addCandlestickSeries({{
      upColor: '#ef4444',
      downColor: '#10b981',
      borderUpColor: '#ef4444',
      borderDownColor: '#10b981',
      wickUpColor: '#ef4444',
      wickDownColor: '#10b981',
    }});
    candleSeries.setData(DATA.candles);

    // 指標線（均線 / 箱頂線 / 防守線）
    for (const ln of DATA.lines) {{
      const s = chart.addLineSeries({{
        color: ln.color,
        lineWidth: ln.lineWidth,
        lineStyle: ln.lineStyle,
        lineType: ln.lineType || 0,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false,
      }});
      s.setData(ln.data);
    }}

    // W 底折線
    for (const wl of DATA.wLines) {{
      const s = chart.addLineSeries({{
        color: wl.color,
        lineWidth: wl.lineWidth,
        lineStyle: 0,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false,
      }});
      s.setData(wl.data);
    }}

    // 關鍵水平價位虛線（標籤停靠右側價格軸）
    for (const pl of DATA.priceLines) {{
      candleSeries.createPriceLine({{
        price: pl.price,
        color: pl.color,
        lineWidth: pl.lineWidth,
        lineStyle: pl.lineStyle,
        axisLabelVisible: true,
        title: pl.title,
      }});
    }}

    // 精巧事件標記
    if (DATA.markers && DATA.markers.length > 0) {{
      candleSeries.setMarkers(DATA.markers);
    }}

    function shortD(t) {{
      if (typeof t === 'string' && t.length >= 10) return t.slice(2, 10).replace(/-/g, '/');
      return String(t);
    }}

    function fmtNum(v) {{
      return Number.isInteger(v) ? String(v) : Number(v).toFixed(1).replace(/\\.0$/, '');
    }}

    // 十字線移動即時更新頂部價量列
    chart.subscribeCrosshairMove((param) => {{
      if (!param || !param.time || !param.seriesData) {{
        ohlcBar.textContent = DATA.defaultOhlc;
        return;
      }}
      const bar = param.seriesData.get(candleSeries);
      if (!bar) {{
        ohlcBar.textContent = DATA.defaultOhlc;
        return;
      }}
      const vol = param.seriesData.get(volSeries);
      const pct = bar.open > 0 ? ((bar.close - bar.open) / bar.open * 100) : 0;
      const volStr = vol && vol.value ? ` 量 ${{(vol.value / 1000).toFixed(0)}}張` : '';
      ohlcBar.textContent = `${{shortD(param.time)}} 開${{fmtNum(bar.open)}} 高${{fmtNum(bar.high)}} 低${{fmtNum(bar.low)}} 收${{fmtNum(bar.close)}} (${{pct >= 0 ? '+' : ''}}${{pct.toFixed(1)}}%)${{volStr}}`;
    }});

    function applyRange(mode) {{
      const n = DATA.totalBars;
      if (mode === 'focus') {{
        chart.timeScale().setVisibleLogicalRange(DATA.focusRange);
      }} else if (mode === 'all') {{
        chart.timeScale().fitContent();
      }} else {{
        const bars = parseInt(mode, 10);
        chart.timeScale().setVisibleLogicalRange({{
          from: Math.max(-2, n - bars),
          to: n + 3,
        }});
      }}
    }}

    applyRange('focus');

    // 頂部一鍵縮放按鈕
    const btns = document.querySelectorAll('.zbtn');
    btns.forEach((btn) => {{
      btn.addEventListener('click', () => {{
        btns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        applyRange(btn.getAttribute('data-mode'));
      }});
    }});

    // 自動響應手機旋轉或寬度變化
    if (window.ResizeObserver) {{
      new ResizeObserver(() => {{
        const w = container.clientWidth;
        if (w > 0) chart.applyOptions({{ width: w }});
      }}).observe(container);
    }}
  }}

  if (window.LightweightCharts) {{
    init();
  }} else {{
    loadScript('{_LWC_PRIMARY_CDN}', init, () => {{
      loadScript('{_LWC_FALLBACK_CDN}', init, init);
    }});
  }}
}})();
</script>
</body>
</html>
"""


def build_equity_html(
    equity_df: pd.DataFrame,
    title: str = "策略資金曲線與回撤",
    chart_height: int = 290,
) -> str:
    """建構手機友善 TradingView Lightweight Charts 資金淨值與回撤圖 HTML。"""
    if equity_df is None or equity_df.empty:
        return "<div style='padding:20px;text-align:center;color:#64748b;'>無資金曲線資料</div>"

    df = equity_df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    eq_data = []
    bm_data = []
    dd_data = []
    has_bm = "benchmark_equity" in df.columns

    for row in df.itertuples(index=False):
        d = str(row.date)
        ev = _clean_float(row.equity)
        dv = _clean_float(row.drawdown_pct)
        if ev is not None:
            eq_data.append({"time": d, "value": ev})
        if dv is not None:
            dd_data.append({"time": d, "value": dv})
        if has_bm:
            bv = _clean_float(row.benchmark_equity)
            if bv is not None:
                bm_data.append({"time": d, "value": bv})

    payload = {
        "eq": eq_data,
        "bm": bm_data,
        "dd": dd_data,
        "chartHeight": chart_height,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    safe_title = html.escape(title)
    bm_legend = (
        '<span class="lg-item"><span class="lg-dot" style="background:#94a3b8;"></span>買進持有</span>'
        if bm_data
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang TC", "Microsoft JhengHei", sans-serif;
    background: transparent;
    color: #0f172a;
    overflow: hidden;
  }}
  .card {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
  }}
  .hdr {{
    padding: 8px 10px 6px 10px;
    border-bottom: 1px solid #f1f5f9;
    background: #f8fafc;
  }}
  .hdr-title {{
    font-size: 13px;
    font-weight: 700;
    color: #0f172a;
  }}
  .lg-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 3px;
  }}
  .lg-item {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 10.5px;
    color: #475569;
  }}
  .lg-dot {{
    width: 8px;
    height: 8px;
    border-radius: 99px;
    display: inline-block;
  }}
  #eq-wrap {{
    width: 100%;
    height: {chart_height}px;
    touch-action: pan-y;
  }}
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div class="hdr-title">{safe_title}</div>
    <div class="lg-row">
      <span class="lg-item"><span class="lg-dot" style="background:#2563eb;"></span>策略淨值</span>
      {bm_legend}
      <span class="lg-item"><span class="lg-dot" style="background:#ef4444;"></span>回撤(%)</span>
    </div>
  </div>
  <div id="eq-wrap"></div>
</div>
<script>
(function() {{
  const DATA = {payload_json};
  function loadScript(src, onOk, onErr) {{
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.onload = onOk;
    s.onerror = onErr;
    document.head.appendChild(s);
  }}
  function init() {{
    const container = document.getElementById('eq-wrap');
    if (!window.LightweightCharts) return;
    const chart = LightweightCharts.createChart(container, {{
      width: container.clientWidth,
      height: DATA.chartHeight,
      layout: {{
        background: {{ type: 'solid', color: '#ffffff' }},
        textColor: '#334155',
        fontSize: 11,
      }},
      grid: {{
        vertLines: {{ color: '#f1f5f9' }},
        horzLines: {{ color: '#f1f5f9' }},
      }},
      rightPriceScale: {{
        borderColor: '#e2e8f0',
        scaleMargins: {{ top: 0.08, bottom: 0.30 }},
      }},
      timeScale: {{
        borderColor: '#e2e8f0',
        timeVisible: false,
      }},
      handleScroll: {{
        mouseWheel: true,
        pressedMouseMove: true,
        horzTouchDrag: true,
        vertTouchDrag: false,
      }},
      handleScale: {{
        mouseWheel: true,
        pinch: true,
      }},
    }});

    const ddSeries = chart.addAreaSeries({{
      priceScaleId: 'dd',
      lineColor: 'rgba(239, 68, 68, 0.75)',
      topColor: 'rgba(239, 68, 68, 0.02)',
      bottomColor: 'rgba(239, 68, 68, 0.22)',
      lineWidth: 1.2,
      lastValueVisible: false,
      priceLineVisible: false,
    }});
    chart.priceScale('dd').applyOptions({{
      scaleMargins: {{ top: 0.74, bottom: 0.0 }},
    }});
    ddSeries.setData(DATA.dd);

    if (DATA.bm && DATA.bm.length > 0) {{
      const bmSeries = chart.addLineSeries({{
        color: '#94a3b8',
        lineWidth: 1.4,
        lineStyle: 2,
        lastValueVisible: false,
        priceLineVisible: false,
      }});
      bmSeries.setData(DATA.bm);
    }}

    const eqSeries = chart.addLineSeries({{
      color: '#2563eb',
      lineWidth: 2.2,
      lastValueVisible: true,
      priceLineVisible: false,
    }});
    eqSeries.setData(DATA.eq);
    chart.timeScale().fitContent();

    if (window.ResizeObserver) {{
      new ResizeObserver(() => {{
        const w = container.clientWidth;
        if (w > 0) chart.applyOptions({{ width: w }});
      }}).observe(container);
    }}
  }}
  if (window.LightweightCharts) {{
    init();
  }} else {{
    loadScript('{_LWC_PRIMARY_CDN}', init, () => {{
      loadScript('{_LWC_FALLBACK_CDN}', init, init);
    }});
  }}
}})();
</script>
</body>
</html>
"""


def render_kline_chart(
    df_full: pd.DataFrame,
    title: str,
    strategy_type: str = "trend",
    w_patterns: Optional[List[WBottomPattern]] = None,
    highlight_w: Optional[WBottomPattern] = None,
    trend_ind_full: Optional[pd.DataFrame] = None,
    highlight_trend: Optional[TrendSignal] = None,
    trades: Optional[List[TradeRecord]] = None,
    focus_trade: Optional[TradeRecord] = None,
    initial_range_idx: Optional[Tuple[int, int]] = None,
    trend_ma_label: str = "MA60",
    exit_lookback_label: int = 10,
    chart_height: int = 380,
) -> None:
    """在 Streamlit 中渲染手機友善 TradingView Lightweight Charts K 線圖。"""
    html_str = build_kline_html(
        df_full=df_full,
        title=title,
        strategy_type=strategy_type,
        w_patterns=w_patterns,
        highlight_w=highlight_w,
        trend_ind_full=trend_ind_full,
        highlight_trend=highlight_trend,
        trades=trades,
        focus_trade=focus_trade,
        initial_range_idx=initial_range_idx,
        trend_ma_label=trend_ma_label,
        exit_lookback_label=exit_lookback_label,
        chart_height=chart_height,
    )
    # 預留標題列高度（約 82px）避免 iframe 裁切或出現內部捲軸
    components.html(html_str, height=chart_height + 92, scrolling=False)


def render_equity_chart(
    equity_df: pd.DataFrame,
    title: str = "策略資金曲線與回撤",
    chart_height: int = 290,
) -> None:
    """在 Streamlit 中渲染手機友善 TradingView Lightweight Charts 資金淨值圖。"""
    html_str = build_equity_html(
        equity_df=equity_df,
        title=title,
        chart_height=chart_height,
    )
    components.html(html_str, height=chart_height + 64, scrolling=False)
