"""
手機優先 TradingView Lightweight Charts（v4.2.1）互動圖表模組（清爽實線箱型框 + 獨立雙圖同步資金／回撤座標軸版）。

核心視覺與工程修正：
1. K 線圖：實線矩形箱型框 + 局部 W 底頸線，當聚焦歷史舊交易時自動於表頭提示「歷史特寫區間 vs 最新日收盤價」，避免表頭與畫面價格錯位誤讀。
2. 資金與回撤圖：徹底拆分為「上方淨值／累積報酬圖」與「下方獨立回撤 (%) 副圖」雙實例時間軸 1:1 同步，
   杜絕共用單一座標軸向下外推產生 `-2,000,000%` 的錯誤刻度，並提供「報酬%／對數淨值／僅看策略」一鍵切換，解決台積電 B&H +1000% 壓扁策略曲線問題。
3. 參數熱力圖：交易筆數 < 30 筆的低樣本網格一律強制灰階虛線淡化並標註 `⚠️低樣本`，防止極小樣本的高 PF 誘使過度擬合選參。
"""

from __future__ import annotations

import html
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit.components.v1 as components

from backtester import MIN_RELIABLE_SAMPLE_SIZE, TradeRecord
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


_KLINE_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang TC", "Microsoft JhengHei", sans-serif;
    background: transparent;
    color: #0f172a;
    overflow: hidden;
  }
  .card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
  }
  .hdr {
    padding: 8px 10px 6px 10px;
    border-bottom: 1px solid #f1f5f9;
    background: #f8fafc;
  }
  .hdr-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .hdr-title {
    font-size: 13px;
    font-weight: 700;
    color: #0f172a;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .btn-group {
    display: flex;
    gap: 4px;
    flex-shrink: 0;
  }
  .zbtn {
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 7px;
    cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }
  .zbtn:active, .zbtn.active {
    background: #2563eb;
    color: #ffffff;
    border-color: #2563eb;
  }
  .ohlc-bar {
    font-size: 11px;
    color: #475569;
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-height: 16px;
  }
  .hist-tag {
    display: inline-block;
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fcd34d;
    border-radius: 4px;
    padding: 0 5px;
    font-size: 10.5px;
    font-weight: 600;
    margin-right: 5px;
  }
  .lg-row {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 12px;
    margin-top: 4px;
  }
  .lg-item {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 10.5px;
    color: #475569;
  }
  .lg-dot {
    width: 8px;
    height: 8px;
    border-radius: 99px;
    display: inline-block;
  }
  .lg-box {
    width: 11px;
    height: 8px;
    border: 1.6px solid #4f46e5;
    background: rgba(79, 70, 229, 0.14);
    border-radius: 2px;
    display: inline-block;
  }
  #chart-wrap {
    position: relative;
    width: 100%;
    height: __HEIGHT__px;
    touch-action: pan-y;
  }
  #tv-chart {
    width: 100%;
    height: 100%;
  }
  #overlay-canvas {
    position: absolute;
    left: 0;
    top: 0;
    pointer-events: none;
    z-index: 4;
  }
  .fallback-msg {
    display: flex;
    align-items: center;
    justify-content: center;
    height: __HEIGHT__px;
    color: #64748b;
    font-size: 13px;
    padding: 16px;
    text-align: center;
  }
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div class="hdr-top">
      <div class="hdr-title">__TITLE__</div>
      <div class="btn-group">
        <button class="zbtn" data-mode="focus">聚焦</button>
        <button class="zbtn" data-mode="65">3月</button>
        <button class="zbtn" data-mode="130">6月</button>
        <button class="zbtn" data-mode="250">1年</button>
        <button class="zbtn" data-mode="all">全覽</button>
      </div>
    </div>
    <div class="ohlc-bar" id="ohlc-bar"></div>
    <div class="lg-row">__LEGEND_HTML__</div>
  </div>
  <div id="chart-wrap">
    <div id="tv-chart"></div>
    <canvas id="overlay-canvas"></canvas>
  </div>
</div>

<script>
(function() {
  const DATA = __PAYLOAD_JSON__;

  function loadScript(src, onOk, onErr) {
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.onload = onOk;
    s.onerror = onErr;
    document.head.appendChild(s);
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  function init() {
    const wrap = document.getElementById('chart-wrap');
    const tvContainer = document.getElementById('tv-chart');
    const overlay = document.getElementById('overlay-canvas');
    const ohlcBar = document.getElementById('ohlc-bar');
    let currentMode = DATA.initialMode || 'focus';

    function renderDefaultHeader() {
      if (currentMode === 'focus' && DATA.isHistoricalFocus && DATA.focusHeaderHtml) {
        ohlcBar.innerHTML = DATA.focusHeaderHtml;
      } else {
        ohlcBar.textContent = DATA.defaultOhlc;
      }
    }
    renderDefaultHeader();

    if (!window.LightweightCharts) {
      tvContainer.innerHTML = '<div class="fallback-msg">圖表套件載入失敗，請檢查網路連線後重新整理頁面。</div>';
      return;
    }

    const initW = Math.max(280, wrap.clientWidth || (window.innerWidth ? window.innerWidth - 24 : 360));
    const chart = LightweightCharts.createChart(tvContainer, {
      width: initW,
      height: DATA.chartHeight,
      layout: {
        background: { type: 'solid', color: '#ffffff' },
        textColor: '#334155',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: '#f8fafc' },
        horzLines: { color: '#f1f5f9' },
      },
      crosshair: {
        mode: LightweightCharts.CrosshairMode.Normal,
        vertLine: { color: '#94a3b8', width: 1, style: 3, labelBackgroundColor: '#334155' },
        horzLine: { color: '#94a3b8', width: 1, style: 3, labelBackgroundColor: '#334155' },
      },
      rightPriceScale: {
        borderColor: '#e2e8f0',
        autoScale: true,
        scaleMargins: { top: 0.14, bottom: 0.25 },
      },
      timeScale: {
        borderColor: '#e2e8f0',
        timeVisible: false,
        rightOffset: 4,
        barSpacing: 8,
        minBarSpacing: 1.5,
      },
      handleScroll: {
        mouseWheel: true,
        pressedMouseMove: true,
        horzTouchDrag: true,
        vertTouchDrag: false,
      },
      handleScale: {
        axisPressedMouseMove: true,
        mouseWheel: true,
        pinch: true,
      },
    });

    const volSeries = chart.addHistogramSeries({
      priceFormat: { type: 'volume' },
      priceScaleId: 'vol',
      lastValueVisible: false,
      priceLineVisible: false,
    });
    chart.priceScale('vol').applyOptions({
      scaleMargins: { top: 0.80, bottom: 0.0 },
    });
    volSeries.setData(DATA.volumes);

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#ef4444',
      downColor: '#10b981',
      borderUpColor: '#ef4444',
      borderDownColor: '#10b981',
      wickUpColor: '#ef4444',
      wickDownColor: '#10b981',
    });
    candleSeries.setData(DATA.candles);

    for (const ln of DATA.lines) {
      const s = chart.addLineSeries({
        color: ln.color,
        lineWidth: ln.lineWidth,
        lineStyle: 0,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false,
      });
      s.setData(ln.data);
    }

    for (const wl of DATA.wLines) {
      const s = chart.addLineSeries({
        color: wl.color,
        lineWidth: wl.lineWidth,
        lineStyle: 0,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false,
      });
      s.setData(wl.data);
    }

    if (DATA.markers && DATA.markers.length > 0) {
      candleSeries.setMarkers(DATA.markers);
    }

    function syncOverlaySize() {
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(280, wrap.clientWidth || initW);
      const h = DATA.chartHeight;
      overlay.style.width = w + 'px';
      overlay.style.height = h + 'px';
      overlay.width = Math.max(1, Math.round(w * dpr));
      overlay.height = Math.max(1, Math.round(h * dpr));
    }

    let rafId = null;
    function drawOverlay() {
      const ctx = overlay.getContext('2d');
      if (!ctx) return;
      const dpr = window.devicePixelRatio || 1;
      const totalW = Math.max(280, wrap.clientWidth || initW);
      const totalH = DATA.chartHeight;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, totalW, totalH);

      const rightAxisW = chart.priceScale('right').width() || 52;
      const timeAxisH = chart.timeScale().height() || 26;
      const plotW = Math.max(0, totalW - rightAxisW);
      const plotH = Math.max(0, totalH - timeAxisH);
      if (plotW <= 10 || plotH <= 10) return;

      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, plotW, plotH);
      ctx.clip();

      const ts = chart.timeScale();
      const c0 = ts.logicalToCoordinate(0);
      const c1Ref = ts.logicalToCoordinate(1);
      const halfBar = (c0 !== null && c1Ref !== null)
        ? Math.max(1.5, Math.abs(c1Ref - c0) * 0.45)
        : 3.5;

      if (DATA.boxes && DATA.boxes.length > 0) {
        for (const b of DATA.boxes) {
          const x1 = ts.logicalToCoordinate(b.i1);
          const x2 = ts.logicalToCoordinate(b.i2);
          if (x1 === null || x2 === null) continue;

          const xLeft = Math.min(x1, x2) - halfBar;
          const xRight = Math.max(x1, x2) + halfBar;
          if (xRight < 0 || xLeft > plotW) continue;

          const py1 = candleSeries.priceToCoordinate(b.high);
          const py2 = candleSeries.priceToCoordinate(b.low);
          if (py1 === null || py2 === null) continue;

          const yTop = Math.min(py1, py2);
          const yBot = Math.max(py1, py2);
          const bw = Math.max(2, xRight - xLeft);
          const bh = Math.max(3, yBot - yTop);

          ctx.fillStyle = b.primary ? 'rgba(79, 70, 229, 0.10)' : 'rgba(79, 70, 229, 0.06)';
          ctx.fillRect(xLeft, yTop, bw, bh);

          ctx.strokeStyle = b.primary ? 'rgba(79, 70, 229, 0.90)' : 'rgba(99, 102, 241, 0.62)';
          ctx.lineWidth = b.primary ? 2.0 : 1.4;
          ctx.setLineDash([]);
          ctx.strokeRect(xLeft, yTop, bw, bh);

          const visLeft = Math.max(4, xLeft);
          const visRight = Math.min(plotW - 4, xRight);
          if (b.label && (visRight - visLeft >= 58)) {
            ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, "PingFang TC", sans-serif';
            const tw = ctx.measureText(b.label).width;
            const padX = 5;
            const pillW = tw + padX * 2;
            const pillH = 16;
            const pillX = visLeft;
            const pillY = (yTop >= 20) ? (yTop - pillH - 2) : (yTop + 3);

            roundRectPath(ctx, pillX, pillY, pillW, pillH, 4);
            ctx.fillStyle = b.primary ? 'rgba(79, 70, 229, 0.92)' : 'rgba(99, 102, 241, 0.80)';
            ctx.fill();

            ctx.fillStyle = '#ffffff';
            ctx.textBaseline = 'middle';
            ctx.fillText(b.label, pillX + padX, pillY + pillH / 2 + 0.5);
          }
        }
      }

      if (DATA.neckSegments && DATA.neckSegments.length > 0) {
        for (const seg of DATA.neckSegments) {
          const sx1 = ts.logicalToCoordinate(seg.i1);
          const sx2 = ts.logicalToCoordinate(seg.i2);
          const sy = candleSeries.priceToCoordinate(seg.price);
          if (sx1 === null || sx2 === null || sy === null) continue;
          const xL = Math.min(sx1, sx2) - halfBar;
          const xR = Math.max(sx1, sx2) + halfBar;
          if (xR < 0 || xL > plotW) continue;

          ctx.beginPath();
          ctx.moveTo(xL, sy);
          ctx.lineTo(xR, sy);
          ctx.strokeStyle = 'rgba(147, 51, 234, 0.88)';
          ctx.lineWidth = seg.primary ? 2.0 : 1.5;
          ctx.setLineDash([]);
          ctx.stroke();
        }
      }

      ctx.restore();
    }

    function scheduleDraw() {
      drawOverlay();
      if (rafId !== null) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        rafId = null;
        drawOverlay();
      });
    }

    syncOverlaySize();

    chart.timeScale().subscribeVisibleLogicalRangeChange(scheduleDraw);
    chart.timeScale().subscribeSizeChange(() => {
      syncOverlaySize();
      scheduleDraw();
    });

    function shortD(t) {
      if (typeof t === 'string' && t.length >= 10) return t.slice(2, 10).replace(/-/g, '/');
      return String(t);
    }

    function fmtNum(v) {
      return Number.isInteger(v) ? String(v) : Number(v).toFixed(1).replace(/\.0$/, '');
    }

    chart.subscribeCrosshairMove((param) => {
      scheduleDraw();
      if (!param || !param.time || !param.seriesData) {
        renderDefaultHeader();
        return;
      }
      const bar = param.seriesData.get(candleSeries);
      if (!bar) {
        renderDefaultHeader();
        return;
      }
      const vol = param.seriesData.get(volSeries);
      const pct = bar.open > 0 ? ((bar.close - bar.open) / bar.open * 100) : 0;
      const volStr = vol && vol.value ? ` 量 ${(vol.value / 1000).toFixed(0)}張` : '';
      ohlcBar.textContent = `${shortD(param.time)} 開${fmtNum(bar.open)} 高${fmtNum(bar.high)} 低${fmtNum(bar.low)} 收${fmtNum(bar.close)} (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%)${volStr}`;
    });

    function applyRange(mode) {
      currentMode = mode;
      const n = DATA.totalBars;
      if (mode === 'focus') {
        chart.timeScale().setVisibleLogicalRange(DATA.focusRange);
      } else if (mode === 'all') {
        chart.timeScale().fitContent();
      } else {
        const bars = parseInt(mode, 10);
        chart.timeScale().setVisibleLogicalRange({
          from: Math.max(-2, n - bars),
          to: n + 3,
        });
      }
      renderDefaultHeader();
      scheduleDraw();
    }

    const btns = document.querySelectorAll('.zbtn');
    btns.forEach((btn) => {
      if (btn.getAttribute('data-mode') === currentMode) {
        btn.classList.add('active');
      }
      btn.addEventListener('click', () => {
        btns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        applyRange(btn.getAttribute('data-mode'));
      });
    });

    applyRange(currentMode);

    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        const w = wrap.clientWidth;
        if (w > 0) {
          chart.applyOptions({ width: w });
          syncOverlaySize();
          scheduleDraw();
        }
      }).observe(wrap);
    }
  }

  if (window.LightweightCharts) {
    init();
  } else {
    loadScript('__CDN1__', init, () => {
      loadScript('__CDN2__', init, init);
    });
  }
})();
</script>
</body>
</html>
"""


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
    initial_zoom_mode: str = "focus",
) -> str:
    """建構清爽無虛線、以「實線矩形方框」框出箱型整理區的 TradingView Lightweight Charts HTML。"""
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
                "color": "rgba(239, 68, 68, 0.42)" if is_up else "rgba(16, 185, 129, 0.42)",
            }
        )

    lines_payload: List[Dict[str, Any]] = []
    legend_parts: List[str] = ['<span class="lg-item">🕯️ 紅K漲/綠K跌</span>']
    boxes_payload: List[Dict[str, Any]] = []
    neck_segments: List[Dict[str, Any]] = []
    w_overlay_lines: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []

    if strategy_type == "trend":
        legend_parts.append('<span class="lg-item"><span class="lg-box"></span>箱型整理區</span>')
        if trend_ind_full is not None and not trend_ind_full.empty and "ma_trend" in trend_ind_full.columns:
            ind = trend_ind_full.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            ma_pts = []
            for d_str, val in zip(ind["date"].astype(str), ind["ma_trend"]):
                fv = _clean_float(val)
                if fv is not None and d_str in date_to_idx:
                    ma_pts.append({"time": d_str, "value": fv})
            if ma_pts:
                lines_payload.append({"data": ma_pts, "color": "#2563eb", "lineWidth": 1.7})
                legend_parts.append(
                    f'<span class="lg-item"><span class="lg-dot" style="background:#2563eb;"></span>{html.escape(trend_ma_label)}</span>'
                )
    else:
        ma20_series = df["close"].rolling(20, min_periods=5).mean()
        ma20_pts = []
        for d_str, val in zip(dates_list, ma20_series):
            fv = _clean_float(val)
            if fv is not None:
                ma20_pts.append({"time": d_str, "value": fv})
        if ma20_pts:
            lines_payload.append({"data": ma20_pts, "color": "#f59e0b", "lineWidth": 1.6})
            legend_parts.append(
                '<span class="lg-item"><span class="lg-dot" style="background:#f59e0b;"></span>MA20</span>'
            )

    def _add_trend_box(sig: TrendSignal, is_primary: bool) -> None:
        bh = _clean_float(sig.breakout_level)
        bl = _clean_float(sig.box_low)
        if bh is None or bl is None or bh <= 0:
            return
        i1 = date_to_idx.get(sig.lookback_start_date, max(0, sig.lookback_start_idx))
        i2_sig = date_to_idx.get(sig.signal_date, min(n - 1, sig.signal_idx))
        i2 = max(i1 + 1, i2_sig)
        boxes_payload.append(
            {
                "i1": int(i1),
                "i2": int(i2),
                "high": bh,
                "low": bl,
                "label": f"箱頂 {bh:g}",
                "primary": bool(is_primary),
            }
        )

    if strategy_type == "trend":
        active_trend_sig = highlight_trend or (
            focus_trade.trend_signal if (focus_trade and focus_trade.trend_signal) else None
        )
        if active_trend_sig is not None:
            _add_trend_box(active_trend_sig, is_primary=True)
            if focus_trade is None and active_trend_sig.signal_date in date_to_idx:
                is_trig = active_trend_sig.status == "triggered"
                if is_trig:
                    markers.append(
                        {
                            "time": active_trend_sig.signal_date,
                            "position": "aboveBar",
                            "color": "#4f46e5",
                            "shape": "circle",
                            "text": "突破",
                            "sortKey": (date_to_idx[active_trend_sig.signal_date], 0),
                        }
                    )
        elif trades:
            for tr in trades:
                if tr.trend_signal is not None:
                    _add_trend_box(tr.trend_signal, is_primary=False)

    active_w_list: List[WBottomPattern] = []
    if highlight_w is not None:
        active_w_list = [highlight_w]
    elif w_patterns:
        active_w_list = w_patterns

    if active_w_list:
        legend_parts.append(
            '<span class="lg-item"><span class="lg-dot" style="background:#2563eb;"></span>W底結構</span>'
        )
        legend_parts.append(
            '<span class="lg-item"><span class="lg-dot" style="background:#9333ea;"></span>頸線</span>'
        )

    for pat in active_w_list:
        pts_map: Dict[str, float] = {}
        for d_str, p_val in [
            (pat.l1_date, _clean_float(pat.l1_low)),
            (pat.peak_date, _clean_float(pat.neckline)),
            (pat.l2_date, _clean_float(pat.l2_low)),
        ]:
            if d_str in date_to_idx and p_val is not None:
                pts_map[d_str] = p_val
        end_d = pat.breakout_date if (pat.breakout_date and pat.breakout_date in date_to_idx) else dates_list[-1]
        if pat.breakout_date and pat.breakout_close and pat.breakout_date in date_to_idx:
            bc = _clean_float(pat.breakout_close)
            if bc is not None:
                pts_map[pat.breakout_date] = bc

        if len(pts_map) >= 2:
            sorted_pts = [{"time": k, "value": pts_map[k]} for k in sorted(pts_map.keys())]
            w_overlay_lines.append(
                {
                    "data": sorted_pts,
                    "color": "#2563eb",
                    "lineWidth": 2.3 if highlight_w is not None else 1.8,
                }
            )

        if pat.l1_date in date_to_idx and end_d in date_to_idx:
            nk_v = _clean_float(pat.neckline)
            if nk_v is not None:
                neck_segments.append(
                    {
                        "i1": int(date_to_idx[pat.l1_date]),
                        "i2": int(date_to_idx[end_d]),
                        "price": nk_v,
                        "primary": highlight_w is not None,
                    }
                )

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

    visible_trades: List[TradeRecord] = []
    if focus_trade is not None:
        visible_trades = [focus_trade]
    elif trades:
        visible_trades = trades

    if visible_trades:
        legend_parts.append(
            '<span class="lg-item"><span class="lg-dot" style="background:#f97316;"></span>買進</span>'
        )
        legend_parts.append(
            '<span class="lg-item"><span class="lg-dot" style="background:#059669;"></span>獲利出 / <span class="lg-dot" style="background:#dc2626;"></span>停損出</span>'
        )

    for tr in visible_trades:
        if tr.entry_date in date_to_idx:
            markers.append(
                {
                    "time": tr.entry_date,
                    "position": "belowBar",
                    "color": "#f97316",
                    "shape": "arrowUp",
                    "text": "買" if focus_trade is None else f"買 {tr.entry_price:g}",
                    "sortKey": (date_to_idx[tr.entry_date], 3),
                }
            )
        if tr.exit_date in date_to_idx:
            exit_color = "#059669" if tr.net_return_pct > 0 else "#dc2626"
            exit_txt = (
                f"{'抱' if tr.is_open else '出'} {tr.net_return_pct:+.1f}%"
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

    markers.sort(key=lambda m: m["sortKey"])
    clean_markers = [{k: v for k, v in m.items() if k != "sortKey"} for m in markers]

    if initial_range_idx is not None:
        r_from = max(0, int(initial_range_idx[0]))
        r_to = min(n - 1, int(initial_range_idx[1]))
    else:
        r_from = max(0, n - 125)
        r_to = n - 1
    focus_range = {"from": r_from - 2, "to": r_to + 4}

    last_bar = candles[-1]
    default_ohlc_text = (
        f"最新 {_short_date(last_bar['time'])}  "
        f"開 {last_bar['open']:g}  高 {last_bar['high']:g}  低 {last_bar['low']:g}  收 {last_bar['close']:g}"
    )

    is_hist_focus = (r_to < len(candles) - 3) and len(candles) > 0
    focus_header_html = ""
    if is_hist_focus:
        f_start_bar = candles[min(max(0, r_from), len(candles) - 1)]
        f_end_bar = candles[min(max(0, r_to), len(candles) - 1)]
        focus_header_html = (
            f'<span class="hist-tag">📍歷史交易特寫 {_short_date(f_start_bar["time"])}~{_short_date(f_end_bar["time"])} '
            f"(區間末收 {f_end_bar['close']:g})</span>"
            f"最新 {_short_date(last_bar['time'])} 收 {last_bar['close']:g}"
        )

    payload = {
        "candles": candles,
        "volumes": volumes,
        "lines": lines_payload,
        "wLines": w_overlay_lines,
        "boxes": boxes_payload,
        "neckSegments": neck_segments,
        "markers": clean_markers,
        "focusRange": focus_range,
        "initialMode": initial_zoom_mode,
        "isHistoricalFocus": is_hist_focus,
        "focusHeaderHtml": focus_header_html,
        "totalBars": n,
        "chartHeight": chart_height,
        "defaultOhlc": default_ohlc_text,
    }

    return (
        _KLINE_HTML_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__HEIGHT__", str(chart_height))
        .replace("__LEGEND_HTML__", "".join(legend_parts))
        .replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
        .replace("__CDN1__", _LWC_PRIMARY_CDN)
        .replace("__CDN2__", _LWC_FALLBACK_CDN)
    )


_EQUITY_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang TC", "Microsoft JhengHei", sans-serif;
    background: transparent;
    color: #0f172a;
    overflow: hidden;
  }
  .card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
  }
  .hdr {
    padding: 8px 10px 6px 10px;
    border-bottom: 1px solid #f1f5f9;
    background: #f8fafc;
  }
  .hdr-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .hdr-title {
    font-size: 12.5px;
    font-weight: 700;
    color: #0f172a;
  }
  .mode-btns {
    display: flex;
    gap: 4px;
  }
  .mbtn {
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    border-radius: 6px;
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 6px;
    cursor: pointer;
  }
  .mbtn.active {
    background: #2563eb;
    color: #ffffff;
    border-color: #2563eb;
  }
  .lg-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px 10px;
    margin-top: 3px;
  }
  .lg-left {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }
  .lg-item {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 10.5px;
    color: #475569;
  }
  .lg-dot {
    width: 8px;
    height: 8px;
    border-radius: 99px;
    display: inline-block;
  }
  .val-readout {
    font-size: 10.5px;
    color: #334155;
    font-variant-numeric: tabular-nums;
  }
  #eq-main {
    width: 100%;
    height: __MAIN_H__px;
    touch-action: pan-y;
  }
  .dd-divider {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 2px 10px;
    background: #f8fafc;
    border-top: 1px solid #e2e8f0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 10px;
    font-weight: 600;
    color: #64748b;
  }
  #eq-dd {
    width: 100%;
    height: __DD_H__px;
    touch-action: pan-y;
  }
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div class="hdr-top">
      <div class="hdr-title">__TITLE__</div>
      <div class="mode-btns">
        <button class="mbtn active" data-scale="pct">報酬(%)</button>
        <button class="mbtn" data-scale="log">對數淨值</button>
        <button class="mbtn" data-scale="strat">僅看策略</button>
      </div>
    </div>
    <div class="lg-row">
      <div class="lg-left">
        <span class="lg-item"><span class="lg-dot" style="background:#2563eb;"></span>策略淨值</span>
        __BM_LEGEND__
        <span class="lg-item"><span class="lg-dot" style="background:#dc2626;"></span>策略回撤(%)</span>
      </div>
      <div class="val-readout" id="eq-readout">__DEFAULT_READOUT__</div>
    </div>
  </div>
  <div id="eq-main"></div>
  <div class="dd-divider">
    <span>📉 獨立回撤副圖（0% ~ 最大回撤，獨立百分比座標軸）</span>
    <span id="dd-readout">__DEFAULT_DD_READOUT__</span>
  </div>
  <div id="eq-dd"></div>
</div>
<script>
(function() {
  const DATA = __PAYLOAD_JSON__;
  function loadScript(src, onOk, onErr) {
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.onload = onOk;
    s.onerror = onErr;
    document.head.appendChild(s);
  }
  function init() {
    const mainEl = document.getElementById('eq-main');
    const ddEl = document.getElementById('eq-dd');
    const eqReadout = document.getElementById('eq-readout');
    const ddReadout = document.getElementById('dd-readout');
    if (!window.LightweightCharts) return;

    const initW = Math.max(280, mainEl.clientWidth || (window.innerWidth ? window.innerWidth - 28 : 360));
    let hadZeroWidth = (mainEl.clientWidth === 0);

    // 1. 上方主圖：策略報酬/淨值 vs 基準（絕不留 30% 底部空白外推負數百萬！）
    const mainChart = LightweightCharts.createChart(mainEl, {
      width: initW,
      height: DATA.mainHeight,
      layout: {
        background: { type: 'solid', color: '#ffffff' },
        textColor: '#334155',
        fontSize: 10.5,
      },
      grid: {
        vertLines: { color: '#f8fafc' },
        horzLines: { color: '#f1f5f9' },
      },
      rightPriceScale: {
        borderColor: '#e2e8f0',
        minimumWidth: 66,
        scaleMargins: { top: 0.10, bottom: 0.10 },
      },
      timeScale: {
        borderColor: '#e2e8f0',
        visible: false,
      },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { mouseWheel: true, pinch: true },
    });

    // 2. 下方獨立回撤副圖：專屬 0% ~ -MDD% 百分比座標軸，徹底消滅 -2,000,000% 錯位刻度！
    const ddChart = LightweightCharts.createChart(ddEl, {
      width: initW,
      height: DATA.ddHeight,
      layout: {
        background: { type: 'solid', color: '#ffffff' },
        textColor: '#64748b',
        fontSize: 10,
      },
      grid: {
        vertLines: { color: '#f8fafc' },
        horzLines: { color: '#f1f5f9' },
      },
      rightPriceScale: {
        borderColor: '#e2e8f0',
        minimumWidth: 66,
        scaleMargins: { top: 0.08, bottom: 0.12 },
      },
      timeScale: {
        borderColor: '#e2e8f0',
        timeVisible: false,
      },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { mouseWheel: true, pinch: true },
    });

    const pctFormatter = (v) => (v >= 0 ? '+' : '') + Number(v).toFixed(0) + '%';
    const twdFormatter = (v) => (Number(v) / 10000).toFixed(Number(v) >= 10000000 ? 0 : 1) + '萬';
    const ddFormatter = (v) => Number(v).toFixed(1) + '%';

    let bmSeries = null;
    if (DATA.bmPct && DATA.bmPct.length > 0) {
      bmSeries = mainChart.addLineSeries({
        color: '#94a3b8',
        lineWidth: 1.5,
        lineStyle: 0,
        lastValueVisible: true,
        priceLineVisible: false,
        priceFormat: { type: 'custom', minMove: 0.1, formatter: pctFormatter },
      });
      bmSeries.setData(DATA.bmPct);
    }

    const eqSeries = mainChart.addLineSeries({
      color: '#2563eb',
      lineWidth: 2.2,
      lastValueVisible: true,
      priceLineVisible: false,
      priceFormat: { type: 'custom', minMove: 0.1, formatter: pctFormatter },
    });
    eqSeries.setData(DATA.eqPct);
    if (DATA.markers && DATA.markers.length > 0) {
      eqSeries.setMarkers(DATA.markers);
    }

    const ddSeries = ddChart.addBaselineSeries({
      baseValue: { type: 'price', price: 0 },
      topLineColor: 'rgba(148, 163, 184, 0.4)',
      topFillColor1: 'rgba(148, 163, 184, 0.0)',
      topFillColor2: 'rgba(148, 163, 184, 0.0)',
      bottomLineColor: 'rgba(220, 38, 38, 0.85)',
      bottomFillColor1: 'rgba(220, 38, 38, 0.06)',
      bottomFillColor2: 'rgba(220, 38, 38, 0.26)',
      lineWidth: 1.3,
      lastValueVisible: true,
      priceLineVisible: false,
      priceFormat: { type: 'custom', minMove: 0.1, formatter: ddFormatter },
      autoscaleInfoProvider: (orig) => {
        const res = orig();
        if (res && res.priceRange) {
          res.priceRange.maxValue = 0.0;
          if (res.priceRange.minValue > -2.0) {
            res.priceRange.minValue = -2.0;
          }
        }
        return res;
      },
    });
    ddSeries.setData(DATA.dd);

    // 雙圖時間軸 1:1 雙向同步
    let syncing = false;
    mainChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      if (syncing || !range) return;
      syncing = true;
      ddChart.timeScale().setVisibleLogicalRange(range);
      syncing = false;
    });
    ddChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      if (syncing || !range) return;
      syncing = true;
      mainChart.timeScale().setVisibleLogicalRange(range);
      syncing = false;
    });

    function applyScaleMode(mode) {
      if (mode === 'log') {
        eqSeries.applyOptions({ priceFormat: { type: 'custom', minMove: 100, formatter: twdFormatter } });
        eqSeries.setData(DATA.eqRaw);
        if (bmSeries) {
          bmSeries.applyOptions({ visible: true, priceFormat: { type: 'custom', minMove: 100, formatter: twdFormatter } });
          bmSeries.setData(DATA.bmRaw);
        }
        mainChart.priceScale('right').applyOptions({ mode: 1, autoScale: true });
      } else if (mode === 'strat') {
        eqSeries.applyOptions({ priceFormat: { type: 'custom', minMove: 0.1, formatter: pctFormatter } });
        eqSeries.setData(DATA.eqPct);
        if (bmSeries) {
          bmSeries.applyOptions({ visible: false });
        }
        mainChart.priceScale('right').applyOptions({ mode: 0, autoScale: true });
      } else {
        eqSeries.applyOptions({ priceFormat: { type: 'custom', minMove: 0.1, formatter: pctFormatter } });
        eqSeries.setData(DATA.eqPct);
        if (bmSeries) {
          bmSeries.applyOptions({ visible: true, priceFormat: { type: 'custom', minMove: 0.1, formatter: pctFormatter } });
          bmSeries.setData(DATA.bmPct);
        }
        mainChart.priceScale('right').applyOptions({ mode: 0, autoScale: true });
      }
      if (DATA.markers && DATA.markers.length > 0) {
        eqSeries.setMarkers(DATA.markers);
      }
      mainChart.timeScale().fitContent();
      ddChart.timeScale().fitContent();
    }

    document.querySelectorAll('.mbtn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.mbtn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        applyScaleMode(btn.getAttribute('data-scale'));
      });
    });

    mainChart.subscribeCrosshairMove((param) => {
      if (!param || !param.time) {
        eqReadout.textContent = DATA.defaultReadout;
        return;
      }
      const d = String(param.time);
      const idx = DATA.dateIndex[d];
      if (idx === undefined) return;
      const ep = DATA.eqPct[idx] ? DATA.eqPct[idx].value : 0;
      const bp = (DATA.bmPct && DATA.bmPct[idx]) ? DATA.bmPct[idx].value : null;
      const dd = DATA.dd[idx] ? DATA.dd[idx].value : 0;
      const bmPart = bp !== null ? ` ｜ 基準 ${bp >= 0 ? '+' : ''}${bp.toFixed(1)}%` : '';
      eqReadout.textContent = `${d.slice(2).replace(/-/g, '/')} 策略 ${ep >= 0 ? '+' : ''}${ep.toFixed(1)}%${bmPart}`;
      ddReadout.textContent = `當日回撤 ${dd.toFixed(1)}%`;
    });

    mainChart.timeScale().fitContent();
    ddChart.timeScale().fitContent();

    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        const w = mainEl.clientWidth;
        if (w > 0) {
          mainChart.applyOptions({ width: w });
          ddChart.applyOptions({ width: w });
          if (hadZeroWidth) {
            hadZeroWidth = false;
            mainChart.timeScale().fitContent();
            ddChart.timeScale().fitContent();
          }
        }
      }).observe(mainEl);
    }
  }
  if (window.LightweightCharts) {
    init();
  } else {
    loadScript('__CDN1__', init, () => {
      loadScript('__CDN2__', init, init);
    });
  }
})();
</script>
</body>
</html>
"""


def build_equity_html(
    equity_df: pd.DataFrame,
    title: str = "策略資金曲線與回撤",
    chart_height: int = 290,
    benchmark_label: str = "買進持有",
    oos_split_date: Optional[str] = None,
) -> str:
    """建構上下雙圖分離（淨值／報酬率主圖 + 獨立回撤百分比副圖）的 TradingView Lightweight Charts HTML。"""
    if equity_df is None or equity_df.empty:
        return "<div style='padding:20px;text-align:center;color:#64748b;'>無資金曲線資料</div>"

    df = equity_df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    eq_raw, eq_pct, bm_raw, bm_pct, dd_data = [], [], [], [], []
    date_index: Dict[str, int] = {}
    has_bm = "benchmark_equity" in df.columns

    base_eq = float(df["equity"].iloc[0]) if float(df["equity"].iloc[0]) > 0 else 1_000_000.0
    base_bm = (
        float(df["benchmark_equity"].dropna().iloc[0])
        if (has_bm and not df["benchmark_equity"].dropna().empty and float(df["benchmark_equity"].dropna().iloc[0]) > 0)
        else base_eq
    )

    for row in df.itertuples(index=False):
        d = str(row.date)
        ev = _clean_float(row.equity)
        dv = _clean_float(row.drawdown_pct)
        if ev is None:
            continue
        idx_cur = len(eq_raw)
        date_index[d] = idx_cur
        eq_raw.append({"time": d, "value": ev})
        eq_pct.append({"time": d, "value": round((ev / base_eq - 1.0) * 100.0, 2)})
        dd_val = min(0.0, dv) if dv is not None else 0.0
        dd_data.append({"time": d, "value": dd_val})
        if has_bm:
            bv = _clean_float(row.benchmark_equity)
            if bv is not None and bv > 0:
                bm_raw.append({"time": d, "value": bv})
                bm_pct.append({"time": d, "value": round((bv / base_bm - 1.0) * 100.0, 2)})

    markers = []
    has_oos_marker = False
    if oos_split_date and len(eq_raw) >= 2:
        has_is_part = any(pt["time"] < oos_split_date for pt in eq_raw)
        oos_pts = [pt["time"] for pt in eq_raw if pt["time"] >= oos_split_date]
        if has_is_part and oos_pts:
            has_oos_marker = True
            markers.append(
                {
                    "time": oos_pts[0],
                    "position": "aboveBar",
                    "color": "#7c3aed",
                    "shape": "arrowDown",
                    "text": f"OOS 樣本外 ({oos_split_date[:7]}~)",
                }
            )

    dd_h = max(84, int(round(chart_height * 0.31)))
    main_h = max(165, int(chart_height) - dd_h)

    final_ep = eq_pct[-1]["value"] if eq_pct else 0.0
    final_bp = bm_pct[-1]["value"] if bm_pct else None
    min_dd = min((pt["value"] for pt in dd_data), default=0.0)
    default_readout = (
        f"期末策略 {final_ep:+.1f}%"
        + (f" ｜ 基準 {final_bp:+.1f}%" if final_bp is not None else "")
    )
    default_dd_readout = f"最大回撤 {min_dd:.1f}%"

    payload = {
        "eqRaw": eq_raw,
        "eqPct": eq_pct,
        "bmRaw": bm_raw,
        "bmPct": bm_pct,
        "dd": dd_data,
        "dateIndex": date_index,
        "markers": markers,
        "mainHeight": main_h,
        "ddHeight": dd_h,
        "defaultReadout": default_readout,
    }
    bm_legend = (
        f'<span class="lg-item"><span class="lg-dot" style="background:#94a3b8;"></span>{html.escape(benchmark_label)}</span>'
        if bm_pct
        else ""
    )
    if has_oos_marker and oos_split_date:
        bm_legend += (
            f'<span class="lg-item"><span class="lg-dot" style="background:#7c3aed;"></span>OOS切分 ({html.escape(oos_split_date)})</span>'
        )

    return (
        _EQUITY_HTML_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__MAIN_H__", str(main_h))
        .replace("__DD_H__", str(dd_h))
        .replace("__BM_LEGEND__", bm_legend)
        .replace("__DEFAULT_READOUT__", html.escape(default_readout))
        .replace("__DEFAULT_DD_READOUT__", html.escape(default_dd_readout))
        .replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
        .replace("__CDN1__", _LWC_PRIMARY_CDN)
        .replace("__CDN2__", _LWC_FALLBACK_CDN)
    )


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
    initial_zoom_mode: str = "focus",
) -> None:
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
        initial_zoom_mode=initial_zoom_mode,
    )
    components.html(html_str, height=chart_height + 94, scrolling=False)


def render_equity_chart(
    equity_df: pd.DataFrame,
    title: str = "策略資金曲線與回撤",
    chart_height: int = 300,
    benchmark_label: str = "買進持有",
    oos_split_date: Optional[str] = None,
) -> None:
    html_str = build_equity_html(
        equity_df=equity_df,
        title=title,
        chart_height=chart_height,
        benchmark_label=benchmark_label,
        oos_split_date=oos_split_date,
    )
    components.html(html_str, height=chart_height + 92, scrolling=False)


def _fmt_axis_val(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def build_parameter_heatmap_html(
    heatmap_res: Dict[str, Any],
    segment: str = "oos",  # "oos" | "is" | "full"
    min_sample_size: int = MIN_RELIABLE_SAMPLE_SIZE,
) -> str:
    """
    建構手機與桌機皆免捲動、零 iframe 裁切的 5x5 二維參數穩健度熱力圖 HTML 卡片：
    - 每格同時顯示「賺賠比 PF」與「區間報酬% · 筆數」。
    - 凡交易筆數 < min_sample_size (預設 30 筆) 的格子一律強制灰階虛線淡化並標示「⚠️低樣本」，防止極小樣本高 PF 誤導挑參！
    - 目前套用中的參數格以紫色實線外框與「★目前」徽章醒目標示。
    """
    grid = heatmap_res.get("grid", [])
    if not grid:
        return ""

    row_label = html.escape(str(heatmap_res.get("row_label", "列參數")))
    col_label = html.escape(str(heatmap_res.get("col_label", "欄參數")))
    row_vals = heatmap_res.get("row_vals", [])
    col_vals = heatmap_res.get("col_vals", [])
    seg_key = segment if segment in ("oos", "is", "full") else "oos"
    eff_min_sample = max(1, int(heatmap_res.get("min_reliable_sample", min_sample_size)))

    seg_title_map = {
        "oos": f"🔬 樣本外 OOS ({heatmap_res.get('oos_split_date', '2025-01-01')}~)",
        "is": f"🧪 樣本內 IS (~{heatmap_res.get('oos_split_date', '2025-01-01')})",
        "full": "📊 全區間合計",
    }
    seg_title = html.escape(seg_title_map[seg_key])

    def _cell_style(pf: float, ret: float, n_tr: int) -> Tuple[str, str, str, bool]:
        if n_tr <= 0:
            return "rgba(148, 163, 184, 0.10)", "#94a3b8", "1px solid rgba(148, 163, 184, 0.24)", True
        if n_tr < eff_min_sample:
            # 樣本數不足 (< 30 筆)：強制灰階虛線淡化，即使 PF 20+ 也不塗成深綠誘人色！
            return "rgba(148, 163, 184, 0.15)", "#64748b", "1px dashed rgba(100, 116, 139, 0.48)", True
        if pf < 1.0 or ret < 0:
            return "rgba(239, 68, 68, 0.14)", "#b91c1c", "1px solid rgba(239, 68, 68, 0.30)", False
        if pf < 1.3:
            return "rgba(245, 158, 11, 0.16)", "#92400e", "1px solid rgba(245, 158, 11, 0.34)", False
        if pf < 2.0:
            return "rgba(16, 185, 129, 0.15)", "#065f46", "1px solid rgba(16, 185, 129, 0.34)", False
        if pf < 3.0:
            return "rgba(16, 185, 129, 0.25)", "#064e3b", "1px solid rgba(16, 185, 129, 0.45)", False
        return "rgba(5, 150, 105, 0.34)", "#022c22", "1px solid rgba(5, 150, 105, 0.55)", False

    th_cols = "".join(
        f'<th style="padding:5px 3px;font-size:0.73rem;color:#334155;text-align:center;font-weight:700;">{_fmt_axis_val(float(cv))}</th>'
        for cv in col_vals
    )

    low_sample_in_view = 0
    body_rows = []
    for r_idx, row_cells in enumerate(grid):
        rv_str = _fmt_axis_val(float(row_vals[r_idx])) if r_idx < len(row_vals) else str(r_idx)
        tds = [
            f'<td style="padding:5px 4px;font-size:0.73rem;font-weight:700;color:#334155;text-align:right;white-space:nowrap;">{rv_str}</td>'
        ]
        for cell in row_cells:
            m = cell.get(seg_key, {})
            n_tr = int(m.get("total_trades", 0))
            pf = float(m.get("profit_factor", 0.0))
            ret = float(m.get("total_return_pct", 0.0))
            is_act = bool(cell.get("is_active", False))

            bg, fg, bdr_rule, is_low_s = _cell_style(pf, ret, n_tr)
            if 0 < n_tr < eff_min_sample:
                low_sample_in_view += 1

            border_css = "2.2px solid #4f46e5" if is_act else bdr_rule
            shadow_css = "0 0 0 2px rgba(79,70,229,0.18)" if is_act else "none"
            opacity_css = "0.78" if (is_low_s and not is_act) else "1.0"
            star_badge = (
                '<span style="font-size:0.62rem;background:#4f46e5;color:#fff;border-radius:4px;padding:0 4px;margin-left:2px;vertical-align:middle;">★目前</span>'
                if is_act
                else ""
            )
            pf_txt = f"PF {min(pf, 99.9):.2f}" if n_tr > 0 else "無交易"
            if n_tr <= 0:
                sub_txt = "0筆"
            elif n_tr < eff_min_sample:
                sub_txt = f"{ret:+.0f}% · {n_tr}筆(低樣本)"
            else:
                sub_txt = f"{ret:+.0f}% · {n_tr}筆"

            tds.append(
                f'<td style="padding:3px;">'
                f'<div style="background:{bg};color:{fg};border:{border_css};box-shadow:{shadow_css};opacity:{opacity_css};'
                f'border-radius:7px;padding:5px 3px;text-align:center;line-height:1.25;">'
                f'<div style="font-size:0.78rem;font-weight:800;white-space:nowrap;">{pf_txt}{star_badge}</div>'
                f'<div style="font-size:0.65rem;opacity:0.90;white-space:nowrap;">{sub_txt}</div>'
                f"</div></td>"
            )
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    diag = heatmap_res.get("diagnosis", {})
    status = diag.get("status", "moderate")
    nb_p = diag.get("neighbor_pass", 0)
    nb_t = diag.get("neighbor_total", 0)
    gr_p = diag.get("grid_pass", 0)
    gr_t = diag.get("grid_total", 25)

    low_s_note = (
        f"（註：網格中有 <b>{low_sample_in_view} 格</b>筆數 &lt; {eff_min_sample} 筆已自動灰階淡化，切勿因小樣本極端高 PF 而追逐角落參數。）"
        if low_sample_in_view > 0
        else ""
    )

    if status == "plateau":
        diag_bg, diag_bdr, diag_txt = (
            "rgba(16, 185, 129, 0.10)",
            "#10b981",
            f"🟢 <b>穩健參數高原</b>：目前參數與緊鄰九宮格有 <b>{nb_p}/{nb_t} 組</b>樣本外 PF ≥ 1.3（全網格 <b>{gr_p}/{gr_t} 組</b>達標），並非單點挑出來的過擬合孤峰。{low_s_note}",
        )
    elif status == "moderate":
        diag_bg, diag_bdr, diag_txt = (
            "rgba(245, 158, 11, 0.10)",
            "#f59e0b",
            f"🟡 <b>中度參數敏感區</b>：周邊九宮格有 <b>{nb_p}/{nb_t} 組</b>樣本外 PF ≥ 1.3（全網格 <b>{gr_p}/{gr_t} 組</b>達標），部分鄰近方向有衰退，調整時請留意紅黃格邊界。{low_s_note}",
        )
    else:
        diag_bg, diag_bdr, diag_txt = (
            "rgba(239, 68, 68, 0.10)",
            "#ef4444",
            f"🔴 <b>孤峰過擬合警告</b>：周邊九宮格僅 <b>{nb_p}/{nb_t} 組</b>樣本外 PF ≥ 1.3（全網格 <b>{gr_p}/{gr_t} 組</b>達標），鄰近參數一旦微調即明顯轉弱，實盤不宜重倉依賴此組參數！{low_s_note}",
        )

    return (
        f'<div style="border:1px solid rgba(128,128,128,0.2);border-radius:11px;padding:9px 10px;margin:6px 0;background:rgba(128,128,128,0.03);">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:4px;">'
        f'<div style="font-size:0.83rem;font-weight:700;">🗺️ 鄰近參數穩健度熱力圖 — {seg_title}</div>'
        f'<div style="font-size:0.70rem;opacity:0.78;">列：{row_label} ｜ 欄：{col_label} ｜ ⬜ 灰虛線 = &lt;{eff_min_sample}筆低樣本</div>'
        f"</div>"
        f'<div style="overflow-x:auto;">'
        f'<table style="width:100%;border-collapse:collapse;table-layout:fixed;min-width:350px;">'
        f'<thead><tr><th style="width:54px;padding:4px;font-size:0.68rem;color:#64748b;text-align:right;">列\\欄</th>{th_cols}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
        f'<div style="margin-top:6px;background:{diag_bg};border-left:3px solid {diag_bdr};border-radius:6px;padding:6px 9px;font-size:0.76rem;line-height:1.45;">'
        f"{diag_txt}</div>"
        f"</div>"
    )
