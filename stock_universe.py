"""
台股選股池與全市場（上市 TWSE + 上櫃 TPEX）動態流動性篩選模組。

支援：
1. 內建精選 42 檔跨產業高流動性龍頭與代表性 ETF。
2. 即時串接證交所（TWSE）與櫃買中心（TPEX）官方免費盤後 OpenAPI：
   - 一次取得全市場 ~1,950 檔上市櫃普通股（與熱門 ETF）最新成交張數、成交金額與官方中文股名。
   - 依「最低成交張數（預設 1,000 張）」或「最低成交金額（預設 5,000 萬 = 50 百萬，保留高價千金股）」動態排除無量殭屍股。
   - 內建本地快照備援（data/tw_market_fallback.json），即使證交所半夜維護也能正常運作。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

BASE_DIR = Path(__file__).resolve().parent
FALLBACK_JSON_PATH = BASE_DIR / "data" / "tw_market_fallback.json"

# 精選 42 檔跨產業龍頭股池
DEFAULT_STOCK_POOL: Dict[str, Tuple[str, str]] = {
    # 半導體與權值核心
    "2330": ("台積電", "TW"),
    "2454": ("聯發科", "TW"),
    "2303": ("聯電", "TW"),
    "3711": ("日月光投控", "TW"),
    "2379": ("瑞昱", "TW"),
    "3034": ("聯詠", "TW"),
    "5274": ("信驊", "TWO"),
    "6488": ("環球晶", "TWO"),
    # AI 伺服器與電子硬體
    "2317": ("鴻海", "TW"),
    "2308": ("台達電", "TW"),
    "2382": ("廣達", "TW"),
    "3231": ("緯創", "TW"),
    "6669": ("緯穎", "TW"),
    "2357": ("華碩", "TW"),
    "2345": ("智邦", "TW"),
    "3017": ("奇鋐", "TW"),
    "3037": ("欣興", "TW"),
    "2327": ("國巨", "TW"),
    "8069": ("元太", "TWO"),
    # 金融控股
    "2881": ("富邦金", "TW"),
    "2882": ("國泰金", "TW"),
    "2891": ("中信金", "TW"),
    "2886": ("兆豐金", "TW"),
    "2884": ("玉山金", "TW"),
    # 電信與內需防禦股
    "2412": ("中華電", "TW"),
    "3045": ("台灣大", "TW"),
    "4904": ("遠傳", "TW"),
    "1216": ("統一", "TW"),
    "2912": ("統一超", "TW"),
    # 重電綠能、航運與傳產龍頭
    "1519": ("華城", "TW"),
    "1513": ("中興電", "TW"),
    "1504": ("東元", "TW"),
    "2603": ("長榮", "TW"),
    "2609": ("陽明", "TW"),
    "2618": ("長榮航", "TW"),
    "2002": ("中鋼", "TW"),
    "1101": ("台泥", "TW"),
    # 代表性 ETF
    "0050": ("元大台灣50", "TW"),
    "0056": ("元大高股息", "TW"),
    "00878": ("國泰永續高股息", "TW"),
    "00713": ("元大台灣高息低波", "TW"),
    "00679B": ("元大美債20年", "TWO"),
}

# 全市場動態股名與市場別快取: code -> (name, "TW" | "TWO")
_DYNAMIC_REGISTRY: Dict[str, Tuple[str, str]] = dict(DEFAULT_STOCK_POOL)
_MARKET_QUOTES_CACHE: Dict[str, object] = {"ts": 0.0, "items": []}
_DISPOSAL_CACHE: Dict[str, object] = {"ts": 0.0, "map": {}}

_RE_COMMON_4DIGIT = re.compile(r"^[1-9]\d{3}$")
_RE_ETF = re.compile(r"^00\d{2,4}[A-Z]?$")
_RE_ROC_DATE = re.compile(r"(\d{2,3})[/.\-]?(\d{2})[/.\-]?(\d{2})")


def _to_float(val: object) -> float:
    if val is None:
        return 0.0
    try:
        return float(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return 0.0


def _load_fallback_registry_once() -> List[Dict]:
    """載入本地預存的全市場快照（作為股名查詢與官方 API 離線時的備援）。"""
    if not FALLBACK_JSON_PATH.exists():
        return []
    try:
        items = json.loads(FALLBACK_JSON_PATH.read_text(encoding="utf-8"))
        for it in items:
            c = it.get("code", "")
            if c and c not in _DYNAMIC_REGISTRY:
                _DYNAMIC_REGISTRY[c] = (it.get("name", c), it.get("market", "TW"))
        return items
    except Exception:
        return []


_load_fallback_registry_once()


def fetch_full_market_quotes(force_refresh: bool = False) -> List[Dict]:
    """
    從證交所（TWSE）與櫃買中心（TPEX）抓取全市場最新收盤總表（記憶體快取 2 小時）。
    每筆結構: {"code": str, "name": str, "market": "TW"|"TWO", "is_etf": bool,
               "close": float, "lots": float, "turnover_m": float}
    """
    now = time.time()
    cached_items = _MARKET_QUOTES_CACHE.get("items", [])
    if (
        not force_refresh
        and cached_items
        and (now - float(_MARKET_QUOTES_CACHE.get("ts", 0.0)) < 7200)
    ):
        return list(cached_items)  # type: ignore[arg-type]

    headers = {"User-Agent": "Mozilla/5.0"}
    items: List[Dict] = []

    # 1. 上市 TWSE STOCK_DAY_ALL
    try:
        r_tw = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
            headers=headers,
            timeout=12,
        )
        if r_tw.status_code == 200:
            for row in r_tw.json():
                code = str(row.get("Code", "")).strip().upper()
                is_common = bool(_RE_COMMON_4DIGIT.match(code))
                is_etf_flag = bool(_RE_ETF.match(code))
                if not (is_common or is_etf_flag):
                    continue
                px = _to_float(row.get("ClosingPrice"))
                if px <= 0:
                    continue
                name = str(row.get("Name", code)).strip()
                lots = round(_to_float(row.get("TradeVolume")) / 1000.0, 1)
                val_m = round(_to_float(row.get("TradeValue")) / 1_000_000.0, 2)
                _DYNAMIC_REGISTRY[code] = (name, "TW")
                items.append(
                    {
                        "code": code,
                        "name": name,
                        "market": "TW",
                        "is_etf": is_etf_flag,
                        "close": px,
                        "lots": lots,
                        "turnover_m": val_m,
                    }
                )
    except Exception:
        pass

    # 2. 上櫃 TPEX tpex_mainboard_daily_close_quotes
    try:
        r_tp = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",
            headers=headers,
            timeout=15,
        )
        if r_tp.status_code == 200:
            for row in r_tp.json():
                code = str(row.get("SecuritiesCompanyCode", "")).strip().upper()
                is_common = bool(_RE_COMMON_4DIGIT.match(code))
                is_etf_flag = bool(_RE_ETF.match(code))
                if not (is_common or is_etf_flag):
                    continue
                px = _to_float(row.get("Close"))
                if px <= 0:
                    continue
                name = str(row.get("CompanyName", code)).strip()
                lots = round(_to_float(row.get("TradingShares")) / 1000.0, 1)
                val_m = round(_to_float(row.get("TransactionAmount")) / 1_000_000.0, 2)
                _DYNAMIC_REGISTRY[code] = (name, "TWO")
                items.append(
                    {
                        "code": code,
                        "name": name,
                        "market": "TWO",
                        "is_etf": is_etf_flag,
                        "close": px,
                        "lots": lots,
                        "turnover_m": val_m,
                    }
                )
    except Exception:
        pass

    # 若官方 API 暫時維護或無回應，自動回退至本地快照備援
    if len(items) < 500:
        fallback = _load_fallback_registry_once()
        if fallback:
            items = fallback

    if items:
        _MARKET_QUOTES_CACHE["ts"] = now
        _MARKET_QUOTES_CACHE["items"] = items

    return items


def get_latest_official_close_map(force_refresh: bool = False) -> Dict[str, float]:
    """回傳證交所／櫃買中心最新官方原始收盤價對照表 (code -> raw_close)，供下單清單除權息價差校驗。"""
    quotes = fetch_full_market_quotes(force_refresh=force_refresh)
    out: Dict[str, float] = {}
    for q in quotes:
        c = str(q.get("code", "")).strip().upper()
        px = _to_float(q.get("close", 0.0))
        if c and px > 0:
            out[c] = px
    return out


def _roc_tuple_to_int(y_str: str, m_str: str, d_str: str) -> int:
    try:
        return (int(y_str) + 1911) * 10000 + int(m_str) * 100 + int(d_str)
    except ValueError:
        return 0


def _extract_disposal_tag(detail_text: str) -> str:
    txt = str(detail_text or "")
    for mins, label in [
        ("二十五分鐘", "25分盤"),
        ("25分鐘", "25分盤"),
        ("二十分鐘", "20分盤"),
        ("20分鐘", "20分盤"),
        ("五分鐘", "5分盤"),
        ("5分鐘", "5分盤"),
        ("二分鐘", "2分盤"),
        ("2分鐘", "2分盤"),
    ]:
        if mins in txt:
            return f"⚠️處置股({label})"
    return "⚠️處置股(分盤/預收)"


def fetch_active_disposal_stocks(
    ref_date_iso: Optional[str] = None,
    force_refresh: bool = False,
) -> Dict[str, str]:
    """
    即時查詢證交所（TWSE）與櫃買中心（TPEX）官方處置有價證券公告 OpenAPI（快取 2 小時）：
    回傳目前處於處置期間之普通股／ETF 對照表：{code: "⚠️處置股(20分盤)"}。
    網路離線或非處置期間自動優雅降級回傳空字典。
    """
    now = time.time()
    cached_map = _DISPOSAL_CACHE.get("map", {})
    if (
        not force_refresh
        and isinstance(cached_map, dict)
        and (now - float(_DISPOSAL_CACHE.get("ts", 0.0)) < 7200)
        and ref_date_iso is None
    ):
        return dict(cached_map)

    if ref_date_iso:
        try:
            ref_int = int(str(ref_date_iso)[:10].replace("-", ""))
        except ValueError:
            ref_int = int(time.strftime("%Y%m%d"))
    else:
        ref_int = int(time.strftime("%Y%m%d"))

    headers = {"User-Agent": "Mozilla/5.0"}
    disposal_map: Dict[str, str] = {}

    # 1. 上市 TWSE 處置股
    try:
        r_tw = requests.get(
            "https://openapi.twse.com.tw/v1/announcement/punish",
            headers=headers,
            timeout=6,
        )
        if r_tw.status_code == 200:
            for row in r_tw.json():
                code = str(row.get("Code", "")).strip().upper()
                if not (_RE_COMMON_4DIGIT.match(code) or _RE_ETF.match(code)):
                    continue
                period = str(row.get("DispositionPeriod", ""))
                matches = _RE_ROC_DATE.findall(period)
                is_active = True
                if len(matches) >= 2:
                    d_start = _roc_tuple_to_int(*matches[0])
                    d_end = _roc_tuple_to_int(*matches[-1])
                    if d_start > 0 and d_end > 0:
                        is_active = d_start <= ref_int <= d_end
                if is_active:
                    detail = f"{row.get('DispositionMeasures', '')} {row.get('Detail', '')}"
                    disposal_map[code] = _extract_disposal_tag(detail)
    except Exception:
        pass

    # 2. 上櫃 TPEX 處置股
    try:
        r_tp = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_disposal_information",
            headers=headers,
            timeout=6,
        )
        if r_tp.status_code == 200:
            for row in r_tp.json():
                code = str(row.get("SecuritiesCompanyCode", "")).strip().upper()
                if not (_RE_COMMON_4DIGIT.match(code) or _RE_ETF.match(code)):
                    continue
                period = str(row.get("DispositionPeriod", ""))
                matches = _RE_ROC_DATE.findall(period)
                is_active = True
                if len(matches) >= 2:
                    d_start = _roc_tuple_to_int(*matches[0])
                    d_end = _roc_tuple_to_int(*matches[-1])
                    if d_start > 0 and d_end > 0:
                        is_active = d_start <= ref_int <= d_end
                if is_active:
                    detail = str(row.get("DisposalCondition", ""))
                    disposal_map[code] = _extract_disposal_tag(detail)
    except Exception:
        pass

    if ref_date_iso is None:
        _DISPOSAL_CACHE["ts"] = now
        _DISPOSAL_CACHE["map"] = dict(disposal_map)

    return disposal_map


def get_liquid_market_funnel(
    min_lots: float = 1000.0,
    min_turnover_m: float = 50.0,
    include_etf: bool = False,
    max_stocks: Optional[int] = None,
    force_refresh: bool = False,
) -> Tuple[List[str], int, int]:
    """
    回傳全市場篩選三階段漏斗明細：
    (最終納入代碼清單, 上市櫃總母體檔數, 符合流動性門檻總檔數)
    """
    quotes = fetch_full_market_quotes(force_refresh=force_refresh)
    universe_pool = [
        q for q in quotes if (include_etf or not q.get("is_etf", False))
    ]
    total_universe = len(universe_pool)

    qualified = []
    for q in universe_pool:
        lots_ok = float(q.get("lots", 0.0)) >= min_lots
        val_ok = (min_turnover_m > 0) and (float(q.get("turnover_m", 0.0)) >= min_turnover_m)
        if lots_ok or val_ok:
            qualified.append(q)

    qualified.sort(key=lambda x: (float(x.get("turnover_m", 0.0)), float(x.get("lots", 0.0))), reverse=True)
    total_qualified = len(qualified)

    if max_stocks is not None and max_stocks > 0:
        selected = qualified[: int(max_stocks)]
    else:
        selected = qualified

    return [str(q["code"]) for q in selected], total_universe, total_qualified


def get_liquid_market_tickers(
    min_lots: float = 1000.0,
    min_turnover_m: float = 50.0,
    include_etf: bool = False,
    max_stocks: Optional[int] = None,
    force_refresh: bool = False,
) -> Tuple[List[str], int]:
    """
    篩選全市場上市＋上櫃活躍股，排除無量冷門股：
    - 保留條件：(單日成交張數 >= min_lots) 或 (min_turnover_m > 0 且 單日成交額 >= min_turnover_m 百萬)
    - 依成交金額由高到低排序（最具市場代表性的熱門股優先）。
    - 回傳: (符合條件的代碼清單, 全市場總掃描母體檔數)
    """
    codes, total_universe, _ = get_liquid_market_funnel(
        min_lots=min_lots,
        min_turnover_m=min_turnover_m,
        include_etf=include_etf,
        max_stocks=max_stocks,
        force_refresh=force_refresh,
    )
    return codes, total_universe


def normalize_code(raw: str) -> str:
    """將輸入如 '2330.TW'、'8069.TWO' 或 ' 2330 ' 標準化為純代碼 '2330'。"""
    s = raw.strip().upper()
    for suffix in (".TWO", ".TW"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s.strip()


def get_stock_name(code: str) -> str:
    """取得股票中文名稱（支援全市場 1,950+ 檔上市櫃股票與 ETF）。"""
    clean = normalize_code(code)
    if clean in _DYNAMIC_REGISTRY:
        return _DYNAMIC_REGISTRY[clean][0]
    return clean


def get_stock_market(code: str) -> Optional[str]:
    """回傳已知市場別 ('TW' 或 'TWO')，未知則回傳 None。"""
    clean = normalize_code(code)
    if clean in _DYNAMIC_REGISTRY:
        return _DYNAMIC_REGISTRY[clean][1]
    return None


def get_display_label(code: str) -> str:
    """回傳如 '2330 台積電' 的顯示字串。"""
    clean = normalize_code(code)
    name = get_stock_name(clean)
    return f"{clean} {name}" if name != clean else clean


def is_etf(code: str) -> bool:
    """台股代碼以 '00' 開頭者視為 ETF（證交稅 0.1%）。"""
    return normalize_code(code).startswith("00")


def candidate_yf_symbols(raw: str) -> List[str]:
    """依優先順序回傳可嘗試的 yfinance 代碼清單（已知市場別直接命中，免雙重試誤）。"""
    s = raw.strip().upper()
    if s.endswith(".TW") or s.endswith(".TWO"):
        other = s[:-3] + ".TWO" if s.endswith(".TW") else s[:-4] + ".TW"
        return [s, other]

    clean = normalize_code(s)
    mkt = get_stock_market(clean)
    if mkt in ("TW", "TWO"):
        primary = f"{clean}.{mkt}"
        secondary = f"{clean}.TWO" if mkt == "TW" else f"{clean}.TW"
        return [primary, secondary]

    return [f"{clean}.TW", f"{clean}.TWO"]


def primary_yf_symbol(code: str) -> str:
    """取得批次下載用的首選 yfinance symbol（如 '2330.TW' 或 '8069.TWO'）。"""
    clean = normalize_code(code)
    mkt = get_stock_market(clean) or "TW"
    return f"{clean}.{mkt}"


# 已知核心龍頭產業分類表（供組合回測「同產業持倉上限」分散相關性風險使用）
_KNOWN_SECTOR_MAP: Dict[str, str] = {
    # 半導體與 IC 設計／晶圓／封測
    "2330": "半導體", "2454": "半導體", "2303": "半導體", "3711": "半導體",
    "2379": "半導體", "3034": "半導體", "5274": "半導體", "6488": "半導體",
    "2408": "半導體", "3661": "半導體", "3443": "半導體", "3035": "半導體",
    "2344": "半導體", "2449": "半導體", "6770": "半導體", "5347": "半導體",
    "6415": "半導體", "4966": "半導體", "8299": "半導體", "3529": "半導體",
    # AI 伺服器與電子硬體／零組件
    "2317": "AI與電子硬體", "2308": "AI與電子硬體", "2382": "AI與電子硬體",
    "3231": "AI與電子硬體", "6669": "AI與電子硬體", "2357": "AI與電子硬體",
    "2345": "網通與光通訊", "3017": "AI與電子硬體", "3037": "PCB與載板",
    "2327": "電子零組件", "8069": "光電與面板", "2356": "AI與電子硬體",
    "2376": "AI與電子硬體", "2377": "AI與電子硬體", "2301": "AI與電子硬體",
    "2395": "AI與電子硬體", "3037": "PCB與載板", "8046": "PCB與載板",
    "3189": "PCB與載板", "2368": "PCB與載板", "2383": "PCB與載板",
    "2409": "光電與面板", "3481": "光電與面板", "3008": "光電與面板",
    # 金融控股
    "2881": "金融保險", "2882": "金融保險", "2891": "金融保險", "2886": "金融保險",
    "2884": "金融保險", "2885": "金融保險", "2892": "金融保險", "2880": "金融保險",
    "2883": "金融保險", "2887": "金融保險", "2890": "金融保險", "5880": "金融保險",
    # 電信與內需防禦
    "2412": "通信電信", "3045": "通信電信", "4904": "通信電信",
    "1216": "食品內需", "2912": "百貨零售",
    # 重電綠能、航運與傳產
    "1519": "重電電機", "1513": "重電電機", "1504": "重電電機", "1503": "重電電機",
    "2603": "航運航空", "2609": "航運航空", "2615": "航運航空",
    "2618": "航運航空", "2610": "航運航空",
    "2002": "鋼鐵原物料", "1101": "水泥建材", "1102": "水泥建材",
}


def get_stock_sector(code: str) -> str:
    """
    回傳台股產業群組名稱（供組合控制相關性集中度使用）：
    1. 優先命中核心權值股精確分類表。
    2. 全市場上市櫃代碼依台股官方代碼字首規則自動歸類。
    """
    clean = normalize_code(code)
    if not clean:
        return "其他"
    if clean.startswith("00"):
        return "ETF"
    if clean in _KNOWN_SECTOR_MAP:
        return _KNOWN_SECTOR_MAP[clean]

    p2 = clean[:2]
    prefix_map = {
        "11": "水泥建材",
        "12": "食品內需",
        "13": "塑化化工",
        "14": "紡織服飾",
        "15": "重電電機",
        "16": "電器電纜",
        "17": "化學生技",
        "18": "玻陶建材",
        "19": "造紙工業",
        "20": "鋼鐵原物料",
        "21": "橡膠輪胎",
        "22": "汽車工業",
        "25": "營建資產",
        "26": "航運航空",
        "27": "觀光餐旅",
        "28": "金融保險",
        "29": "百貨零售",
        "41": "生技醫療",
        "47": "化學生技",
        "55": "營建資產",
        "57": "觀光餐旅",
        "58": "金融保險",
        "59": "百貨零售",
    }
    if p2 in prefix_map:
        return prefix_map[p2]

    # 電子股依常見台股代碼區段細分為「半導體／光電網通／電子硬體與零組件」，避免全市場電子股全塞同一籃
    if p2 in ("23", "32", "33", "35", "61", "62", "81"):
        return "AI與電子硬體"
    if p2 in ("24", "30", "34", "36", "49", "53", "64"):
        return "網通與光電電子"
    if p2 in ("31", "37", "52", "54", "65", "66", "67", "80", "82"):
        return "半導體與IC"
    return "一般傳產其他"


def parse_ticker_list(text: str) -> List[str]:
    """解析使用者輸入的多檔股票代碼（支援逗號、空白、換行分隔）。"""
    tokens = (
        text.replace("，", ",")
        .replace(";", ",")
        .replace("\n", ",")
        .replace(" ", ",")
        .split(",")
    )
    seen = set()
    result = []
    for tok in tokens:
        c = normalize_code(tok)
        if c and c not in seen:
            seen.add(c)
            result.append(c)
    return result
