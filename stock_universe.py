"""台股預設觀察股票池與代碼解析工具（支援上市 .TW、上櫃 .TWO 與 ETF）。"""

from typing import Dict, List, Tuple

# 預設高流動性代表股（含台灣 50 核心成分股、熱門上櫃股與代表性 ETF）
DEFAULT_STOCK_POOL: Dict[str, Tuple[str, str]] = {
    "2330": ("台積電", "TW"),
    "2317": ("鴻海", "TW"),
    "2454": ("聯發科", "TW"),
    "2308": ("台達電", "TW"),
    "2382": ("廣達", "TW"),
    "2881": ("富邦金", "TW"),
    "2882": ("國泰金", "TW"),
    "2891": ("中信金", "TW"),
    "2303": ("聯電", "TW"),
    "3711": ("日月光投控", "TW"),
    "2357": ("華碩", "TW"),
    "3231": ("緯創", "TW"),
    "6669": ("緯穎", "TW"),
    "2345": ("智邦", "TW"),
    "3017": ("奇鋐", "TW"),
    "2379": ("瑞昱", "TW"),
    "3037": ("欣興", "TW"),
    "2327": ("國巨", "TW"),
    "2603": ("長榮", "TW"),
    "2609": ("陽明", "TW"),
    "2618": ("長榮航", "TW"),
    "1519": ("華城", "TW"),
    "1513": ("中興電", "TW"),
    "2002": ("中鋼", "TW"),
    "1216": ("統一", "TW"),
    "8069": ("元太", "TWO"),
    "6488": ("環球晶", "TWO"),
    "5274": ("信驊", "TWO"),
    "0050": ("元大台灣50", "TW"),
    "0056": ("元大高股息", "TW"),
}


def normalize_code(raw: str) -> str:
    """將輸入如 '2330.TW'、'8069.TWO' 或 ' 2330 ' 標準化為純代碼 '2330'。"""
    s = raw.strip().upper()
    for suffix in (".TWO", ".TW"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s.strip()


def get_stock_name(code: str) -> str:
    """取得股票中文名稱，若不在預設清單則回傳代碼本身。"""
    clean = normalize_code(code)
    if clean in DEFAULT_STOCK_POOL:
        return DEFAULT_STOCK_POOL[clean][0]
    return clean


def get_display_label(code: str) -> str:
    """回傳如 '2330 台積電' 的顯示字串。"""
    clean = normalize_code(code)
    name = get_stock_name(clean)
    return f"{clean} {name}" if name != clean else clean


def is_etf(code: str) -> bool:
    """台股代碼以 '00' 開頭者視為 ETF（證交稅 0.1%）。"""
    return normalize_code(code).startswith("00")


def candidate_yf_symbols(raw: str) -> List[str]:
    """依優先順序回傳可嘗試的 yfinance 代碼清單（例如 ['8069.TWO', '8069.TW']）。"""
    s = raw.strip().upper()
    if s.endswith(".TW") or s.endswith(".TWO"):
        other = s[:-3] + ".TWO" if s.endswith(".TW") else s[:-4] + ".TW"
        return [s, other]

    clean = normalize_code(s)
    if clean in DEFAULT_STOCK_POOL:
        mkt = DEFAULT_STOCK_POOL[clean][1]
        primary = f"{clean}.{mkt}"
        secondary = f"{clean}.TWO" if mkt == "TW" else f"{clean}.TW"
        return [primary, secondary]

    return [f"{clean}.TW", f"{clean}.TWO"]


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
