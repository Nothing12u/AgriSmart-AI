"""Agricultural market (mandi) price intelligence.

Real data only. Two supported ways to get records into the local SQLite store:
  1. Import a CSV exported from Agmarknet / the Open Government Data platform / CEDA Agmarknet
     (Market Intelligence page -> Import, or ``import_csv``). Column names are auto-mapped.
  2. Fetch from the data.gov.in resource API if ``DATA_GOV_API_KEY`` and ``DATA_GOV_RESOURCE_ID``
     are configured (``fetch_from_api``). NOTE: the availability of an API for a given
     data.gov.in resource is decided by the publisher; verify yours (docs/API_CONFIGURATION.md).
Records fetched from a "current daily price" resource accumulate in the local store, so history
builds up from the day you start fetching. This module never fabricates or forecasts prices.
"""
from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import pandas as pd
import requests

from config import settings
from src.utils import get_logger

log = get_logger("market")

CANONICAL = ["date", "state", "district", "market", "commodity", "variety", "min_price", "max_price", "modal_price"]
_ALIASES = {
    "date": ["date", "arrival_date", "report_date", "price_date", "reported_date"],
    "state": ["state", "state_name"],
    "district": ["district", "district_name"],
    "market": ["market", "market_name", "market_center", "mandi"],
    "commodity": ["commodity", "commodity_name", "crop"],
    "variety": ["variety", "variety_name"],
    "min_price": ["min_price", "min_price_rs_quintal", "minimum_price", "min price (rs./quintal)", "min_price_(rs./quintal)"],
    "max_price": ["max_price", "max_price_rs_quintal", "maximum_price", "max price (rs./quintal)", "max_price_(rs./quintal)"],
    "modal_price": ["modal_price", "modal_price_rs_quintal", "modal price (rs./quintal)", "modal_price_(rs./quintal)"],
}
PRICE_UNIT = "Rs./quintal (as published by Agmarknet)"


class MarketError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind  # 'config' | 'network' | 'api' | 'format'


def _db(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or settings.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS market_prices (
        date TEXT, state TEXT, district TEXT, market TEXT, commodity TEXT, variety TEXT,
        min_price REAL, max_price REAL, modal_price REAL, source TEXT,
        UNIQUE(date, state, district, market, commodity, variety))""")
    return con


def normalise_records(df: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary column names to the canonical schema and coerce types. Raises MarketError."""
    cols = {c: str(c).strip().lower() for c in df.columns}
    inv = {v: k for k, v in cols.items()}
    out = {}
    for canon, aliases in _ALIASES.items():
        for a in aliases:
            if a in inv:
                out[canon] = df[inv[a]]
                break
    need = {"date", "commodity", "modal_price"}
    if not need <= out.keys():
        raise MarketError("format", f"Could not find required columns {sorted(need - out.keys())} in the file. "
                                    f"Columns found: {list(df.columns)}")
    res = pd.DataFrame(out)
    for c in CANONICAL:
        if c not in res:
            res[c] = pd.NA
    res["date"] = pd.to_datetime(res["date"], dayfirst=True, errors="coerce")
    for c in ("min_price", "max_price", "modal_price"):
        res[c] = pd.to_numeric(res[c], errors="coerce")
    for c in ("state", "district", "market", "commodity", "variety"):
        res[c] = res[c].astype("string").str.strip()
    res = res.dropna(subset=["date", "commodity"])
    res = res[res["modal_price"].notna() & (res["modal_price"] > 0)]  # missing/zero prices are not records
    return res[CANONICAL].reset_index(drop=True)


def save_records(df: pd.DataFrame, source: str, path: Path | None = None) -> int:
    df = df.copy()
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["source"] = source
    for c in ("state", "district", "market", "commodity", "variety"):
        df[c] = df[c].fillna("").astype(str)
    rows = list(df[CANONICAL + ["source"]].itertuples(index=False, name=None))
    with _db(path) as con:
        before = con.total_changes
        con.executemany("INSERT OR IGNORE INTO market_prices VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        return con.total_changes - before


def import_csv(file_or_path, source: str = "csv_import", path: Path | None = None) -> dict:
    try:
        raw = pd.read_csv(file_or_path, low_memory=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise MarketError("format", f"Could not read the CSV file: {exc}")
    recs = normalise_records(raw)
    added = save_records(recs, source, path)
    return {"rows_in_file": len(raw), "valid_rows": len(recs), "new_rows": added}


def fetch_from_api(filters: dict | None = None, limit: int = 500, max_pages: int = 5,
                   path: Path | None = None, timeout: float | None = None) -> dict:
    key, rid = settings.DATA_GOV_API_KEY(), settings.DATA_GOV_RESOURCE_ID()
    if not key or not rid:
        raise MarketError("config", "DATA_GOV_API_KEY and DATA_GOV_RESOURCE_ID are not set. See docs/API_CONFIGURATION.md "
                                    "or import a CSV exported from Agmarknet instead.")
    frames, offset = [], 0
    for _ in range(max_pages):
        params = {"api-key": key, "format": "json", "limit": limit, "offset": offset}
        for k, v in (filters or {}).items():
            if v:
                params[f"filters[{k}]"] = v
        try:
            r = requests.get(f"{settings.DATA_GOV_API_URL}/{rid}", params=params, timeout=timeout or settings.HTTP_TIMEOUT_S)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise MarketError("network", f"Could not reach data.gov.in ({type(exc).__name__}).")
        if r.status_code in (401, 403):
            raise MarketError("api", "data.gov.in rejected the API key (HTTP %d)." % r.status_code)
        if r.status_code == 429:
            raise MarketError("api", "data.gov.in rate limit reached; try again later.")
        if r.status_code >= 400:
            raise MarketError("api", f"data.gov.in returned HTTP {r.status_code}.")
        try:
            recs = r.json().get("records", [])
        except ValueError:
            raise MarketError("api", "data.gov.in returned a non-JSON response.")
        if not recs:
            break
        frames.append(pd.DataFrame(recs))
        if len(recs) < limit:
            break
        offset += limit
    if not frames:
        return {"fetched": 0, "new_rows": 0}
    recs = normalise_records(pd.concat(frames, ignore_index=True))
    return {"fetched": len(recs), "new_rows": save_records(recs, "data.gov.in API", path)}


def load_prices(path: Path | None = None) -> pd.DataFrame:
    try:
        with _db(path) as con:
            df = pd.read_sql_query("SELECT date, state, district, market, commodity, variety, min_price, max_price, "
                                   "modal_price, source FROM market_prices", con)
    except sqlite3.Error:
        return pd.DataFrame(columns=CANONICAL + ["source"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def filter_prices(df, commodity=None, state=None, district=None, markets=None, start=None, end=None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if commodity:
        m &= df["commodity"] == commodity
    if state:
        m &= df["state"] == state
    if district:
        m &= df["district"] == district
    if markets:
        m &= df["market"].isin(markets)
    if start is not None:
        m &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        m &= df["date"] <= pd.Timestamp(end)
    return df[m]


def daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Median modal price per day per market (median, not mean, to damp variety/outlier effects)."""
    return df.groupby(["date", "market"], as_index=False)["modal_price"].median().sort_values("date")


def price_trend(df: pd.DataFrame, window_days: int = 30) -> dict:
    """Compare the latest ``window_days`` median modal price with the preceding window. Descriptive only."""
    if df.empty:
        return {}
    latest = df["date"].max()
    cur = df[df["date"] > latest - pd.Timedelta(days=window_days)]["modal_price"]
    prev = df[(df["date"] <= latest - pd.Timedelta(days=window_days)) & (df["date"] > latest - pd.Timedelta(days=2 * window_days))]["modal_price"]
    out = {"latest_date": latest, "latest_median_modal": float(cur.median()), "n_records_window": int(len(cur))}
    if len(prev):
        out["previous_median_modal"] = float(prev.median())
        out["change_pct"] = float(100 * (cur.median() - prev.median()) / prev.median())
    return out


def market_comparison(df: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    latest = df["date"].max()
    w = df[df["date"] > latest - pd.Timedelta(days=window_days)]
    g = w.groupby(["state", "district", "market"], dropna=False).agg(
        records=("modal_price", "size"), median_modal=("modal_price", "median"),
        min_price=("min_price", "min"), max_price=("max_price", "max"), last_date=("date", "max")).reset_index()
    return g.sort_values("median_modal", ascending=False)


def build_report_csv(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
