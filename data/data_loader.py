"""Market data of the replication.

OHLCV bars come from the QuantX Dataloader REST API; option reference data, quotes,
dividends and Treasury yields from Massive REST; volatility indices from Yahoo Finance
(Massive index data require an index entitlement); DVOL from the Deribit public API;
BTC option quotes from the free first-of-month files of Tardis. All responses are cached outside the repository.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from src import config

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
DERIBIT_ROOT = "https://www.deribit.com/api/v2/public"
TARDIS_URL = "https://datasets.tardis.dev/v1/deribit/options_chain/{y}/{m}/01/OPTIONS.csv.gz"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15
MAX_PARALLEL = 4
QUOTE_THREADS = 16
RETRY_STATUSES = {429, 500, 502, 503, 504}
CACHE_DIR = Path(tempfile.gettempdir()) / "sv_robust_cache"


class DataError(RuntimeError):
    """A failed data request or a load that returned nothing usable."""


def _key(name: str) -> str:
    load_dotenv()
    value = os.environ.get(name)
    if not value:
        raise DataError(f"{name} must be set")
    return value


def _cache_path(kind: str, payload: object, suffix: str) -> Path:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]
    path = CACHE_DIR / kind / f"{digest}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.{time.monotonic_ns()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _get(url: str, params: dict | None, headers: dict | None = None, timeout: int = 120) -> requests.Response:
    """GET with bounded backoff on transient failures."""
    for attempt in range(6):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 5:
                raise
            time.sleep(2**attempt)
            continue
        if response.status_code not in RETRY_STATUSES or attempt == 5:
            return response
        wait = float(response.headers.get("Retry-After") or 2**attempt)
        if wait > config.MAX_RETRY_WAIT:
            return response
        time.sleep(wait)
    return response


# ---------------------------------------------------------------------------
# QuantX Dataloader: OHLCV bars
# ---------------------------------------------------------------------------
def _dataloader(method: str, route: str, body: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {_key('DATALOADER_API_KEY')}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = _key("MASSIVE_API_KEY")
    for attempt in range(4):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(method, API_ROOT + route, json=body, headers=headers, timeout=900)
        if response.status_code not in {429, 503, 504} or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        raise DataError(f"{route}: HTTP {response.status_code} {response.text[:300]}")
    return response.json()


def _bars_of(answer: dict, request: dict) -> pd.DataFrame:
    """Wide table of one answer: inline rows, or one CSV export when the result is stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _dataloader("POST", "/save-dataframe", {
        "result_id": result.get("result_id") or answer.get("result_id"), "ticker": "batch",
        "dataset_name": "ohlcv", "timeframe": request["timeframe"], "start_date": request["start_date"],
        "end_date": request["end_date"], "file_format": "csv", "data_kind": "ohlcv",
    })
    link = _dataloader("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)  # signed link, never logged
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Rows of timestamp, date, ticker, open, high, low, close, volume."""
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))
    bars = pd.concat(frames, ignore_index=True)
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def load_ohlcv(tickers: list[str], start_date: str, end_date: str, timeframe: str = "1d",
               *, adjust_dividends: bool = True, identity_date: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Bars for ``tickers`` over the inclusive window, with per-ticker metadata.

    Returns an empty frame when every requested ticker has no bars (option contracts
    without trades); any other failure raises ``DataError``.
    """
    request = {"timeframe": timeframe, "start_date": start_date, "end_date": end_date,
               "source": "massive", "adjust_dividends": adjust_dividends}
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    payload = {**request, "tickers": tickers}
    bars_path, meta_path = _cache_path("bars", payload, ".csv.gz"), _cache_path("bars", payload, ".json")
    if bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path)
        if not bars.empty:
            bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
            bars["date"] = pd.to_datetime(bars["date"])
        return bars, json.loads(meta_path.read_text())

    def one(batch: list[str]) -> tuple[pd.DataFrame, list[dict]]:
        body = {**request, "tickers": batch}
        try:
            answer = _dataloader("POST", "/fetch-ohlcvs", body)
        except DataError as exc:
            if all(t.startswith("O:") for t in batch) and "HTTP 502" in str(exc):
                return pd.DataFrame(), [{"ticker": t, "error": {"message": "no bars"}} for t in batch]
            raise
        details = answer["result"].get("ticker_details") or []
        loaded = [d for d in details if not d.get("error")]
        return (_tidy(_bars_of(answer, body), details) if loaded else pd.DataFrame()), details

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(one, batches))
    frames = [bars for bars, _ in results if not bars.empty]
    details = [detail for _, batch_details in results for detail in batch_details]
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames and not all(t.startswith("O:") for t in tickers):
        raise DataError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    meta = {"request": request, "failed": failed,
            "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
            "data_source": {d["ticker"]: d.get("data_source") for d in details if not d.get("error")}}
    _write_atomic(meta_path, json.dumps(meta, default=str).encode())
    _write_atomic(bars_path, gzip.compress(bars.to_csv(index=False).encode()))
    return bars, meta


def daily_close(ticker: str, start: str, end: str, *, adjust_dividends: bool = True) -> pd.Series:
    """Daily closes of one instrument indexed by New York trading date."""
    bars, _ = load_ohlcv([ticker], start, end, adjust_dividends=adjust_dividends)
    series = bars.set_index("date")["close"].astype(float)
    assert series.index.is_unique and (series > 0).all(), f"{ticker}: invalid closes"
    return series


def btc_hourly(start: str, end: str) -> pd.Series:
    """Hourly BTC-USD closes indexed by the UTC time at which each bar ends."""
    bars, _ = load_ohlcv(["X:BTCUSD"], start, end, "1h")
    series = pd.Series(bars["close"].to_numpy(float),
                       index=pd.DatetimeIndex(bars["timestamp"]) + pd.Timedelta(hours=1))
    return series[~series.index.duplicated()].sort_index()


# ---------------------------------------------------------------------------
# Volatility indices and realised variance
# ---------------------------------------------------------------------------
def yahoo_vol_index(symbol: str, start: str, end: str) -> pd.Series:
    """Daily closes of a Cboe volatility index (^VIX, ^GVZ, ^VXTLT) in decimal units."""
    path = _cache_path("yahoo", [symbol, start, end], ".csv")
    if not path.exists():
        frame = yf.download(symbol, start=start, end=str(pd.Timestamp(end) + pd.Timedelta(days=1))[:10],
                            progress=False, auto_adjust=False)
        if frame.empty:
            raise DataError(f"Yahoo returned no data for {symbol}")
        close = frame["Close"].squeeze("columns").dropna()
        _write_atomic(path, close.rename("close").to_csv().encode())
    series = pd.read_csv(path, index_col=0, parse_dates=True)["close"] / 100.0
    series.index.name = "date"
    assert (series > 0).all() and series.index.is_unique, f"{symbol}: invalid index values"
    return series


def dvol(start: str, end: str, resolution: str = "1D") -> pd.Series:
    """Deribit BTC DVOL closes in decimal units, indexed by the UTC start of each candle."""
    path = _cache_path("dvol", [start, end, resolution], ".csv")
    if not path.exists():
        lo = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        hi = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000) - 1
        rows: list[list[float]] = []
        while hi is not None:
            response = _get(f"{DERIBIT_ROOT}/get_volatility_index_data",
                            {"currency": "BTC", "start_timestamp": lo, "end_timestamp": hi,
                             "resolution": resolution})
            response.raise_for_status()
            result = response.json()["result"]
            rows.extend(result["data"])
            hi = result.get("continuation")
        if not rows:
            raise DataError("Deribit returned no DVOL data")
        frame = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"]).drop_duplicates("t")
        _write_atomic(path, frame.sort_values("t").to_csv(index=False).encode())
    frame = pd.read_csv(path)
    index = pd.to_datetime(frame["t"], unit="ms", utc=True)
    return pd.Series(frame["close"].to_numpy() / 100.0, index=index, name="dvol")


def realised_variance(ticker: str, start: str, end: str) -> pd.Series:
    """Daily five-minute realised variance of a stock or ETF over the regular session.

    Sum of squared five-minute log returns from 09:30 to 16:00 New York time, the first
    return running from the opening price. Returns within a day do not depend on price
    adjustments, so the window can be loaded one calendar year at a time.
    """
    years = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        lo = max(pd.Timestamp(start), pd.Timestamp(year, 1, 1)).strftime("%Y-%m-%d")
        hi = min(pd.Timestamp(end), pd.Timestamp(year, 12, 31)).strftime("%Y-%m-%d")
        bars, _ = load_ohlcv([ticker], lo, hi, "5m", adjust_dividends=False)
        years.append(session_variance(bars))
    series = pd.concat(years).sort_index()
    assert series.index.is_unique and (series > 0).all(), f"{ticker}: invalid realised variance"
    return series


def session_variance(bars: pd.DataFrame, min_bars: int = 30) -> pd.Series:
    """Realised variance per New York date from intraday bars stamped at their start.

    Days with fewer than ``min_bars`` regular-session bars are dropped.
    """
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    minutes = local.dt.hour * 60 + local.dt.minute
    day = bars.loc[(minutes >= 570) & (minutes < 960), ["date", "timestamp", "open", "close"]]
    day = day.sort_values("timestamp")
    log_close = np.log(day["close"])
    previous = log_close.groupby(day["date"]).shift(1).fillna(np.log(day["open"]))
    squared = (log_close - previous) ** 2
    grouped = squared.groupby(day["date"])
    variance = grouped.sum()[grouped.size() >= min_bars]
    return variance[variance > 0].rename("rv")


# ---------------------------------------------------------------------------
# Massive REST: options, dividends, Treasury yields
# ---------------------------------------------------------------------------
def massive_get(path: str, params: dict, paginate: bool = True) -> list[dict]:
    """All results of a Massive REST query, following ``next_url``; cached."""
    cache = _cache_path("massive", [path, params, paginate], ".json.gz")
    if cache.exists():
        return json.loads(gzip.decompress(cache.read_bytes()))
    headers = {"Authorization": f"Bearer {_key('MASSIVE_API_KEY')}"}
    url, query, results, seen = MASSIVE_ROOT + path, params, [], set()
    while url and url not in seen:
        seen.add(url)
        response = _get(url, query, headers)
        if response.status_code != 200:
            raise DataError(f"Massive {path}: HTTP {response.status_code} {response.text[:200]}")
        body = response.json()
        results.extend(body.get("results") or [])
        url, query = (body.get("next_url") if paginate else None), None
    _write_atomic(cache, gzip.compress(json.dumps(results).encode()))
    return results


def option_contracts(underlying: str, as_of: str, expiry_from: str, expiry_to: str,
                     strike_from: float, strike_to: float) -> pd.DataFrame:
    """Listed contracts of ``underlying`` as of a date: ticker, type, expiry, strike."""
    params = {"underlying_ticker": underlying, "as_of": as_of, "limit": 1000,
              "expiration_date.gte": expiry_from, "expiration_date.lte": expiry_to,
              "strike_price.gte": round(strike_from, 2), "strike_price.lte": round(strike_to, 2)}
    rows = massive_get("/v3/reference/options/contracts", params)
    frame = pd.DataFrame(
        [{"ticker": r["ticker"], "type": r["contract_type"], "expiry": r["expiration_date"],
          "strike": float(r["strike_price"]), "shares": r.get("shares_per_contract", 100)} for r in rows],
        columns=["ticker", "type", "expiry", "strike", "shares"])
    return frame[frame["shares"] == 100].reset_index(drop=True)


def eod_quotes(tickers: list[str], date: str) -> pd.DataFrame:
    """Last NBBO of each contract at or before ``config.QUOTE_TIME`` New York: ticker, bid, ask."""
    close = pd.Timestamp(f"{date} {config.QUOTE_TIME}", tz="America/New_York").tz_convert("UTC")
    start = close - pd.Timedelta(hours=6)

    def one(ticker: str) -> dict | None:
        rows = massive_get(f"/v3/quotes/{ticker}", {
            "timestamp.gte": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timestamp.lte": close.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "order": "desc", "sort": "timestamp", "limit": 1}, paginate=False)
        if not rows:
            return None
        return {"ticker": ticker, "bid": rows[0].get("bid_price", 0.0), "ask": rows[0].get("ask_price", 0.0)}

    with ThreadPoolExecutor(QUOTE_THREADS) as pool:
        found = [r for r in pool.map(one, tickers) if r]
    return pd.DataFrame(found, columns=["ticker", "bid", "ask"])


def option_closes(tickers: list[str], date: str) -> pd.DataFrame:
    """Daily closing price of option contracts that traded on ``date``: ticker, close."""
    if not tickers:
        return pd.DataFrame(columns=["ticker", "close"])
    # the route needs start_date < end_date
    start = (pd.Timestamp(date) - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    bars, _ = load_ohlcv(sorted(tickers), start, date)
    if bars.empty:
        return pd.DataFrame(columns=["ticker", "close"])
    return bars.loc[bars["date"] == pd.Timestamp(date), ["ticker", "close"]].reset_index(drop=True)


def treasury_curve(date: str) -> tuple[np.ndarray, np.ndarray]:
    """Last Treasury par curve before ``date``: maturities (years) and decimal yields."""
    rows = massive_get("/fed/v1/treasury-yields", {
        "date.lt": date, "sort": "date.desc", "limit": 1}, paginate=False)
    if not rows:
        raise DataError(f"no Treasury curve before {date}")
    keys = {"yield_1_month": 1 / 12, "yield_3_month": 0.25, "yield_6_month": 0.5,
            "yield_1_year": 1.0, "yield_2_year": 2.0}
    points = [(t, rows[0][k] / 100.0) for k, t in keys.items() if rows[0].get(k) is not None]
    maturities, yields = zip(*points)
    return np.array(maturities), np.array(yields)


def dividends(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Cash distributions with ex-date, declaration date and amount."""
    rows = massive_get("/v3/reference/dividends", {
        "ticker": ticker, "ex_dividend_date.gte": start, "ex_dividend_date.lte": end, "limit": 1000})
    frame = pd.DataFrame(
        [{"ex_date": r["ex_dividend_date"], "declared": r.get("declaration_date"),
          "amount": float(r["cash_amount"])} for r in rows], columns=["ex_date", "declared", "amount"])
    return frame.sort_values("ex_date", ignore_index=True)


# ---------------------------------------------------------------------------
# BTC option chain (Deribit quotes distributed by Tardis)
# ---------------------------------------------------------------------------
def btc_option_snapshot(date: str) -> pd.DataFrame:
    """Last quote of every BTC option at or before 08:00 UTC on the first day of a month.

    Prices are in BTC; ``underlying_price`` is the Deribit forward of each expiry.
    """
    day = pd.Timestamp(date)
    if day.day != 1:
        raise DataError("free Tardis files cover the first day of each month only")
    path = _cache_path("tardis", date, ".csv")
    if not path.exists():
        cutoff = int(pd.Timestamp(f"{date} 08:00", tz="UTC").timestamp() * 1_000_000)
        url = TARDIS_URL.format(y=day.year, m=f"{day.month:02d}")
        for attempt in range(5):
            response = requests.get(url, stream=True, timeout=120)
            if response.status_code != 429 or attempt == 4:
                break
            wait = float(response.headers.get("Retry-After") or 30 * 2**attempt)
            if wait > config.MAX_RETRY_WAIT:
                raise DataError(f"Tardis {date}: download quota exhausted, retry after {wait:.0f} s")
            time.sleep(wait)
        if response.status_code != 200:
            raise DataError(f"Tardis {date}: HTTP {response.status_code}")
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        header, tail, latest, done = None, b"", {}, False
        for chunk in response.iter_content(1 << 20):
            data = decoder.decompress(chunk)
            while decoder.unused_data:  # multi-member gzip
                rest = decoder.unused_data
                decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
                data += decoder.decompress(rest)
            lines = (tail + data).split(b"\n")
            tail = lines.pop()
            for line in lines:
                if header is None:
                    header = line.decode().split(",")
                    continue
                parts = line.split(b",", 3)
                if int(parts[2]) > cutoff:
                    done = True
                    break
                if parts[1].startswith(b"BTC-"):
                    latest[parts[1]] = line
            if done:
                break
        response.close()
        if not latest:
            raise DataError(f"Tardis {date}: no BTC quotes")
        text = ",".join(header) + "\n" + b"\n".join(latest.values()).decode() + "\n"
        _write_atomic(path, text.encode())
    frame = pd.read_csv(path, usecols=["symbol", "type", "strike_price", "expiration", "bid_price",
                                       "ask_price", "underlying_price"])
    frame["expiry"] = pd.to_datetime(frame["expiration"], unit="us", utc=True)
    return frame.rename(columns={"strike_price": "strike", "bid_price": "bid", "ask_price": "ask"})


def btc_snapshot_available(date: str) -> bool:
    """Whether the Tardis quotes of ``date`` can be served: cached, or the download is not refused."""
    if _cache_path("tardis", date, ".csv").exists():
        return True
    day = pd.Timestamp(date)
    url = TARDIS_URL.format(y=day.year, m=f"{day.month:02d}")
    with requests.get(url, stream=True, timeout=120) as response:
        return response.status_code == 200


def btc_option_trades(instruments: list[str], end: str, hours: int = 24) -> pd.DataFrame:
    """Last traded price of each Deribit BTC option in the ``hours`` before ``end`` (UTC).

    Prices are in BTC and come from hourly candles; ``time`` is the end of the last candle with
    volume. Instruments that do not exist or did not trade are omitted.
    """
    path = _cache_path("deribit_trades", [sorted(instruments), end, hours], ".csv")
    if not path.exists():
        close = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)

        def one(instrument: str) -> dict | None:
            params = {"instrument_name": instrument, "resolution": "60",
                      "start_timestamp": close - hours * 3_600_000, "end_timestamp": close - 3_600_000}
            for attempt in range(8):
                response = _get(f"{DERIBIT_ROOT}/get_tradingview_chart_data", params)
                body = response.json()
                error = body.get("error")
                if not error:
                    break
                if error.get("code") != 10028:  # anything but the rate limit: no such instrument
                    if response.status_code != 400:
                        raise DataError(f"Deribit {instrument}: {error}")
                    return None
                time.sleep(2**attempt)
            else:
                raise DataError("Deribit rate limit")
            result = body["result"]
            traded = [(t, c) for t, c, v in zip(result.get("ticks", []), result.get("close", []),
                                                result.get("volume", [])) if v > 0]
            if not traded:
                return None
            tick, price = traded[-1]
            return {"instrument": instrument, "price": price, "time": tick + 3_600_000}

        with ThreadPoolExecutor(MAX_PARALLEL * 2) as pool:
            rows = [r for r in pool.map(one, instruments) if r]
        frame = pd.DataFrame(rows, columns=["instrument", "price", "time"])
        _write_atomic(path, frame.to_csv(index=False).encode())
    frame = pd.read_csv(path)
    frame["time"] = pd.to_datetime(frame["time"], unit="ms", utc=True)
    return frame
