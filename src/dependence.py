"""Observed leverage signs (Section 7.2, equation (58)).

Exponentially weighted regression of the daily change of a volatility index on the log return,
its Newey-West band, and the sign of the 25-delta risk reversal (call less put implied
volatility) of listed options.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from data import data_loader as dl
from src import black, config, panel
from src.american import early_exercise_premium


# ---------------------------------------------------------------------------
# Regression of equation (58)
# ---------------------------------------------------------------------------
def span_decay(span: int) -> float:
    """Weight decay delta = 1 - 2/(span + 1) of an exponential span."""
    return 1.0 - 2.0 / (span + 1.0)


def weighted_fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Coefficients (a, beta) minimising sum w (y - a - beta x)^2."""
    design = np.column_stack((np.ones_like(x), x))
    weighted = design * weights[:, None]
    return np.linalg.solve(weighted.T @ design, weighted.T @ y)


def newey_west_cov(x: np.ndarray, y: np.ndarray, weights: np.ndarray, coef: np.ndarray,
                   lags: int = config.NW_LAGS) -> np.ndarray:
    """Weighted Newey-West covariance of (a, beta).

    The paper does not print the formula; the form used here is the sandwich V = H^-1 Omega H^-1
    with H = sum w z z', scores g_s = w_s z_s e_s, z = (1, x), and the Bartlett-weighted sum
    Omega = sum g g' + sum_{l=1..lags} (1 - l/(lags+1)) (Gamma_l + Gamma_l'),
    Gamma_l = sum g_s g_{s-l}', without a small-sample correction.
    """
    design = np.column_stack((np.ones_like(x), x))
    bread = np.linalg.inv((design * weights[:, None]).T @ design)
    scores = design * (weights * (y - design @ coef))[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, len(x) - 1) + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        meat += (1.0 - lag / (lags + 1.0)) * (gamma + gamma.T)
    return bread @ meat @ bread


def rolling_leverage(ret: pd.Series, change: pd.Series, span: int) -> pd.DataFrame:
    """Coefficient beta_t of equation (58) with its pointwise 95% band.

    The window ending at t holds the last ``SPAN_WINDOWS * span`` observations, or all of them
    while fewer exist; dates with fewer than ``MIN_WINDOW_SPANS * span`` observations are omitted.
    Columns: ``beta``, ``lower``, ``upper``, ``nobs``.
    """
    if not ret.index.equals(change.index):
        raise ValueError("returns and index changes must share their dates")
    x, y = ret.to_numpy(float), change.to_numpy(float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("non-finite observations")
    length = config.SPAN_WINDOWS * span
    first = int(config.MIN_WINDOW_SPANS * span) - 1
    weights = span_decay(span) ** np.arange(length - 1, -1, -1)
    rows = []
    for end in range(first + 1, len(x) + 1):
        start = max(0, end - length)
        xw, yw, w = x[start:end], y[start:end], weights[length - (end - start):]
        coef = weighted_fit(xw, yw, w)
        half = config.BAND_Z * np.sqrt(newey_west_cov(xw, yw, w, coef)[1, 1])
        rows.append((coef[1], coef[1] - half, coef[1] + half, end - start))
    return pd.DataFrame(rows, columns=["beta", "lower", "upper", "nobs"], index=ret.index[first:])


# ---------------------------------------------------------------------------
# Sign of the option skew
# ---------------------------------------------------------------------------
def delta_quotes(strikes: np.ndarray, values: np.ndarray, forward: float, ttm: float,
                 is_call: bool) -> pd.DataFrame:
    """Implied volatility and absolute forward delta of forward-unit prices of one option type.

    ``values`` are European prices divided by discount times forward; rows without an implied
    volatility are dropped. Columns: ``strike``, ``k``, ``iv``, ``delta``.
    """
    strikes = np.asarray(strikes, float)
    k = np.log(strikes / forward)
    iv = black.implied_vol(np.asarray(values, float), k, ttm, is_call)
    delta = np.abs(black.forward_delta(k, ttm, np.nan_to_num(iv, nan=1.0), is_call))
    frame = pd.DataFrame({"strike": strikes, "k": k, "iv": iv, "delta": delta})
    return frame.dropna(subset=["iv"])


def nearest_delta(quotes: pd.DataFrame, tolerance: float = config.SKEW_DELTA_TOL
                  ) -> tuple[float, float] | None:
    """(implied volatility, delta) of the quote closest to ``SKEW_DELTA``.

    None when no quote lies within ``tolerance`` of the target.
    """
    if quotes.empty:
        return None
    distance = (quotes["delta"] - config.SKEW_DELTA).abs()
    if distance.min() > tolerance:
        return None
    row = quotes.loc[distance.idxmin()]
    return float(row["iv"]), float(row["delta"])


def skew_sign(skews: list[float | None]) -> bool | None:
    """True when call IV exceeds put IV at all four expiries; None if any expiry is missing."""
    if len(skews) != len(config.SKEW_EXPIRY_DAYS) or any(s is None or not np.isfinite(s) for s in skews):
        return None
    return bool(all(s > 0 for s in skews))


def expiry_skew(call: pd.DataFrame, put: pd.DataFrame) -> float | None:
    """Call less put implied volatility at the quotes closest to the target delta."""
    chosen_call, chosen_put = nearest_delta(call), nearest_delta(put)
    if chosen_call is None or chosen_put is None:
        return None
    return chosen_call[0] - chosen_put[0]


# ---------------------------------------------------------------------------
# Month-end option skews of listed equity and ETF options
# ---------------------------------------------------------------------------
def _closing_prices(tickers: list[str], date: str) -> pd.DataFrame:
    """Daily closes requested one batch at a time, so that every answered batch stays cached
    while a rate limit of the service is waited out."""
    frames = []
    for start in range(0, len(tickers), dl.BATCH_SIZE):
        for attempt in range(config.SKEW_RETRIES):
            try:
                frames.append(dl.option_closes(tickers[start:start + dl.BATCH_SIZE], date))
                break
            except dl.DataError as error:
                if "HTTP 429" not in str(error) or attempt == config.SKEW_RETRIES - 1:
                    raise
                time.sleep(config.SKEW_RETRY_SECONDS)
    if not frames:
        return pd.DataFrame(columns=["ticker", "close"])
    return pd.concat(frames, ignore_index=True)


def _priced(contracts: pd.DataFrame, date: str, source: str) -> pd.DataFrame:
    """Contracts with a price on ``date``: NBBO midpoint or daily closing price."""
    tickers = contracts["ticker"].tolist()
    if source == "nbbo":
        quotes = dl.eod_quotes(tickers, date)
        quotes = quotes[(quotes["bid"] > 0) & (quotes["ask"] >= quotes["bid"])]
        quotes = quotes.assign(mid=0.5 * (quotes["bid"] + quotes["ask"]))
    else:
        quotes = _closing_prices(sorted(tickers), date).rename(columns={"close": "mid"})
        quotes = quotes[quotes["mid"] > 0]
    return contracts.merge(quotes[["ticker", "mid"]], on="ticker", how="inner")


def _listed_chain(asset: str, date: str, spot: float, vol: float) -> pd.DataFrame:
    """Contracts of the expiries within 5 to 100 days that have a usable strike grid."""
    day = pd.Timestamp(date)
    underlying, prefix = panel.CONTRACT_ROOT[asset]
    band = config.SKEW_STRIKE_WIDTH * vol * np.sqrt(100.0 / 365.0) + config.SKEW_STRIKE_MARGIN
    contracts = dl.option_contracts(underlying, date, str((day + pd.Timedelta(days=5)).date()),
                                    str((day + pd.Timedelta(days=100)).date()),
                                    spot * np.exp(-band), spot * np.exp(band))
    # SPX: weekly (PM-settled) and monthly roots; the weekly wins on a shared expiry and strike.
    pattern = r"O:SPXW?\d{6}[CP]" if asset == "SPX" else prefix + r"\d{6}[CP]"
    contracts = contracts[contracts["ticker"].str.match(pattern)].copy()
    contracts = contracts.sort_values("ticker", key=lambda t: ~t.str.startswith("O:SPXW"), kind="stable")
    contracts = contracts.drop_duplicates(["expiry", "strike", "type"])
    contracts["expiry"] = pd.to_datetime(contracts["expiry"])
    # An expiry with a handful of listed strikes cannot bracket the 25-delta points.
    near = contracts[np.abs(contracts["strike"] / spot - 1.0) <= config.SKEW_NEAR_BAND]
    counts = near.groupby("expiry")["strike"].nunique()
    usable = counts[counts >= config.SKEW_MIN_STRIKES].index
    return contracts[contracts["expiry"].isin(usable)].reset_index(drop=True)


def _parity_contracts(asset: str, chain: pd.DataFrame, guess: float, count: int) -> pd.DataFrame:
    """Calls and puts of the listed strikes nearest the first forward estimate."""
    strikes = np.sort(chain["strike"].unique())
    if asset == "SPX":
        strikes = strikes[np.isclose(strikes % 25.0, 0.0)]
    near = strikes[np.argsort(np.abs(strikes - guess))[:count]]
    return chain[chain["strike"].isin(near)]


def _forward(asset: str, quotes: pd.DataFrame, guess: float, ttm: float, rate: float,
             div_t: np.ndarray, div_a: np.ndarray) -> float | None:
    """Forward from put-call parity of near-the-money pairs, American premium removed for ETFs."""
    pairs = quotes.pivot_table(index="strike", columns="type", values="mid").dropna()
    if pairs.empty or not {"call", "put"} <= set(pairs.columns):
        return None
    discount = float(np.exp(-rate * ttm))
    gap = pairs["call"] - pairs["put"]
    closest = gap.abs().idxmin()
    first = float(closest + gap[closest] / discount)
    near = pairs[np.abs(pairs.index / first - 1.0) <= config.DEAMERICAN_BAND]
    if near.empty:
        near = pairs.loc[[closest]]
    if asset == "SPX":
        forward = float(np.median(near.index + (near["call"] - near["put"]) / discount))
    else:
        try:
            forward = panel._american_forward(quotes[quotes["strike"].isin(near.index)], ttm, rate,
                                              div_t, div_a)
        except dl.DataError:
            return None
    return forward if abs(forward / guess - 1.0) <= config.SKEW_FORWARD_TOL else None


class _Side:
    """Search for the out-of-the-money strike of one expiry and type closest to the target delta."""

    def __init__(self, asset: str, chain: pd.DataFrame, is_call: bool, market: dict) -> None:
        self.asset, self.is_call, self.market = asset, is_call, market
        sign = 1.0 if is_call else -1.0
        side = chain[chain["type"] == ("call" if is_call else "put")]
        distance = sign * np.log(side["strike"] / market["forward"])
        total = market["vol"] * np.sqrt(market["ttm"])
        side = side.assign(distance=distance / total)
        self.listed = side[(side["distance"] >= 0) & (side["distance"] <= 3.5)].sort_values("distance")
        self.requested: set[str] = set()
        self.quotes = delta_quotes(np.empty(0), np.empty(0), market["forward"], market["ttm"], is_call)
        self.distance: dict[float, float] = dict(zip(self.listed["strike"], self.listed["distance"]))

    def _spread(self, frame: pd.DataFrame, count: int) -> pd.DataFrame:
        picks = np.unique(np.round(np.linspace(0, len(frame) - 1, min(count, len(frame)))).astype(int))
        return frame.iloc[picks]

    def first_batch(self, count: int) -> pd.DataFrame:
        """Strikes spread over the range that contains the target delta."""
        low, high = config.SKEW_SEARCH_RANGE
        window = self.listed[(self.listed["distance"] >= low) & (self.listed["distance"] <= high)]
        if len(window) < 4:
            window = self.listed.iloc[np.argsort(np.abs(self.listed["distance"] - 0.674).to_numpy())[:6]]
            window = window.sort_values("distance")
        if self.asset == "SPX":
            coarse = window[np.isclose(window["strike"] % 25.0, 0.0)]
            window = coarse if len(coarse) >= 6 else window
        return self._spread(window, count)

    def second_batch(self, count: int) -> pd.DataFrame:
        """Listed strikes between the priced strikes that bracket the target delta."""
        fresh = self.listed[~self.listed["ticker"].isin(self.requested)]
        if self.quotes.empty:
            return self._spread(fresh, count)
        place = self.quotes["strike"].map(self.distance)
        inner = place[self.quotes["delta"] > config.SKEW_DELTA]
        outer = place[self.quotes["delta"] <= config.SKEW_DELTA]
        low = inner.max() if len(inner) else 0.0
        high = outer[outer > low].min() if (outer > low).any() else 3.5
        between = fresh[(fresh["distance"] > low) & (fresh["distance"] < high)]
        if between.empty:
            return between
        best = place.loc[(self.quotes["delta"] - config.SKEW_DELTA).abs().idxmin()]
        order = np.argsort(np.abs(between["distance"] - best).to_numpy())[:count]
        return between.iloc[order]

    def add(self, priced: pd.DataFrame, requested: pd.DataFrame) -> None:
        """Turn the prices of a requested batch into implied volatilities and deltas."""
        self.requested |= set(requested["ticker"])
        rows = priced[priced["ticker"].isin(requested["ticker"])]
        if rows.empty:
            return
        m = self.market
        mid = rows["mid"].to_numpy(float)
        if self.asset != "SPX":
            model_spot = m["forward"] * m["discount"] + float(np.sum(m["div_a"] * np.exp(-m["rate"] * m["div_t"])))
            premium = np.array([early_exercise_premium(model_spot, strike, price, m["ttm"], m["rate"],
                                                       self.is_call, m["div_t"], m["div_a"])
                                for strike, price in zip(rows["strike"], mid)], dtype=float)
            mid = mid - premium
        new = delta_quotes(rows["strike"].to_numpy(float), mid / (m["discount"] * m["forward"]),
                           m["forward"], m["ttm"], self.is_call)
        self.quotes = new if self.quotes.empty else pd.concat([self.quotes, new], ignore_index=True)


def _side_record(sides: dict[str, _Side]) -> dict:
    """Implied volatilities and deltas of the chosen call and put of one expiry."""
    record = {}
    for name, side in sides.items():
        chosen = nearest_delta(side.quotes)
        record[f"{name}_iv"], record[f"{name}_delta"] = chosen if chosen else (None, None)
    return record


def _expiry_entries(asset: str, date: str, level: float, vol: float, chain: pd.DataFrame,
                    chosen: list[pd.Timestamp]) -> list[dict]:
    """Forward, call and put implied volatilities of the chosen expiries, priced in three passes."""
    source = "nbbo" if date >= config.QUOTES_FROM else "close"
    first, second, parity = config.SKEW_STRIKES[source]
    markets = []
    for expiry in chosen:
        ttm = (expiry - pd.Timestamp(date)).days / 365.0
        rate = panel.zero_rate(date, ttm)
        div_t, div_a = panel._expiry_distributions(asset, date, expiry)
        discount = float(np.exp(-rate * ttm))
        guess = (level - float(np.sum(div_a))) / discount
        markets.append({"expiry": expiry, "chain": chain[chain["expiry"] == expiry], "ttm": ttm, "rate": rate,
                        "div_t": div_t, "div_a": div_a, "discount": discount, "guess": guess, "vol": vol})
    near = pd.concat([_parity_contracts(asset, m["chain"], m["guess"], parity) for m in markets])
    near = _priced(near, date, source)
    sides: dict[pd.Timestamp, dict[str, _Side]] = {}
    for m in markets:
        m["forward"] = _forward(asset, near[near["expiry"] == m["expiry"]], m["guess"], m["ttm"],
                                m["rate"], m["div_t"], m["div_a"])
        if m["forward"] is not None:
            sides[m["expiry"]] = {"call": _Side(asset, m["chain"], True, m),
                                  "put": _Side(asset, m["chain"], False, m)}
    searches = [side for pair in sides.values() for side in pair.values()]
    for step, count in (("first_batch", first), ("second_batch", second)):
        batches = [getattr(side, step)(count) for side in searches]
        if not any(len(batch) for batch in batches):
            continue
        priced = _priced(pd.concat(batches), date, source)
        for side, batch in zip(searches, batches):
            side.add(priced, batch)
    entries = []
    for m in markets:
        entry = {"expiry": str(m["expiry"].date()), "forward": m["forward"],
                 "call_iv": None, "put_iv": None}
        if m["forward"] is not None:
            entry |= _side_record(sides[m["expiry"]])
        entries.append(entry)
    return entries


def _complete(entry: dict) -> bool:
    return entry["call_iv"] is not None and entry["put_iv"] is not None


def _with_substitutes(chosen: list[pd.Timestamp], listed: list[pd.Timestamp], day: pd.Timestamp,
                      build: Callable[[list[pd.Timestamp]], list[dict]]) -> list[dict]:
    """Records of the chosen expiries; one without a usable call and put (no price near 25 delta)
    is replaced by the nearest other expiry within ``SKEW_SUBSTITUTE_DAYS``, if that one has both."""
    entries = build(chosen)
    used, substitutes = set(chosen), {}
    for position, entry in enumerate(entries):
        if _complete(entry):
            continue
        near = [e for e in listed if e not in used and 5 <= (e - day).days <= 100
                and abs((e - chosen[position]).days) <= config.SKEW_SUBSTITUTE_DAYS]
        if near:
            substitutes[position] = min(near, key=lambda e: abs((e - chosen[position]).days))
            used.add(substitutes[position])
    if substitutes:
        for position, entry in zip(substitutes, build(list(substitutes.values()))):
            if _complete(entry):
                entries[position] = entry | {"substituted": True}
    return entries


def equity_month_skew(asset: str, date: str, spot: float, vol: float) -> dict:
    """Call and put implied volatilities at 25 delta for the four expiries of one month-end.

    ``spot`` is the unadjusted close of the proxy of the underlying and ``vol`` the volatility
    index, used only to size the strike search.
    """
    day = pd.Timestamp(date)
    level = spot * panel.SPOT_PROXY[asset][1]
    chain = _listed_chain(asset, date, level, vol)
    listed = sorted(chain["expiry"].unique())
    chosen = panel.target_expiries(listed, day)
    record = {"asset": asset, "date": date, "source": "nbbo" if date >= config.QUOTES_FROM else "close",
              "expiries": []}
    if not chosen:
        return record
    record["expiries"] = _with_substitutes(
        chosen, listed, day, lambda expiries: _expiry_entries(asset, date, level, vol, chain, expiries))
    return record


# ---------------------------------------------------------------------------
# Month-end option skews of BTC (Deribit inverse options)
# ---------------------------------------------------------------------------
def btc_month_skew(date: str) -> dict:
    """Skew record from the 08:00 UTC Deribit quotes of the first day of a month."""
    chain = dl.btc_option_snapshot(date)
    day = pd.Timestamp(f"{date} 08:00", tz="UTC")
    record = {"asset": "BTC", "date": date, "source": "deribit", "expiries": []}
    for expiry in panel.target_expiries(sorted(chain["expiry"].unique()), day):
        rows = chain[chain["expiry"] == expiry]
        forward = float(rows["underlying_price"].median())
        ttm = (expiry - day).total_seconds() / (365.0 * 86400.0)
        rows = rows[(rows["bid"] > 0) & (rows["ask"] >= rows["bid"])]
        entry = {"expiry": str(expiry.date()), "forward": forward}
        for name, is_call in (("call", True), ("put", False)):
            side = rows[(rows["type"] == name)
                        & ((rows["strike"] >= forward) if is_call else (rows["strike"] <= forward))]
            # inverse-option prices in BTC are already in units of the forward
            quotes = delta_quotes(side["strike"].to_numpy(float), 0.5 * (side["bid"] + side["ask"]).to_numpy(),
                                  forward, ttm, is_call)
            chosen = nearest_delta(quotes)
            entry[f"{name}_iv"], entry[f"{name}_delta"] = chosen if chosen else (None, None)
        record["expiries"].append(entry)
    return record


def _btc_instruments(expiries: list[pd.Timestamp], strikes: list[np.ndarray]) -> dict:
    """Deribit instrument names mapped to (expiry, strike, is_call)."""
    names = {}
    for expiry, grid in zip(expiries, strikes):
        stem = f"BTC-{expiry.day}{expiry.strftime('%b%y').upper()}"
        for strike in grid:
            for kind in "CP":
                names[f"{stem}-{int(strike)}-{kind}"] = (expiry, float(strike), kind == "C")
    return names


def _btc_traded(names: dict, date: str, hourly: pd.Series) -> pd.DataFrame:
    """Traded prices of the instruments with the bitcoin price of the hour of each trade."""
    trades = dl.btc_option_trades(list(names), f"{date} 08:00", config.BTC_TRADE_HOURS)
    fields = pd.DataFrame([names[i] for i in trades["instrument"]], columns=["expiry", "strike", "is_call"])
    out = pd.concat([trades.reset_index(drop=True), fields], axis=1)
    out["spot"] = hourly.reindex(pd.DatetimeIndex(out["time"]), method="ffill").to_numpy()
    return out


def btc_trade_skew(date: str, vol: float, hourly: pd.Series) -> dict:
    """Skew record from the last trades before 08:00 UTC of the first day of a month, used where
    no quote file is available.

    The forward of an expiry is the hourly bitcoin price times the basis implied by put-call
    parity (inverse options: C - P = 1 - K/F in BTC); each trade is inverted at the forward and
    maturity of its own hour. ``vol`` (DVOL) only sizes the strike search.
    """
    day = pd.Timestamp(f"{date} 08:00", tz="UTC")
    spot = float(hourly.asof(day))
    step = 1000.0 if spot >= 30_000 else 500.0
    probe = np.unique(np.concatenate([np.round(spot / s) * s + s * np.arange(-1, 2)
                                      for s in (step, 2000.0, 5000.0)]))
    fridays = list(pd.date_range(day + pd.Timedelta(days=5), day + pd.Timedelta(days=100), freq="W-FRI"))
    atm = _btc_traded(_btc_instruments(fridays, [probe] * len(fridays)), date, hourly)
    basis = {}
    for expiry, rows in atm.groupby("expiry"):
        pairs = rows.pivot_table(index="strike", columns="is_call", values=["price", "spot"]).dropna()
        if pairs.empty or pairs.shape[1] != 4:
            continue
        forward = pairs.index.to_numpy() / (1.0 - (pairs["price", True] - pairs["price", False]))
        basis[expiry] = float(np.median(forward / pairs["spot"].mean(axis=1)))

    def build(expiries: list[pd.Timestamp]) -> list[dict]:
        grids = []
        for expiry in expiries:
            width = 3.0 * vol * np.sqrt((expiry - day).days / 365.0)
            forward = spot * basis[expiry]
            grid = np.arange(np.ceil(forward * np.exp(-width) / step), forward * np.exp(width) / step) * step
            picks = np.unique(np.round(np.linspace(0, len(grid) - 1, min(config.BTC_TRADE_STRIKES, len(grid)))))
            grids.append(grid[picks.astype(int)])
        trades = _btc_traded(_btc_instruments(expiries, grids), date, hourly)
        entries = []
        for expiry in expiries:
            entry = {"expiry": str(expiry.date()), "forward": spot * basis[expiry]}
            for name, is_call in (("call", True), ("put", False)):
                rows = trades[(trades["expiry"] == expiry) & (trades["is_call"] == is_call)]
                strikes = rows["strike"].to_numpy(float)
                forward = (rows["spot"] * basis[expiry]).to_numpy(float)
                ttm = (expiry - pd.DatetimeIndex(rows["time"])).total_seconds().to_numpy() / (365.0 * 86400.0)
                otm = strikes >= forward if is_call else strikes <= forward
                quotes = delta_quotes(strikes[otm], rows["price"].to_numpy(float)[otm], forward[otm],
                                      ttm[otm], is_call)
                chosen = nearest_delta(quotes)
                entry[f"{name}_iv"], entry[f"{name}_delta"] = chosen if chosen else (None, None)
            entries.append(entry)
        return entries

    record = {"asset": "BTC", "date": date, "source": "deribit_trades", "expiries": []}
    listed = sorted(basis)
    chosen = panel.target_expiries(listed, day)
    if chosen:
        record["expiries"] = _with_substitutes(chosen, listed, day, build)
    return record


def skew_path(asset: str, date: str) -> Path:
    """Cache file of one month-end record, outside the repository."""
    return dl.CACHE_DIR / "skew" / f"{asset}_{date}.json"


def save_skew(record: dict) -> None:
    """Atomically write a month-end record to the cache."""
    path = skew_path(record["asset"], record["date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)


def record_skews(record: dict) -> list[float | None]:
    """Call less put implied volatility of every expiry of a record."""
    return [None if e.get("call_iv") is None or e.get("put_iv") is None else e["call_iv"] - e["put_iv"]
            for e in record["expiries"]]
