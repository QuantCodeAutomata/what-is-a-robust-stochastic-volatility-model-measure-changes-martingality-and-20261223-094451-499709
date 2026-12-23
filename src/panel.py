"""Option surfaces of the calibration panel (Sections 7.1 and 7.4): expiry and strike
selection, forwards, removal of the American premium, quote screen and vega weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import data_loader as dl
from src import black, config
from src.american import early_exercise_premium, implied_spot_vol

SPOT_PROXY = {"SPX": ("SPY", 10.0), "GLD": ("GLD", 1.0), "TLT": ("TLT", 1.0)}
CONTRACT_ROOT = {"SPX": ("SPX", "O:SPXW"), "GLD": ("GLD", "O:GLD"), "TLT": ("TLT", "O:TLT")}
COLUMNS = ["asset", "date", "expiry", "ttm", "forward", "discount", "strike", "k", "is_call",
           "bid", "ask", "mid", "iv_bid", "iv_ask", "iv_mid", "weight"]


def surface_dates(asset: str) -> list[str]:
    """Valuation dates of the panel for one asset."""
    if asset == "BTC":
        return sorted(config.BTC_DATES)
    return sorted(set(config.PANEL_DATES) | set(config.SINGLE_SURFACES[asset]))


def target_expiries(expiries: list[pd.Timestamp], date: pd.Timestamp) -> list[pd.Timestamp]:
    """Listed expiry nearest each target maturity, without repetition (Section 7.1)."""
    days = np.array([(e - date).days for e in expiries])
    chosen: list[pd.Timestamp] = []
    for target in config.PANEL_EXPIRY_DAYS:
        eligible = [i for i in range(len(expiries)) if 5 <= days[i] <= 100 and expiries[i] not in chosen]
        if not eligible:
            continue
        chosen.append(expiries[min(eligible, key=lambda i: (abs(days[i] - target), days[i]))])
    return sorted(chosen)


def strike_subset(strikes: np.ndarray, forward: float) -> np.ndarray:
    """At most 25 evenly spaced strikes inside the moneyness window plus the nearest to the forward."""
    strikes = np.unique(strikes)
    inside = strikes[np.abs(np.log(strikes / forward)) <= config.MAX_LOG_MONEYNESS]
    if inside.size == 0:
        return inside
    picks = np.unique(np.round(np.linspace(0, inside.size - 1, min(config.MAX_STRIKES, inside.size))).astype(int))
    nearest = inside[np.argmin(np.abs(inside - forward))]
    return np.union1d(inside[picks], [nearest])


def zero_rate(date: str, ttm: float) -> float:
    """Continuously compounded rate of the last Treasury par curve before ``date``."""
    maturities, yields = dl.treasury_curve(date)
    return float(np.log1p(np.interp(ttm, maturities, yields)))


def screen(quotes: pd.DataFrame) -> pd.DataFrame:
    """Quote screen of Section 7.1 on forward-normalised out-of-the-money quotes and weights (59)."""
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])].copy()
    q = q[q["k"].abs() <= config.MAX_LOG_MONEYNESS]
    for side in ("bid", "ask", "mid"):
        price = q[side] if side != "mid" else 0.5 * (q["bid"] + q["ask"])
        q["mid" if side == "mid" else side] = price
        q[f"iv_{side}"] = black.implied_vol(price.to_numpy(), q["k"].to_numpy(), q["ttm"].to_numpy(),
                                            q["is_call"].to_numpy(bool))
    q = q.dropna(subset=["iv_bid", "iv_ask", "iv_mid"])
    q = q[q["iv_ask"] - q["iv_bid"] <= config.MAX_SPREAD_VOL]
    delta = black.forward_delta(q["k"].to_numpy(), q["ttm"].to_numpy(), q["iv_mid"].to_numpy(),
                                q["is_call"].to_numpy(bool))
    q = q[np.abs(delta) > config.MIN_DELTA]
    q = q.sort_values(["expiry", "strike"], ignore_index=True)
    vega = pd.Series(black.vega(q["k"].to_numpy(), q["ttm"].to_numpy(), q["iv_mid"].to_numpy()), index=q.index)
    q["weight"] = vega / vega.groupby(q["expiry"]).transform("sum") / q["expiry"].nunique()
    assert np.isclose(q["weight"].sum(), 1.0), "weights must sum to one"
    return q.reindex(columns=COLUMNS)


def _nbbo(contracts: pd.DataFrame, date: str) -> pd.DataFrame:
    quotes = dl.eod_quotes(contracts["ticker"].tolist(), date)
    return contracts.merge(quotes, on="ticker", how="inner")


def _listed(asset: str, date: str) -> tuple[pd.DataFrame, float]:
    """Contracts of the target expiries and a first estimate of spot from the reference asset."""
    proxy, scale = SPOT_PROXY[asset]
    start = str((pd.Timestamp(date) - pd.Timedelta(days=10)).date())
    spot = float(dl.daily_close(proxy, start, date, adjust_dividends=False).iloc[-1]) * scale
    underlying, prefix = CONTRACT_ROOT[asset]
    day = pd.Timestamp(date)
    contracts = dl.option_contracts(underlying, date, str((day + pd.Timedelta(days=5)).date()),
                                    str((day + pd.Timedelta(days=100)).date()), 0.83 * spot, 1.19 * spot)
    contracts = contracts[contracts["ticker"].str.match(prefix + r"\d{6}[CP]")].copy()
    contracts["expiry"] = pd.to_datetime(contracts["expiry"])
    chosen = target_expiries(sorted(contracts["expiry"].unique()), day)
    return contracts[contracts["expiry"].isin(chosen)], spot


def _american_forward(quotes: pd.DataFrame, ttm: float, rate: float, div_t: np.ndarray,
                      div_a: np.ndarray) -> float:
    """Median spot of the near-forward call/put pairs, carried to the expiry."""
    spots = []
    pairs = quotes.pivot_table(index="strike", columns="type", values="mid").dropna()
    for strike, row in pairs.iterrows():
        found = implied_spot_vol(float(strike), row["call"], row["put"], ttm, rate, div_t, div_a)
        if found is not None:
            spots.append(found[0])
    if not spots:
        raise dl.DataError("no call/put pair determines the forward")
    pv = float(np.sum(div_a * np.exp(-rate * div_t)))
    return (float(np.median(spots)) - pv) * float(np.exp(rate * ttm))


def _expiry_distributions(asset: str, date: str, expiry: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Cash distributions with ex-date in (date, expiry]; undeclared ones at the last declared amount."""
    if asset != "TLT":
        return np.empty(0), np.empty(0)
    day = pd.Timestamp(date)
    events = dl.dividends("TLT", str((day - pd.Timedelta(days=120)).date()), str((day + pd.Timedelta(days=130)).date()))
    declared = events[pd.to_datetime(events["declared"]) <= day]
    past = declared if len(declared) else events[pd.to_datetime(events["ex_date"]) <= day]
    last = float(past.sort_values("ex_date")["amount"].iloc[-1])
    due = events[(pd.to_datetime(events["ex_date"]) > day) & (pd.to_datetime(events["ex_date"]) <= expiry)]
    amounts = np.where(pd.to_datetime(due["declared"]) <= day, due["amount"], last)
    times = (pd.to_datetime(due["ex_date"]) - day).dt.days.to_numpy() / 365.0
    return times.astype(float), amounts.astype(float)


def equity_surface(asset: str, date: str) -> pd.DataFrame:
    """Screened surface of SPX (European) or GLD/TLT (American) options at the 16:00 quote."""
    contracts, spot = _listed(asset, date)
    frames = []
    for expiry, chain in contracts.groupby("expiry"):
        ttm = (expiry - pd.Timestamp(date)).days / 365.0
        rate = zero_rate(date, ttm)
        discount = float(np.exp(-rate * ttm))
        div_t, div_a = _expiry_distributions(asset, date, expiry)
        guess = (spot - float(np.sum(div_a))) / discount
        strikes = np.sort(chain["strike"].unique())
        near = strikes[np.argsort(np.abs(strikes - guess))[:12]]
        atm = _nbbo(chain[chain["strike"].isin(near)], date)
        atm = atm[(atm["bid"] > 0) & (atm["ask"] >= atm["bid"])].assign(mid=lambda f: 0.5 * (f["bid"] + f["ask"]))
        pairs = atm.pivot_table(index="strike", columns="type", values="mid").dropna()
        if pairs.empty:
            continue
        gap = pairs["call"] - pairs["put"]
        closest = gap.abs().idxmin()
        forward = float(closest + gap[closest] / discount)
        band = atm[(np.abs(atm["strike"] / forward - 1) <= config.DEAMERICAN_BAND)]
        if asset == "SPX":
            parity = band.pivot_table(index="strike", columns="type", values="mid").dropna()
            forward = float(np.median(parity.index + (parity["call"] - parity["put"]) / discount))
        else:
            forward = _american_forward(band, ttm, rate, div_t, div_a)
        chosen = strike_subset(strikes, forward)
        otm = chain[chain["strike"].isin(chosen)]
        otm = otm[((otm["type"] == "call") & (otm["strike"] >= forward))
                  | ((otm["type"] == "put") & (otm["strike"] < forward))]
        quotes = _nbbo(otm, date)
        quotes = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])].copy()
        if asset != "SPX":
            model_spot = forward * discount + float(np.sum(div_a * np.exp(-rate * div_t)))
            premium = [early_exercise_premium(model_spot, row.strike, 0.5 * (row.bid + row.ask), ttm, rate,
                                              row.type == "call", div_t, div_a) for row in quotes.itertuples()]
            quotes["premium"] = np.array(premium, dtype=float)
            quotes = quotes.dropna(subset=["premium"])
            quotes[["bid", "ask"]] = quotes[["bid", "ask"]].sub(quotes["premium"], axis=0)
        scale = discount * forward
        frames.append(pd.DataFrame({
            "asset": asset, "date": date, "expiry": str(expiry.date()), "ttm": ttm, "forward": forward,
            "discount": discount, "strike": quotes["strike"], "k": np.log(quotes["strike"] / forward),
            "is_call": quotes["type"] == "call", "bid": quotes["bid"] / scale, "ask": quotes["ask"] / scale}))
    return screen(pd.concat(frames, ignore_index=True))


def btc_surface(date: str) -> pd.DataFrame:
    """Screened BTC inverse-option surface at 08:00 UTC; prices are already in forward units."""
    chain = dl.btc_option_snapshot(date)
    day = pd.Timestamp(f"{date} 08:00", tz="UTC")
    chosen = target_expiries(sorted(chain["expiry"].unique()), day)
    frames = []
    for expiry in chosen:
        rows = chain[chain["expiry"] == expiry]
        forward = float(rows["underlying_price"].median())
        strikes = strike_subset(rows["strike"].to_numpy(float), forward)
        rows = rows[rows["strike"].isin(strikes)]
        rows = rows[((rows["type"] == "call") & (rows["strike"] >= forward))
                    | ((rows["type"] == "put") & (rows["strike"] < forward))]
        frames.append(pd.DataFrame({
            "asset": "BTC", "date": date, "expiry": str(expiry.date()),
            "ttm": (expiry - day).total_seconds() / (365.0 * 86400.0), "forward": forward, "discount": 1.0,
            "strike": rows["strike"], "k": np.log(rows["strike"] / forward), "is_call": rows["type"] == "call",
            "bid": rows["bid"].fillna(0.0), "ask": rows["ask"].fillna(0.0)}))
    return screen(pd.concat(frames, ignore_index=True))


def load_surface(asset: str, date: str) -> pd.DataFrame:
    """Screened surface, cached outside the repository."""
    path = dl.CACHE_DIR / "surfaces" / f"{asset}_{date}.csv"
    if not path.exists():
        frame = btc_surface(date) if asset == "BTC" else equity_surface(asset, date)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").rename(path)
    return pd.read_csv(path)


def all_surfaces() -> list[tuple[str, str]]:
    """(asset, date) of the 38 panel surfaces."""
    return [(asset, date) for asset in config.ASSETS for date in surface_dates(asset)]
