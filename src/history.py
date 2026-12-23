"""Daily histories of returns, realised variance and volatility index (Section 7.3, Appendix D)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from data import data_loader
from src import config


def equity_history(asset: str, end: str) -> pd.DataFrame:
    """Sessions of an equity-type asset from its sample start through ``end``.

    Columns: ``ret`` (log return of the dividend-adjusted close), ``rv`` (five-minute realised
    variance of the session, NaN when unavailable), ``iv`` (volatility index, decimal).
    """
    start = config.FILTER_SAMPLES[asset][0]
    ticker = config.PRICE_TICKERS[asset]
    lead = str((pd.Timestamp(start) - pd.Timedelta(days=10)).date())
    close = data_loader.daily_close(ticker, lead, end)
    ret = np.log(close).diff()
    rv = data_loader.realised_variance(ticker, start, end)
    iv = data_loader.yahoo_vol_index(config.VOL_INDEX[asset], start, end)
    frame = pd.DataFrame({"ret": ret, "rv": rv.reindex(close.index), "iv": iv.reindex(close.index)})
    return frame.loc[start:end].dropna(subset=["ret"])


def btc_history(end: str) -> pd.DataFrame:
    """Daily 08:00 UTC observations of bitcoin: index return, hourly realised variance, DVOL."""
    start = config.FILTER_SAMPLES["BTC"][0]
    lead = str((pd.Timestamp(start) - pd.Timedelta(days=3)).date())
    hourly = data_loader.btc_hourly(lead, end)
    hourly_ret = np.log(hourly).diff()
    # A return ending at time s belongs to the session that ends at the next 08:00 UTC.
    session = (hourly_ret.index - pd.Timedelta(hours=8)).ceil("D")
    squared = (hourly_ret**2).groupby(session)
    rv = squared.sum()[squared.size() >= 20]
    at_eight = hourly[(hourly.index.hour == 8) & (hourly.index.minute == 0)]
    close = pd.Series(at_eight.to_numpy(), index=at_eight.index.normalize())
    dvol = data_loader.dvol(start, end, "3600")
    # The hourly candle that starts at 07:00 closes at 08:00 UTC.
    seven = dvol[dvol.index.hour == 7]
    iv = pd.Series(seven.to_numpy(), index=seven.index.normalize())
    frame = pd.DataFrame({"ret": np.log(close).diff(), "rv": rv.reindex(close.index),
                          "iv": iv.reindex(close.index)})
    frame.index = frame.index.tz_localize(None)
    frame.index.name = "date"
    return frame.loc[start:end].dropna(subset=["ret"])


@lru_cache(maxsize=None)
def full_history(asset: str, end: str) -> pd.DataFrame:
    """History of ``asset`` from its sample start through ``end`` (inclusive)."""
    if asset not in config.ASSETS:
        raise ValueError(f"unknown asset {asset!r}")
    frame = btc_history(end) if asset == "BTC" else equity_history(asset, end)
    if frame.empty or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{asset}: empty or unordered history")
    return frame


def sample_before(asset: str, surface_date: str) -> pd.DataFrame:
    """Observations strictly before ``surface_date`` (the close preceding the surface)."""
    end = config.HISTORY_END[asset]
    frame = full_history(asset, end)
    out = frame[frame.index < pd.Timestamp(surface_date)]
    if len(out) <= config.FILTER_WARMUP:
        raise ValueError(f"{asset} {surface_date}: only {len(out)} observations")
    return out


def filter_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Demeaned returns, log realised variance and log index of an estimation sample."""
    ret = frame["ret"].to_numpy(float)
    rv = frame["rv"].to_numpy(float)
    iv = frame["iv"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        return ret - ret.mean(), np.log(rv), np.log(iv)
