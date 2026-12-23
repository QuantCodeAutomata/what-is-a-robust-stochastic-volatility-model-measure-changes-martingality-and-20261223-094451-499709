"""Experiment 5: observed leverage signs (Section 7.2, equation (58), Figure 1).

``python -m exp.exp5`` downloads the month-end option skews that are not cached yet and writes
the sign counts, the daily band coverage and Figure 1. ``--collect ASSET ...`` only downloads;
``--cached-only`` only reports. Date-indexed series stay outside the repository.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import requests

from data import data_loader as dl
from src import config, dependence, history, panel

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

RESULTS = Path("results")
TITLES = {"SPX": "VIX on S&P 500 (SPY)", "GLD": "GVZ on GLD", "TLT": "VXTLT on TLT", "BTC": "DVOL on BTC"}
# Alternative samples of the daily coverage.
SENSITIVITIES = {"TLT": "index history from launch", "BTC": "08:00 UTC closes"}
COUNT_FIELDS = ("months", "beta_positive", "skew_positive", "both_positive", "both_band_above_zero")


def observations(asset: str, sensitivity: bool = False) -> pd.DataFrame:
    """Log returns ``ret`` and index changes ``change`` between consecutive common closes.

    Figure 1 uses the full volatility-index histories and dates DVOL by the start of its daily
    candle (00:00 UTC). ``sensitivity`` selects the alternative sample of ``SENSITIVITIES``: VXTLT
    from its launch only, or bitcoin and DVOL closed at 08:00 UTC.
    """
    if asset == "BTC" and not sensitivity:
        first = config.DVOL_START
        lead = str((pd.Timestamp(first) - pd.Timedelta(days=1)).date())
        bars, _ = dl.load_ohlcv([config.PRICE_TICKERS[asset]], lead, config.OBS_END)
        days = bars["timestamp"].dt.tz_localize(None).dt.normalize()
        log_price = pd.Series(np.log(bars["close"].to_numpy(float)), index=days)
        index = dl.dvol(first, config.OBS_END)
        index.index = index.index.tz_localize(None).normalize()
    elif asset == "BTC":
        daily = history.btc_history(config.OBS_END)
        log_price, index = daily["ret"].cumsum(), daily["iv"]
    else:
        log_price = np.log(dl.daily_close(config.PRICE_TICKERS[asset], config.OBS_START, config.OBS_END))
        index = dl.yahoo_vol_index(config.VOL_INDEX[asset], config.OBS_START, config.OBS_END)
        if sensitivity:
            index = index[index.index >= pd.Timestamp(config.VXTLT_LAUNCH)]
    levels = pd.concat({"ret": log_price, "change": index}, axis=1, join="inner").dropna().sort_index()
    return levels.diff().dropna()


def proxy_closes(asset: str) -> pd.Series:
    """Unadjusted closes of the proxy of the underlying over the skew months."""
    start = str((pd.Timestamp(config.SKEW_START[asset]) - pd.Timedelta(days=10)).date())
    return dl.daily_close(panel.SPOT_PROXY[asset][0], start, config.OBS_END, adjust_dividends=False)


def month_ends(asset: str) -> list[str]:
    """Valuation dates of the skew: last session of each complete month.

    For BTC it is 08:00 UTC of the first day of the following month, the day of the free Deribit
    quote files; where a file cannot be downloaded, the last trades before that time are used.
    """
    first, last = pd.Timestamp(config.SKEW_START[asset]), pd.Timestamp(config.SKEW_END[asset])
    if asset == "BTC":
        days = pd.date_range(first, last, freq="ME") + pd.Timedelta(days=1)
    else:
        sessions = proxy_closes(asset).index.to_series()
        days = sessions[(sessions >= first) & (sessions <= last)].resample("ME").max().dropna()
        days = [d for d in days if pd.offsets.BMonthEnd().rollforward(d) <= last]
    return [str(d.date()) for d in days]


def _log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def collect(asset: str) -> None:
    """Download and cache the skew record of every month-end that is not cached."""
    missing = [d for d in month_ends(asset) if not dependence.skew_path(asset, d).exists()]
    _log(f"{asset}: {len(missing)} month-ends to download")
    if not missing:
        return
    if asset == "BTC":
        index = dl.dvol(config.DVOL_START, config.OBS_END)
        hourly = dl.btc_hourly(config.SKEW_START["BTC"],
                               str((pd.Timestamp(config.SKEW_END["BTC"]) + pd.Timedelta(days=2)).date()))

        def build(date: str) -> dict:
            if dl.btc_snapshot_available(date):
                return dependence.btc_month_skew(date)
            # last daily DVOL candle closed before the valuation time
            vol = float(index.asof(pd.Timestamp(date, tz="UTC") - pd.Timedelta(days=1)))
            return dependence.btc_trade_skew(date, vol, hourly)

        threads = 1
    else:
        closes = proxy_closes(asset)
        index = dl.yahoo_vol_index(config.VOL_INDEX[asset], config.OBS_START, config.OBS_END)

        def build(date: str) -> dict:
            day = pd.Timestamp(date)
            return dependence.equity_month_skew(asset, date, float(closes.asof(day)), float(index.asof(day)))

        threads = config.SKEW_THREADS

    def one(date: str) -> float:
        started = time.time()
        dependence.save_skew(build(date))
        return time.time() - started

    with ThreadPoolExecutor(threads) as pool:
        futures = {pool.submit(one, date): date for date in missing}
        for future in as_completed(futures):
            try:
                _log(f"{asset} {futures[future]}: {future.result():.1f} s")
            except (dl.DataError, requests.RequestException) as error:
                # not cached, so that a later run retries the month
                _log(f"{asset} {futures[future]}: FAILED {type(error).__name__}: {str(error)[:200]}")


def month_table(asset: str, beta: pd.DataFrame) -> pd.DataFrame:
    """One row per month-end: level coefficient, band and skew sign (kept in memory only)."""
    rows = []
    for date in month_ends(asset):
        # A BTC candle dated d closes at 00:00 UTC of d + 1, before the 08:00 skew snapshot.
        cutoff = pd.Timestamp(date) - pd.Timedelta(days=1 if asset == "BTC" else 0)
        past = beta.loc[:cutoff]
        row = {"date": pd.Timestamp(date), "beta": np.nan, "lower": np.nan, "collected": False,
               "skew": None, "source": None, "substituted": 0}
        if len(past):
            row["beta"], row["lower"] = past["beta"].iloc[-1], past["lower"].iloc[-1]
        path = dependence.skew_path(asset, date)
        if path.exists():
            record = json.loads(Path(path).read_text())
            row |= {"collected": True, "source": record["source"],
                    "skew": dependence.skew_sign(dependence.record_skews(record)),
                    "substituted": sum(bool(e.get("substituted")) for e in record["expiries"])}
        rows.append(row)
    return pd.DataFrame(rows)


def count_signs(table: pd.DataFrame) -> dict[str, int]:
    """Counts of Section 7.2; eligible months have a coefficient and four skews."""
    with_beta = table["beta"].notna()
    eligible = table[with_beta & table["skew"].notna()]
    skew_positive = eligible["skew"].astype(bool)
    both = (eligible["beta"] > 0) & skew_positive
    return {
        "month_ends": len(table),
        "months_with_beta": int(with_beta.sum()),
        "months_collected": int(table["collected"].sum()),
        "months": len(eligible),
        "beta_positive": int((eligible["beta"] > 0).sum()),
        "beta_positive_all_months": int((table["beta"] > 0).sum()),
        "skew_positive": int(skew_positive.sum()),
        "both_positive": int(both.sum()),
        "both_band_above_zero": int((both & (eligible["lower"] > 0)).sum()),
        "months_trade_prices": int(eligible["source"].isin(["close", "deribit_trades"]).sum()),
        "months_with_substituted_expiry": int((eligible["substituted"] > 0).sum()),
    }


def sign_rows(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Counts per asset and for the gold sub-period, next to the published values."""
    low, high = (pd.Timestamp(d) for d in config.GOLD_SUBPERIOD)
    groups = [(asset, table, config.PAPER_SIGN_COUNTS[asset]) for asset, table in tables.items()]
    gold = tables["GLD"]
    sub = gold[(gold["date"] >= low) & (gold["date"] <= high)]
    groups.append(("GLD 2023-2025", sub, config.PAPER_SIGN_COUNTS["GLD 2023-2025"]))
    for year, both in zip(range(low.year, high.year + 1), (8, 8, 7)):
        groups.append((f"GLD {year}", sub[sub["date"].dt.year == year], (None, None, None, both, both)))
    rows = []
    for name, table, paper in groups:
        row = {"asset": name, **count_signs(table)}
        row |= {f"paper_{field}": value for field, value in zip(COUNT_FIELDS, paper)}
        rows.append(row)
    frame = pd.DataFrame(rows)
    paper_columns = [c for c in frame.columns if c.startswith("paper_")]
    return frame.astype({c: "Int64" for c in paper_columns})


def coverage_rows(betas: dict[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    """Share of days with the band above and below zero, for all days and full windows only."""
    rows = []
    for (asset, span), frame in betas.items():
        row = {"asset": asset, "span": span, "days": len(frame),
               "first_date": str(frame.index[0].date()), "last_date": str(frame.index[-1].date())}
        full = frame[frame["nobs"] == config.SPAN_WINDOWS * span]
        for suffix, part in (("", frame), ("_full_window", full)):
            row[f"pct_above{suffix}"] = round(100.0 * float((part["lower"] > 0).mean()), 1)
            row[f"pct_below{suffix}"] = round(100.0 * float((part["upper"] < 0).mean()), 1)
        row |= {"beta_min": round(float(frame["beta"].min()), 3),
                "beta_median": round(float(frame["beta"].median()), 3),
                "beta_max": round(float(frame["beta"].max()), 3), "days_full_window": len(full)}
        paper = config.PAPER_BAND_COVERAGE[asset] if span == config.SPANS[0] else (None, None)
        row["paper_pct_above"], row["paper_pct_below"] = paper
        rows.append(row)
    return pd.DataFrame(rows)


def figure(betas: dict[tuple[str, int], pd.DataFrame], path: Path) -> None:
    """Figure 1: coefficient of equation (58) with spans 65 (with band) and 260."""
    short, long = config.SPANS
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, asset in zip(axes.flat, config.ASSETS):
        fast, slow = betas[asset, short], betas[asset, long]
        ax.fill_between(fast.index, fast["lower"], fast["upper"], color="tab:blue", alpha=0.25, linewidth=0)
        ax.plot(fast.index, fast["beta"], color="tab:blue", linewidth=0.9, label=f"span {short}, 95% band")
        ax.plot(slow.index, slow["beta"], color="tab:orange", linewidth=1.1, label=f"span {long}")
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set_title(TITLES[asset])
        ax.set_xlim(fast.index[0], fast.index[-1])
        ax.set_ylabel(r"$\beta_t$")
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def leverage_paths(asset: str, sensitivity: bool = False) -> dict[tuple[str, int], pd.DataFrame]:
    """Coefficient and band of equation (58) for every span."""
    data = observations(asset, sensitivity)
    return {(asset, span): dependence.rolling_leverage(data["ret"], data["change"], span)
            for span in config.SPANS}


def report() -> None:
    """Write the tables and the figure from the histories and the cached skew records."""
    betas = {}
    for asset in config.ASSETS:
        betas |= leverage_paths(asset)
    tables = {asset: month_table(asset, betas[asset, config.SPANS[0]]) for asset in config.ASSETS}
    RESULTS.mkdir(exist_ok=True)
    signs = sign_rows(tables)
    samples = [coverage_rows(betas).assign(sample="baseline")]
    samples += [coverage_rows(leverage_paths(asset, True)).assign(sample=label)
                for asset, label in SENSITIVITIES.items()]
    coverage = pd.concat(samples, ignore_index=True)
    signs.to_csv(RESULTS / "exp5_sign_counts.csv", index=False)
    coverage.to_csv(RESULTS / "exp5_band_coverage.csv", index=False)
    figure(betas, RESULTS / "figure1_leverage.png")
    print(signs.T.to_string())
    print(coverage.to_string(index=False))
    for asset, table in tables.items():
        dropped = table[table["beta"].isna() | table["skew"].isna()]
        print(f"{asset}: {len(dropped)} month-ends not eligible, "
              f"{int((~table['collected']).sum())} of them not collected: "
              f"{[d.strftime('%Y-%m') for d in dropped['date']]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect", nargs="+", choices=config.ASSETS, help="only download these assets")
    group.add_argument("--cached-only", action="store_true", help="report from cached records")
    args = parser.parse_args()
    started = time.time()
    if not args.cached_only:
        # headline asset first
        for asset in args.collect or ("GLD", "TLT", "BTC", "SPX"):
            collect(asset)
    if not args.collect:
        report()
    _log(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
