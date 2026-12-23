"""Shared pytest configuration."""

import os
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

from data import data_loader
from src import config, panel

load_dotenv()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs a reduced slice of real market data")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"):
        return
    skip = pytest.mark.skip(reason="DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    for item in items:
        if "market_data" in item.keywords:
            item.add_marker(skip)


SLICE_START, SLICE_END = "2022-01-03", "2023-12-29"
SLICE_SURFACE = ("SPX", "2022-06-30")


def _cached_frame(request: pytest.FixtureRequest, name: str,
                  build: Callable[[], pd.DataFrame], dates: list[str]) -> pd.DataFrame:
    """A data slice loaded once and kept in the pytest cache between runs."""
    path = request.config.cache.mkdir("market_slice") / f"{name}.csv"
    if not path.exists():
        build().to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=dates)


@pytest.fixture(scope="session")
def history_slice(request: pytest.FixtureRequest) -> pd.DataFrame:
    """Two years of SPY returns and realised variance with the VIX close (decimal)."""
    def build() -> pd.DataFrame:
        close = data_loader.daily_close("SPY", SLICE_START, SLICE_END)
        rv = data_loader.realised_variance("SPY", SLICE_START, SLICE_END)
        iv = data_loader.yahoo_vol_index(config.VOL_INDEX["SPX"], SLICE_START, SLICE_END)
        frame = pd.DataFrame({"ret": np.log(close).diff(), "rv": rv.reindex(close.index),
                              "iv": iv.reindex(close.index)})
        return frame.dropna(subset=["ret"])

    return _cached_frame(request, "history_spy", build, [0])


@pytest.fixture(scope="session")
def surface_slice(request: pytest.FixtureRequest) -> pd.DataFrame:
    """One screened option surface of the panel."""
    return _cached_frame(request, "surface_spx", lambda: panel.load_surface(*SLICE_SURFACE),
                         ["date", "expiry"])
