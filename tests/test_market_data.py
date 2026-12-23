"""Integration tests of the experiment workflows on a reduced slice of market data."""

import numpy as np
import pandas as pd
import pytest

from src import calibration, conditional_mc, config, dependence, historical, history

pytestmark = pytest.mark.market_data

# Speeds of the SPXW example in Table 14 (per year).
HESTON_KAPPA = 3.52


@pytest.fixture(scope="module")
def heston_fit(surface_slice: pd.DataFrame) -> dict:
    """Heston calibration of the slice surface."""
    setting = calibration.FitSetting("heston", "SPX", "2022-06-30", HESTON_KAPPA, 0.0, 0.04, "base")
    return calibration.fit(setting, surface_slice)


def test_slice_is_ordered_and_in_decimal_units(history_slice: pd.DataFrame) -> None:
    assert history_slice.index.is_monotonic_increasing and history_slice.index.is_unique
    assert len(history_slice) > 450
    assert 0.08 < history_slice["iv"].median() < 0.5
    assert (history_slice["rv"].dropna() > 0).all()


def test_level_beta_is_negative_and_causal(history_slice: pd.DataFrame) -> None:
    frame = history_slice.dropna(subset=["iv"])
    change = frame["iv"].diff().dropna()
    ret = frame["ret"].reindex(change.index)
    full = dependence.rolling_leverage(ret, change, 65).dropna()
    short = dependence.rolling_leverage(ret.iloc[:-50], change.iloc[:-50], 65).dropna()
    assert (full["beta"] < 0).all()
    assert (full["lower"] <= full["beta"]).all() and (full["beta"] <= full["upper"]).all()
    pd.testing.assert_frame_equal(full.loc[short.index], short)


def test_filter_estimate_on_slice(history_slice: pd.DataFrame) -> None:
    frame = history_slice.dropna(subset=["iv"])
    arrays = history.filter_arrays(frame)
    result = historical.estimate("SPX", "heston", arrays, float(frame["iv"].median()))
    p = result.parameters
    assert -0.99 <= p["rho"] < -0.5
    assert p["theta"] > 0 and p["nu"] > 0 and p["kappa"] > 0


def test_screen_and_weights_of_surface(surface_slice: pd.DataFrame) -> None:
    assert (surface_slice["k"].abs() <= config.MAX_LOG_MONEYNESS + 1e-12).all()
    assert (surface_slice["ask"] > surface_slice["bid"]).all()
    sums = surface_slice.groupby("expiry")["weight"].sum()
    np.testing.assert_allclose(sums, 1.0 / len(sums), rtol=1e-8)


def test_heston_calibration_is_admissible(heston_fit: dict) -> None:
    p = heston_fit["params"]
    assert 2.0 * p["kappa"] * p["theta"] >= p["volvol"] ** 2 * (1.0 - 1e-6)
    assert p["dep"] < 0.0
    assert 0.0 < heston_fit["rmse"] < 3.0


def test_monte_carlo_agrees_with_spectral_prices(surface_slice: pd.DataFrame, heston_fit: dict) -> None:
    ttm, k = surface_slice["ttm"].to_numpy(float), surface_slice["k"].to_numpy(float)
    is_call = surface_slice["is_call"].to_numpy(bool)
    params = calibration.SVParams(**heston_fit["params"])
    spectral, _ = calibration.model_vols(params, surface_slice, config.CHEB_DEGREE, config.QUAD_ORDER)
    mc = conditional_mc.mc_prices(params, ttm, k, is_call, pairs=4096)
    assert np.mean(np.abs(mc.prices - spectral) <= 4.0 * mc.se + 2e-5) > 0.95
