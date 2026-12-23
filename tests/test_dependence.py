"""Leverage regression of equation (58) and the skew sign of Section 7.2."""

import numpy as np
import pandas as pd
import pytest

from data import data_loader as dl
from src import black, config, dependence

SPAN = 65


def synthetic(n: int = 600, beta: float = -0.8, noise: float = 0.002) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(config.SEED)
    dates = pd.bdate_range("2015-01-01", periods=n)
    ret = pd.Series(0.01 * rng.standard_normal(n), index=dates)
    change = 0.0001 + beta * ret + noise * rng.standard_normal(n)
    return ret, change


def test_weighted_fit_equals_weighted_lstsq() -> None:
    ret, change = synthetic(200)
    x, y = ret.to_numpy(), change.to_numpy()
    w = dependence.span_decay(SPAN) ** np.arange(len(x) - 1, -1, -1)
    design = np.column_stack((np.ones_like(x), x)) * np.sqrt(w)[:, None]
    expected = np.linalg.lstsq(design, y * np.sqrt(w), rcond=None)[0]
    np.testing.assert_allclose(dependence.weighted_fit(x, y, w), expected, rtol=1e-10)


def test_newey_west_equals_bartlett_double_sum() -> None:
    ret, change = synthetic(80)
    x, y = ret.to_numpy(), change.to_numpy()
    w = dependence.span_decay(SPAN) ** np.arange(len(x) - 1, -1, -1)
    coef = dependence.weighted_fit(x, y, w)
    z = np.column_stack((np.ones_like(x), x))
    scores = z * (w * (y - z @ coef))[:, None]
    time = np.arange(len(x))
    kernel = np.clip(1.0 - np.abs(time[:, None] - time[None, :]) / (config.NW_LAGS + 1.0), 0.0, None)
    bread = np.linalg.inv(z.T @ (z * w[:, None]))
    expected = bread @ (scores.T @ kernel @ scores) @ bread
    np.testing.assert_allclose(dependence.newey_west_cov(x, y, w, coef), expected, rtol=1e-10)


def test_known_slope_recovered_and_band_has_positive_width() -> None:
    ret, change = synthetic()
    out = dependence.rolling_leverage(ret, change, SPAN)
    assert np.all(np.abs(out["beta"] + 0.8) < 0.15)
    assert np.all(out["upper"] > out["lower"])
    assert np.all((out["lower"] < out["beta"]) & (out["beta"] < out["upper"]))


def test_window_grows_from_one_span_to_five() -> None:
    ret, change = synthetic()
    out = dependence.rolling_leverage(ret, change, SPAN)
    assert out.index[0] == ret.index[SPAN - 1]
    assert out["nobs"].iloc[0] == SPAN
    assert out["nobs"].iloc[-1] == config.SPAN_WINDOWS * SPAN


def test_no_look_ahead() -> None:
    ret, change = synthetic()
    cut = 400
    altered_ret, altered_change = ret.copy(), change.copy()
    altered_ret.iloc[cut:] *= -3.0
    altered_change.iloc[cut:] += 0.05
    before = dependence.rolling_leverage(ret, change, SPAN).loc[:ret.index[cut - 1]]
    after = dependence.rolling_leverage(altered_ret, altered_change, SPAN).loc[:ret.index[cut - 1]]
    pd.testing.assert_frame_equal(before, after)


def chain_skew(slope: float, ttm: float) -> float | None:
    """Skew of a synthetic chain with implied volatility linear in log moneyness."""
    forward = 100.0
    strikes = np.arange(70.0, 131.0, 1.0)
    k = np.log(strikes / forward)
    vol = 0.2 + slope * k
    sides = []
    for is_call, keep in ((True, k >= 0), (False, k <= 0)):
        values = black.price(k[keep], ttm, vol[keep], is_call)
        sides.append(dependence.delta_quotes(strikes[keep], values, forward, ttm, is_call))
    return dependence.expiry_skew(*sides)


@pytest.mark.parametrize("slope, positive", [(0.3, True), (-0.3, False)])
def test_skew_sign_on_synthetic_chain(slope: float, positive: bool) -> None:
    skews = [chain_skew(slope, days / 365.0) for days in config.SKEW_EXPIRY_DAYS]
    assert dependence.skew_sign(skews) is positive


def test_skew_sign_needs_all_four_expiries_positive() -> None:
    assert dependence.skew_sign([0.01, 0.02, -0.001, 0.01]) is False
    assert dependence.skew_sign([0.01, 0.02, None, 0.01]) is None
    assert dependence.skew_sign([0.01, 0.02, 0.01]) is None


def test_no_quote_near_target_delta() -> None:
    quotes = pd.DataFrame({"strike": [130.0], "k": [0.26], "iv": [0.2], "delta": [0.02]})
    assert dependence.nearest_delta(quotes) is None


@pytest.mark.market_data
def test_vix_loading_is_negative() -> None:
    close = dl.daily_close("SPY", "2023-01-01", "2023-12-31")
    index = dl.yahoo_vol_index("^VIX", "2023-01-01", "2023-12-31")
    levels = pd.concat({"ret": np.log(close), "change": index}, axis=1, join="inner").diff().dropna()
    out = dependence.rolling_leverage(levels["ret"], levels["change"], SPAN)
    assert np.all(out["upper"] < 0)
