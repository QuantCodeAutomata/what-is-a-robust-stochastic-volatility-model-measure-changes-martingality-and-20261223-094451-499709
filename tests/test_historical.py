"""Gaussian-filter quasi-maximum likelihood (Section 7.3, Appendix D) on simulated histories."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from exp import exp4
from src import config, historical, history, index_map
from src.specs import SVParams

DT = 1.0 / config.DAYS_PER_YEAR["GLD"]
HESTON_TRUTH = dict(theta=0.04, kappa=4.0, nu=0.4, kappa_q=3.0, a_r=-0.5, s_r=0.5, s_v=0.03)


def simulate_heston(rho: float, n: int = 1500, seed: int = config.SEED, **changes: float) -> tuple:
    """(demeaned return, log RV, log index) of the Euler scheme that the filter assumes."""
    p = HESTON_TRUTH | changes
    rng = np.random.default_rng(seed)
    z0, z1, e_rv, e_iv = rng.standard_normal((4, n))
    ret, rv, iv = np.empty(n), np.empty(n), np.empty(n)
    c0, c1, _ = index_map.moment_map("heston", p["kappa"], p["theta"], p["kappa_q"], p["nu"])
    v = p["theta"]
    for t in range(n):
        ret[t] = np.sqrt(v * DT) * z0[t]
        rv[t] = np.log(v * DT) + p["a_r"] + p["s_r"] * e_rv[t]
        shock = np.sqrt(v * DT) * (rho * z0[t] + np.sqrt(1.0 - rho**2) * z1[t])
        v = max(v + p["kappa"] * (p["theta"] - v) * DT + p["nu"] * shock, 1e-5)
        iv[t] = 0.5 * np.log(c0 + c1 * v) + p["s_v"] * e_iv[t]
    return ret - ret.mean(), rv, iv


@pytest.fixture(scope="module")
def arrays() -> tuple:
    return simulate_heston(-0.7)


def median_index(data: tuple) -> float:
    return float(np.exp(np.median(data[2])))


def start_parameters(model: str, data: tuple) -> dict[str, float]:
    seeds, bounds, _ = historical.design("GLD", model, median_index(data))
    x = np.clip(seeds[0], bounds[:, 0], bounds[:, 1])
    return historical.parameters(model, x)


@pytest.mark.parametrize("rho", [-0.7, 0.5])
def test_recovers_correlation_and_level(rho: float) -> None:
    data = simulate_heston(rho)
    fit = historical.estimate("GLD", "heston", data, median_index(data), max_iter=60)
    assert fit.parameters["rho"] == pytest.approx(rho, abs=0.2)
    assert fit.parameters["theta"] == pytest.approx(HESTON_TRUTH["theta"], rel=0.35)


@pytest.mark.parametrize("model", config.PANEL_MODELS)
def test_no_look_ahead(model: str, arrays: tuple) -> None:
    cut = 400
    p, median = start_parameters(model, arrays), median_index(arrays)
    base = historical.filter_path(model, p, arrays, DT, median)
    truncated = historical.filter_path(model, p, tuple(a[:cut] for a in arrays), DT, median)
    future_reversed = tuple(np.concatenate([a[:cut], a[cut:][::-1]]) for a in arrays)
    changed = historical.filter_path(model, p, future_reversed, DT, median)
    assert np.array_equal(truncated, base[:cut])
    assert np.array_equal(changed[:cut], base[:cut])
    assert not np.allclose(changed[cut:], base[cut:])


def test_warm_up_is_excluded_from_the_score(arrays: tuple) -> None:
    median = median_index(arrays)
    fit = historical.estimate("GLD", "heston", arrays, median, max_iter=5)
    path = historical.filter_path("heston", fit.parameters, arrays, DT, median)
    assert fit.scored == len(arrays[0]) - config.FILTER_WARMUP
    assert fit.mean_score == pytest.approx(path[config.FILTER_WARMUP:, 2].mean())
    altered = path.copy()
    altered[: config.FILTER_WARMUP, 2] = -1e6
    assert historical.mean_score(altered) == historical.mean_score(path)


def test_filter_arrays_demeans_returns_and_keeps_missing_variance() -> None:
    frame = pd.DataFrame({"ret": [0.02, -0.01, 0.05], "rv": [1e-4, np.nan, 2e-4], "iv": [0.2, 0.25, 0.3]})
    ret, rv, iv = history.filter_arrays(frame)
    assert ret.mean() == pytest.approx(0.0, abs=1e-15)
    assert np.diff(ret) == pytest.approx(np.diff(frame["ret"]))
    assert np.isnan(rv[1]) and rv[0] == pytest.approx(np.log(1e-4))
    assert iv == pytest.approx(np.log(frame["iv"]))


def test_missing_variance_still_gives_a_finite_path(arrays: tuple) -> None:
    ret, rv, iv = (a.copy() for a in arrays)
    rv[::7] = np.nan
    path = historical.filter_path("heston", start_parameters("heston", arrays), (ret, rv, iv), DT,
                                  median_index(arrays))
    assert np.isfinite(path).all()


def test_garch_estimate_has_finite_second_moment() -> None:
    data = simulate_heston(-0.7, n=600, kappa=1.0, nu=0.6)
    fit = historical.estimate("GLD", "garch", data, median_index(data), max_iter=30)
    assert fit.parameters["nu"] ** 2 < 2.0 * fit.parameters["kappa"]


def test_three_halves_estimate_respects_shape_floor() -> None:
    data = simulate_heston(-0.7, n=600, kappa=1.0, nu=0.6)
    p = historical.estimate("GLD", "three_halves", data, median_index(data), max_iter=30).parameters
    assert 2.0 + 2.0 * p["c"] / p["nu"] ** 2 >= config.SHAPE_FLOOR - 1e-12


def test_signed_gaussian_quantile_is_of_the_absolute_state() -> None:
    p = SVParams("signed_gaussian", 0.15, 0.15, -0.5, 0.25, 2.5)
    sd = p.volvol / np.sqrt(2.0 * p.kappa)
    for prob in exp4.QUANTILE_LEVELS:
        q = exp4.volatility_quantile(p, prob)
        cdf = stats.norm.cdf(q, p.theta, sd) - stats.norm.cdf(-q, p.theta, sd)
        assert q > 0 and cdf == pytest.approx(prob, rel=1e-6)


def test_published_estimates_reproduce_published_quantiles() -> None:
    for (model, level), published in exp4.PAPER_QUANTILES.items():
        value = 100.0 * exp4.volatility_quantile(exp4.paper_params(model, "SPX"), level)
        assert value == pytest.approx(published, rel=0.05)
