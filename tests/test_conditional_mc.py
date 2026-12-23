import math

import numpy as np
import pytest

from src import black, config, spectral
from src import conditional_mc as cm
from src.specs import SVParams

PARAMS = {
    "heston": SVParams("heston", 0.04, 0.05, -0.7, 0.5, 3.5),
    "signed_gaussian": SVParams("signed_gaussian", 0.2, 0.18, -0.7, 0.4, 4.0),
    "exp_ou": SVParams("exp_ou", 0.2, math.log(0.18), -0.7, 1.2, 4.0),
    "linear_logsv": SVParams("linear_logsv", 0.2, 0.18, -1.2, 1.0, 4.0),
    "quad_logsv": SVParams("quad_logsv", 0.2, 0.18, -1.5, 1.5, 4.0, 12.0),
    "garch": SVParams("garch", 0.04, 0.035, -0.7, 1.8, 4.0),
    "three_halves": SVParams("three_halves", 0.04, 100.0, -0.6, 10.0, 4.0),
}
# initial state at the level and almost no volatility of volatility: the variance stays at 0.04
NEAR_DETERMINISTIC = {
    "heston": SVParams("heston", 0.04, 0.04, -0.5, 1e-3, 3.5),
    "signed_gaussian": SVParams("signed_gaussian", 0.2, 0.2, -0.5, 1e-3, 4.0),
    "exp_ou": SVParams("exp_ou", 0.2, math.log(0.2), -0.5, 1e-3, 4.0),
    "linear_logsv": SVParams("linear_logsv", 0.2, 0.2, -1e-3, 1e-3, 4.0),
    "quad_logsv": SVParams("quad_logsv", 0.2, 0.2, -1e-3, 1e-3, 4.0, 12.0),
    "garch": SVParams("garch", 0.04, 0.04, -0.5, 1e-3, 4.0),
    "three_halves": SVParams("three_halves", 0.04, 100.0, -0.5, 1e-3, 4.0),
}
TTM = np.array([0.05, 0.05, 0.05, 0.15, 0.15, 0.15])
K = np.array([-0.08, 0.0, 0.08, -0.1, 0.0, 0.1])
IS_CALL = K >= 0
PAIRS = 16_384


@pytest.mark.parametrize("model", config.MODELS)
def test_forward_is_a_martingale(model: str) -> None:
    result = cm.mc_prices(PARAMS[model], TTM, K, IS_CALL, PAIRS, seed=1)
    assert result.prices.shape == result.se.shape == K.shape
    assert result.forward.shape == result.forward_se.shape == (2,)
    assert np.all(result.forward_se > 0)
    assert np.all(np.abs(result.forward - 1.0) < 4.0 * result.forward_se)


@pytest.mark.parametrize("model", config.MODELS)
def test_small_volatility_of_volatility_gives_black(model: str) -> None:
    result = cm.mc_prices(NEAR_DETERMINISTIC[model], TTM, K, IS_CALL, PAIRS, seed=2)
    reference = black.price(K, TTM, np.full(K.shape, 0.2), IS_CALL)
    assert np.all(np.abs(result.prices - reference) < 4.0 * result.se + 2e-6)


@pytest.mark.parametrize("model", ["heston", "quad_logsv"])
def test_prices_agree_with_spectral_method(model: str) -> None:
    result = cm.mc_prices(PARAMS[model], TTM, K, IS_CALL, seed=3)
    reference = spectral.prices(PARAMS[model], TTM, K, IS_CALL)
    assert np.all(np.abs(result.prices - reference) < 4.0 * result.se)


@pytest.mark.parametrize("model", ["signed_gaussian", "exp_ou"])
def test_ou_effective_correlation_tends_to_rho(model: str) -> None:
    p = PARAMS[model]
    assert abs(cm.effective_correlation(p, 0.5)) < abs(p.rho)
    assert cm.effective_correlation(p, 1e-6) == pytest.approx(p.rho, abs=1e-10)


@pytest.mark.parametrize("a,b,c", [(0.72, 44.0, 12.0), (0.72, -4.0, 0.0), (0.16, -4.0, 0.0)])
def test_implicit_lognormal_step_solves_equation_and_keeps_state_positive(a: float, b: float,
                                                                          c: float) -> None:
    dt, vol = 0.05, 4.0
    z = np.array([-8.0, -1.0, 0.0, 1.0, 8.0])
    start = np.full(2 * z.size, math.log(0.2))
    xi, g = start.copy(), np.exp(start)
    m, var = np.zeros(xi.size), np.zeros(xi.size)
    assert cm.log_step(xi, g, m, var, z, a, b, c, vol, -0.7, dt, 1.0) == 0
    shocks = np.concatenate([z, -z])
    residual = (xi - dt * a * np.exp(-xi) + dt * c * np.exp(xi)
                - (start + dt * (b - 0.5 * vol**2) + vol * math.sqrt(dt) * shocks))
    np.testing.assert_allclose(residual, 0.0, atol=1e-9)
    assert np.all(np.isfinite(g) & (g > 0) & (var > 0))


def test_implicit_three_halves_step_keeps_state_positive() -> None:
    z = np.array([-20.0, -1.0, 0.0, 1.0, 20.0])
    a, c, nu, dt = 4.0, 2.0, 12.0, 0.05
    xi = np.full(2 * z.size, 5.0)
    g = 1.0 / xi
    cm.three_halves_step(xi, g, np.zeros(xi.size), np.zeros(xi.size), z, a, c, nu, -0.6, dt)
    shocks = np.concatenate([z, -z])
    residual = ((1 + 0.5 * a * dt) * xi - (4 * c + 3 * nu**2) * dt / (8 * xi)
                - (5.0 - 0.5 * nu * math.sqrt(dt) * shocks))
    np.testing.assert_allclose(residual, 0.0, atol=1e-10)
    assert np.all(xi > 0)


def test_heston_step_keeps_variance_non_negative_in_both_branches() -> None:
    z = np.array([-6.0, -0.5, 0.0, 0.5, 6.0])
    v = np.array([0.0, 0.0, 0.04, 0.04, 0.5] * 2)
    m, var = np.zeros(v.size), np.zeros(v.size)
    assert cm.heston_step(v, m, var, z, 1.0, 0.04, 1.5, -0.7, 0.01, config.QE_PSI) == 0
    assert np.all(np.isfinite(v) & (v >= 0) & np.isfinite(m) & (var >= 0))


def test_antithetic_paths_mirror_the_shocks() -> None:
    z = np.array([-1.3, 0.2, 2.1])
    xi, g = np.full(6, 0.25), np.full(6, 0.25)
    cm.ou_step(xi, g, np.zeros(6), np.zeros(6), z, 0.1, 0.18, 0.05, -0.7, 0.01, False)
    np.testing.assert_allclose(xi[:3] + xi[3:], 2 * (0.25 + 0.1 * (0.18 - 0.25)))
    np.testing.assert_allclose(xi[:3] - xi[3:], 2 * 0.05 * z)


def test_simulate_yields_one_state_per_observation_date() -> None:
    states = [(m.copy(), var.copy()) for m, var in
              cm.simulate(PARAMS["quad_logsv"], np.array([0.02, 0.1]), pairs=64, seed=4)]
    assert len(states) == 2
    assert all(m.shape == var.shape == (128,) for m, var in states)
    assert np.all(states[1][1] > states[0][1])
    with pytest.raises(ValueError):
        next(cm.simulate(PARAMS["quad_logsv"], np.array([0.1, 0.02]), pairs=4))


def test_time_grid_and_payoff_without_variance() -> None:
    assert cm.steps_in_interval(30 / 365) == config.MC_STEP_BASE * 30
    assert cm.steps_in_interval(30 / 365, refine=4) == 4 * cm.steps_in_interval(30 / 365)
    m = np.array([-0.1, 0.2])
    for var in (0.0, 1e-16):
        np.testing.assert_allclose(cm.conditional_payoff(m, np.full(2, var), 0.0), [math.exp(-0.1), 1.0])
