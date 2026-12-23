import numpy as np
import pytest

from src import black, config, spectral
from src.specs import SVParams, coefficients, domain_width

PARAMS = {
    "heston": SVParams("heston", 0.04, 0.04, -0.7, 0.5, 3.5),
    "signed_gaussian": SVParams("signed_gaussian", 0.2, 0.2, -0.7, 0.4, 4.0),
    "exp_ou": SVParams("exp_ou", 0.2, np.log(0.18), -0.7, 1.2, 4.0),
    "linear_logsv": SVParams("linear_logsv", 0.2, 0.2, -1.2, 1.0, 4.0),
    "quad_logsv": SVParams("quad_logsv", 0.2, 0.2, -1.5, 1.5, 4.0, 12.0),
    "garch": SVParams("garch", 0.04, 0.04, -0.7, 1.8, 4.0),
    "three_halves": SVParams("three_halves", 0.04, 100.0, -0.6, 10.0, 4.0),
}


@pytest.mark.parametrize("model", config.MODELS)
def test_transform_is_one_at_zero_and_minus_one_and_bounded_on_strip(model: str) -> None:
    ttms = np.array([12 / 365, 93 / 365])
    degree = 48
    values = spectral.transform(PARAMS[model], ttms, np.array([0.0, -1.0], complex), degree)
    np.testing.assert_allclose(values, 1.0, atol=1e-8)
    strip = spectral.transform(PARAMS[model], ttms, 1j * np.array([0.5, 5.0, 40.0]) - 0.5, degree)
    assert np.abs(strip).max() <= 1.0 + 1e-7


@pytest.mark.parametrize("model", config.MODELS)
def test_prices_respect_no_arbitrage_and_converge_in_degree(model: str) -> None:
    k = np.array([-0.1, 0.0, 0.1])
    fine = spectral.prices(PARAMS[model], 60 / 365, k, True, degree=64, order=24, tail_tol=1e-9)
    coarse = spectral.prices(PARAMS[model], 60 / 365, k, True, degree=48, order=20, tail_tol=1e-9)
    assert np.all(fine > np.maximum(1 - np.exp(k), 0)) and np.all(fine < 1)
    assert np.all(np.diff(fine) < 0)
    iv_fine = black.implied_vol(fine, k, 60 / 365, True)
    iv_coarse = black.implied_vol(coarse, k, 60 / 365, True)
    np.testing.assert_allclose(iv_coarse, iv_fine, atol=2e-4)


def test_negative_leverage_gives_negative_skew() -> None:
    p = PARAMS["heston"]
    k = np.array([-0.08, 0.08])
    ivs = black.implied_vol(spectral.prices(p, 0.25, k, k > 0, degree=48, order=20), k, 0.25, k > 0)
    assert ivs[0] > ivs[1]
    mirrored = p.with_(dep=0.7)
    ivs = black.implied_vol(spectral.prices(mirrored, 0.25, k, k > 0, degree=48, order=20), k, 0.25, k > 0)
    assert ivs[0] < ivs[1]


def test_interpolation_row_reproduces_polynomials() -> None:
    z, _, d = spectral.chebyshev_basis(12)
    values = z**3 - 2 * z
    assert spectral.interpolation_row(0.3, 12) @ values == pytest.approx(0.3**3 - 0.6)
    np.testing.assert_allclose(d @ values, 3 * z**2 - 2, atol=1e-10)


def test_invalid_strip_and_parameters_raise() -> None:
    with pytest.raises(ValueError):
        spectral.transform(PARAMS["heston"], np.array([0.1]), np.array([0.5 + 0j]))
    with pytest.raises(ValueError):
        SVParams("sabr", 0.2, 0.2, 0.0, 1.0, 1.0)


def test_quadratic_log_drift_follows_ito() -> None:
    p = PARAMS["quad_logsv"]
    y = np.array([-0.5, 0.0, 0.7])
    s = p.x0 * np.exp(y)
    drift, var, cov, g2 = coefficients(p, y)
    np.testing.assert_allclose(drift, (p.kappa + p.kappa2 * s) * (p.theta - s) / s - 0.5 * (p.dep**2 + p.volvol**2))
    np.testing.assert_allclose(cov, p.dep * s)
    np.testing.assert_allclose(g2, s**2)
    assert domain_width(p) >= config.WIDTH_QUAD_MIN
