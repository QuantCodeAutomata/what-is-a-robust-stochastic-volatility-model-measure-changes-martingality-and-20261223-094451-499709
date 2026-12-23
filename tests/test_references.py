import numpy as np
import pytest

from src import black, config, references, spectral
from src.specs import SVParams

PARAMS = {spec[0]: SVParams(*spec) for spec in config.VALID_PARAMS[::2]}
TTMS = np.array([12 / 365, 93 / 365])
STRIP = 1j * np.array([0.0, 0.5, 5.0, 40.0]) - np.array([0.0, 0.25, 0.5, 1.0])
K = np.array([-0.05, 0.0, 0.05])


def closed_iv(p: SVParams, t: float) -> np.ndarray:
    values = spectral.fourier_prices(lambda times, phi: references.closed_form_transform(p, times, phi),
                                     t, K, K >= 0, order=24)
    return black.implied_vol(values, K, t, K >= 0)


@pytest.mark.parametrize("model", references.CLOSED_FORM_MODELS)
def test_closed_form_identities_and_bound(model: str) -> None:
    ends = references.closed_form_transform(PARAMS[model], TTMS, np.array([0.0, -1.0], complex))
    np.testing.assert_allclose(ends, 1.0, atol=1e-12)
    assert np.abs(references.closed_form_transform(PARAMS[model], TTMS, STRIP)).max() <= 1 + 1e-12


@pytest.mark.parametrize("model", references.CLOSED_FORM_MODELS)
def test_closed_form_matches_spectral_transform(model: str) -> None:
    phi = 1j * np.array([0.0, 1.0, 10.0, 40.0]) - 0.5
    degree = 98 if model == "three_halves" else 80
    np.testing.assert_allclose(references.closed_form_transform(PARAMS[model], TTMS, phi),
                               spectral.transform(PARAMS[model], TTMS, phi, degree), atol=1e-7)


@pytest.mark.parametrize("model", ("heston", "signed_gaussian"))
def test_closed_form_matches_spectral_implied_volatility(model: str) -> None:
    t = 60 / 365
    values = spectral.prices(PARAMS[model], t, K, K >= 0, degree=64, order=24)
    np.testing.assert_allclose(black.implied_vol(values, K, t, K >= 0), closed_iv(PARAMS[model], t), atol=1e-6)


def test_finite_differences_match_spectral_on_a_coarse_mesh() -> None:
    p, t = PARAMS["linear_logsv"], 60 / 365
    reference = references.fd_prices(p, t, K, K >= 0, meshes=((300, 48), (600, 96)), order=24)
    values = spectral.prices(p, t, K, K >= 0, degree=64, order=24)
    np.testing.assert_allclose(black.implied_vol(values, K, t, K >= 0),
                               black.implied_vol(reference, K, t, K >= 0), atol=1e-5)


@pytest.mark.parametrize("model", references.FD_MODELS)
def test_finite_difference_identities_and_bound(model: str) -> None:
    ends = references.fd_transform(PARAMS[model], TTMS, np.array([0.0, -1.0], complex), 300, 48)
    np.testing.assert_allclose(ends, 1.0, atol=1e-8)
    assert np.abs(references.fd_transform(PARAMS[model], TTMS, STRIP, 300, 48)).max() <= 1 + 1e-6


def test_control_variate_is_exact_for_black() -> None:
    values = references.control_variate_prices(
        lambda t, phi: references.black_transform(t, phi, 0.3), 0.25, K, K >= 0, order=24)
    np.testing.assert_allclose(values, black.price(K, 0.25, 0.3, K >= 0), atol=1e-12)


def test_transform_pde_does_not_detect_a_strict_local_martingale() -> None:
    p = SVParams(*config.DIAG_STRICT_LOCAL_PARAMS[-1])
    assert p.dep * p.volvol - 0.5 * p.volvol**2 > p.theta
    ttm, phi = np.array([1.0]), np.array([-1.0 + 0j])
    assert references.three_halves_transform(p, ttm, phi)[0, 0].real < 0.95
    assert spectral.transform(p, ttm, phi, 48)[0, 0].real == pytest.approx(1.0, abs=1e-8)
