import numpy as np
import pytest

from src import black


@pytest.mark.parametrize("vol", [0.05, 0.2, 1.5])
def test_implied_vol_inverts_price_for_calls_and_puts(vol: float) -> None:
    k = np.array([-0.15, -0.05, 0.0, 0.05, 0.15])
    for is_call in (True, False):
        value = black.price(k, 0.25, vol, is_call)
        np.testing.assert_allclose(black.implied_vol(value, k, 0.25, is_call), vol, rtol=1e-5)


def test_put_call_parity_and_delta_signs() -> None:
    k = np.linspace(-0.15, 0.15, 7)
    call, put = black.price(k, 0.1, 0.3, True), black.price(k, 0.1, 0.3, False)
    np.testing.assert_allclose(call - put, 1.0 - np.exp(k), atol=1e-15)
    assert (black.forward_delta(k, 0.1, 0.3, True) > 0).all()
    assert (black.forward_delta(k, 0.1, 0.3, False) < 0).all()


def test_implied_vol_outside_bounds_is_nan() -> None:
    assert np.isnan(black.implied_vol(1.5, 0.0, 0.5, True))
    assert np.isnan(black.implied_vol(-0.1, 0.0, 0.5, True))


def test_vega_matches_finite_difference() -> None:
    h = 1e-5
    numeric = (black.price(0.05, 0.2, 0.25 + h, True) - black.price(0.05, 0.2, 0.25 - h, True)) / (2 * h)
    assert black.vega(0.05, 0.2, 0.25) == pytest.approx(float(numeric), rel=1e-6)
