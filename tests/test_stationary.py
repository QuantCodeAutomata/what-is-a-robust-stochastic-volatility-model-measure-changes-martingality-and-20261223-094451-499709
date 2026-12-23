import numpy as np
import pytest
from scipy.integrate import quad

from src import config
from src import martingale as mg
from src.stationary import gig_moment, quadratic_coefficients, quadratic_law

CASES = dict(zip(("geninvgauss", "invgamma", "gamma"), config.STATIONARY_CASES))


@pytest.mark.parametrize("name", CASES)
def test_law_type_and_normalisation(name: str) -> None:
    a, b_coef, c_coef, v = CASES[name]
    q, b, eta = quadratic_coefficients(a, b_coef, c_coef, v)
    law = quadratic_law(a, b_coef, c_coef, v)
    assert law.dist.name == name
    mass = mg.speed_integral(0.0, q, b, eta)
    assert mass == pytest.approx(mg.normalising_constant(q, b, eta), rel=1e-9)
    assert quad(law.pdf, 0.0, np.inf)[0] == pytest.approx(1.0, abs=1e-7)
    x = law.ppf([0.05, 0.5, 0.95])
    np.testing.assert_allclose(np.exp(mg.log_speed_density(x, q, b, eta)) / mass, law.pdf(x), rtol=1e-9)
    np.testing.assert_allclose(mg.invariant_cdf(x, q, b, eta), law.cdf(x), atol=1e-6)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("m", [-2.0, -0.5, 0.5, 1.0, 2.0, 2.5])
def test_moments_match_quadrature(name: str, m: float) -> None:
    q, b, eta = quadratic_coefficients(*CASES[name])
    quadrature = mg.speed_integral(m, q, b, eta) / mg.speed_integral(0.0, q, b, eta)
    assert mg.law_moment(m, q, b, eta) == pytest.approx(quadrature, rel=1e-8)
    if name == "geninvgauss":
        assert gig_moment(m, q, b, eta) == pytest.approx(quadrature, rel=1e-8)


def test_divergent_moments_are_infinite() -> None:
    assert mg.law_moment(3.0, *quadratic_coefficients(*CASES["invgamma"])) == np.inf
    assert mg.law_moment(-3.0, *quadratic_coefficients(*CASES["gamma"])) == np.inf


@pytest.mark.parametrize("coefficients", [
    (0.0, 1.0, 0.0, 1.0),   # A = C = 0
    (0.5, 1.0, 0.0, 1.0),   # C = 0 with B >= v^2 / 2
    (0.0, 0.25, 2.0, 1.0),  # A = 0 with B <= v^2 / 2
])
def test_no_invariant_law(coefficients: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        quadratic_law(*coefficients)
    with pytest.raises(ValueError):
        mg.normalising_constant(*quadratic_coefficients(*coefficients))


@pytest.mark.parametrize("name", CASES)
def test_long_run_simulation_matches_the_law(name: str) -> None:
    a, b_coef, c_coef, v = CASES[name]
    law = quadratic_law(a, b_coef, c_coef, v)
    sample = mg.long_run_sample(a, b_coef, c_coef, v, 8.0, 1.0 / 250, 10_000, 1.0, 11)
    assert sample.mean() == pytest.approx(law.mean(), rel=0.04)
    ordered = np.sort(sample)
    ks = np.max(np.abs(law.cdf(ordered[::20]) - np.arange(0, ordered.size, 20) / ordered.size))
    assert ks < 0.03


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        quadratic_coefficients(1.0, 0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        gig_moment(1.0, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        mg.long_run_sample(-0.5, 0.0, 1.0, 1.0, 1.0, 0.01, 100, 1.0, 1)
