"""Stationary laws of the seven specifications (Table 3) and of quadratic LogSV (Proposition 4.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from scipy.special import kve

from src.specs import VARIANCE_STATE, SVParams


def quadratic_coefficients(a: float, b_coef: float, c_coef: float, v: float) -> tuple[float, float, float]:
    """(q, b, eta) of the invariant density (41)-(43) of d sigma = (A + B sigma - C sigma^2) dt + v sigma dW."""
    if v <= 0:
        raise ValueError("v must be positive")
    return 2.0 * a / v**2, 2.0 * c_coef / v**2, 2.0 * b_coef / v**2 - 1.0


def quadratic_law(a: float, b_coef: float, c_coef: float, v: float) -> Any:
    """Frozen scipy law of sigma: GIG, inverse-Gamma or Gamma (Proposition 4.4).

    Raises ``ValueError`` when no invariant probability exists.
    """
    q, b, eta = quadratic_coefficients(a, b_coef, c_coef, v)
    if q > 0 and b > 0:
        return stats.geninvgauss(eta, 2.0 * np.sqrt(q * b), scale=np.sqrt(q / b))
    if q > 0 and b == 0 and eta < 0:
        return stats.invgamma(-eta, scale=q)
    if q == 0 and b > 0 and eta > 0:
        return stats.gamma(eta, scale=1.0 / b)
    raise ValueError("no invariant probability for these coefficients")


def gig_moment(m: float, q: float, b: float, eta: float) -> float:
    """E[sigma^m] of the GIG law by the Bessel-function ratio (45)."""
    if q <= 0 or b <= 0:
        raise ValueError("GIG moments require q, b > 0")
    z = 2.0 * np.sqrt(q * b)
    # kve = exp(z) K_nu(z): the scaling cancels in the ratio
    return float((q / b) ** (m / 2.0) * kve(eta + m, z) / kve(eta, z))


def state_law(p: SVParams) -> tuple[Any, str]:
    """(law, kind) of the stationary state; kind is 'sigma', 'variance', 'signed' or 'log_sigma'."""
    if p.model == "signed_gaussian":
        return stats.norm(p.theta, p.volvol / np.sqrt(2.0 * p.kappa)), "signed"
    if p.model == "exp_ou":
        return stats.norm(p.theta, p.volvol / np.sqrt(2.0 * p.kappa)), "log_sigma"
    if p.model == "heston":
        shape, rate = 2.0 * p.kappa * p.theta / p.volvol**2, 2.0 * p.kappa / p.volvol**2
        return stats.gamma(shape, scale=1.0 / rate), "variance"
    if p.model == "linear_logsv":
        v2 = p.v**2
        return stats.invgamma(1.0 + 2.0 * p.kappa / v2, scale=2.0 * p.kappa * p.theta / v2), "sigma"
    if p.model == "garch":
        v2 = p.volvol**2
        return stats.invgamma(1.0 + 2.0 * p.kappa / v2, scale=2.0 * p.kappa * p.theta / v2), "variance"
    if p.model == "three_halves":
        v2 = p.volvol**2
        return stats.invgamma(2.0 + 2.0 * p.theta / v2, scale=2.0 * p.kappa / v2), "variance"
    a, b_coef = p.kappa * p.theta, p.kappa2 * p.theta - p.kappa
    return quadratic_law(a, b_coef, p.kappa2, p.v), "sigma"


def mean_variance(p: SVParams) -> float:
    """Stationary E[V]; infinite or undefined moments return inf."""
    if p.model == "signed_gaussian":
        return p.theta**2 + p.volvol**2 / (2.0 * p.kappa)
    if p.model == "exp_ou":
        return float(np.exp(2.0 * p.theta + p.volvol**2 / p.kappa))
    if p.model == "heston":
        return p.theta
    if p.model == "linear_logsv":
        shape, scale = 1.0 + 2.0 * p.kappa / p.v**2, 2.0 * p.kappa * p.theta / p.v**2
        return float(scale**2 / ((shape - 1.0) * (shape - 2.0))) if shape > 2 else np.inf
    if p.model == "garch":
        return p.theta
    if p.model == "three_halves":
        return p.kappa / (p.theta + 0.5 * p.volvol**2)
    law_args = quadratic_coefficients(p.kappa * p.theta, p.kappa2 * p.theta - p.kappa, p.kappa2, p.v)
    q, b, _ = law_args
    if q > 0 and b > 0:
        return gig_moment(2.0, *law_args)
    return float(quadratic_law(p.kappa * p.theta, p.kappa2 * p.theta - p.kappa, p.kappa2, p.v).moment(2))


def log_sigma_density(p: SVParams, x: np.ndarray) -> np.ndarray:
    """Density of log sigma (Figure 3); for the signed Gaussian, of log |Y|."""
    x = np.asarray(x, float)
    law, kind = state_law(p)
    sigma = np.exp(x)
    if kind == "log_sigma":
        return law.pdf(x)
    if kind == "variance":
        return law.pdf(sigma**2) * 2.0 * sigma**2
    if kind == "signed":
        return (law.pdf(sigma) + law.pdf(-sigma)) * sigma
    return law.pdf(sigma) * sigma


def sigma_quantile(p: SVParams, prob: float) -> float:
    """Stationary quantile of the volatility |g|."""
    law, kind = state_law(p)
    if kind == "log_sigma":
        return float(np.exp(law.ppf(prob)))
    if kind == "signed":
        sd = law.std()
        return float(stats.foldnorm(abs(p.theta) / sd, scale=sd).ppf(prob))
    value = float(law.ppf(prob))
    if p.model in VARIANCE_STATE:
        return float(np.sqrt(value))
    return value


def params_from_estimate(model: str, est: dict[str, float], x0: float | None = None) -> SVParams:
    """``SVParams`` under P from a historical estimate (keys of ``historical.parameters``)."""
    if model == "quad_logsv":
        return SVParams(model, x0 or est["theta"], est["theta"], est["beta"], est["eps"],
                        est["kappa1"], est["kappa2"])
    if model == "three_halves":
        return SVParams(model, x0 or est["a"] / est["c"], est["c"], est["rho"], est["nu"], est["a"])
    if model == "exp_ou":
        return SVParams(model, x0 or float(np.exp(est["m"])), est["m"], est["rho"], est["nu"], est["kappa"])
    if model == "linear_logsv":
        return SVParams(model, x0 or est["theta"], est["theta"], est["beta"], est["eps"], est["kappa"])
    return SVParams(model, x0 or est["theta"], est["theta"], est["rho"], est["nu"], est["kappa"])
