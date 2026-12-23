"""Log volatility index as a function of the latent state, F of equation (54) (Appendix D).

The filter evaluates log F either on a grid of the state coordinate (quadratic and exponential OU
volatility, 3/2) or through the closed moment system of the polynomial specifications, for which
F^2 is a quadratic polynomial in the level.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.integrate import cumulative_simpson
from scipy.linalg import expm
from scipy.special import hyp1f1, logsumexp

from src import config

TAU = config.INDEX_TAU
_NODES_T, _WEIGHTS_T = np.polynomial.legendre.leggauss(32)


def _bernoulli(z: np.ndarray) -> np.ndarray:
    return np.divide(z, np.expm1(z), out=np.ones_like(z), where=z != 0)


@njit(cache=True)
def _crank_nicolson(lower: np.ndarray, upper: np.ndarray, source: np.ndarray, dt: float,
                    steps: int) -> np.ndarray:
    """Solve u_t = L u + source, u(0) = 0, for the birth-death generator L."""
    n = len(source)
    u = np.zeros(n)
    rhs = np.empty(n)
    sup = np.empty(n)
    for _ in range(steps):
        for i in range(n):
            value = u[i] - 0.5 * dt * (lower[i] + upper[i]) * u[i] + dt * source[i]
            if i > 0:
                value += 0.5 * dt * lower[i] * u[i - 1]
            if i < n - 1:
                value += 0.5 * dt * upper[i] * u[i + 1]
            rhs[i] = value
        diag = 1.0 + 0.5 * dt * (lower[0] + upper[0])
        sup[0] = -0.5 * dt * upper[0] / diag
        rhs[0] /= diag
        for i in range(1, n):
            sub = -0.5 * dt * lower[i]
            diag = 1.0 + 0.5 * dt * (lower[i] + upper[i]) - sub * sup[i - 1]
            sup[i] = -0.5 * dt * upper[i] / diag
            rhs[i] = (rhs[i] - sub * rhs[i - 1]) / diag
        u[n - 1] = rhs[n - 1]
        for i in range(n - 2, -1, -1):
            u[i] = rhs[i] - sup[i] * u[i + 1]
    return u


def quadratic_map(mean_coeff: float, level_coeff: float, cq: float, v: float,
                  nodes: int = config.MAP_NODES, steps: int = config.MAP_STEPS
                  ) -> tuple[np.ndarray, np.ndarray]:
    """log F on a grid of log sigma for dsigma = (A + B sigma - C_Q sigma^2) dt + v sigma dW.

    Backward equation of the expected integrated variance with exponentially fitted differences
    and Crank-Nicolson steps (Appendix D).
    """
    y = np.linspace(*np.log(config.MAP_LIMITS), nodes)
    s = np.exp(y)
    h = y[1] - y[0]
    diffusion = 0.5 * v**2
    drift = mean_coeff / s + level_coeff - cq * s - diffusion
    z = np.clip(drift * h / diffusion, -600.0, 600.0)
    lower = diffusion / h**2 * _bernoulli(z)
    upper = diffusion / h**2 * _bernoulli(-z)
    lower[0] = 0.0
    upper[-1] = 0.0
    u = _crank_nicolson(lower, upper, s**2, TAU / steps, steps)
    return y, 0.5 * np.log(u / TAU)


def exp_ou_map(kappa: float, m_q: float, nu: float,
               nodes: int = config.MAP_NODES) -> tuple[np.ndarray, np.ndarray]:
    """log F on a grid of log sigma from the Gaussian law of the OU state."""
    y = np.linspace(*np.log(config.MAP_LIMITS), nodes)
    t = 0.5 * TAU * (1.0 + _NODES_T)
    change = -np.expm1(-kappa * t)
    mean = y[:, None] * (1.0 - change) + m_q * change
    var = -0.5 * nu**2 * np.expm1(-2.0 * kappa * t) / kappa
    return y, 0.5 * logsumexp(2.0 * (mean + var), b=0.5 * _WEIGHTS_T, axis=1)


def three_halves_map(a: float, c_q: float, nu: float,
                     nodes: int = config.MAP_NODES) -> tuple[np.ndarray, np.ndarray]:
    """log F on a grid of log V for the 3/2 model.

    Ito's formula for log V gives (c_Q + nu^2/2) int E[V] dt = a tau + y - E[log V_tau], and the
    reciprocal square-root law gives its derivative in y = log V as 1F1(1, 1 + d, -mu), with
    d = 1 + 2 c_Q / nu^2 and mu = 2 a e^{-y} / (nu^2 (e^{a tau} - 1)).
    """
    d = 1.0 + 2.0 * c_q / nu**2
    y = np.linspace(-24.0, 12.0, 8 * (nodes - 1) + 1)
    mu = 2.0 * a / nu**2 / np.expm1(TAU * a) * np.exp(-y)
    slope = hyp1f1(1.0, 1.0 + d, -mu)
    integral = cumulative_simpson(slope, x=y, initial=d / mu[0])
    return y, 0.5 * np.log(integral / (TAU * (c_q + 0.5 * nu**2)))


def moment_map(model: str, kappa: float, theta: float, kappa_q: float, vol_vol: float) -> np.ndarray:
    """Coefficients (c0, c1, c2) of F^2 = c0 + c1 u + c2 u^2 under Q with fixed kappa * theta.

    u is V for Heston and the GARCH diffusion and sigma (or Y) for the volatility states.
    """
    a = kappa * theta
    generator = np.zeros((4, 4))
    generator[1, :2] = a, -kappa_q
    if model in ("heston", "garch"):
        generator[3, 1] = 1.0
    elif model in ("signed_gaussian", "linear_logsv"):
        generator[2, 1:3] = 2.0 * a, -2.0 * kappa_q
        if model == "signed_gaussian":
            generator[2, 0] = vol_vol**2
        else:
            generator[2, 2] += vol_vol**2
        generator[3, 2] = 1.0
    else:
        raise ValueError(f"no closed moment system for {model!r}")
    return expm(TAU * generator)[3, :3] / TAU
