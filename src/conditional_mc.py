"""Conditional Monte Carlo of the seven specifications (Section 7.5, Appendix E).

Conditionally on the path of the state driver W^y = rho W0 + sqrt(1 - rho^2) W1, the log forward
return is M + Sigma Z with Z standard normal, so that option values follow from the capped payoff
in closed form (equations (82)-(84)). Only the running M and Sigma^2 of each path are stored.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import ndtr

from src import config
from src.specs import OU_STATE, SVParams

NEWTON_TOL = 1e-12
NEWTON_MAX_ITER = 100

Step = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None]


def steps_in_interval(delta: float, refine: int = 1) -> int:
    """Number of equal time steps of an interval of ``delta`` years between observation dates."""
    return refine * config.MC_STEP_BASE * (math.floor(config.MC_STEP_RATE * delta) + 1)


def effective_correlation(p: SVParams, dt: float) -> float:
    """rho~ of one step; the exact OU transition rescales rho by sqrt(2 tanh(kappa dt / 2) / (kappa dt))."""
    if p.model not in OU_STATE:
        return p.rho
    return p.rho * math.sqrt(2.0 * math.tanh(0.5 * p.kappa * dt) / (p.kappa * dt))


@njit
def _accumulate(m: np.ndarray, var: np.ndarray, i: int, g0: float, g1: float, z: float,
                rt: float, dt: float) -> None:
    """Add one step to M and Sigma^2 with the trapezoidal variance (85)."""
    s2 = (1.0 - rt * rt) * 0.5 * dt * (g0 * g0 + g1 * g1)
    m[i] += rt * g0 * math.sqrt(dt) * z - 0.5 * rt * rt * g0 * g0 * dt - 0.5 * s2
    var[i] += s2


@njit
def ou_step(xi: np.ndarray, g: np.ndarray, m: np.ndarray, var: np.ndarray, z: np.ndarray,
            decay: float, mean: float, sd: float, rt: float, dt: float, exponential: bool) -> None:
    """Exact transition (86) of Y (``exponential`` False) or log sigma for the paths z and -z."""
    n = z.size
    for i in range(2 * n):
        shock = z[i] if i < n else -z[i - n]
        x = xi[i] + decay * (mean - xi[i]) + sd * shock
        g1 = math.exp(x) if exponential else x
        _accumulate(m, var, i, g[i], g1, shock, rt, dt)
        xi[i] = x
        g[i] = g1


@njit
def solve_log_step(rhs: float, start: float, dt_a: float, dt_c: float) -> float:
    """Root x of x - dt_a exp(-x) + dt_c exp(x) = rhs (87) by bracketed Newton; NaN if not found."""
    low = rhs - dt_c * math.exp(rhs)
    high = rhs + dt_a * math.exp(-rhs)
    x = min(max(start, low), high)
    for _ in range(NEWTON_MAX_ITER):
        down = dt_a * math.exp(-x)
        up = dt_c * math.exp(x)
        value = x - down + up - rhs
        if value > 0.0:
            high = x
        else:
            low = x
        new = x - value / (1.0 + down + up)
        if not low <= new <= high:
            new = 0.5 * (low + high)
        if abs(new - x) <= NEWTON_TOL:
            return new
        x = new
    return np.nan


@njit
def log_step(xi: np.ndarray, g: np.ndarray, m: np.ndarray, var: np.ndarray, z: np.ndarray,
             a: float, b: float, c: float, vol: float, rt: float, dt: float, half: float) -> int:
    """Drift-implicit step (87) of xi = log X with g = exp(half * xi); returns the failed solves."""
    n = z.size
    failed = 0
    drift = dt * (b - 0.5 * vol * vol)
    scale = vol * math.sqrt(dt)
    for i in range(2 * n):
        shock = z[i] if i < n else -z[i - n]
        x = solve_log_step(xi[i] + drift + scale * shock, xi[i], dt * a, dt * c)
        if not math.isfinite(x):
            failed += 1
        g1 = math.exp(half * x)
        _accumulate(m, var, i, g[i], g1, shock, rt, dt)
        xi[i] = x
        g[i] = g1
    return failed


@njit
def three_halves_step(xi: np.ndarray, g: np.ndarray, m: np.ndarray, var: np.ndarray, z: np.ndarray,
                      a: float, c: float, nu: float, rt: float, dt: float) -> None:
    """Drift-implicit step (89) of xi = V^(-1/2): the positive root of a quadratic."""
    n = z.size
    alpha = 1.0 + 0.5 * a * dt
    pull = (4.0 * c + 3.0 * nu * nu) * dt / 8.0
    scale = 0.5 * nu * math.sqrt(dt)
    for i in range(2 * n):
        shock = z[i] if i < n else -z[i - n]
        r = xi[i] - scale * shock
        root = math.sqrt(r * r + 4.0 * alpha * pull)
        # the two forms of the root avoid cancellation
        x = (r + root) / (2.0 * alpha) if r >= 0.0 else 2.0 * pull / (root - r)
        g1 = 1.0 / x
        _accumulate(m, var, i, g[i], g1, shock, rt, dt)
        xi[i] = x
        g[i] = g1


@njit
def heston_step(v: np.ndarray, m: np.ndarray, var: np.ndarray, z: np.ndarray, kappa: float,
                theta: float, nu: float, rho: float, dt: float, switch: float) -> int:
    """Andersen quadratic-exponential step with martingale correction (90).

    The exponential branch uses the uniform Phi(z), mirrored for the antithetic path. Returns the
    number of paths whose exponential moment is infinite.
    """
    n = z.size
    infinite = 0
    decay = math.exp(-kappa * dt)
    var_slope = nu * nu * decay * (1.0 - decay) / kappa
    var_level = theta * nu * nu * (1.0 - decay) ** 2 / (2.0 * kappa)
    weight = rho / nu * (1.0 + 0.5 * kappa * dt) - 0.25 * rho * rho * dt
    for i in range(2 * n):
        shock = z[i] if i < n else -z[i - n]
        v0 = v[i]
        mean = theta + (v0 - theta) * decay
        psi = (v0 * var_slope + var_level) / (mean * mean)
        if psi <= switch:
            inv = 2.0 / psi
            b2 = inv - 1.0 + math.sqrt(inv) * math.sqrt(inv - 1.0)
            a = mean / (1.0 + b2)
            v1 = a * (math.sqrt(b2) + shock) ** 2
            room = 1.0 - 2.0 * weight * a
            if room > 0.0:
                log_moment = weight * a * b2 / room - 0.5 * math.log(room)
            else:
                log_moment = np.inf
        else:
            atom = (psi - 1.0) / (psi + 1.0)
            beta = (1.0 - atom) / mean
            survival = 0.5 * math.erfc(shock / math.sqrt(2.0))
            v1 = math.log((1.0 - atom) / survival) / beta if survival < 1.0 - atom else 0.0
            if weight < beta:
                log_moment = math.log(atom + (1.0 - atom) * beta / (beta - weight))
            else:
                log_moment = np.inf
        if not math.isfinite(log_moment):
            infinite += 1
        s2 = (1.0 - rho * rho) * 0.5 * dt * (v0 + v1)
        m[i] += weight * v1 - log_moment - 0.5 * s2
        var[i] += s2
        v[i] = v1
    return infinite


def lognormal_coefficients(p: SVParams) -> tuple[float, float, float, float]:
    """(A, B, C, v_X) of dX = (A + B X - C X^2) dt + v_X X dW for X = sigma (LogSV) or V (GARCH)."""
    if p.model == "quad_logsv":
        return p.kappa * p.theta, p.kappa2 * p.theta - p.kappa, p.kappa2, p.v
    if p.model in ("linear_logsv", "garch"):
        return p.kappa * p.theta, -p.kappa, 0.0, p.v
    raise ValueError(f"{p.model} is not a lognormal-type specification")


def _initial_state(p: SVParams, paths: int) -> tuple[np.ndarray, np.ndarray]:
    """Coordinate of the scheme and g at time zero."""
    if p.model == "heston":
        xi, g = p.x0, math.sqrt(p.x0)
    elif p.model == "signed_gaussian":
        xi, g = p.x0, p.x0
    elif p.model == "three_halves":
        xi, g = 1.0 / math.sqrt(p.x0), math.sqrt(p.x0)
    else:
        xi, g = math.log(p.x0), p.initial_volatility
    return np.full(paths, xi), np.full(paths, g)


def _stepper(p: SVParams, dt: float) -> Step:
    """One time step of length ``dt`` updating (state, g, M, Sigma^2) from the shocks of the pairs."""
    rt = effective_correlation(p, dt)
    if p.model == "heston":
        def step(state, g, m, var, z):
            if heston_step(state, m, var, z, p.kappa, p.theta, p.volvol, p.rho, dt, config.QE_PSI):
                raise ValueError(f"infinite exponential moment in the QE scheme: {p}, dt={dt}")
    elif p.model in OU_STATE:
        decay = -math.expm1(-p.kappa * dt)
        sd = p.volvol * math.sqrt(-math.expm1(-2.0 * p.kappa * dt) / (2.0 * p.kappa))

        def step(state, g, m, var, z):
            ou_step(state, g, m, var, z, decay, p.theta, sd, rt, dt, p.model == "exp_ou")
    elif p.model == "three_halves":
        def step(state, g, m, var, z):
            three_halves_step(state, g, m, var, z, p.kappa, p.theta, p.volvol, rt, dt)
    else:
        a, b, c, vol = lognormal_coefficients(p)
        half = 0.5 if p.model == "garch" else 1.0

        def step(state, g, m, var, z):
            if log_step(state, g, m, var, z, a, b, c, vol, rt, dt, half):
                raise FloatingPointError(f"implicit step did not converge: {p}, dt={dt}")
    return step


def simulate(p: SVParams, times: np.ndarray, pairs: int = config.MC_PAIRS,
             seed: int | Sequence[int] = config.SEED, refine: int = 1
             ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (M, Sigma^2) of the 2 * ``pairs`` paths at each of the increasing observation times.

    Path i + pairs is the antithetic partner of path i. The arrays are the running accumulators:
    they are overwritten when the iteration continues.
    """
    times = np.asarray(times, float)
    if times.size == 0 or np.any(np.diff(times, prepend=0.0) <= 0):
        raise ValueError("observation times must be positive and increasing")
    rng = np.random.default_rng(seed)
    state, g = _initial_state(p, 2 * pairs)
    m, var = np.zeros(2 * pairs), np.zeros(2 * pairs)
    start = 0.0
    for end in times:
        count = steps_in_interval(end - start, refine)
        step = _stepper(p, (end - start) / count)
        for _ in range(count):
            step(state, g, m, var, rng.standard_normal(pairs))
        start = end
        yield m, var


def conditional_payoff(m: np.ndarray, var: np.ndarray, k: float) -> np.ndarray:
    """E[min(exp(M + Sigma Z), exp(k))] per path (equations (82)-(84) with X* = -k)."""
    sigma = np.sqrt(var)
    forward = np.exp(m + 0.5 * var)
    strike = math.exp(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = (m - k) / sigma
    smooth = forward * ndtr(-d2 - sigma) + strike * ndtr(d2)
    return np.where(sigma > 0, smooth, np.minimum(forward, strike))


def pair_statistics(values: np.ndarray) -> tuple[float, float]:
    """Mean and standard error from the independent antithetic pair averages."""
    pairs = values.size // 2
    average = 0.5 * (values[:pairs] + values[pairs:])
    return float(average.mean()), float(average.std(ddof=1) / math.sqrt(pairs))


@dataclass(frozen=True)
class MCPrices:
    """Forward-unit prices per contract and E[S_T / F] per distinct expiry, with standard errors."""

    prices: np.ndarray
    se: np.ndarray
    forward: np.ndarray
    forward_se: np.ndarray


def mc_prices(p: SVParams, ttm: np.ndarray, k: np.ndarray, is_call: np.ndarray,
              pairs: int = config.MC_PAIRS, seed: int | Sequence[int] = config.SEED,
              refine: int = 1) -> MCPrices:
    """Conditional Monte Carlo prices over the forward; calls are 1 - E[Pi], puts e^k - E[Pi]."""
    ttm, k, is_call = np.broadcast_arrays(np.asarray(ttm, float), np.asarray(k, float),
                                          np.asarray(is_call, bool))
    times = np.unique(ttm)
    values, errors = np.empty(k.shape), np.empty(k.shape)
    forward, forward_se = np.empty(times.size), np.empty(times.size)
    for j, (m, var) in enumerate(simulate(p, times, pairs, seed, refine)):
        forward[j], forward_se[j] = pair_statistics(np.exp(m + 0.5 * var))
        for i in np.flatnonzero(ttm == times[j]):
            intrinsic = 1.0 if is_call[i] else math.exp(k[i])
            values[i], errors[i] = pair_statistics(intrinsic - conditional_payoff(m, var, float(k[i])))
    return MCPrices(values, errors, forward, forward_se)
