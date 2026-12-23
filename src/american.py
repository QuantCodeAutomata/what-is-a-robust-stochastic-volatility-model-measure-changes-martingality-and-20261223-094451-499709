"""Finite-difference lognormal pricing with cash distributions, used to remove the
early-exercise premium of American ETF options (Section 7.1, footnote)."""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import brentq, least_squares

from src import config


def fd_price(spot: float, strike: float, ttm: float, rate: float, vol: float, is_call: bool,
             div_times: np.ndarray, div_amounts: np.ndarray, american: bool = True,
             grid: tuple[int, int] = config.AMERICAN_GRID) -> float:
    """Option price under lognormal dynamics between cash distributions.

    ``div_times`` are ex-dates in years from valuation inside (0, ttm]. A log-spot grid
    is marched backwards with implicit steps; at an ex-date the value is re-read at the
    spot less the distribution.
    """
    n_space, n_time = grid
    half = max(5.0 * vol * np.sqrt(ttm), 0.3)
    x = np.linspace(np.log(spot) - half, np.log(spot) + half, n_space + 1)
    dx = x[1] - x[0]
    s = np.exp(x)
    payoff = np.maximum(s - strike, 0.0) if is_call else np.maximum(strike - s, 0.0)
    values = payoff.copy()
    times = np.asarray(div_times, float)
    knots = np.unique(np.concatenate(([0.0, ttm], times[(times > 0) & (times <= ttm)])))
    for left, right in zip(knots[-2::-1], knots[:0:-1]):
        # distribution paid at the right end of the interval
        amount = float(np.sum(np.asarray(div_amounts, float)[np.isclose(times, right)]))
        if amount > 0:
            values = np.interp(np.log(np.maximum(s - amount, s[0])), x, values)
            if american:
                values = np.maximum(values, payoff)
        steps = max(2, int(np.ceil(n_time * (right - left) / ttm)))
        dt = (right - left) / steps
        a = 0.5 * vol**2 / dx**2
        b = (rate - 0.5 * vol**2) / (2 * dx)
        values = _solve(values, payoff, -dt * (a - b), 1 + dt * (2 * a + rate), -dt * (a + b), steps, american)
    return float(np.interp(np.log(spot), x, values))


@njit(cache=False)
def _solve(start: np.ndarray, payoff: np.ndarray, lower: float, diag: float, upper: float,
           steps: int, american: bool) -> np.ndarray:
    """Implicit steps with a projected tridiagonal solve; end values are intrinsic."""
    n = start.size
    values = start.copy()
    c = np.empty(n)
    d = np.empty(n)
    for _ in range(steps):
        c[0] = 0.0
        d[0] = payoff[0]
        for i in range(1, n - 1):
            denom = diag - lower * c[i - 1]
            c[i] = upper / denom
            d[i] = (values[i] - lower * d[i - 1]) / denom
        values[0] = payoff[0]
        values[n - 1] = payoff[n - 1]
        for i in range(n - 2, 0, -1):
            values[i] = d[i] - c[i] * values[i + 1]
        if american:
            for i in range(n):
                values[i] = max(values[i], payoff[i])
    return values


def implied_spot_vol(strike: float, call_mid: float, put_mid: float, ttm: float, rate: float,
                     div_times: np.ndarray, div_amounts: np.ndarray) -> tuple[float, float] | None:
    """Spot and volatility whose American prices match the call and put midpoints."""
    discount = np.exp(-rate * ttm)
    pv = float(np.sum(div_amounts * np.exp(-rate * div_times)))
    guess_spot = call_mid - put_mid + strike * discount + pv
    guess_vol = np.clip((call_mid + put_mid) / guess_spot * np.sqrt(np.pi / 2 / ttm), 0.03, 2.0)

    def residual(z: np.ndarray) -> np.ndarray:
        spot, vol = z
        return np.array([fd_price(spot, strike, ttm, rate, vol, True, div_times, div_amounts) - call_mid,
                         fd_price(spot, strike, ttm, rate, vol, False, div_times, div_amounts) - put_mid])

    fit = least_squares(residual, [guess_spot, guess_vol], x_scale=[0.01 * guess_spot, 0.01],
                        bounds=([0.5 * guess_spot, 0.01], [1.5 * guess_spot, 4.0]), xtol=1e-9)
    if np.abs(fit.fun).max() > 0.005 * (call_mid + put_mid) + 0.01:
        return None
    return float(fit.x[0]), float(fit.x[1])


def early_exercise_premium(spot: float, strike: float, mid: float, ttm: float, rate: float,
                           is_call: bool, div_times: np.ndarray, div_amounts: np.ndarray) -> float | None:
    """American less European price at the implied volatility of the midpoint."""
    def gap(vol: float) -> float:
        return fd_price(spot, strike, ttm, rate, vol, is_call, div_times, div_amounts) - mid

    low, high = 0.01, 3.0
    if gap(low) > 0 or gap(high) < 0:
        return None
    vol = brentq(gap, low, high, xtol=1e-6)
    american = fd_price(spot, strike, ttm, rate, vol, is_call, div_times, div_amounts)
    european = fd_price(spot, strike, ttm, rate, vol, is_call, div_times, div_amounts, american=False)
    return max(american - european, 0.0)
