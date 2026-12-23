"""Black (1976) prices, vegas, deltas and implied volatilities in units of the forward.

All prices are undiscounted and divided by the forward; ``k`` is log(K/F) and
``t`` the time to expiry in years.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def _d1(k: np.ndarray, t: np.ndarray, vol: np.ndarray) -> np.ndarray:
    total = np.maximum(vol * np.sqrt(t), 1e-12)
    return -k / total + 0.5 * total


def price(k: np.ndarray, t: np.ndarray, vol: np.ndarray, is_call: np.ndarray) -> np.ndarray:
    """Black price divided by the forward."""
    k, t, vol = np.asarray(k, float), np.asarray(t, float), np.asarray(vol, float)
    d1 = _d1(k, t, vol)
    d2 = d1 - vol * np.sqrt(t)
    strike = np.exp(k)
    call = ndtr(d1) - strike * ndtr(d2)
    put = strike * ndtr(-d2) - ndtr(-d1)
    return np.where(is_call, call, put)


def vega(k: np.ndarray, t: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Derivative of the forward-unit price with respect to volatility."""
    d1 = _d1(np.asarray(k, float), np.asarray(t, float), np.asarray(vol, float))
    return np.sqrt(t) * np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)


def forward_delta(k: np.ndarray, t: np.ndarray, vol: np.ndarray, is_call: np.ndarray) -> np.ndarray:
    """Black forward delta: N(d1) for calls and N(d1) - 1 for puts."""
    d1 = _d1(np.asarray(k, float), np.asarray(t, float), np.asarray(vol, float))
    return np.where(is_call, ndtr(d1), ndtr(d1) - 1.0)


def implied_vol(value: np.ndarray, k: np.ndarray, t: np.ndarray, is_call: np.ndarray) -> np.ndarray:
    """Invert forward-unit prices by safeguarded Newton iteration on out-of-the-money values.

    Returns NaN where the price is outside the no-arbitrage bounds (within rounding).
    """
    value, k, t, is_call = np.broadcast_arrays(
        np.asarray(value, float), np.asarray(k, float), np.asarray(t, float), np.asarray(is_call, bool))
    otm_call = k >= 0
    # parity: call - put = 1 - K/F
    parity = 1.0 - np.exp(k)
    target = np.where(is_call == otm_call, value, np.where(otm_call, value + parity, value - parity))
    upper = np.where(otm_call, 1.0, np.exp(k))
    valid = (target > 1e-300) & (target < upper)
    low, high = np.full(k.shape, 1e-6), np.full(k.shape, 20.0)
    vol = np.full(k.shape, 0.3)
    for _ in range(100):
        diff = price(k, t, vol, otm_call) - target
        high = np.where(diff > 0, vol, high)
        low = np.where(diff <= 0, vol, low)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = vol - diff / vega(k, t, vol)
        inside = np.isfinite(newton) & (newton > low) & (newton < high)
        step = np.where(inside, newton, 0.5 * (low + high))
        if np.all(np.abs(step - vol) <= 1e-14 * np.maximum(vol, 1.0)):
            vol = step
            break
        vol = step
    return np.where(valid, vol, np.nan)
