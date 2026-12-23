"""Spectral semi-analytic pricing: Chebyshev collocation of the transform PDE (49),
matrix-exponential time integration and the capped-payoff Fourier integral (52).

The end conditions, rational Heston map and frequency bands follow Appendix C.3 and
the authors' module stochvolmodels/pricers/chebyshev_pricer.py.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm

from src import config
from src.specs import LOG_STATE, SVParams, coefficients, domain_width, initial_coordinate

Transform = Callable[[np.ndarray, np.ndarray], np.ndarray]


class TransformError(FloatingPointError):
    """The computed transform is not finite or violates |E| <= 1."""


@lru_cache(maxsize=64)
def chebyshev_basis(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chebyshev-Lobatto points z_j = cos(j pi / n), barycentric weights and D (Berrut-Trefethen)."""
    z = np.cos(np.arange(n + 1) * np.pi / n)
    if n % 2 == 0:
        z[n // 2] = 0.0
    w = (-1.0) ** np.arange(n + 1)
    w[[0, -1]] *= 0.5
    d = (w[None, :] / w[:, None]) / (z[:, None] - z[None, :] + np.eye(n + 1))
    d -= np.diag(d.sum(axis=1))
    return z, w, d


def interpolation_row(x: float, n: int) -> np.ndarray:
    """Row of the barycentric interpolant at x in [-1, 1] (iota_0 of Section 5)."""
    z, w, _ = chebyshev_basis(n)
    nearest = int(np.argmin(np.abs(x - z)))
    if abs(x - z[nearest]) < 1e-13:
        return np.eye(n + 1)[nearest]
    weights = w / (x - z)
    return weights / weights.sum()


def operator(p: SVParams, degree: int, width: float, chi: float = config.HESTON_CHI
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parts of M_Phi = base - Phi cross + Phi (1 + Phi) / 2 diag(g2), and the initial row."""
    z, _, d_unit = chebyshev_basis(degree)
    x0 = initial_coordinate(p)
    if p.model == "heston":
        # rational map V = chi Vbar (1 + z) / (1 - z + 2 chi)
        scale = chi * width
        y = scale * (1 + z) / (1 - z + 2 * chi)
        dz = 2 * (1 + chi) * scale / (scale + y) ** 2
        d2 = dz[:, None] ** 2 * (d_unit @ d_unit) - (2 * dz / (scale + y))[:, None] * d_unit
        d1 = dz[:, None] * d_unit
        d2[0] = 0.0  # zero second derivative at the cap; V = 0 keeps the limiting equation
        row = interpolation_row(2 * (1 + chi) * x0 / (scale + x0) - 1.0, degree)
    else:
        y = width * z
        d1 = d_unit / width
        d2 = d1 @ d1
        row = interpolation_row(x0 / width, degree)
        if p.model in LOG_STATE:
            # continuation linear in the level (lower end) and its reciprocal (upper end)
            d2[-1] = d1[-1]
            d2[0] = -d1[0]
        else:
            # zero slope at both ends: eliminate the end values
            ends, inner = [0, degree], slice(1, -1)
            extend = np.eye(degree + 1)[:, inner]
            extend[ends] = -np.linalg.solve(d1[ends][:, ends], d1[ends, inner])
            d1, d2, row, y = d1[inner] @ extend, d2[inner] @ extend, row @ extend, y[inner]
    drift, var, cov, g2 = coefficients(p, y)
    return drift[:, None] * d1 + 0.5 * var[:, None] * d2, cov[:, None] * d1, g2, row


def matrix_exponential_action(matrices: np.ndarray, row: np.ndarray, times: np.ndarray) -> np.ndarray:
    """row . exp(t A) . 1 for a stack of matrices A, one eigendecomposition per matrix.

    Matrices whose decomposition fails the checks of Appendix C.4 are recomputed by
    scaling and squaring. Returns shape (len(times), len(matrices)).
    """
    count, n, _ = matrices.shape
    values = np.empty((times.size, count), dtype=complex)
    safe = np.zeros(count, dtype=bool)
    try:
        eigenvalues, vectors = np.linalg.eig(matrices)
        with np.errstate(over="ignore", invalid="ignore"):
            coefficient = (row @ vectors) * np.linalg.solve(vectors, np.ones((count, n, 1)))[:, :, 0]
            values[:] = (np.exp(times[:, None, None] * eigenvalues) * coefficient).sum(axis=2)
            safe = ((np.abs(coefficient.sum(axis=1) - 1) <= config.EIG_SUM_TOL)
                    & (np.abs(coefficient).sum(axis=1) <= 1e6)
                    & (eigenvalues.real.max(axis=1) <= config.EIG_REAL_TOL)
                    & (np.abs(values).max(axis=0) <= 1 + config.EIG_BOUND_TOL))
    except np.linalg.LinAlgError:
        pass
    for j in np.flatnonzero(~safe):
        for i, t in enumerate(times):
            values[i, j] = row @ expm(t * matrices[j]).sum(axis=1)
    return values


def frequency_grids(p: SVParams, degree: int, width: float, u: np.ndarray
                    ) -> list[tuple[np.ndarray, float, float]]:
    """(mask, width, chi) of the point set used for each frequency band (Appendix C.3)."""
    everything = np.ones(u.shape, dtype=bool)
    if p.model == "heston":
        inverse = np.minimum(u / p.volvol, (1 + u**2) / (2 * p.kappa))
        layers = np.maximum(1.0, width * inverse / (4 * degree))
        chis = config.HESTON_CHI * np.exp2(-np.ceil(np.log2(layers)))
        return [(chis == chi, width, float(chi)) for chi in np.unique(chis)]
    if p.model == "signed_gaussian":
        band = np.exp2(np.floor(np.log2(np.maximum(1.0, u))))
        span = abs(p.x0) + 8 * np.sqrt(p.volvol / band) + 2 * p.kappa * abs(p.theta) / (p.volvol * band)
        widths = width * np.minimum(1.0, span / width)
        return [(widths == w, float(w), config.HESTON_CHI) for w in np.unique(widths)]
    return [(everything, width, config.HESTON_CHI)]


def transform(p: SVParams, ttms: np.ndarray, phi: np.ndarray, degree: int = config.CHEB_DEGREE,
              width: float | None = None) -> np.ndarray:
    """E(tau, y0; Phi) = E[exp(-Phi X_tau)] of the log forward return, shape (len(ttms), len(phi))."""
    ttms = np.asarray(ttms, float)
    phi = np.asarray(phi, complex)
    if np.any(ttms < 0) or np.any((phi.real < -1 - 1e-12) | (phi.real > 1e-12)):
        raise ValueError("require ttm >= 0 and -1 <= Re(Phi) <= 0")
    if p.volvol <= 0:
        raise ValueError("volatility of volatility must be positive")
    width = domain_width(p) if width is None else width
    if p.model == "heston" and p.x0 >= width:
        raise ValueError("Heston variance cap must exceed V0")
    values = np.empty((ttms.size, phi.size), dtype=complex)
    for mask, band_width, chi in frequency_grids(p, degree, width, np.abs(phi.imag)):
        index = np.flatnonzero(mask)
        base, cross, g2, row = operator(p, degree, band_width, chi)
        diag = np.arange(g2.size)
        for start in range(0, index.size, 32):
            chunk = index[start:start + 32]
            f = phi[chunk]
            matrices = base - f[:, None, None] * cross
            matrices[:, diag, diag] += (0.5 * f * (1 + f))[:, None] * g2
            values[:, chunk] = matrix_exponential_action(matrices, row, ttms)
    return values


@lru_cache(maxsize=16)
def fourier_panels(order: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Gauss-Legendre nodes and weights on each panel of the frequency axis."""
    x, w = leggauss(order)
    edges = config.PANEL_EDGES
    return tuple((0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w) for a, b in zip(edges[:-1], edges[1:]))


def fourier_prices(transform_fn: Transform, ttm: np.ndarray, k: np.ndarray, is_call: np.ndarray,
                   order: int = config.QUAD_ORDER, tail_tol: float = config.FOURIER_TAIL_TOL) -> np.ndarray:
    """Undiscounted option prices over the forward by equations (52)-(53).

    ``transform_fn(times, phi)`` returns E[exp(-phi X)] of shape (len(times), len(phi));
    ``k`` = log(K/F) so that the X* of the paper is -k.
    """
    ttm, k, is_call = np.broadcast_arrays(np.asarray(ttm, float), np.asarray(k, float),
                                          np.asarray(is_call, bool))
    times, which = np.unique(ttm, return_inverse=True)
    integral = np.zeros(k.shape)
    for u, weight in fourier_panels(order):
        phi = 1j * u - 0.5
        values = transform_fn(times, phi)
        if not np.isfinite(values).all() or np.abs(values).max() > 1 + 1e-6:
            raise TransformError("transform is not finite or exceeds the martingale bound")
        damped = weight / (u**2 + 0.25)
        integral += np.real(np.exp(phi[None, :] * k[:, None]) * values[which]) @ damped
        if (np.abs(values).max(axis=0) / (u**2 + 0.25)).max() < tail_tol:
            break
    capped = np.exp(k) / np.pi * integral
    return np.where(is_call, 1.0 - capped, np.exp(k) - capped)


def prices(p: SVParams, ttm: np.ndarray, k: np.ndarray, is_call: np.ndarray,
           degree: int = config.CHEB_DEGREE, order: int = config.QUAD_ORDER,
           tail_tol: float = config.FOURIER_TAIL_TOL) -> np.ndarray:
    """Spectral prices over the forward; see ``fourier_prices`` for the arguments."""
    return fourier_prices(lambda t, phi: transform(p, t, phi, degree), ttm, k, is_call, order, tail_tol)


def inverse_prices(p: SVParams, ttm: np.ndarray, k: np.ndarray, is_call: np.ndarray,
                   degree: int = config.CHEB_DEGREE, order: int = config.QUAD_ORDER) -> np.ndarray:
    """Coin-settled (inverse) option prices in units of the underlying with unit discount.

    Under the stock-numeraire measure the inverse call is 1 - U~ and the inverse put
    K/F - U~ with U~ = U / F; for a true martingale this equals the forward-unit price.
    """
    return prices(p, ttm, k, is_call, degree, order)
