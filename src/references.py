"""References independent of the spectral method: closed-form transforms (Heston 1993,
Schoebel-Zhu 1999, Carr-Sun 2007) and finite differences of the transform PDE (49) (Appendix C.6).

All transforms are E[exp(-phi X_tau)] of the log forward return X with shape (len(ttms), len(phi)),
-1 <= Re(phi) <= 0.
"""

from __future__ import annotations

import mpmath
import numpy as np
from scipy.linalg.lapack import zgttrf, zgttrs

from src import black, config, spectral
from src.specs import SVParams, coefficients

CLOSED_FORM_MODELS = ("heston", "signed_gaussian", "three_halves")
FD_MODELS = ("exp_ou", "linear_logsv", "quad_logsv", "garch")


def heston_transform(p: SVParams, ttms: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Heston (1993) transform in the form that stays on the principal branch of the logarithm."""
    tau = np.asarray(ttms, float)[:, None]
    phi = np.asarray(phi, complex)
    nu2 = p.volvol**2
    b = p.kappa + p.dep * p.volvol * phi
    d = np.sqrt(b**2 - nu2 * phi * (1 + phi))
    g = (b - d) / (b + d)
    decay = np.exp(-d * tau)
    slope = (b - d) / nu2 * (1 - decay) / (1 - g * decay)
    level = p.kappa * p.theta / nu2 * ((b - d) * tau - 2 * np.log((1 - g * decay) / (1 - g)))
    return np.exp(level + slope * p.x0)


def signed_gaussian_transform(p: SVParams, ttms: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Schoebel-Zhu (1999) transform exp(A + B Y0 + C Y0^2).

    With q = phi (1 + phi), b = kappa + rho nu phi, d^2 = b^2 - nu^2 q and r = b / d the Riccati
    system C' = 2 nu^2 C^2 - 2 b C + q / 2, B' = 2 kappa theta C - (b - 2 nu^2 C) B,
    A' = kappa theta B + nu^2 (C + B^2 / 2) integrates in elementary functions.
    """
    tau = np.asarray(ttms, float)[:, None]
    phi = np.asarray(phi, complex)
    q = phi * (1 + phi)
    b = p.kappa + p.dep * p.volvol * phi
    d = np.sqrt(b**2 - p.volvol**2 * q)
    r = b / d
    e = np.exp(-d * tau)
    denominator = (d + b) + (d - b) * e**2
    curvature = 0.5 * q * (1 - e**2) / denominator
    slope = p.kappa * p.theta * q * (1 - e) ** 2 / (d * denominator)
    # (sinh(d tau) + 2 r (cosh(d tau) - 1)) / (cosh(d tau) + r sinh(d tau)) in decaying exponentials
    ratio = ((1 - e**2) + 2 * r * (1 - e) ** 2) / ((1 + r) + (1 - r) * e**2)
    integral = (p.kappa * p.theta) ** 2 * q / (2 * d**2) * (tau - ratio / d)
    level = integral + 0.5 * (b - d) * tau - 0.5 * np.log(denominator / (2 * d))
    return np.exp(level + slope * p.x0 + curvature * p.x0**2)


def three_halves_transform(p: SVParams, ttms: np.ndarray, phi: np.ndarray,
                           digits: int = config.HYP1F1_DIGITS) -> np.ndarray:
    """Carr-Sun (2007) transform Gamma(g - a) / Gamma(g) z^a M(a, g, -z) of the 3/2 model.

    Here dV = V (kappa - c V) dt + nu V^{3/2} dW; the confluent hypergeometric function is
    evaluated in arbitrary precision. At phi = -1 the value is E[S_tau] / S_0, which is below one
    when rho nu - nu^2 / 2 > c.
    """
    ttms = np.asarray(ttms, float)
    phi = np.asarray(phi, complex)
    values = np.empty((ttms.size, phi.size), dtype=complex)
    with mpmath.workdps(digits):
        nu2 = mpmath.mpf(p.volvol) ** 2
        for j, f in enumerate(phi):
            f = mpmath.mpc(f.real, f.imag)
            mu = 0.5 + (p.theta + p.dep * p.volvol * f) / nu2
            root = mpmath.sqrt(mu**2 - f * (1 + f) / nu2)
            alpha, gamma = root - mu, 1 + 2 * root
            log_ratio = mpmath.loggamma(gamma - alpha) - mpmath.loggamma(gamma)
            for i, t in enumerate(ttms):
                if t == 0:
                    values[i, j] = 1.0
                    continue
                integrated = p.x0 * mpmath.expm1(p.kappa * mpmath.mpf(t)) / p.kappa
                z = 2 / (nu2 * integrated)
                values[i, j] = complex(mpmath.exp(log_ratio + alpha * mpmath.log(z))
                                       * mpmath.hyp1f1(alpha, gamma, -z, maxterms=10**6))
    return values


def closed_form_transform(p: SVParams, ttms: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Closed-form transform of the Heston, signed Gaussian or 3/2 model."""
    functions = {"heston": heston_transform, "signed_gaussian": signed_gaussian_transform,
                 "three_halves": three_halves_transform}
    return functions[p.model](p, ttms, phi)


def fd_transform(p: SVParams, ttms: np.ndarray, phi: np.ndarray, intervals: int, steps: int) -> np.ndarray:
    """Finite-difference solution of the transform PDE (49) on a uniform mesh in the log state.

    Three-point central differences, artificial diffusion only where the cell Peclet number
    exceeds two, zero slope at both ends, Crank-Nicolson with the first step replaced by two
    implicit half-steps. All frequencies are solved as one block tridiagonal system.
    """
    if p.model not in FD_MODELS:
        raise ValueError(f"no finite-difference reference for {p.model!r}")
    ttms = np.asarray(ttms, float)
    phi = np.asarray(phi, complex)
    # the bounds are in log volatility and the GARCH coordinate is log variance
    scale = 2.0 if p.model == "garch" else 1.0
    y = np.linspace(*(scale * bound for bound in config.FD_LOG_VOL_BOUNDS), intervals + 1)
    origin = int(np.argmin(np.abs(y)))
    if abs(y[origin]) > 1e-9:
        raise ValueError("the initial state must be a mesh node")
    h = y[1] - y[0]
    drift, var, cov, g2 = coefficients(p, y)
    total_drift = drift[None, :] - phi[:, None] * cov[None, :]
    diffusion = np.maximum(0.5 * var, 0.5 * h * np.abs(total_drift.real))
    lower = diffusion / h**2 - total_drift / (2 * h)
    upper = diffusion / h**2 + total_drift / (2 * h)
    diagonal = -2 * diffusion / h**2 + (0.5 * phi * (1 + phi))[:, None] * g2
    upper[:, 0], lower[:, -1] = 2 * diffusion[:, 0] / h**2, 2 * diffusion[:, -1] / h**2
    lower[:, 0] = upper[:, -1] = 0.0  # no coupling between the blocks of different frequencies
    lower, diagonal, upper = lower.ravel()[1:], diagonal.ravel(), upper.ravel()[:-1]
    values = np.empty((ttms.size, phi.size), dtype=complex)
    for i, t in enumerate(ttms):
        half = 0.5 * t / steps
        *factors, info = zgttrf(-half * lower, 1 - half * diagonal, -half * upper)
        if info != 0:
            raise FloatingPointError("singular finite-difference system")
        u = np.ones(diagonal.size, dtype=complex)
        for _ in range(2):
            u = zgttrs(*factors, u)[0]
        for _ in range(steps - 1):
            # (I - A)^{-1} (I + A) u = 2 (I - A)^{-1} u - u
            u = 2 * zgttrs(*factors, u)[0] - u
        values[i] = u.reshape(phi.size, y.size)[:, origin]
    return values


def black_transform(ttms: np.ndarray, phi: np.ndarray, vol: float) -> np.ndarray:
    """E[exp(-phi X)] for X = -vol^2 t / 2 + vol W_t."""
    ttms = np.asarray(ttms, float)
    phi = np.asarray(phi, complex)
    return np.exp(0.5 * vol**2 * ttms[:, None] * phi * (1 + phi))


def control_variate_prices(transform_fn: spectral.Transform, ttm: np.ndarray, k: np.ndarray,
                           is_call: np.ndarray, order: int = config.QUAD_ORDER_FD,
                           vol: float = config.CONTROL_VARIATE_VOL) -> np.ndarray:
    """Forward-unit prices as Black(vol) plus the integral (52) of E - E_black (Appendix C.6)."""
    ttm, k, is_call = np.broadcast_arrays(np.asarray(ttm, float), np.asarray(k, float),
                                          np.asarray(is_call, bool))
    times, which = np.unique(ttm, return_inverse=True)
    integral = np.zeros(k.shape)
    for u, weight in spectral.fourier_panels(order):
        phi = 1j * u - 0.5
        values = transform_fn(times, phi)
        control = black_transform(times, phi, vol)
        if not np.isfinite(values).all() or np.abs(values).max() > 1 + 1e-6:
            raise spectral.TransformError("transform is not finite or exceeds the martingale bound")
        damped = weight / (u**2 + 0.25)
        integral += np.real(np.exp(phi[None, :] * k[:, None]) * (values - control)[which]) @ damped
        largest = np.maximum(np.abs(values), np.abs(control)).max(axis=0)
        if (largest / (u**2 + 0.25)).max() < config.FOURIER_TAIL_TOL:
            break
    return black.price(k, ttm, vol, is_call) - np.exp(k) / np.pi * integral


def fd_prices(p: SVParams, ttm: np.ndarray, k: np.ndarray, is_call: np.ndarray,
              meshes: tuple[tuple[int, int], tuple[int, int]] = config.FD_MESHES,
              order: int = config.QUAD_ORDER_FD) -> np.ndarray:
    """Richardson combination (4 P_fine - P_coarse) / 3 of the finite-difference prices."""
    coarse, fine = (
        control_variate_prices(lambda t, phi: fd_transform(p, t, phi, *mesh), ttm, k, is_call, order)
        for mesh in meshes)
    return (4.0 * fine - coarse) / 3.0


def reference_kind(p: SVParams) -> str:
    """Type of the reference of a specification."""
    return "closed_form" if p.model in CLOSED_FORM_MODELS else "finite_difference"


def reference_prices(p: SVParams, ttm: np.ndarray, k: np.ndarray, is_call: np.ndarray,
                     meshes: tuple[tuple[int, int], tuple[int, int]] = config.FD_MESHES,
                     order: int = config.QUAD_ORDER_CLOSED) -> np.ndarray:
    """Forward-unit prices from the closed form where one exists, else from finite differences.

    ``order`` is the quadrature order of closed forms and ``meshes`` the finite-difference pair.
    """
    if p.model in CLOSED_FORM_MODELS:
        return spectral.fourier_prices(lambda t, phi: closed_form_transform(p, t, phi), ttm, k, is_call,
                                       order=order)
    return fd_prices(p, ttm, k, is_call, meshes)
