"""The seven one-factor specifications in the coordinates of Table 4.

``SVParams`` holds pricing-measure parameters:

=================  ===================  ==================  ==========  =======  ============
model              x0                   theta               dep         volvol   kappa
=================  ===================  ==================  ==========  =======  ============
signed_gaussian    Y0                   theta               rho         nu       kappa
exp_ou             sigma0               m (mean of log s.)  rho         nu       kappa
heston             V0                   theta (variance)    rho         nu       kappa
linear_logsv       sigma0               theta               beta        eps      kappa
garch              V0                   theta (variance)    rho         nu       kappa
three_halves       V0                   c                   rho         nu       a
quad_logsv         sigma0               theta               beta        eps      kappa1
=================  ===================  ==================  ==========  =======  ============

``kappa2`` is used by quad_logsv only: dsigma = (kappa + kappa2 sigma)(theta - sigma) dt
+ beta sigma dW0 + eps sigma dW1.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from src import config

LOG_STATE = ("linear_logsv", "quad_logsv", "garch", "three_halves")
OU_STATE = ("signed_gaussian", "exp_ou")
VARIANCE_STATE = ("heston", "garch", "three_halves")


@dataclass(frozen=True)
class SVParams:
    """Parameters of one specification under the pricing measure (see module table)."""

    model: str
    x0: float
    theta: float
    dep: float
    volvol: float
    kappa: float
    kappa2: float = 0.0

    def __post_init__(self) -> None:
        if self.model not in config.MODELS:
            raise ValueError(f"unknown model {self.model!r}")
        if not self.volvol >= 0 or not np.isfinite([self.x0, self.theta, self.dep, self.kappa]).all():
            raise ValueError(f"invalid parameters: {self}")

    def with_(self, **changes: float) -> "SVParams":
        """Copy with some fields replaced."""
        return replace(self, **changes)

    @property
    def v(self) -> float:
        """Total volatility of volatility: sqrt(beta^2 + eps^2) or nu."""
        if self.model in ("linear_logsv", "quad_logsv"):
            return float(np.hypot(self.dep, self.volvol))
        return self.volvol

    @property
    def rho(self) -> float:
        """Return-volatility correlation (beta / v for the lognormal specifications)."""
        if self.model in ("linear_logsv", "quad_logsv"):
            return self.dep / self.v
        return self.dep

    @property
    def initial_volatility(self) -> float:
        """|g| at time zero."""
        return float(np.sqrt(self.x0)) if self.model in VARIANCE_STATE else abs(self.x0)

    def asset_volatility(self, state: np.ndarray) -> np.ndarray:
        """g as a function of the native state (V, Y or sigma)."""
        if self.model in VARIANCE_STATE:
            return np.sqrt(np.maximum(state, 0.0))
        return state


def coefficients(p: SVParams, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Drift, factor variance rate, covariance rate with the log return and g^2 (Table 4).

    ``y`` is the pricing coordinate: V for Heston, Y - Y0 for the signed Gaussian,
    log(sigma/sigma0) or log(V/V0) otherwise.
    """
    y = np.asarray(y, float)
    one = np.ones_like(y)
    if p.model == "heston":
        v = np.maximum(y, 0.0)
        return p.kappa * (p.theta - y), p.volvol**2 * v, p.dep * p.volvol * v, v
    if p.model == "signed_gaussian":
        s = p.x0 + y
        return p.kappa * (p.theta - s), p.volvol**2 * one, p.dep * p.volvol * s, s**2
    if p.model == "exp_ou":
        s = p.x0 * np.exp(y)
        drift = p.kappa * (p.theta - np.log(p.x0) - y)
        return drift, p.volvol**2 * one, p.dep * p.volvol * s, s**2
    if p.model in ("linear_logsv", "quad_logsv"):
        s = p.x0 * np.exp(y)
        v2 = p.dep**2 + p.volvol**2
        speed = p.kappa + (p.kappa2 * s if p.model == "quad_logsv" else 0.0)
        return speed * (p.theta / s - 1.0) - 0.5 * v2, v2 * one, p.dep * s, s**2
    variance = p.x0 * np.exp(y)
    if p.model == "garch":
        drift = p.kappa * (p.theta / variance - 1.0) - 0.5 * p.volvol**2
        return drift, p.volvol**2 * one, p.dep * p.volvol * np.sqrt(variance), variance
    drift = p.kappa - (p.theta + 0.5 * p.volvol**2) * variance  # 3/2: theta is c, kappa is a
    return drift, p.volvol**2 * variance, p.dep * p.volvol * variance, variance


def initial_coordinate(p: SVParams) -> float:
    """Pricing coordinate at time zero."""
    return p.x0 if p.model == "heston" else 0.0


def domain_width(p: SVParams) -> float:
    """Upper variance (Heston) or half-width of the coordinate interval (Appendix C.3)."""
    if p.model == "heston":
        return max(5.0 * p.x0, 5.0 * p.theta + 8.0 * p.volvol**2 / p.kappa)
    if p.model == "signed_gaussian":
        return abs(p.x0 - p.theta) + 8.0 * p.volvol / np.sqrt(2.0 * p.kappa)
    if p.model == "exp_ou":
        raw = abs(np.log(p.x0) - p.theta) + 8.0 * p.volvol / np.sqrt(2.0 * p.kappa)
        return float(min(raw, config.WIDTH_EXPOU_CAP))
    if p.model == "linear_logsv":
        return config.WIDTH_LINEAR
    if p.model == "quad_logsv":
        base = max(config.WIDTH_QUAD_SLOPE * p.v, abs(np.log(p.theta / p.x0)) + 2.0)
        return float(np.clip(base, config.WIDTH_QUAD_MIN, config.WIDTH_QUAD_MAX))
    if p.model == "garch":
        return config.WIDTH_GARCH_LOW if abs(np.log(p.theta / p.x0)) + 2.0 <= config.WIDTH_GARCH_LOW \
            else config.WIDTH_GARCH_HIGH
    spread = abs(np.log(p.kappa / (p.theta * p.x0))) + 2.0 if p.theta > 0 else 9.0
    return float(np.clip(spread, config.WIDTH_THREE_HALVES, 9.0))
