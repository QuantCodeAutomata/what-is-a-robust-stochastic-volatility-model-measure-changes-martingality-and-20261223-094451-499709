"""Calibration of one specification to one option surface (Section 7.4, equation (59)).

The four free parameters (initial state, level, return-volatility dependence, volatility of
volatility) are searched in unit-cube coordinates whose upper ends encode the Table 3
conditions inside the Table 13 box, so that every trial parameter vector is admissible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src import black, config, spectral
from src.specs import LOG_STATE, SVParams

EPS = 1e-4
VARIANTS = ("base", "no_feller", "free_speeds")


@dataclass(frozen=True)
class FitSetting:
    """Inputs of one fit that are not searched over."""

    model: str
    asset: str
    date: str
    kappa: float
    kappa2: float = 0.0
    hist_level: float = 0.2
    variant: str = "base"


def historical_speeds(model: str, est: dict[str, float]) -> tuple[float, float]:
    """(kappa, kappa2) fixed in the calibration from a historical estimate."""
    if model == "quad_logsv":
        return est["kappa1"], est["kappa2"]
    if model == "three_halves":
        return est["a"], 0.0
    return est["kappa"], 0.0


def historical_level(quadratic_estimate: dict[str, float]) -> float:
    """Level theta of the quadratic LogSV history; it sets the 3/2 volatility-of-volatility bound."""
    return quadratic_estimate["theta"]


def state_bounds(s: FitSetting) -> tuple[float, float]:
    """Bounds of the initial volatility, or of the initial variance for Heston (Appendix C.5)."""
    quarterly_btc = s.asset == "BTC" and s.date not in ("2023-12-01", "2024-03-01")
    if s.model == "heston":
        if quarterly_btc:
            return config.BOX_HESTON_V0_BTC
        if s.asset == "BTC" and s.date == "2024-03-01":
            return config.BOX_HESTON_V0_BTC_MARCH
        return config.BOX_HESTON_V0
    return config.BOX_INITIAL_VOL_BTC if quarterly_btc else config.BOX_INITIAL_VOL


class _Cube:
    """Sequential map between unit-cube coordinates and admissible parameters."""

    def __init__(self) -> None:
        self.values: list[float] = []
        self.kinds: list[tuple[str, str]] = []

    def add(self, u: float, lo: float, hi: float, log: bool, kinds: tuple[str, str] = ("box", "box")) -> float:
        if not hi > lo:
            raise ValueError(f"empty admissible interval [{lo}, {hi}]")
        value = lo * (hi / lo) ** u if log else lo + u * (hi - lo)
        self.values.append(value)
        self.kinds.append(kinds)
        return value


def _upper(box: float, constraint: float, name: str) -> tuple[float, str]:
    return (constraint, name) if constraint < box else (box, "box")


def decode(s: FitSetting, u: np.ndarray) -> tuple[SVParams, list[tuple[str, str]], list[str]]:
    """Parameters, the (lower, upper) limit kind of each coordinate, and coordinate names.

    Coordinates are (state, level, dependence, volvol) followed by (kappa1, kappa2) for
    the free-speed variant of quadratic LogSV.
    """
    m, cube = s.model, _Cube()
    u = np.clip(u, 0.0, 1.0)
    state_lo, state_hi = state_bounds(s)
    state = cube.add(u[0], state_lo, state_hi, log=True)
    x0 = state**2 if m in LOG_STATE and m in ("garch", "three_halves") else state
    level_lo, level_hi = config.BOX_LEVEL[m]
    dep_lo, dep_hi = config.BOX_DEPENDENCE[m]
    vol_lo, vol_hi = config.BOX_VOLVOL[m]
    kappa, kappa2 = s.kappa, s.kappa2
    names = ["state", "level", "dependence", "volvol"]

    if m == "three_halves":
        nu = cube.add(u[3], vol_lo, config.THREE_HALVES_VOLVOL_NUM / s.hist_level, log=True)
        # c is searched as its distance above max(shape floor, martingale bound); level = sqrt(a/c)
        shape = 0.5 * (config.SHAPE_FLOOR - 2.0) * nu**2
        rho = cube.add(u[2], dep_lo, dep_hi, log=False)
        floor = max(shape, rho * nu - 0.5 * nu**2)
        span = kappa / config.BOX_LEVEL[m][0] ** 2 - floor
        distance = float(np.expm1(u[1] * np.log1p(span)))
        cube.values.append(distance)
        cube.kinds.append(("shape" if shape >= floor else "martingale", "box"))
        params = SVParams(m, x0, floor + distance, rho, nu, kappa)
        order = [0, 3, 2, 1]  # cube entries: state, volvol, dependence, level
    else:
        level = cube.add(u[1], level_lo, level_hi, log=True)
        theta = level**2 if m in ("heston", "garch") else level
        if m == "exp_ou":
            theta = float(np.log(level))
        if m == "linear_logsv":
            v_max = np.sqrt(2.0 * kappa / 3.0 * (1 - EPS))
            beta_lo, kind_dep = max(dep_lo, -np.sqrt(max(v_max**2 - vol_lo**2, 0.0))), "box"
            if beta_lo > dep_lo:
                kind_dep = "moment"
            beta = cube.add(u[2], beta_lo, dep_hi, log=False, kinds=(kind_dep, "martingale"))
            hi, kind = _upper(vol_hi, np.sqrt(max(v_max**2 - beta**2, 0.0)), "moment")
            vol = cube.add(u[3], min(vol_lo, 0.5 * hi), hi, log=True, kinds=("box", kind))
        elif m == "quad_logsv":
            if s.variant == "free_speeds":
                beta = cube.add(u[2], dep_lo, dep_hi, log=False)
            else:
                hi, kind = _upper(dep_hi, kappa2, "martingale")
                beta = cube.add(u[2], dep_lo, hi, log=False, kinds=("box", kind))
            vol = cube.add(u[3], vol_lo, vol_hi, log=True)
        else:
            upper_kind = "martingale" if m in ("exp_ou", "garch") else "box"
            beta = cube.add(u[2], dep_lo, dep_hi, log=False, kinds=("box", upper_kind))
            hi, kind = vol_hi, "box"
            if m == "heston" and s.variant != "no_feller":
                hi, kind = _upper(vol_hi, np.sqrt(2.0 * kappa * theta * (1 - EPS)), "feller")
            if m == "garch":
                hi, kind = _upper(vol_hi, np.sqrt(2.0 * kappa * (1 - EPS)), "moment")
            vol = cube.add(u[3], min(vol_lo, 0.5 * hi), hi, log=True, kinds=("box", kind))
        order = [0, 1, 2, 3]
        if s.variant == "free_speeds":
            kappa = cube.add(u[4], 0.05, 30.0, log=True)
            floor = max(beta, 0.0)
            kappa2 = cube.add(u[5], floor, 30.0, log=False, kinds=("martingale" if beta > 0 else "box", "box"))
            names += ["kappa1", "kappa2"]
            order += [4, 5]
        params = SVParams(m, x0, theta, beta, vol, kappa, kappa2)
    return params, [cube.kinds[i] for i in order], names


def encode(s: FitSetting, target: np.ndarray) -> np.ndarray:
    """Unit coordinates of (state vol, level, dependence, volvol[, kappa1, kappa2]), clipped to the box.

    ``state`` is the initial volatility (the variance for Heston).
    """
    size = len(target)
    u = np.full(size, 0.5)
    # monotone in each coordinate given the earlier ones, solved in the decode order
    order = [0, 3, 2, 1] if s.model == "three_halves" else list(range(size))
    for i in order:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            u[i] = 0.5 * (lo + hi)
            if (_native(s, u)[i] > target[i]) != (s.model == "three_halves" and i == 1):
                hi = u[i]
            else:
                lo = u[i]
        u[i] = float(np.clip(u[i], 0.01, 0.99))
    return u


def _native(s: FitSetting, u: np.ndarray) -> list[float]:
    p, _, _ = decode(s, u)
    state = p.x0 if s.model not in ("garch", "three_halves") else np.sqrt(p.x0)
    level = {"heston": lambda: np.sqrt(p.theta), "garch": lambda: np.sqrt(p.theta),
             "exp_ou": lambda: np.exp(p.theta), "three_halves": lambda: np.sqrt(p.kappa / p.theta)
             }.get(s.model, lambda: p.theta)()
    out = [state, level, p.dep, p.volvol]
    if s.variant == "free_speeds":
        out += [p.kappa, p.kappa2]
    return out


def model_vols(p: SVParams, quotes: pd.DataFrame, degree: int, order: int,
               tail_tol: float = config.FOURIER_TAIL_TOL) -> tuple[np.ndarray, np.ndarray]:
    """(forward-unit prices, Black implied volatilities) of the quoted contracts."""
    ttm = quotes["ttm"].to_numpy(float)
    k = quotes["k"].to_numpy(float)
    is_call = quotes["is_call"].to_numpy(bool)
    values = spectral.prices(p, ttm, k, is_call, degree, order, tail_tol)
    return values, black.implied_vol(values, k, ttm, is_call)


def rmse(iv_model: np.ndarray, quotes: pd.DataFrame) -> tuple[float, float]:
    """Vega-weighted RMSE in volatility points and relative RMSE in percent (59)."""
    mid = quotes["iv_mid"].to_numpy(float)
    weight = quotes["weight"].to_numpy(float)
    error = np.nan_to_num(iv_model, nan=0.0) - mid
    return (float(100 * np.sqrt(np.sum(weight * error**2))),
            float(100 * np.sqrt(np.sum(weight * (error / mid) ** 2))))


def starting_points(s: FitSetting, quotes: pd.DataFrame) -> list[np.ndarray]:
    """Start from the shortest-expiry quote nearest the forward; reversed dependence where admissible.

    The paper does not specify the other starting values.
    """
    short = quotes[quotes["ttm"] == quotes["ttm"].min()]
    atm = float(short.loc[short["k"].abs().idxmin(), "iv_mid"])
    state = atm**2 if s.model == "heston" else atm
    dep = -1.0 if s.model in ("linear_logsv", "quad_logsv") else -0.5
    volvol = {"heston": 0.5, "signed_gaussian": 0.3, "exp_ou": 1.0, "linear_logsv": 1.0,
              "quad_logsv": 1.5, "garch": 1.5, "three_halves": 2.0 / atm}[s.model]
    base = [state, atm, dep, volvol]
    if s.variant == "free_speeds":
        base += [s.kappa, s.kappa2]
    starts = [encode(s, np.array(base))]
    if s.model in ("heston", "signed_gaussian", "three_halves", "quad_logsv"):
        other = list(base)
        other[2] = -dep
        starts.append(encode(s, np.array(other)))
    return starts


def fit(s: FitSetting, quotes: pd.DataFrame, final_degree: int = config.CHEB_DEGREE,
        final_order: int = config.QUAD_ORDER, max_nfev: int = config.SEARCH_MAX_NFEV) -> dict:
    """Minimise (59) from the two starts and evaluate the retained fit at the final accuracy."""
    if s.variant not in VARIANTS:
        raise ValueError(f"unknown variant {s.variant!r}")
    mid = quotes["iv_mid"].to_numpy(float)
    root_w = np.sqrt(quotes["weight"].to_numpy(float))
    failures = 0

    def residual(u: np.ndarray, degree: int, order: int, tail: float) -> np.ndarray:
        nonlocal failures
        try:
            _, iv = model_vols(decode(s, u)[0], quotes, degree, order, tail)
        except (spectral.TransformError, np.linalg.LinAlgError):
            failures += 1
            return root_w.copy()
        return root_w * (np.nan_to_num(iv, nan=0.0) - mid)

    search = (config.SEARCH_DEGREE, config.SEARCH_QUAD_ORDER, config.SEARCH_TAIL_TOL)
    runs = []
    for start in starting_points(s, quotes):
        runs.append(least_squares(residual, start, bounds=(0.0, 1.0), args=search, max_nfev=max_nfev,
                                  diff_step=1e-5, ftol=1e-7, xtol=1e-7, gtol=1e-8))
    best = min(runs, key=lambda r: r.cost)

    final = (final_degree, final_order, config.FOURIER_TAIL_TOL)
    u = best.x.copy()
    r = residual(u, *final)
    # one Gauss-Newton step at the final accuracy with the search Jacobian, on the free coordinates
    free = (u > 1e-3) & (u < 1 - 1e-3)
    if free.any():
        step = np.zeros_like(u)
        step[free] = -np.linalg.lstsq(best.jac[:, free], r, rcond=1e-6)[0]
        trial = np.clip(u + np.clip(step, -0.05, 0.05), 0.0, 1.0)
        r_trial = residual(trial, *final)
        if r_trial @ r_trial < r @ r:
            u, r = trial, r_trial

    params, kinds, names = decode(s, u)
    prices_model, iv = model_vols(params, quotes, final_degree, final_order)
    error, relative = rmse(iv, quotes)
    binding = {}
    for name, value, (lower, upper) in zip(names, u, kinds):
        if value <= 2e-3:
            binding[name] = lower
        elif value >= 1 - 2e-3:
            binding[name] = upper
    return {
        "setting": asdict(s), "params": asdict(params), "rmse": error, "relative_rmse": relative,
        "quotes": int(len(quotes)), "binding": binding, "iv": iv.tolist(), "prices": prices_model.tolist(),
        "start_rmse": [float(100 * np.sqrt(2 * run.cost)) for run in runs],
        "nfev": int(sum(run.nfev for run in runs)), "transform_failures": failures,
    }
