"""Gaussian-filter quasi-maximum likelihood of the physical dynamics (Section 7.3, Appendix D).

Search vector: quad_logsv ``(theta, kappa1, kappa2*theta, v, rho, m_C/5, a_R, s_R, s_V)``; the
other specifications ``(L, kappa, vol-of-vol, rho, price, a_R, s_R, s_V)`` with L the long-run
level in volatility units (mean of log sigma = log L for exponential OU, a for 3/2 is ``kappa``
and L is replaced by the excess of c over the shape floor) and ``price`` the coefficient of the
index map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize

from src import config, index_map

CODES = {name: code for code, name in enumerate(
    ("heston", "signed_gaussian", "exp_ou", "linear_logsv", "quad_logsv", "garch", "three_halves"))}
HESTON, SIGNED, EXPOU, LINEAR, QUAD, GARCH, THREE = range(7)

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(config.FILTER_NODES)
WEIGHTS = WEIGHTS / np.sqrt(2.0 * np.pi)


@njit(nogil=True, cache=True)
def _filter(model, ret, logrv, logiv, p, grid, values, poly, nodes, weights, dt, history):
    """Stages 1-3 of the filter. ``p`` = (level, speed, q, beta, eps^2, a_R, s_R, s_V, c, m0, var0).

    Writes (mean, variance, log predictive density) per observation into ``history`` and returns
    False when the state law degenerates.
    """
    level, speed, q, beta, eps2 = p[0], p[1], p[2], p[3], p[4]
    a_r, s_r, s_v, c, m, var = p[5], p[6], p[7], p[8], p[9], p[10]
    v2 = beta**2 + eps2
    k = len(nodes)
    lw = np.empty(k)
    nxt = np.empty(k)
    load2 = np.empty(k)
    quad = np.empty(k)
    mapped = np.empty(k)
    for t in range(len(ret)):
        r = ret[t]
        for i in range(k):
            x = m + np.sqrt(var) * nodes[i]
            load2[i] = 1.0
            if model == HESTON or model == SIGNED:
                g = np.sqrt(max(x, 0.0)) if model == HESTON else x
                s = max(abs(g), 1e-6)
                if g < 0:
                    s = -s
                log_s = np.log(abs(s))
                log_g = np.log(abs(g))
                target = level
                loading = g if model == HESTON else 1.0
                load2[i] = loading**2
                nxt[i] = x + speed * (target - x) * dt + beta * loading * r / s
            elif model == GARCH or model == THREE:
                log_s = 0.5 * x
                log_g = log_s
                s = np.exp(log_s)
                if model == GARCH:
                    drift = speed * (level / np.exp(x) - 1.0) - 0.5 * v2
                    nxt[i] = x + drift * dt + beta * r / s
                else:
                    drift = speed - (c + 0.5 * v2) * np.exp(x)
                    nxt[i] = x + drift * dt + beta * r
                    load2[i] = s**2
            else:
                log_s = x
                log_g = x
                s = np.exp(x)
                if model == EXPOU:
                    drift = speed * (np.log(level) - x)
                else:
                    drift = speed * (level / s - 1.0) + q * (1.0 - s / level) - 0.5 * v2
                nxt[i] = x + drift * dt + beta * r / s
            z = r / (s * np.sqrt(dt))
            lw[i] = np.log(weights[i]) - 0.5 * (np.log(2.0 * np.pi * dt) + 2.0 * log_s + z * z)
            if np.isfinite(logrv[t]):
                u = (logrv[t] - np.log(dt) - 2.0 * log_g - a_r) / s_r
                lw[i] -= 0.5 * (np.log(2.0 * np.pi * s_r**2) + u * u)
        high = lw.max()
        ww = np.exp(lw - high)
        total = ww.sum()
        ll = high + np.log(total)
        ww /= total
        m = np.sum(ww * nxt)
        residual = eps2 * dt
        if model == HESTON or model == THREE:
            residual *= np.sum(ww * load2)
        var = residual + np.sum(ww * (nxt - m) ** 2)
        if not np.isfinite(m + var) or var <= 0 or (model >= EXPOU and abs(m) > 15.0):
            return False
        for i in range(k):
            quad[i] = m + np.sqrt(var) * nodes[i]
        if np.isfinite(logiv[t]):
            if len(grid) > 0:
                mapped[:] = np.interp(quad, grid, values)
            else:
                for i in range(k):
                    if model == HESTON:
                        u0 = max(quad[i], 0.0)
                    elif model == SIGNED:
                        u0 = quad[i]
                    else:
                        u0 = np.exp(quad[i])
                    mapped[i] = 0.5 * np.log(poly[0] + u0 * (poly[1] + poly[2] * u0))
            pred = np.sum(weights * mapped)
            innovation = logiv[t] - pred
            vy = s_v**2 + np.sum(weights * (mapped - pred) ** 2)
            cov = np.sum(weights * (mapped - pred) * (quad - m))
            m += cov / vy * innovation
            var -= cov * cov / vy
            ll -= 0.5 * (np.log(2.0 * np.pi * vy) + innovation**2 / vy)
        if var <= 0 or not np.isfinite(m + var + ll):
            return False
        history[t, 0] = m
        history[t, 1] = var
        history[t, 2] = ll
    return True


def parameters(model: str, x: np.ndarray) -> dict[str, float]:
    """Physical parameters and the index-map coefficient from a search vector."""
    if model == "quad_logsv":
        theta, kappa1, q, v, rho, margin, a_r, s_r, s_v = x
        beta = v * rho
        return dict(theta=theta, kappa1=kappa1, kappa2=q / theta, beta=beta,
                    eps=v * np.sqrt(1.0 - rho**2), rho=rho, v=v,
                    c_q=max(beta, 0.0) + 5.0 * margin, a_r=a_r, s_r=s_r, s_v=s_v)
    first, kappa, vol, rho, price, a_r, s_r, s_v = x
    out = dict(rho=rho, a_r=a_r, s_r=s_r, s_v=s_v)
    if model == "three_halves":
        floor = 0.5 * (config.SHAPE_FLOOR - 2.0) * vol**2
        c = floor + first
        c_q = max(floor, rho * vol - 0.5 * vol**2) + price
        return dict(out, a=kappa, c=c, nu=vol, c_q=c_q)
    out["kappa"] = kappa
    if model == "exp_ou":
        return dict(out, m=np.log(first), nu=vol, m_q=price)
    out["kappa_q"] = price
    if model == "linear_logsv":
        return dict(out, theta=first, v=vol, beta=rho * vol, eps=vol * np.sqrt(1.0 - rho**2))
    theta = first**2 if model in ("heston", "garch") else first
    return dict(out, theta=theta, nu=vol)


def index_values(model: str, p: dict[str, float], nodes: int = config.MAP_NODES
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(grid, log F on the grid, F^2 polynomial); the grid is empty for moment systems."""
    empty, zero = np.empty(0), np.zeros(3)
    if model == "quad_logsv":
        a = p["kappa1"] * p["theta"]
        b = p["kappa2"] * p["theta"] - p["kappa1"]
        return (*index_map.quadratic_map(a, b, p["c_q"], p["v"], nodes), zero)
    if model == "exp_ou":
        return (*index_map.exp_ou_map(p["kappa"], p["m_q"], p["nu"], nodes), zero)
    if model == "three_halves":
        return (*index_map.three_halves_map(p["a"], p["c_q"], p["nu"], nodes), zero)
    vol = p["v"] if model == "linear_logsv" else p["nu"]
    return empty, empty, index_map.moment_map(model, p["kappa"], p["theta"], p["kappa_q"], vol)


def filter_path(model: str, p: dict[str, float], arrays: tuple, dt: float, median_index: float
                ) -> np.ndarray | None:
    """Filtered (mean, variance, log density) per observation, or None for a degenerate path."""
    grid, values, poly = index_values(model, p)
    q = 0.0
    c = p.get("c", 0.0)
    sd = config.FILTER_SD0
    if model == "quad_logsv":
        level, speed, q = p["theta"], p["kappa1"], p["kappa2"] * p["theta"]
        beta, eps2, m0, var0 = p["beta"], p["eps"] ** 2, np.log(level), sd**2
    else:
        vol = p["v"] if model == "linear_logsv" else p["nu"]
        beta, eps2 = p["rho"] * vol, vol**2 * (1.0 - p["rho"] ** 2)
        if model == "three_halves":
            level, speed = median_index, p["a"]
            m0, var0 = 2.0 * np.log(level), (2.0 * sd) ** 2
        elif model == "exp_ou":
            level, speed = np.exp(p["m"]), p["kappa"]
            m0, var0 = p["m"], sd**2
        else:
            level, speed = p["theta"], p["kappa"]
            if model in ("heston", "signed_gaussian"):
                scale = 2.0 * sd if model == "heston" else sd
                m0, var0 = level, (scale * level) ** 2
            elif model == "garch":
                m0, var0 = np.log(level), (2.0 * sd) ** 2
            else:
                m0, var0 = np.log(level), sd**2
    packed = np.array([level, speed, q, beta, eps2, p["a_r"], p["s_r"], p["s_v"], c, m0, var0])
    history = np.empty((len(arrays[0]), 3))
    ok = _filter(CODES[model], *arrays, packed, grid, values, poly, NODES, WEIGHTS, dt, history)
    return history if ok else None


def mean_score(history: np.ndarray) -> float:
    """Quasi-log-likelihood (81): average over the observations after the warm-up."""
    return float(history[config.FILTER_WARMUP:, 2].mean())


def design(asset: str, model: str, level: float) -> tuple[list, np.ndarray, np.ndarray]:
    """Two fixed starting points, box bounds and search scales (not specified in the paper;
    values of the authors' code, filter_models.py)."""
    low = 1e-6
    level_box = (0.035, 2.5 if asset == "BTC" else 0.75)
    noise = [(-2.5, 1.0), (0.12, 2.2), (0.002, 0.45)]
    starts = [[level, 3.0, 2.0, 1.2, -0.30, 0.4, -0.5, 0.65, 0.04],
              [0.85 * level, 1.0, 4.0, 1.7, 0.35, 0.12, -0.4, 0.85, 0.02]]
    if asset == "SPX":
        starts = [[0.19, 3.0, 1.8, 1.4, -0.65, 0.50, -0.50, 0.65, 0.05],
                  [0.16, 0.3, 4.0, 2.0, -0.82, 0.18, -0.35, 0.85, 0.025]]
    if model == "quad_logsv":
        bounds = [level_box, (0.0, 60.0), (0.0, 40.0), (0.18, 6.0), (-0.985, 0.985), (0.0, 32.0), *noise]
        seeds = [[s[0], s[1], s[2], s[3], s[4], s[5] * 0.8, *s[6:]] for s in starts]
        scale = np.array([0.2, 5.0, 5.0, 1.0, 1.0, 2.0, 1.0, 1.0, 0.1])
        return seeds, np.array(bounds, float), scale
    unit = {"heston": 2 * level, "signed_gaussian": level, "garch": 2.0,
            "three_halves": 2.0 / level}.get(model, 1.0)
    price_unit = 1.0 / level**2 if model == "three_halves" else 1.0
    seeds = []
    for i, (l0, k1, q, v, rho, _, a_r, s_r, s_v) in enumerate(starts):
        kappa = k1 + q
        price = kappa * (0.5 if i == 0 else 0.85) * price_unit
        first = l0
        if model == "exp_ou":
            price = np.log(l0) + (0.2 if i == 0 else 0.08)
        if model in ("heston", "garch") and i == 1:
            v = 1.0
        if model == "three_halves":
            if asset == "SPX":
                v = (0.8, 1.0)[i]
                price = (0.2, 0.05)[i] * kappa * price_unit
            first = max(kappa / l0**2 - 0.005 * (unit * v) ** 2, 0.0)
        seeds.append([first, kappa, unit * v, rho, price, a_r, s_r, s_v])
    price_box = {"exp_ou": (-8.0, 3.0), "three_halves": (0.0, 2000.0)}.get(model, (low, 200.0))
    first_box = (0.0, 2000.0) if model == "three_halves" else level_box
    speed_box = (0.1, 60.0) if model == "garch" else (low, 60.0)
    bounds = [first_box, speed_box, (0.18 * unit, 6.0 * unit), (-0.985, 0.985), price_box, *noise]
    scale = np.array([5.0 / level**2 if model == "three_halves" else level, 5.0, unit, 1.0,
                      1.0 if model == "exp_ou" else 5.0 * price_unit, 1.0, 1.0, 0.1])
    return seeds, np.array(bounds, float), scale


@dataclass
class Estimate:
    """Result of one historical estimation."""

    model: str
    parameters: dict[str, float]
    mean_score: float
    converged: int
    observations: int
    scored: int
    closing_mean: float
    closing_var: float


def estimate(asset: str, model: str, arrays: tuple, median_index: float,
             max_iter: int = config.FILTER_OPTIONS["maxiter"]) -> Estimate:
    """Maximise (81) by L-BFGS-B from two starts on the sample ``arrays`` = (ret, logRV, logI).

    The GARCH diffusion is restricted to a finite second moment, nu^2 < 2 kappa.
    """
    if len(arrays[0]) <= config.FILTER_WARMUP + 1:
        raise ValueError("sample shorter than the warm-up")
    dt = 1.0 / config.DAYS_PER_YEAR[asset]
    seeds, bounds, scale = design(asset, model, median_index)
    bounds = bounds / scale[:, None]
    cap = 1.0 - 1e-4
    top = None
    if model == "garch":
        top = 60.0
        bounds[1] = (0.0, top / scale[1])
        bounds[2, 1] = np.sqrt(2.0 * cap * top) / scale[2]

    def decode(u: np.ndarray) -> np.ndarray:
        x = u * scale
        if model == "garch":
            lo = max(0.1, x[2] ** 2 / (2.0 * cap))
            x[1] = lo + (top - lo) * x[1] / top
        return x

    def loss(u: np.ndarray) -> float:
        history = filter_path(model, parameters(model, decode(u)), arrays, dt, median_index)
        return 1e8 if history is None else -mean_score(history)

    runs = []
    for seed in seeds:
        u = np.array(seed, float) / scale
        if model == "garch":
            lo = max(0.1, seed[2] ** 2 / (2.0 * cap))
            u[1] = (seed[1] - lo) / (top - lo) * top / scale[1]
        u = np.clip(u, bounds[:, 0], bounds[:, 1])
        if loss(u) == 1e8:
            continue
        options = dict(config.FILTER_OPTIONS, maxiter=max_iter)
        runs.append(minimize(loss, u, method="L-BFGS-B", bounds=bounds, options=options))
    finite = [r for r in runs if r.fun < 1e8]
    if not finite:
        raise RuntimeError(f"{asset} {model}: no finite likelihood from either start")
    good = [r for r in finite if r.success] or finite
    best = min(good, key=lambda r: r.fun)
    p = parameters(model, decode(best.x))
    history = filter_path(model, p, arrays, dt, median_index)
    return Estimate(model, {k: float(v) for k, v in p.items()}, mean_score(history),
                    sum(bool(r.success) for r in finite), len(arrays[0]),
                    len(arrays[0]) - config.FILTER_WARMUP, float(history[-1, 0]), float(history[-1, 1]))
