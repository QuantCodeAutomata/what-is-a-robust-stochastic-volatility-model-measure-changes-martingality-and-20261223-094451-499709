"""Martingale conditions and invariant laws of quadratic-drift lognormal volatility (Section 4, Appendix B).

Dynamics: ``dS/S = sigma dW0``, ``dsigma = (A + B sigma - C sigma^2) dt + beta sigma dW0 + eps sigma dW1``.

All simulations use one splitting step for the volatility: the exact geometric Brownian factor,
the constant drift ``A dt``, then the exact flow ``sigma / (1 + C sigma dt)`` of the quadratic
term. For ``C < 0`` a non-positive denominator means that the reciprocal ``1/sigma`` has reached
zero, i.e. explosion (the reciprocal comparison process (65)-(67)).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import gamma as gamma_function
from scipy.special import expit, gammainc, kv

from src.stationary import gig_moment, quadratic_coefficients

CHUNK_PAIRS = 20_000
# Path states are single precision; all accumulated statistics are double precision.
REAL = np.float32


@dataclass(frozen=True)
class VolModel:
    """Coefficients of ``dsigma = (a + b sigma - c sigma^2) dt + beta sigma dW0 + eps sigma dW1``."""

    a: float
    b: float
    c: float
    beta: float
    eps: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.a, self.b, self.c, self.beta, self.eps]).all() or not self.v > 0:
            raise ValueError(f"invalid volatility model: {self}")

    @property
    def v(self) -> float:
        """Total volatility of volatility."""
        return float(np.hypot(self.beta, self.eps))

    def auxiliary(self) -> "VolModel":
        """Auxiliary diffusion (60): the drift under the asset measure has ``D = C - beta``."""
        return replace(self, c=self.c - self.beta)

    def proportional_kernel(self, l0: float, l1: float) -> "VolModel":
        """Drift under Q for the kernel ``lambda_i = l_i sigma``, ``W^Q = W^P + int lambda dt`` (Corollary 4.2)."""
        return replace(self, c=self.c + self.beta * l0 + self.eps * l1)

    def inverse_kernel(self, k0: float, k1: float) -> "VolModel":
        """Drift under Q for the density ``dL = L (k0 dW0 + k1 dW1) / sigma`` (Appendix B.3)."""
        return replace(self, a=self.a + self.beta * k0 + self.eps * k1)

    def w1_kernel(self, d1: float = 0.0, h1: float = 0.0, k1: float = 0.0) -> "VolModel":
        """Drift under the density ``dL = L (d1 + h1 sigma + k1 / sigma) dW1`` (Corollary 4.3)."""
        return replace(self, a=self.a + self.eps * k1, b=self.b + self.eps * d1, c=self.c - self.eps * h1)


def is_true_martingale(model: VolModel) -> bool:
    """Condition ``C - beta >= 0`` for the asset price to be a true martingale."""
    return model.auxiliary().c >= 0.0


def _check_run(model_a: float, sigma0: float, pairs: int, steps_per_year: int, cap: float) -> None:
    if sigma0 <= 0 or pairs < 2 or steps_per_year <= 0 or cap <= sigma0:
        raise ValueError("require sigma0 > 0, pairs >= 2, steps_per_year > 0 and cap > sigma0")
    if model_a < 0:
        raise ValueError("the physical drift constant A must be non-negative")


def _horizon_steps(horizons: Sequence[float], steps_per_year: int) -> list[int]:
    steps = [round(t * steps_per_year) for t in horizons]
    if not steps or steps[0] <= 0 or any(y <= x for x, y in zip(steps, steps[1:])):
        raise ValueError("horizons must be positive, increasing and resolved by the time grid")
    return steps


def _chunks(total: int, size: int) -> Iterator[int]:
    for start in range(0, total, size):
        yield min(size, total - start)


class _Antithetic:
    """Antithetic Brownian increments and geometric factors for ``2 * pairs`` paths."""

    def __init__(self, rng: np.random.Generator, pairs: int, dt: float) -> None:
        self.rng, self.pairs, self.dt, self.sqdt = rng, pairs, dt, np.sqrt(dt)
        self.dw0, self.dw1 = np.empty(2 * pairs, REAL), np.empty(2 * pairs, REAL)

    def draw(self) -> None:
        for dw in (self.dw0, self.dw1):
            half = dw[: self.pairs]
            self.rng.standard_normal(out=half, dtype=REAL)
            half *= self.sqdt
            np.negative(half, out=dw[self.pairs :])

    def factor(self, b: float, beta: float, eps: float, out: np.ndarray) -> None:
        """``exp((b - v^2/2) dt + beta dW0 + eps dW1)`` written into ``out``."""
        drift = (b - 0.5 * (beta**2 + eps**2)) * self.dt
        half = out[: self.pairs]
        np.multiply(self.dw0[: self.pairs], beta, out=half)
        half += eps * self.dw1[: self.pairs]
        half += drift
        np.exp(half, out=half)
        np.divide(np.exp(2.0 * drift), half, out=out[self.pairs :])


def _split_step(sigma: np.ndarray, factor: np.ndarray, a_dt: float, c_dt: float, work: np.ndarray) -> None:
    """One splitting step in place; ``work`` receives the denominator of the quadratic flow."""
    sigma *= factor
    if a_dt:
        sigma += a_dt
    np.multiply(sigma, c_dt, out=work)
    work += 1.0
    sigma /= work


def _absorb_explosions(sigma: np.ndarray, work: np.ndarray, hit: np.ndarray, cap: float) -> None:
    """Flag explosion (reciprocal at zero or ``sigma > cap``) and park flagged paths at zero."""
    new = (work <= 0.0) | (sigma > cap)
    if new.any():
        hit |= new
        sigma[new] = 0.0


class _Moments:
    """Running first and second moments of pair averages."""

    def __init__(self, shape: int | tuple[int, ...]) -> None:
        self.n, self.s1, self.s2 = np.zeros(shape), np.zeros(shape), np.zeros(shape)

    def add(self, index: int, values: np.ndarray) -> None:
        values = np.asarray(values, float)
        pairs = values.size // 2
        mean = 0.5 * (values[:pairs] + values[pairs:])
        self.n[index] += pairs
        self.s1[index] += mean.sum()
        self.s2[index] += np.square(mean).sum()

    def mean(self) -> np.ndarray:
        return self.s1 / self.n

    def se(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.s2 / self.n - self.mean() ** 2, 0.0) / (self.n - 1))


def expectation_ratio(
    models: dict[str, VolModel],
    horizons: Sequence[float],
    pairs: int,
    steps_per_year: int,
    sigma0: float,
    cap: float,
    seed: int,
    direct: Sequence[str] = (),
    chunk_pairs: int = CHUNK_PAIRS,
) -> dict[str, dict[str, np.ndarray]]:
    """``E^Q[S_T] / S_0`` for several models on common random numbers.

    ``identity``: stopped-density identity of Appendix B.2, the probability that the auxiliary
    diffusion (60) has not exploded before ``T``. ``direct`` (labels in ``direct``): sample mean
    of ``S_T / S_0`` under Q; its discrete-time expectation is one, so the defect only shows
    through the heavy right tail.
    """
    for model in models.values():
        _check_run(model.a, sigma0, pairs, steps_per_year, cap)
    steps = _horizon_steps(horizons, steps_per_year)
    dt = 1.0 / steps_per_year
    rng = np.random.default_rng(seed)
    identity = {name: _Moments(len(steps)) for name in models}
    plain = {name: _Moments(len(steps)) for name in direct}
    keys = {name: (m.b, m.beta, m.eps) for name, m in models.items()}

    for size in _chunks(pairs, chunk_pairs):
        noise = _Antithetic(rng, size, dt)
        work = np.empty(2 * size, REAL)
        factors = {key: np.empty(2 * size, REAL) for key in set(keys.values())}
        aux = {name: np.full(2 * size, sigma0, REAL) for name in models}
        hit = {name: np.zeros(2 * size, dtype=bool) for name in models}
        vol = {name: np.full(2 * size, sigma0, REAL) for name in direct}
        log_s = {name: np.zeros(2 * size, REAL) for name in direct}
        done = 0
        for index, stop in enumerate(steps):
            for _ in range(done, stop):
                noise.draw()
                for key, factor in factors.items():
                    noise.factor(*key, factor)
                with np.errstate(divide="ignore"):
                    for name, model in models.items():
                        _split_step(aux[name], factors[keys[name]], model.a * dt, (model.c - model.beta) * dt, work)
                        _absorb_explosions(aux[name], work, hit[name], cap)
                for name in direct:
                    sigma = vol[name]
                    # log S uses the left-point volatility
                    np.multiply(sigma, -0.5 * dt, out=work)
                    work += noise.dw0
                    work *= sigma
                    log_s[name] += work
                    _split_step(sigma, factors[keys[name]], models[name].a * dt, models[name].c * dt, work)
            done = stop
            for name in models:
                identity[name].add(index, (~hit[name]).astype(float))
            for name in direct:
                plain[name].add(index, np.exp(log_s[name]))

    result = {name: {"identity": m.mean(), "identity_se": m.se()} for name, m in identity.items()}
    for name, m in plain.items():
        result[name] |= {"direct": m.mean(), "direct_se": m.se()}
    return result


def _tilt_rate(horizon: float, target: float) -> float:
    """``k`` with ``sinh(2 k T) / (2 k) = target``; zero when no tilt is needed."""
    ratio = target / horizon
    if ratio <= 1.0:
        return 0.0
    z = brentq(lambda x: np.sinh(x) / x - ratio, 1e-8, 700.0)
    return z / (2.0 * horizon)


def defect_importance(
    model: VolModel,
    horizon: float,
    paths: int,
    steps: int,
    sigma0: float,
    cap: float,
    seed: int,
    chunk: int = 2 * CHUNK_PAIRS,
) -> tuple[float, float]:
    """Defect ``1 - E[S_T]/S_0`` as a rare-event explosion probability by importance sampling.

    The Brownian motion of the auxiliary diffusion gets the drift ``(2 k / v) tanh(k (T - t))``,
    the cheapest path with ``|D| sigma0 int_0^T exp(v W) dt = 1``; paths carry the Girsanov
    weight at the explosion time. Returns (estimate, standard error).
    """
    aux = model.auxiliary()
    _check_run(model.a, sigma0, paths, steps, cap)
    if aux.c >= 0 or horizon <= 0:
        raise ValueError("importance sampling needs D = C - beta < 0 and T > 0")
    dt = horizon / steps
    k = _tilt_rate(horizon, 1.0 / (-aux.c * sigma0))
    drift = 2.0 * k / aux.v * np.tanh(k * (horizon - (np.arange(steps) + 0.5) * dt))
    log_drift = (aux.b - 0.5 * aux.v**2) * dt
    rng = np.random.default_rng(seed)
    total, total_sq = 0.0, 0.0
    for size in _chunks(paths, chunk):
        sigma, work, z = np.full(size, sigma0, REAL), np.empty(size, REAL), np.empty(size, REAL)
        log_weight, weight = np.zeros(size), np.zeros(size)
        hit = np.zeros(size, dtype=bool)
        for u in drift:
            rng.standard_normal(out=z, dtype=REAL)
            z *= np.sqrt(dt)
            log_weight -= u * z + 0.5 * u**2 * dt
            z += u * dt
            z *= aux.v
            z += log_drift
            np.exp(z, out=z)
            with np.errstate(divide="ignore"):
                _split_step(sigma, z, aux.a * dt, aux.c * dt, work)
            new = ((work <= 0.0) | (sigma > cap)) & ~hit
            weight[new] = np.exp(log_weight[new])
            hit |= new
            sigma[hit] = 0.0
        total += weight.sum()
        total_sq += np.square(weight).sum()
    mean = total / paths
    return float(mean), float(np.sqrt(max(total_sq / paths - mean**2, 0.0) / (paths - 1)))


def perpetual_defect(model: VolModel, sigma0: float) -> float:
    """Limit of the defect as ``T`` grows for ``A = 0``: law of the exponential functional of (65)-(67)."""
    aux = model.auxiliary()
    if aux.a != 0:
        raise ValueError("the closed form requires A = 0")
    shape = 1.0 - 2.0 * aux.b / aux.v**2
    if aux.c >= 0:
        return 0.0
    if shape <= 0:
        return 1.0
    return float(gammainc(shape, -2.0 * aux.c * sigma0 / aux.v**2))


def level_survival(
    model: VolModel,
    levels: Sequence[float],
    horizon: float,
    pairs: int,
    steps_per_year: int,
    sigma0: float,
    cap: float,
    seed: int,
    upper: bool,
    chunk_pairs: int = CHUNK_PAIRS,
) -> dict[str, np.ndarray]:
    """Survival probabilities under the drift of ``model`` (the Q-diffusion of a kernel).

    ``upper``: ``tau_n`` is the first time ``sigma >= n`` and the boundary is explosion; otherwise
    ``tau_n`` is the first time ``sigma <= 1/n`` and the boundary is zero. ``levels`` entries of the
    result are followed by the limit entry (no explosion / no zero before ``T``). For the lower
    boundary ``comparison`` is the probability that the linear process (69)-(70) stays positive.
    """
    _check_run(max(model.a, 0.0), sigma0, pairs, steps_per_year, cap)
    steps = _horizon_steps([horizon], steps_per_year)[0]
    dt = 1.0 / steps_per_year
    bounds = np.asarray(levels, float)
    rng = np.random.default_rng(seed)
    moments, comparison = _Moments(bounds.size + 1), _Moments(1)
    for size in _chunks(pairs, chunk_pairs):
        noise = _Antithetic(rng, size, dt)
        factor, work = np.empty(2 * size, REAL), np.empty(2 * size, REAL)
        sigma, extreme = np.full(2 * size, sigma0, REAL), np.full(2 * size, sigma0, REAL)
        linear = np.full(2 * size, sigma0, REAL)
        hit, linear_hit = np.zeros(2 * size, dtype=bool), np.zeros(2 * size, dtype=bool)
        for _ in range(steps):
            noise.draw()
            noise.factor(model.b, model.beta, model.eps, factor)
            sigma *= factor
            sigma += model.a * dt
            if not upper:
                linear *= factor
                linear += model.a * dt
                linear_hit |= linear <= 0.0
                new = sigma <= 0.0
                hit |= new
                sigma[new] = 0.0
            np.multiply(sigma, model.c * dt, out=work)
            work += 1.0
            with np.errstate(divide="ignore"):
                sigma /= work
            if upper:
                new = (work <= 0.0) | (sigma > cap)
                hit |= new
                sigma[new] = 0.0
                np.maximum(extreme, sigma, out=extreme)
            else:
                np.minimum(extreme, sigma, out=extreme)
        for j, n in enumerate(bounds):
            inside = extreme < n if upper else extreme > 1.0 / n
            moments.add(j, (inside & ~hit).astype(float))
        moments.add(bounds.size, (~hit).astype(float))
        comparison.add(0, (~linear_hit).astype(float))
    result = {"survival": moments.mean(), "survival_se": moments.se()}
    if not upper:
        result |= {"comparison": comparison.mean(), "comparison_se": comparison.se()}
    return result


def stopped_density(
    model: VolModel,
    loading: tuple[float, float],
    power: int,
    levels: Sequence[float],
    horizon: float,
    pairs: int,
    steps_per_year: int,
    sigma0: float,
    cap: float,
    seed: int,
    mixture: bool = False,
    chunk_pairs: int = CHUNK_PAIRS,
) -> dict[str, np.ndarray]:
    """Density ``dL = L sigma^power (s0 dW0 + s1 dW1)`` simulated under P and stopped at ``tau_n``.

    ``power = 1`` (proportional kernel, ``s = -l``) stops at ``sigma >= n``; ``power = -1``
    (inverse kernel, ``s = k``) stops at ``sigma <= 1/n``. Returns ``stopped`` = ``E[L_{T and tau_n}]``
    and ``survived`` = ``E[L_T 1{tau_n > T}]`` per level, with standard errors.

    Plain sampling under P misses the mass that ``L`` puts on rare paths. With ``mixture`` half
    of the pairs are drawn under P and half with the kernel drift (the measure ``L P``), and the
    same expectations are averages of the bounded variable ``2 L / (1 + L)``; finite levels only.
    """
    _check_run(model.a, sigma0, pairs, steps_per_year, cap)
    if power not in (1, -1):
        raise ValueError("power must be 1 or -1")
    steps = _horizon_steps([horizon], steps_per_year)[0]
    dt = 1.0 / steps_per_year
    s0, s1 = loading
    bounds = np.asarray(levels, float)
    if mixture and (not np.isfinite(bounds).all() or pairs % 2 or chunk_pairs % 2):
        raise ValueError("mixture sampling needs finite levels and even pairs and chunk_pairs")
    q_shift = model.beta * s0 + model.eps * s1
    rng = np.random.default_rng(seed)
    stopped, survived = _Moments(bounds.size), _Moments(bounds.size)
    for size in _chunks(pairs, chunk_pairs):
        noise = _Antithetic(rng, size, dt)
        factor, work = np.empty(2 * size, REAL), np.empty(2 * size, REAL)
        sigma, log_l = np.full(2 * size, sigma0, REAL), np.zeros(2 * size, REAL)
        frozen = np.zeros((bounds.size, 2 * size), REAL)
        crossed = np.zeros((bounds.size, 2 * size), dtype=bool)
        tilted = np.tile(np.arange(size) % 2, 2).astype(REAL) if mixture else 0.0
        for _ in range(steps):
            noise.draw()
            noise.factor(model.b, model.beta, model.eps, factor)
            weight = sigma if power == 1 else 1.0 / np.maximum(sigma, 1.0 / cap)
            log_l += weight * (s0 * noise.dw0 + s1 * noise.dw1) + (tilted - 0.5) * (s0**2 + s1**2) * dt * weight**2
            with np.errstate(over="ignore", invalid="ignore"):
                if mixture:
                    factor *= np.exp(tilted * (q_shift * dt) * weight)
                _split_step(sigma, factor, model.a * dt, model.c * dt, work)
            if mixture:
                np.fmin(sigma, cap, out=sigma)
            for j, n in enumerate(bounds):
                new = (sigma >= n if power == 1 else sigma <= 1.0 / n) & ~crossed[j]
                if new.any():
                    frozen[j, new] = log_l[new]
                    crossed[j] |= new
        for j in range(bounds.size):
            exponent = np.where(crossed[j], frozen[j], log_l).astype(float)
            values = 2.0 * expit(exponent) if mixture else np.exp(exponent)
            stopped.add(j, values)
            survived.add(j, np.where(crossed[j], 0.0, values))
    return {"stopped": stopped.mean(), "stopped_se": stopped.se(),
            "survived": survived.mean(), "survived_se": survived.se()}


# ---------------------------------------------------------------------------
# Feller boundary tests, equations (62)-(64)
# ---------------------------------------------------------------------------


def scale_density(x: np.ndarray | float, a: float, b: float, d: float, v: float) -> np.ndarray:
    """``s(x) = exp(-int_1^x 2 mu(y) / (v^2 y^2) dy)`` with ``mu = a + b y - d y^2``."""
    x = np.asarray(x, float)
    return x ** (-2.0 * b / v**2) * np.exp(2.0 * a / v**2 * (1.0 / x - 1.0) + 2.0 * d * (x - 1.0) / v**2)


def feller_function(xs: Sequence[float], a: float, b: float, d: float, v: float) -> np.ndarray:
    """Feller test function ``v(x) = int_1^x s(y) int_1^y m(z) dz dy`` at increasing ``xs > 1``.

    ``m = 2 / (v^2 z^2 s(z))``. ``G(y) = s(y) int_1^y m`` solves the linear equation
    ``G' = 2 (1 - mu G) / (v^2 y^2)``, integrated in ``u = log y``. A finite limit of ``v(x)``
    means explosion.
    """
    points = np.log(np.asarray(xs, float))
    if points.size == 0 or points[0] <= 0 or np.any(np.diff(points) <= 0):
        raise ValueError("xs must be increasing and larger than one")

    def rhs(u: float, state: np.ndarray) -> list[float]:
        y = np.exp(u)
        mu = a + b * y - d * y**2
        return [2.0 * (1.0 - mu * state[0]) / (v**2 * y), y * state[0]]

    solution = solve_ivp(rhs, (0.0, points[-1]), [0.0, 0.0], method="Radau", t_eval=points,
                         rtol=1e-9, atol=1e-12)
    if not solution.success:
        raise RuntimeError(f"Feller test integration failed: {solution.message}")
    return solution.y[1]


# ---------------------------------------------------------------------------
# Invariant laws, Proposition 4.4 and equations (41)-(45)
# ---------------------------------------------------------------------------


def log_speed_density(x: np.ndarray | float, q: float, b: float, eta: float) -> np.ndarray:
    """Log of the unnormalised invariant density ``x^(eta-1) exp(-q/x - b x)`` of (41)-(43)."""
    x = np.asarray(x, float)
    return (eta - 1.0) * np.log(x) - q / x - b * x


def speed_integral(m: float, q: float, b: float, eta: float) -> float:
    """``int_0^inf x^m x^(eta-1) exp(-q/x - b x) dx`` by quadrature in ``u = log x``."""

    def integrand(u: float) -> float:
        with np.errstate(over="ignore"):
            exponent = (eta + m) * u
            if q:
                exponent -= q * np.exp(-u)
            if b:
                exponent -= b * np.exp(u)
            return float(np.exp(exponent))

    pieces = (-np.inf, -5.0, 0.0, 5.0, np.inf)
    return sum(quad(integrand, lo, hi, limit=200, epsabs=0.0, epsrel=1e-11)[0]
               for lo, hi in zip(pieces, pieces[1:]))


def normalising_constant(q: float, b: float, eta: float) -> float:
    """Closed-form integral of the speed density for the GIG, inverse-Gamma and Gamma cases."""
    if q > 0 and b > 0:
        return float(2.0 * (q / b) ** (eta / 2.0) * kv(eta, 2.0 * np.sqrt(q * b)))
    if q > 0 and b == 0 and eta < 0:
        return float(gamma_function(-eta) * q**eta)
    if q == 0 and b > 0 and eta > 0:
        return float(gamma_function(eta) * b ** (-eta))
    raise ValueError("no invariant probability for these coefficients")


def law_moment(m: float, q: float, b: float, eta: float) -> float:
    """``E[sigma^m]`` of the invariant law, (45); infinite when the integral diverges."""
    if q > 0 and b > 0:
        return gig_moment(m, q, b, eta)
    if q > 0 and b == 0 and eta < 0:
        return float(q**m * gamma_function(-eta - m) / gamma_function(-eta)) if m < -eta else np.inf
    if q == 0 and b > 0 and eta > 0:
        return float(gamma_function(eta + m) / gamma_function(eta) / b**m) if m > -eta else np.inf
    raise ValueError("no invariant probability for these coefficients")


def long_run_sample(
    a: float,
    b: float,
    c: float,
    v: float,
    years: float,
    dt: float,
    paths: int,
    sigma0: float,
    seed: int,
) -> np.ndarray:
    """Terminal volatilities of independent paths after ``years`` of simulation."""
    quadratic_coefficients(a, b, c, v)
    if a < 0 or c < 0 or years <= 0 or dt <= 0 or paths < 2 or sigma0 <= 0:
        raise ValueError("require a, c >= 0, positive years, dt and sigma0, and paths >= 2")
    rng = np.random.default_rng(seed)
    sigma, work, z = np.full(paths, sigma0, REAL), np.empty(paths, REAL), np.empty(paths, REAL)
    for _ in range(round(years / dt)):
        rng.standard_normal(out=z, dtype=REAL)
        z *= v * np.sqrt(dt)
        z += (b - 0.5 * v**2) * dt
        np.exp(z, out=z)
        _split_step(sigma, z, a * dt, c * dt, work)
    return sigma.astype(float)


def invariant_cdf(x: np.ndarray, q: float, b: float, eta: float, points: int = 40_001) -> np.ndarray:
    """Distribution function of the invariant law, from the speed density on a grid in ``log x``."""
    u = np.linspace(-30.0, 30.0, points)
    with np.errstate(over="ignore"):
        density = np.exp(eta * u - q * np.exp(-u) - b * np.exp(u))
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(u))))
    return np.interp(np.log(x), u, cdf / cdf[-1])
