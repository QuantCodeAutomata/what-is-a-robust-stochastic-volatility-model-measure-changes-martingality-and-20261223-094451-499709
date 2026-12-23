"""Closure of one-factor drift families under Girsanov kernel types.

Propositions 2.3 and 2.6, the inverse-kernel remark, Table 1, the coefficient map (15), Table 2 and
equations (34)-(35). Convention of Definition 2.4: under the new measure dW_i = dW_i^N + phi_i dt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import sympy as sp

from src import config

KernelType = Literal["proportional", "deterministic", "inverse"]
KERNEL_TYPES: tuple[KernelType, ...] = ("proportional", "deterministic", "inverse")

X = sp.Symbol("x", positive=True)
V = sp.Symbol("v", positive=True)
RHO = sp.Symbol("rho", real=True)
F0, F1 = sp.symbols("f0 f1", real=True)

YES, NO, THROUGH_MEAN = "yes", "no", "yes (through the OU mean)"


@dataclass(frozen=True)
class Specification:
    """One-factor specification with noise v x^gamma; ``drift_exponents`` is None for exponential OU."""

    name: str
    label: str
    state: Literal["volatility", "variance", "signed"]
    gamma: sp.Rational
    drift_exponents: tuple[int, ...] | None

    @property
    def asset_vol(self) -> sp.Expr:
        """Asset volatility g(x) of Proposition 2.3."""
        return sp.sqrt(X) if self.state == "variance" else X

    @property
    def drift_basis(self) -> tuple[sp.Expr, ...]:
        """Functions of the state spanning the drift family."""
        if self.drift_exponents is None:
            # exponential OU in sigma = e^Y: sigma (kappa m + nu^2/2 - kappa log sigma)
            return (X, X * sp.log(X))
        return tuple(X**p for p in self.drift_exponents)

    @property
    def correction_exponents(self) -> tuple[sp.Rational, sp.Rational, sp.Rational]:
        """(r, gamma, 2 gamma - r) of Definition 2.5."""
        r = self.gamma + (sp.Rational(1, 2) if self.state == "variance" else 1)
        return r, self.gamma, 2 * self.gamma - r


_HALF = sp.Rational(1, 2)
SPECIFICATIONS: dict[str, Specification] = {
    spec.name: spec
    for spec in (
        Specification("signed_gaussian", "Signed Gaussian", "signed", sp.Integer(0), (0, 1)),
        Specification("exp_ou", "Exponential OU", "volatility", sp.Integer(1), None),
        Specification("heston", "Heston", "variance", _HALF, (0, 1)),
        Specification("linear_logsv", "Linear LogSV", "volatility", sp.Integer(1), (0, 1)),
        Specification("garch", "GARCH diffusion", "variance", sp.Integer(1), (0, 1)),
        Specification("three_halves", "3/2", "variance", 3 * _HALF, (1, 2)),
        Specification("quad_logsv", "Quadratic LogSV", "volatility", sp.Integer(1), (0, 1, 2)),
    )
}

# Table 1 of the paper: closure under proportional, deterministic and inverse kernels.
PAPER_TABLE1: dict[str, tuple[str, str, str]] = {
    "signed_gaussian": (YES, YES, NO),
    "exp_ou": (NO, THROUGH_MEAN, NO),
    "heston": (YES, NO, YES),
    "linear_logsv": (NO, YES, YES),
    "garch": (NO, YES, NO),
    "three_halves": (YES, NO, YES),
    "quad_logsv": (YES, YES, YES),
}


def kernel_shape(spec: Specification, kernel: KernelType) -> sp.Expr:
    """State dependence of a kernel of Definition 2.4: g(x), 1 or 1/g(x)."""
    return {"proportional": spec.asset_vol, "deterministic": sp.Integer(1),
            "inverse": 1 / spec.asset_vol}[kernel]


def drift_correction(spec: Specification, kernel: KernelType,
                     loadings: tuple[sp.Expr, sp.Expr] = (F0, F1)) -> sp.Expr:
    """Drift gained by the state: v x^gamma (rho phi_0 + sqrt(1 - rho^2) phi_1), equation (14).

    ``loadings`` are the coefficients (h_i, c_i or k_i) of the kernel type.
    """
    bracket = RHO * loadings[0] + sp.sqrt(1 - RHO**2) * loadings[1]
    return sp.powsimp(V * X**spec.gamma * kernel_shape(spec, kernel) * bracket)


def in_span(target: sp.Expr, basis: Sequence[sp.Expr]) -> bool:
    """Whether ``target`` lies in the span of the linearly independent ``basis`` on (0, inf).

    The Wronskian of (basis, target) vanishes identically iff the augmented set is dependent.
    """
    if target == 0:
        return True
    return sp.simplify(sp.wronskian([*basis, target], X)) == 0


def projection_residual(target: sp.Expr, basis: Sequence[sp.Expr],
                        points: int = config.CLOSURE_TEST_POINTS) -> float:
    """Relative least-squares residual of ``target`` on ``basis`` over a uniform grid of (0, 1]."""
    grid = np.arange(1, points + 1) / points

    def values(expr: sp.Expr) -> np.ndarray:
        return np.broadcast_to(sp.lambdify(X, expr, "numpy")(grid), grid.shape).astype(float)

    matrix = np.column_stack([values(f) for f in basis])
    y = values(target)
    coefficients = np.linalg.lstsq(matrix, y, rcond=None)[0]
    return float(np.linalg.norm(matrix @ coefficients - y) / np.linalg.norm(y))


def is_closed(spec: Specification, kernel: KernelType,
              loadings: tuple[sp.Expr, sp.Expr] = (F0, F1)) -> bool:
    """Closure of the drift family under one kernel type (vanishing corrections are closed, (9))."""
    return in_span(drift_correction(spec, kernel, loadings), spec.drift_basis)


def is_affine_closed(spec: Specification) -> bool:
    """Closure under every affine kernel (13), Proposition 2.6."""
    return is_closed(spec, "proportional") and is_closed(spec, "deterministic")


def closure_label(spec: Specification, kernel: KernelType) -> str:
    """Closure verdict in the wording of Table 1."""
    if not is_closed(spec, kernel):
        return NO
    return THROUGH_MEAN if spec.drift_exponents is None else YES


def exp_ou_shifted_mean() -> sp.Expr:
    """OU mean m' of Y = log sigma after a deterministic kernel (c_0, c_1).

    Solves Ito drift of sigma plus the kernel term = sigma (kappa m' + v^2/2 - kappa log sigma).
    """
    kappa = sp.Symbol("kappa", positive=True)
    m, m_new = sp.symbols("m m_new", real=True)
    c0, c1 = sp.symbols("c0 c1", real=True)
    y_drift = kappa * (m - sp.log(X)) + V * (RHO * c0 + sp.sqrt(1 - RHO**2) * c1)
    sigma_drift = X * (y_drift + V**2 / 2)
    family = X * (kappa * m_new + V**2 / 2 - kappa * sp.log(X))
    (solution,) = sp.solve(sp.expand(sigma_drift - family), m_new)
    if X in solution.free_symbols:
        raise ValueError("the kernel is not absorbed in the OU mean")
    return solution


def table1_rows() -> list[dict[str, object]]:
    """Computed closure verdicts beside those of Table 1."""
    rows = []
    for name in config.MODELS:
        spec = SPECIFICATIONS[name]
        r, gamma, inverse = spec.correction_exponents
        computed = tuple(closure_label(spec, kernel) for kernel in KERNEL_TYPES)
        exponents = ("not polynomial" if spec.drift_exponents is None
                     else "{" + ",".join(map(str, spec.drift_exponents)) + "}")
        row: dict[str, object] = {"specification": name, "drift_exponents": exponents,
                                  "r": str(r), "gamma": str(gamma), "2gamma-r": str(inverse)}
        row |= {f"closed_{k}": verdict for k, verdict in zip(KERNEL_TYPES, computed)}
        row |= {f"paper_{k}": verdict for k, verdict in zip(KERNEL_TYPES, PAPER_TABLE1[name])}
        row["match"] = computed == PAPER_TABLE1[name]
        rows.append(row)
    return rows


SIGMA = sp.Symbol("sigma", positive=True)
BETA, EPS = sp.symbols("beta epsilon", real=True)


def quad_logsv_coefficients(phi0: sp.Expr, phi1: sp.Expr, a: sp.Expr, b: sp.Expr,
                            c: sp.Expr) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """(A, B, C) of the drift A + B sigma - C sigma^2 after the kernel (phi0, phi1).

    Girsanov substitution dW_i = dW_i^N + phi_i dt into the volatility equation (32).
    """
    dt, dw0, dw1 = sp.symbols("dt dW0 dW1")
    increment = ((a + b * SIGMA - c * SIGMA**2) * dt
                 + BETA * SIGMA * (dw0 + phi0 * dt) + EPS * SIGMA * (dw1 + phi1 * dt))
    drift = sp.Poly(sp.expand(increment).coeff(dt), SIGMA)
    if drift.degree() > 2:
        raise ValueError("the kernel leaves the quadratic drift family")
    return (drift.coeff_monomial(1), drift.coeff_monomial(SIGMA),
            -drift.coeff_monomial(SIGMA**2))


@dataclass(frozen=True)
class MeasureChange:
    """A kernel for quadratic LogSV with the coefficient map stated in the paper.

    ``paper`` receives the coefficients (A, B, C) before the change and returns those after it.
    """

    name: str
    equation: str
    before: str
    after: str
    kernel: tuple[sp.Expr, sp.Expr]
    paper: tuple[sp.Expr, sp.Expr, sp.Expr]

    @property
    def coefficients_before(self) -> tuple[sp.Symbol, ...]:
        return _coefficient_symbols(self.before)


def _coefficient_symbols(measure: str) -> tuple[sp.Symbol, ...]:
    suffix = f"_{measure}" if measure else ""
    return tuple(sp.Symbol(f"{name}{suffix}", real=True) for name in "ABC")


def measure_changes() -> list[MeasureChange]:
    """The kernels of (15), Appendix B.3, Table 2 and (34)-(35)."""
    c0, c1, h0, h1, k0, k1 = sp.symbols("c0 c1 h0 h1 k0 k1", real=True)
    l0, l1, lambda0, lambda1 = sp.symbols("l0 l1 lambda0 lambda1", real=True)

    def change(name: str, equation: str, before: str, after: str, kernel: tuple[sp.Expr, sp.Expr],
               d_a: sp.Expr = sp.S.Zero, d_b: sp.Expr = sp.S.Zero,
               d_c: sp.Expr = sp.S.Zero) -> MeasureChange:
        a, b, c = _coefficient_symbols(before)
        return MeasureChange(name, equation, before, after, kernel, (a + d_a, b + d_b, c + d_c))

    deterministic_shift = BETA * c0 + EPS * c1
    inverse_shift = BETA * k0 + EPS * k1
    return [
        change("affine", "(15)", "", "N", (c0 + h0 * SIGMA, c1 + h1 * SIGMA),
               d_b=deterministic_shift, d_c=-BETA * h0 - EPS * h1),
        change("inverse", "Appendix B.3", "", "N", (k0 / SIGMA, k1 / SIGMA), d_a=inverse_shift),
        change("proportional risk prices", "(34), Table 2", "P", "Q", (-l0 * SIGMA, -l1 * SIGMA),
               d_c=BETA * l0 + EPS * l1),
        change("constant risk prices", "Table 2", "P", "Q", (-lambda0, -lambda1),
               d_b=-BETA * lambda0 - EPS * lambda1),
        change("inverse risk prices", "Table 2", "P", "Q", (k0 / SIGMA, k1 / SIGMA),
               d_a=inverse_shift),
        change("stock numeraire", "(35), Table 2", "Q", "S", (SIGMA, sp.S.Zero), d_c=-BETA),
        change("inverse asset to money market", "Table 2", "S", "Q", (-SIGMA, sp.S.Zero), d_c=BETA),
        change("deterministic numeraire", "Table 2", "Q", "N", (c0, c1), d_b=deterministic_shift),
    ]


def coefficient_map_rows() -> list[dict[str, object]]:
    """Derived and stated expression of every coefficient under every measure change."""
    rows = []
    for change in measure_changes():
        derived = quad_logsv_coefficients(*change.kernel, *change.coefficients_before)
        for symbol, got, stated in zip(_coefficient_symbols(change.after), derived, change.paper):
            rows.append({"kernel": change.name, "equation": change.equation,
                         "phi0": str(change.kernel[0]), "phi1": str(change.kernel[1]),
                         "coefficient": str(symbol), "derived": str(got), "paper": str(stated),
                         "match": sp.simplify(got - stated) == 0})
    return rows
