"""Tests of the closure rules (Table 1, Propositions 2.3 and 2.6) and coefficient maps (15)."""

import pytest
import sympy as sp

from src import closure as cl
from src import config

# drift-exponent membership of (r, gamma, 2 gamma - r), independent of the symbolic span test
EXPECTED = {
    "signed_gaussian": ((1, 0, -1), (True, True, False)),
    "exp_ou": ((2, 1, 0), (False, True, False)),
    "heston": ((1, sp.Rational(1, 2), 0), (True, False, True)),
    "linear_logsv": ((2, 1, 0), (False, True, True)),
    "garch": ((sp.Rational(3, 2), 1, sp.Rational(1, 2)), (False, True, False)),
    "three_halves": ((2, sp.Rational(3, 2), 1), (True, False, True)),
    "quad_logsv": ((2, 1, 0), (True, True, True)),
}


@pytest.mark.parametrize("name", config.MODELS)
def test_table1_row(name: str) -> None:
    spec = cl.SPECIFICATIONS[name]
    exponents, closed = EXPECTED[name]
    assert spec.correction_exponents == exponents
    assert tuple(cl.is_closed(spec, k) for k in cl.KERNEL_TYPES) == closed
    assert next(r for r in cl.table1_rows() if r["specification"] == name)["match"]


@pytest.mark.parametrize("name", config.MODELS)
def test_correction_is_monomial_of_stated_exponent(name: str) -> None:
    spec = cl.SPECIFICATIONS[name]
    for kernel, exponent in zip(cl.KERNEL_TYPES, spec.correction_exponents):
        ratio = sp.simplify(cl.drift_correction(spec, kernel) / cl.X**exponent)
        assert cl.X not in ratio.free_symbols and ratio != 0


@pytest.mark.parametrize("name", config.MODELS)
def test_numeric_projection_agrees(name: str) -> None:
    spec = cl.SPECIFICATIONS[name]
    for kernel, exponent in zip(cl.KERNEL_TYPES, spec.correction_exponents):
        residual = cl.projection_residual(cl.X**exponent, spec.drift_basis)
        if cl.is_closed(spec, kernel):
            assert residual < 1e-10
        else:
            assert residual > 1e-4


@pytest.mark.parametrize("name", config.MODELS)
def test_vanishing_corrections_are_closed(name: str) -> None:
    spec = cl.SPECIFICATIONS[name]
    assert all(cl.is_closed(spec, k, (sp.S.Zero, sp.S.Zero)) for k in cl.KERNEL_TYPES)


def test_only_quad_logsv_closed_under_all_three() -> None:
    closed = [n for n, s in cl.SPECIFICATIONS.items() if all(cl.is_closed(s, k) for k in cl.KERNEL_TYPES)]
    assert closed == ["quad_logsv"]


def test_affine_closure() -> None:
    closed = {n for n, s in cl.SPECIFICATIONS.items() if cl.is_affine_closed(s)}
    assert closed == {"signed_gaussian", "quad_logsv"}


def test_exp_ou_mean_absorbs_deterministic_kernel() -> None:
    m, c0, c1 = sp.symbols("m c0 c1", real=True)
    kappa = sp.Symbol("kappa", positive=True)
    expected = m + cl.V * (cl.RHO * c0 + sp.sqrt(1 - cl.RHO**2) * c1) / kappa
    assert sp.simplify(cl.exp_ou_shifted_mean() - expected) == 0


def test_coefficient_maps_match_paper() -> None:
    rows = cl.coefficient_map_rows()
    assert len(rows) == 3 * len(cl.measure_changes())
    assert all(row["match"] for row in rows)


def test_stock_numeraire_after_proportional_risk_prices() -> None:
    """(34) followed by (35): C_S = C_P + beta l0 + eps l1 - beta."""
    changes = {c.name: c for c in cl.measure_changes()}
    first, second = changes["proportional risk prices"], changes["stock numeraire"]
    a, b, c = first.coefficients_before
    q = cl.quad_logsv_coefficients(*first.kernel, a, b, c)
    s = cl.quad_logsv_coefficients(*second.kernel, *q)
    l0, l1 = sp.symbols("l0 l1", real=True)
    assert s[:2] == (a, b)
    assert sp.expand(s[2] - (c + cl.BETA * l0 + cl.EPS * l1 - cl.BETA)) == 0


def test_kernel_outside_family_is_rejected() -> None:
    with pytest.raises(ValueError):
        cl.quad_logsv_coefficients(cl.SIGMA**2, sp.S.Zero, *sp.symbols("A B C"))
