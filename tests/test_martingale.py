import numpy as np
import pytest

from src import martingale as mg

EPS = np.sqrt(0.75)
HORIZONS = (0.5, 1.0, 2.0)


def counter(c: float, a: float = 0.0, b: float = 0.0) -> mg.VolModel:
    return mg.VolModel(a, b, c, 0.5, EPS)


@pytest.fixture(scope="module")
def ratios() -> dict[str, dict[str, np.ndarray]]:
    models = {"C0": counter(0.0), "C25": counter(0.25), "C50": counter(0.5), "C100": counter(1.0),
              "boundary_drift": counter(0.5, 0.5, -1.0), "drift": counter(0.0, 0.5, -1.0)}
    return mg.expectation_ratio(models, HORIZONS, 10_000, 250, 1.0, 1e6, 1, direct=["C100"])


@pytest.mark.parametrize("name", ["C50", "C100", "boundary_drift"])
def test_no_defect_when_d_is_non_negative(ratios: dict, name: str) -> None:
    np.testing.assert_array_equal(ratios[name]["identity"], 1.0)


def test_defect_is_positive_and_increases_with_horizon_and_beta_minus_c(ratios: dict) -> None:
    defect = {name: 1.0 - ratios[name]["identity"] for name in ("C0", "C25", "drift")}
    assert (defect["C0"][1:] > 4 * ratios["C0"]["identity_se"][1:]).all()
    assert (defect["drift"][-1] > 4 * ratios["drift"]["identity_se"][-1]).all()
    assert (np.diff(defect["C0"]) > 0).all()
    assert (defect["C0"] >= defect["C25"]).all() and defect["C0"][-1] > defect["C25"][-1]
    assert defect["C0"][-1] < mg.perpetual_defect(counter(0.0), 1.0)


def test_direct_estimator_of_a_martingale_case_is_close_to_one(ratios: dict) -> None:
    res = ratios["C100"]
    assert abs(res["direct"][0] - 1.0) < 5 * res["direct_se"][0]


def test_perpetual_defect_closed_form() -> None:
    assert mg.perpetual_defect(counter(0.0), 1.0) == pytest.approx(1.0 - np.exp(-1.0))
    assert mg.perpetual_defect(counter(0.5), 1.0) == 0.0


def test_importance_sampling_agrees_with_plain_estimator_and_resolves_short_horizons(ratios: dict) -> None:
    value, se = mg.defect_importance(counter(0.0), 1.0, 20_000, 250, 1.0, 1e6, 2)
    plain, plain_se = 1.0 - ratios["C0"]["identity"][1], ratios["C0"]["identity_se"][1]
    assert abs(value - plain) < 4 * np.hypot(se, plain_se)
    short, short_se = mg.defect_importance(counter(0.0), 0.1, 10_000, 250, 1.0, 1e6, 3)
    assert 0 < short < 1e-30 and short_se < 0.5 * short


@pytest.mark.parametrize("target", [-0.5, 0.0, 0.5])
def test_proportional_kernel_is_valid_iff_c_q_is_non_negative(target: float) -> None:
    base = mg.VolModel(0.5, -1.0, 0.25, 0.5, EPS)
    l0, l1 = (target - base.c) * base.beta, (target - base.c) * base.eps
    q_model = base.proportional_kernel(l0, l1)
    assert q_model.c == pytest.approx(target)
    res = mg.level_survival(q_model, (4.0, 16.0), 1.0, 10_000, 250, 1.0, 1e6, 4, upper=True)
    survival = res["survival"]
    assert (np.diff(survival) >= 0).all()
    if target >= 0:
        assert survival[-1] == 1.0
    else:
        assert 1.0 - survival[-1] > 5 * res["survival_se"][-1]


@pytest.mark.parametrize("target", [-0.5, 0.0, 0.25])
def test_inverse_kernel_is_valid_iff_a_n_is_non_negative(target: float) -> None:
    base = mg.VolModel(0.5, -1.0, 0.5, 0.5, EPS)
    k0, k1 = (target - base.a) * base.beta, (target - base.a) * base.eps
    q_model = base.inverse_kernel(k0, k1)
    assert q_model.a == pytest.approx(target)
    res = mg.level_survival(q_model, (4.0, 16.0), 1.0, 10_000, 250, 1.0, 1e6, 5, upper=False)
    survival = res["survival"]
    assert (np.diff(survival) >= 0).all()
    if target >= 0:
        assert survival[-1] == 1.0 and res["comparison"][0] == 1.0
    else:
        assert survival[-1] < res["comparison"][0] < 1.0


@pytest.mark.parametrize("power, loading, q_model", [
    (1, (0.75 * 0.5, 0.75 * EPS), mg.VolModel(0.5, -1.0, -0.5, 0.5, EPS)),
    (-1, (-1.0 * 0.5, -1.0 * EPS), mg.VolModel(-0.5, -1.0, 0.5, 0.5, EPS)),
])
def test_stopped_density_has_unit_mean_and_matches_q_survival(
    power: int, loading: tuple[float, float], q_model: mg.VolModel
) -> None:
    base = mg.VolModel(0.5, -1.0, 0.25 if power == 1 else 0.5, 0.5, EPS)
    args = (1.0, 10_000, 250, 1.0, 1e6)
    p = mg.stopped_density(base, loading, power, (4.0, 16.0), *args, 6, mixture=True)
    q = mg.level_survival(q_model, (4.0, 16.0), *args, 7, upper=power == 1)
    np.testing.assert_array_less(np.abs(p["stopped"] - 1.0), 4 * p["stopped_se"] + 0.005)
    tolerance = 4 * np.hypot(p["survived_se"], q["survival_se"][:2]) + 0.02
    np.testing.assert_array_less(np.abs(p["survived"] - q["survival"][:2]), tolerance)


@pytest.mark.parametrize("c, c_new", [(1.0, 0.2), (0.2, 1.0), (1.0, 0.75), (0.25, 0.1), (0.5, 0.2)])
def test_w1_proportional_kernel_flips_martingality_iff_signs_differ(c: float, c_new: float) -> None:
    before = counter(c)
    h1 = (c - c_new) / EPS
    after = before.w1_kernel(h1=h1)
    assert after.c == pytest.approx(c_new)
    changed = mg.is_true_martingale(before) != mg.is_true_martingale(after)
    assert changed == ((c - 0.5 >= 0) != (c - EPS * h1 - 0.5 >= 0))


@pytest.mark.parametrize("c", [0.2, 1.0])
def test_deterministic_and_inverse_kernels_preserve_the_property(c: float) -> None:
    before = counter(c, 0.5)
    after = before.w1_kernel(d1=-1.0, k1=-0.3)
    assert (after.a, after.b, after.c) == pytest.approx((0.5 - 0.3 * EPS, -EPS, c))
    res = mg.expectation_ratio({"before": before, "after": after}, (2.0,), 5_000, 250, 1.0, 1e6, 8)
    for name in res:
        assert (res[name]["identity"][0] == 1.0) == (c >= 0.5)


def test_feller_function_is_bounded_only_for_negative_d() -> None:
    xs = (10.0, 20.0, 40.0)
    explosive = np.diff(mg.feller_function(xs, 0.5, -1.0, -0.5, 1.0))
    assert explosive[1] < 0.5 * explosive[0]
    for a, b, d in ((0.5, -1.0, 0.0), (0.5, 1.5, 0.0), (0.5, -1.0, 0.5)):
        steps = np.diff(mg.feller_function(xs, a, b, d, 1.0))
        assert steps[1] > 0.95 * steps[0]


def test_scale_density_is_one_at_one_and_matches_its_ode() -> None:
    x, h = np.array([1.0, 2.0]), 1e-6
    a, b, d, v = 0.5, -1.0, 0.3, 1.2
    values = mg.scale_density(x, a, b, d, v)
    slope = (mg.scale_density(x + h, a, b, d, v) - mg.scale_density(x - h, a, b, d, v)) / (2 * h)
    assert values[0] == 1.0
    np.testing.assert_allclose(slope, -2 * (a + b * x - d * x**2) / (v**2 * x**2) * values, rtol=1e-6)


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        mg.VolModel(0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        mg.expectation_ratio({"m": counter(0.0, -0.1)}, (1.0,), 100, 100, 1.0, 1e6, 1)
    with pytest.raises(ValueError):
        mg.expectation_ratio({"m": counter(0.0)}, (1.0, 0.5), 100, 100, 1.0, 1e6, 1)
    with pytest.raises(ValueError):
        mg.expectation_ratio({"m": counter(0.0)}, (1.0,), 100, 100, 1.0, 0.5, 1)
    with pytest.raises(ValueError):
        mg.defect_importance(counter(1.0), 1.0, 100, 100, 1.0, 1e6, 1)
    with pytest.raises(ValueError):
        mg.stopped_density(counter(0.0), (1.0, 0.0), 2, (4.0,), 1.0, 100, 100, 1.0, 1e6, 1)
    with pytest.raises(ValueError):
        mg.stopped_density(counter(0.0), (1.0, 0.0), 1, (np.inf,), 1.0, 100, 100, 1.0, 1e6, 1, mixture=True)
    with pytest.raises(ValueError):
        mg.perpetual_defect(counter(0.0, 0.5), 1.0)
