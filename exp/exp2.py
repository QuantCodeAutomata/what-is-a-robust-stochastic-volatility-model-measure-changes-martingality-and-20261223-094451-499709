"""Experiment 2: martingale conditions, measure changes and invariant laws of quadratic LogSV.

Section 4 and Appendix B. Run as ``python -m exp.exp2``; writes ``results/exp2_*``.
"""

from __future__ import annotations

import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src import martingale as mg
from src.stationary import quadratic_coefficients, quadratic_law

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRUE, STRICT = "true martingale", "strict local martingale"


def _verdict(model: mg.VolModel) -> str:
    return TRUE if mg.is_true_martingale(model) else STRICT


def defect_parameter_sets() -> dict[str, tuple[str, mg.VolModel]]:
    """Name -> (family, model) for the base sets and the measure changes of Corollary 4.3."""
    sets = {name: ("base", mg.VolModel(*values)) for name, *values in config.MART_DEFECT_CASES}
    a, b, beta, eps = config.MART_COR43_BASE
    for name, c, d1, h1, k1 in config.MART_COR43_CASES:
        before = mg.VolModel(a, b, c, beta, eps)
        after = before.w1_kernel(d1, h1, k1)
        if after.a < 0 or after.c < 0:
            raise ValueError(f"kernel case {name} is not a valid measure change (Corollary 4.2)")
        sets[f"{name}:before"] = ("cor43", before)
        sets[f"{name}:after"] = ("cor43", after)
    return sets


def _defect_row(name: str, family: str, model: mg.VolModel, horizon: float, pairs: int,
                steps_per_year: int) -> dict[str, object]:
    d = model.auxiliary().c
    return {"set": name, "family": family, "A": model.a, "B": model.b, "C": model.c, "beta": model.beta,
            "eps": model.eps, "D": d, "horizon": horizon, "pairs": pairs, "steps_per_year": steps_per_year,
            "perpetual_defect": mg.perpetual_defect(model, config.MART_SIGMA0) if model.a == 0 else np.nan,
            "expected": _verdict(model)}


def _fill_identity(row: dict[str, object], res: dict[str, np.ndarray], j: int) -> None:
    row |= {"identity_ratio": res["identity"][j], "identity_se": res["identity_se"][j],
            "defect": 1.0 - res["identity"][j]}
    if "direct" in res:
        row |= {"direct_ratio": res["direct"][j], "direct_se": res["direct_se"][j]}


def run_defect() -> pd.DataFrame:
    """Rows = parameter set x horizon (stopped-density identity, direct and importance estimators)."""
    sets = defect_parameter_sets()
    unique: dict[mg.VolModel, str] = {}
    for name, (_, model) in sets.items():
        unique.setdefault(model, name)
    res = mg.expectation_ratio(
        {name: model for model, name in unique.items()}, config.MART_HORIZONS, config.MART_PAIRS,
        config.MART_STEPS_PER_YEAR, config.MART_SIGMA0, config.MART_CAP, config.SEED,
        direct=[name for name, (family, _) in sets.items() if family == "base"])
    weighted: dict[tuple[mg.VolModel, float], tuple[float, float]] = {}
    rows = []
    for name, (family, model) in sets.items():
        for j, horizon in enumerate(config.MART_HORIZONS):
            row = _defect_row(name, family, model, horizon, config.MART_PAIRS, config.MART_STEPS_PER_YEAR)
            _fill_identity(row, res[unique[model]], j)
            if model.auxiliary().c < 0 and horizon in config.MART_IS_HORIZONS:
                if (model, horizon) not in weighted:
                    weighted[model, horizon] = mg.defect_importance(
                        model, horizon, config.MART_IS_PATHS, config.MART_IS_STEPS, config.MART_SIGMA0,
                        config.MART_CAP, config.SEED + 1)
                row["is_defect"], row["is_se"] = weighted[model, horizon]
                row["is_paths"], row["is_steps"] = config.MART_IS_PATHS, config.MART_IS_STEPS
            rows.append(row)
    rows += refinement_rows(sets)
    frame = pd.DataFrame(rows)
    frame["confirmed"] = [_confirmed(row) for row in frame.to_dict("records")]
    return frame


def _confirmed(row: dict[str, object]) -> bool:
    """D >= 0: no path exploded; D < 0: a defect estimate exceeds three standard errors."""
    if row["D"] >= 0:
        return row["defect"] == 0.0
    plain = row["defect"] > 3.0 * row["identity_se"] > 0.0
    weighted = row.get("is_defect", np.nan) > 3.0 * row.get("is_se", np.nan)
    return bool(plain or weighted)


def refinement_rows(sets: dict[str, tuple[str, mg.VolModel]]) -> list[dict[str, object]]:
    """Identity estimator with a finer time step (discretisation check)."""
    name = config.MART_REFINE_CASE
    model = sets[name][1]
    steps = config.MART_REFINE * config.MART_STEPS_PER_YEAR
    res = mg.expectation_ratio({name: model}, config.MART_REFINE_HORIZONS, config.MART_REFINE_PAIRS, steps,
                               config.MART_SIGMA0, config.MART_CAP, config.SEED + 2)[name]
    rows = []
    for j, horizon in enumerate(config.MART_REFINE_HORIZONS):
        row = _defect_row(name, "refinement", model, horizon, config.MART_REFINE_PAIRS, steps)
        _fill_identity(row, res, j)
        rows.append(row)
    return rows


def kernel_cases() -> list[dict[str, object]]:
    """Proportional (Corollary 4.2) and inverse (Appendix B.3) kernels reaching the target drifts."""
    cases = []
    base = mg.VolModel(*config.MART_PROPORTIONAL_BASE)
    for target in config.MART_PROPORTIONAL_TARGETS:
        # minimal-norm kernel with C + beta l0 + eps l1 = target
        l0, l1 = ((target - base.c) * x / base.v**2 for x in (base.beta, base.eps))
        cases.append({"kernel": "proportional", "target_name": "C_Q", "target": target, "base": base,
                      "k0": l0, "k1": l1, "q_model": base.proportional_kernel(l0, l1), "power": 1,
                      "loading": (-l0, -l1)})
    base = mg.VolModel(*config.MART_INVERSE_BASE)
    for target in config.MART_INVERSE_TARGETS:
        k0, k1 = ((target - base.a) * x / base.v**2 for x in (base.beta, base.eps))
        cases.append({"kernel": "inverse", "target_name": "A_N", "target": target, "base": base,
                      "k0": k0, "k1": k1, "q_model": base.inverse_kernel(k0, k1), "power": -1,
                      "loading": (k0, k1)})
    return cases


def run_kernels() -> pd.DataFrame:
    """Rows = kernel case x level n; the level ``inf`` row is the limit ``E^P[L_T]``."""
    levels = (*config.MART_LEVELS, np.inf)
    common = (config.MART_KERNEL_HORIZON, config.MART_KERNEL_PAIRS, config.MART_STEPS_PER_YEAR,
              config.MART_SIGMA0, config.MART_CAP)
    rows = []
    for case in kernel_cases():
        upper = case["power"] == 1
        q_side = mg.level_survival(case["q_model"], config.MART_LEVELS, *common, config.SEED + 3, upper)
        density = (case["base"], case["loading"], case["power"])
        p_side = mg.stopped_density(*density, levels, *common, config.SEED + 4)
        mixed = mg.stopped_density(*density, config.MART_LEVELS, *common, config.SEED + 6, mixture=True)
        base = case["base"]
        for j, n in enumerate(levels):
            finite = np.isfinite(n)
            rows.append({
                "kernel": case["kernel"], "drift_name": case["target_name"], "drift": case["target"],
                "A": base.a, "B": base.b, "C_P": base.c, "beta": base.beta, "eps": base.eps,
                "loading0": case["k0"], "loading1": case["k1"], "horizon": config.MART_KERNEL_HORIZON,
                "level_n": n, "pairs": config.MART_KERNEL_PAIRS, "steps_per_year": config.MART_STEPS_PER_YEAR,
                "E_L_stopped": p_side["stopped"][j], "E_L_stopped_se": p_side["stopped_se"][j],
                "E_L_survived_P": p_side["survived"][j], "E_L_survived_P_se": p_side["survived_se"][j],
                "E_L_stopped_mix": mixed["stopped"][j] if finite else np.nan,
                "E_L_stopped_mix_se": mixed["stopped_se"][j] if finite else np.nan,
                "E_L_survived_mix": mixed["survived"][j] if finite else np.nan,
                "E_L_survived_mix_se": mixed["survived_se"][j] if finite else np.nan,
                "survival_Q": q_side["survival"][j], "survival_Q_se": q_side["survival_se"][j],
                "comparison_positive": q_side["comparison"][0] if not upper else np.nan,
                "expected": "valid" if case["target"] >= 0 else "invalid",
            })
    frame = pd.DataFrame(rows)
    limit = frame[np.isinf(frame.level_n)].set_index(["kernel", "drift"])
    lost = 1.0 - limit.survival_Q
    confirmed = np.where(limit.index.get_level_values("drift") >= 0, lost == 0.0, lost > 3.0 * limit.survival_Q_se)
    frame["confirmed"] = frame.set_index(["kernel", "drift"]).index.map(dict(zip(limit.index, confirmed)))
    return frame


def run_feller() -> pd.DataFrame:
    """Numerical Feller test (62)-(64): v(x) stays bounded only for D < 0."""
    cases = (("D<0", 0.5, -1.0, -0.5), ("D=0, eta<=0", 0.5, -1.0, 0.0),
             ("D=0, eta>0", 0.5, 1.5, 0.0), ("D>0", 0.5, -1.0, 0.5))
    rows = []
    for name, a, b, d in cases:
        values = mg.feller_function(config.MART_FELLER_POINTS, a, b, d, config.MART_V)
        row = {"case": name, "A": a, "B": b, "D": d}
        row |= {f"v({x:g})": value for x, value in zip(config.MART_FELLER_POINTS, values)}
        rows.append(row)
    return pd.DataFrame(rows)


def run_stationary() -> tuple[pd.DataFrame, list[tuple[str, np.ndarray, tuple[float, float, float]]]]:
    """Rows = case of Proposition 4.4: closed form, quadrature and long-run simulation."""
    rows, samples = [], []
    for a, b_coef, c_coef, v in config.STATIONARY_CASES:
        q, b, eta = quadratic_coefficients(a, b_coef, c_coef, v)
        law = quadratic_law(a, b_coef, c_coef, v)
        kind = {"geninvgauss": "GIG", "invgamma": "inverse-Gamma", "gamma": "Gamma"}[law.dist.name]
        sample = mg.long_run_sample(a, b_coef, c_coef, v, config.STATIONARY_YEARS, config.STATIONARY_DT,
                                    config.STATIONARY_PATHS, config.MART_SIGMA0, config.SEED + 5)
        mass = mg.speed_integral(0.0, q, b, eta)
        points = law.ppf(np.array([0.1, 0.5, 0.9]))
        pdf_error = np.max(np.abs(np.exp(mg.log_speed_density(points, q, b, eta)) / mass / law.pdf(points) - 1))
        row = {"case": kind, "A": a, "B": b_coef, "C": c_coef, "v": v, "q": q, "b": b, "eta": eta,
               "paths": config.STATIONARY_PATHS, "years": config.STATIONARY_YEARS, "dt": config.STATIONARY_DT,
               "mass_quad_over_closed": mass / mg.normalising_constant(q, b, eta), "pdf_rel_error": pdf_error}
        for m in config.STATIONARY_MOMENTS:
            exact = mg.law_moment(m, q, b, eta)
            row[f"moment[{m:g}]_law"] = exact
            row[f"moment[{m:g}]_quad"] = mg.speed_integral(m, q, b, eta) / mass if np.isfinite(exact) else np.inf
            row[f"moment[{m:g}]_sim"] = float(np.mean(sample**m))
        for source in ("law", "quad", "sim"):
            m1, m2 = row[f"moment[1]_{source}"], row[f"moment[2]_{source}"]
            row[f"mean_{source}"], row[f"std_{source}"] = m1, np.sqrt(m2 - m1**2)
        ordered = np.sort(sample)
        cdf = mg.invariant_cdf(ordered, q, b, eta)
        ranks = np.arange(ordered.size + 1) / ordered.size
        row["ks_distance"] = float(max(np.max(ranks[1:] - cdf), np.max(cdf - ranks[:-1])))
        rows.append(row)
        samples.append((f"{kind}: A={a:g}, B={b_coef:g}, C={c_coef:g}, v={v:g}", sample, (q, b, eta)))
    try:
        quadratic_law(0.0, 0.0, 0.0, config.MART_V)
    except ValueError:
        rows.append({"case": "none (A=C=0): no invariant probability", "A": 0.0, "B": 0.0, "C": 0.0,
                     "v": config.MART_V})
    else:
        raise RuntimeError("A = C = 0 must not admit an invariant probability")
    return pd.DataFrame(rows), samples


def plot_defect(frame: pd.DataFrame, path: Path) -> None:
    """Defect 1 - E[S_T]/S_0 against the horizon, one panel per parameter set."""
    base = frame[frame.family == "base"]
    names = list(dict.fromkeys(base["set"]))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, name in zip(axes.flat, names):
        data = base[base["set"] == name]
        ax.errorbar(data.horizon, data.defect, 2 * data.identity_se, marker="o", label="identity")
        ax.errorbar(data.horizon, 1 - data.direct_ratio, 2 * data.direct_se, fmt="x", label="direct")
        if "is_defect" in data and data.is_defect.notna().any():
            ax.errorbar(data.horizon, data.is_defect, 2 * data.is_se, fmt="s", mfc="none",
                        label="importance sampling")
        limit = data.perpetual_defect.iloc[0]
        if np.isfinite(limit) and limit > 0:
            ax.axhline(limit, color="grey", ls="--", label=r"$T\to\infty$")
        first = data.iloc[0]
        ax.set_title(f"{name} (C - beta = {first.D:g})")
        ax.set_xlabel("horizon T (years)")
        ax.set_ylim(-0.1, 0.8)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    axes[0, 0].set_ylabel(r"$1 - E[S_T]/S_0$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.95, 0.15))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_stationary(samples: list[tuple[str, np.ndarray, tuple[float, float, float]]], path: Path) -> None:
    """Long-run histograms against the invariant densities."""
    fig, axes = plt.subplots(1, len(samples), figsize=(5 * len(samples), 4))
    for ax, (title, sample, (q, b, eta)) in zip(axes, samples):
        upper = np.quantile(sample, 0.995)
        ax.hist(sample, bins=120, range=(0.0, upper), weights=np.full(sample.size, 120 / upper / sample.size),
                alpha=0.5, label="simulation")
        x = np.linspace(upper / 1000, upper, 600)
        density = np.exp(mg.log_speed_density(x, q, b, eta)) / mg.normalising_constant(q, b, eta)
        ax.plot(x, density, color="black", label="invariant density")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"$\sigma$")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(RESULTS / name, index=False, float_format="%.10g")


def main() -> None:
    """Full run of the experiment."""
    start = time.time()
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    print("Feller test function v(x), equations (62)-(64)")
    print(run_feller().to_string(index=False))

    stationary, samples = run_stationary()
    _save(stationary, "exp2_stationary.csv")
    plot_stationary(samples, RESULTS / "exp2_stationary.png")
    columns = ["case", "mass_quad_over_closed", "pdf_rel_error", "mean_law", "mean_quad", "mean_sim",
               "std_law", "std_quad", "std_sim", "ks_distance"]
    print("\nInvariant laws, Proposition 4.4")
    print(stationary[columns].to_string(index=False))
    print(f"[{time.time() - start:.0f} s]", flush=True)

    defect = run_defect()
    _save(defect, "exp2_expectation_defect.csv")
    plot_defect(defect, RESULTS / "exp2_expectation_defect.png")
    columns = ["set", "family", "D", "horizon", "steps_per_year", "defect", "identity_se", "direct_ratio",
               "direct_se", "is_defect", "is_se", "perpetual_defect", "confirmed"]
    print("\nDefect 1 - E[S_T]/S_0 (stopped-density identity, Appendix B.2)")
    print(defect[columns].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"[{time.time() - start:.0f} s]", flush=True)

    kernels = run_kernels()
    _save(kernels, "exp2_kernel_validity.csv")
    columns = ["kernel", "drift", "level_n", "E_L_stopped", "E_L_stopped_se", "E_L_stopped_mix",
               "E_L_stopped_mix_se", "E_L_survived_P", "E_L_survived_mix", "survival_Q", "survival_Q_se",
               "comparison_positive", "expected", "confirmed"]
    print("\nKernel validity, Corollary 4.2 and Appendix B.3")
    print(kernels[columns].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"\nrun time {time.time() - start:.0f} s, peak memory {peak:.0f} MB")


if __name__ == "__main__":
    main()
