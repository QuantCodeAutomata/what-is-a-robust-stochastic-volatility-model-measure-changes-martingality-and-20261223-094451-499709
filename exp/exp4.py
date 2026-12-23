"""Experiment 4: historical estimation of the seven specifications (Section 7.3, Appendix D).

``python -m exp.exp4`` estimates the specifications on the four samples of Table 14, compares them
with the published values, writes the stationary densities of log sigma under P (Figure 3) and
their quantiles, and counts the binding restrictions over the historical fits behind the option
panel. Only aggregate tables and a static figure are written to ``results/``.

Estimates are read from the run cache when present. The fits behind the panel counts cover all
SPX, GLD and TLT surface dates and the BTC dates whose fits the panel experiment has cached.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

from src import config, history, panel, pipeline
from src.specs import SVParams
from src.stationary import log_sigma_density, params_from_estimate, sigma_quantile, state_law

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

RESULTS = Path("results")
LABELS = {"heston": "Heston", "signed_gaussian": "Signed Gaussian", "exp_ou": "Exponential OU",
          "linear_logsv": "Linear LogSV", "quad_logsv": "Quadratic LogSV", "garch": "GARCH diffusion",
          "three_halves": "3/2"}
TICKER_LABELS = {"SPX": "SPXW", "GLD": "GLD", "TLT": "TLT", "BTC": "BTC"}


def _by_asset(*values: float) -> dict[str, float]:
    return dict(zip(config.ASSETS, values))


# Published estimates, Table 14 (columns SPXW, GLD, TLT, BTC).
PAPER_TABLE14 = {
    "heston": {"theta": _by_asset(0.042, 0.032, 0.037, 0.450), "kappa": _by_asset(3.52, 2.82, 1.19, 3.99),
               "nu": _by_asset(0.50, 0.26, 0.24, 1.23), "rho": _by_asset(-0.855, 0.013, -0.022, -0.207)},
    "signed_gaussian": {"theta": _by_asset(0.161, 0.155, 0.136, 0.586),
                        "kappa": _by_asset(2.73, 2.53, 1.30, 3.28),
                        "nu": _by_asset(0.226, 0.118, 0.116, 0.550),
                        "rho": _by_asset(-0.848, 0.007, -0.018, -0.219)},
    "exp_ou": {"m": _by_asset(-2.01, -1.99, -2.01, -0.59), "kappa": _by_asset(4.02, 1.54, 1.37, 3.83),
               "nu": _by_asset(1.35, 0.76, 0.80, 1.02), "rho": _by_asset(-0.834, 0.016, 0.005, -0.182)},
    "linear_logsv": {"theta": _by_asset(0.146, 0.154, 0.159, 0.596),
                     "kappa": _by_asset(5.45, 2.82, 1.44, 3.48),
                     "beta": _by_asset(-1.162, 0.019, 0.005, -0.176),
                     "eps": _by_asset(0.783, 0.801, 0.802, 0.994)},
    "quad_logsv": {"theta": _by_asset(0.178, 0.159, 0.151, 0.615),
                   "kappa1": _by_asset(4.20, 1.22, 0.50, 2.99),
                   "kappa2": _by_asset(15.09, 20.98, 16.14, 4.51),
                   "beta": _by_asset(-1.214, 0.012, 0.002, -0.179),
                   "eps": _by_asset(0.795, 0.760, 0.786, 0.984)},
    "garch": {"theta": _by_asset(0.029, 0.032, 0.026, 0.514), "kappa": _by_asset(4.57, 2.17, 1.25, 2.31),
              "nu": _by_asset(3.02, 1.60, 1.58, 2.03), "rho": _by_asset(-0.854, 0.031, 0.007, -0.176)},
    "three_halves": {"a": _by_asset(5.50, 6.23, 4.82, 9.39), "c": _by_asset(1.10, 184.48, 137.78, 15.01),
                     "nu": _by_asset(14.80, 9.49, 10.99, 3.72), "rho": _by_asset(-0.857, 0.034, 0.012, -0.135)},
}
# Quantile levels of the volatility quoted in Appendix D.
QUANTILE_LEVELS = (0.001, 0.999)
# Published SPXW quantiles of sigma in percent, keyed by (specification, level); Appendix D.
PAPER_QUANTILES = {("quad_logsv", 0.999): 50.6, ("garch", 0.999): 80.2, ("three_halves", 0.999): 104.1,
                   ("heston", 0.001): 1.1}
# Published range of the SPX correlation and bound of its absolute value for GLD and TLT; Appendix D.
PAPER_SPX_CORRELATION = (-0.86, -0.83)
PAPER_WEAK_CORRELATION = 0.04
# Published range of the inverse-Gamma shape of the SPX index map; Appendix D.
PAPER_SPX_SHAPE = (2.4, 2.5)
# Published counts over the 38 panel surfaces (nine of them SPX); Appendix D.
PAPER_SURFACES = 38
PAPER_SPX_SURFACES = 9
PAPER_GARCH_BINDING = 19
PAPER_LOWER_END = 163

# Relative slack under which a box restriction of the search counts as binding.
BINDING_TOL = 1e-3


def surface_date(asset: str) -> str:
    """Day after the Table 14 sample, so that the sample is everything strictly before it."""
    end = pd.Timestamp(config.FILTER_SAMPLES[asset][1])
    return str((end + pd.Timedelta(days=1)).date())


def sample_description(asset: str) -> dict[str, object]:
    """Dates and size of one Table 14 sample."""
    frame = history.sample_before(asset, surface_date(asset))
    start, end = (str(d.date()) for d in (frame.index[0], frame.index[-1]))
    if end != config.FILTER_SAMPLES[asset][1]:
        raise ValueError(f"{asset}: sample ends {end}, expected {config.FILTER_SAMPLES[asset][1]}")
    return {"sample_start": start, "sample_end": end,
            "score_start": str(frame.index[config.FILTER_WARMUP].date()), "observations": len(frame)}


def correlation(parameters: dict[str, float]) -> float:
    """Return-volatility correlation, rho or beta / v."""
    if "rho" in parameters:
        return parameters["rho"]
    return parameters["beta"] / float(np.hypot(parameters["beta"], parameters["eps"]))


def paper_correlation(asset: str, model: str) -> float:
    return correlation({k: v[asset] for k, v in PAPER_TABLE14[model].items()})


def table14_rows(asset: str, fits: dict[str, dict], sample: dict[str, object]) -> list[dict]:
    """One row per specification and parameter; unpublished parameters have no paper value."""
    rows = []
    for model in config.PANEL_MODELS:
        fit = fits[model]
        values = dict(fit["parameters"], rho=correlation(fit["parameters"]))
        for name, value in values.items():
            if name == "rho" and "rho" not in PAPER_TABLE14[model]:
                paper = paper_correlation(asset, model)
            else:
                paper = PAPER_TABLE14[model].get(name, {}).get(asset, np.nan)
            rows.append({"asset": asset, "specification": model, "parameter": name, "estimate": value,
                         "paper": paper, "difference": value - paper,
                         "relative_difference": (value - paper) / abs(paper),
                         "mean_score": fit["score"], "converged_starts": fit["converged"],
                         "scored": fit["scored"], **sample})
    return rows


def paper_params(model: str, asset: str) -> SVParams:
    values = {k: v[asset] for k, v in PAPER_TABLE14[model].items()}
    return params_from_estimate(model, values)


def volatility_quantile(p: SVParams, prob: float) -> float:
    """Stationary quantile of |g|; the signed Gaussian volatility |Y| has a folded normal law."""
    if p.model == "signed_gaussian":
        law, _ = state_law(p)
        sd = law.std()
        return float(stats.foldnorm(abs(p.theta) / sd, scale=sd).ppf(prob))
    return sigma_quantile(p, prob)


def quantile_rows(asset: str, fits: dict[str, dict]) -> list[dict]:
    """Quantiles of sigma in percent at our estimates and at the published estimates."""
    rows = []
    for model in config.PANEL_MODELS:
        ours, theirs = params_from_estimate(model, fits[model]["parameters"]), paper_params(model, asset)
        for level in QUANTILE_LEVELS:
            rows.append({"asset": asset, "specification": model, "level": level,
                         "sigma_pct": 100.0 * volatility_quantile(ours, level),
                         "sigma_pct_at_paper_estimates": 100.0 * volatility_quantile(theirs, level),
                         "paper_sigma_pct": PAPER_QUANTILES.get((model, level), np.nan)
                         if asset == "SPX" else np.nan})
    return rows


def figure3(fits: dict[str, dict[str, dict]], samples: dict[str, dict], path: Path) -> None:
    """Stationary densities of log sigma under P at the estimates, one panel per asset."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, asset in zip(axes.flat, config.ASSETS):
        laws = {m: params_from_estimate(m, fits[asset][m]["parameters"]) for m in config.PANEL_MODELS}
        # |Y| has positive density at zero, so its lower quantile does not bound the axis.
        low = min(volatility_quantile(p, QUANTILE_LEVELS[0]) for m, p in laws.items() if m != "signed_gaussian")
        high = max(volatility_quantile(p, QUANTILE_LEVELS[1]) for p in laws.values())
        x = np.linspace(np.log(low), np.log(high), 600)
        for model, p in laws.items():
            ax.plot(100.0 * np.exp(x), log_sigma_density(p, x), label=LABELS[model],
                    lw=1.3, ls="--" if model == "signed_gaussian" else "-")
        ax.set_xscale("log")
        ticks = [t for t in (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300) if 100 * low <= t <= 100 * high]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        dates = (pd.Timestamp(samples[asset][k]).strftime("%d %b %Y") for k in ("sample_start", "sample_end"))
        ax.set_title(f"{TICKER_LABELS[asset]}, {' to '.join(dates)}")
        ax.set_xlabel("Annual volatility σ (%)")
        ax.set_ylabel("Density per unit of log σ")
        ax.set_ylim(bottom=0.0)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def binding(fits: dict[str, dict]) -> dict[str, float]:
    """Restrictions that bind in one set of seven fits, and the shape of the quadratic index map.

    The index map of quadratic LogSV at C_Q = 0 has an inverse-Gamma law with shape
    1 - 2B/v^2, B = kappa2 theta - kappa1 (Proposition 4.4); it is NaN when C_Q > 0.
    """
    q, g, t = (fits[m]["parameters"] for m in ("quad_logsv", "garch", "three_halves"))
    floor = 0.5 * (config.SHAPE_FLOOR - 2.0) * t["nu"] ** 2
    ratio = g["nu"] ** 2 / (2.0 * g["kappa"])
    alpha = 2.0 + 2.0 * t["c"] / t["nu"] ** 2
    lower = {"quad_logsv": q["c_q"] - max(q["beta"], 0.0) <= BINDING_TOL,
             "three_halves": t["c_q"] - max(floor, t["rho"] * t["nu"] - 0.5 * t["nu"] ** 2) <= BINDING_TOL}
    for model in ("heston", "signed_gaussian", "linear_logsv", "garch"):
        lower[model] = fits[model]["parameters"]["kappa_q"] <= BINDING_TOL
    shape = 1.0 - 2.0 * (q["kappa2"] * q["theta"] - q["kappa1"]) / q["v"] ** 2
    return {"c_q": q["c_q"], "garch_moment_ratio": ratio, "garch_bound": ratio >= 1.0 - BINDING_TOL,
            "shape_alpha": alpha, "floor_physical": alpha <= config.SHAPE_FLOOR + BINDING_TOL,
            "floor_index": lower["three_halves"] and floor >= t["rho"] * t["nu"] - 0.5 * t["nu"] ** 2,
            "beta_negative": q["beta"] < 0.0,
            "index_map_shape": shape if q["c_q"] <= BINDING_TOL else np.nan,
            **{f"lower_end_{m}": flag for m, flag in lower.items()}}


def _row(metric: str, value: float, paper: float = np.nan, asset: str = "all",
         specification: str = "all") -> dict:
    return {"metric": metric, "asset": asset, "specification": specification,
            "value": float(value), "paper": float(paper)}


def correlation_rows(fits: dict[str, dict[str, dict]]) -> list[dict]:
    rows = []
    for asset in config.ASSETS:
        values = [correlation(fits[asset][m]["parameters"]) for m in config.PANEL_MODELS]
        rows += [_row("correlation", v, paper_correlation(asset, m), asset, m)
                 for m, v in zip(config.PANEL_MODELS, values)]
        if asset == "SPX":
            low, high = PAPER_SPX_CORRELATION
            rows += [_row("correlation_min", min(values), low, asset),
                     _row("correlation_max", max(values), high, asset)]
        elif asset in ("GLD", "TLT"):
            rows.append(_row("correlation_max_abs", np.max(np.abs(values)), PAPER_WEAK_CORRELATION, asset))
    return rows


def spx_rows(fits: dict[str, dict]) -> list[dict]:
    """Binding restrictions of the SPX fits of the Table 14 sample."""
    state = binding(fits)
    rows = [_row("quad_c_q", state["c_q"], 0.0, "SPX", "quad_logsv"),
            _row("garch_nu2_over_2kappa", state["garch_moment_ratio"],
                 PAPER_TABLE14["garch"]["nu"]["SPX"] ** 2 / (2.0 * PAPER_TABLE14["garch"]["kappa"]["SPX"]),
                 "SPX", "garch"),
            _row("three_halves_shape_alpha", state["shape_alpha"], config.SHAPE_FLOOR, "SPX", "three_halves"),
            _row("index_map_inverse_gamma_shape", state["index_map_shape"], np.nan, "SPX", "quad_logsv")]
    rows += [_row("coefficient_at_lower_end", state[f"lower_end_{m}"], np.nan, "SPX", m)
             for m in config.PANEL_MODELS if m != "exp_ou"]
    return rows


def panel_rows(states: dict[tuple[str, str], dict]) -> list[dict]:
    """Counts over the historical fits of the panel surfaces."""
    frame = pd.DataFrame.from_dict(states, orient="index")
    frame.index.names = ["asset", "date"]
    lower = frame[[c for c in frame.columns if c.startswith("lower_end_")]]
    spx = frame.loc["SPX"]
    rows = [_row("surfaces", len(frame), PAPER_SURFACES),
            _row("garch_bound_count", frame["garch_bound"].sum(), PAPER_GARCH_BINDING, specification="garch"),
            _row("floor_physical_count", frame["floor_physical"].sum(), specification="three_halves"),
            _row("floor_index_count", frame["floor_index"].sum(), specification="three_halves"),
            _row("lower_end_count", lower.to_numpy().sum(), PAPER_LOWER_END),
            _row("lower_end_bounded_coefficients", lower.size),
            _row("fits", len(frame) * len(config.PANEL_MODELS), PAPER_SURFACES * len(config.PANEL_MODELS))]
    rows += [_row("lower_end_count", lower[f"lower_end_{m}"].sum(), specification=m)
             for m in config.PANEL_MODELS if m != "exp_ou"]
    for asset, group in frame.groupby(level="asset", sort=False):
        rows += [_row("surfaces", len(group), asset=asset),
                 _row("garch_bound_count", group["garch_bound"].sum(), asset=asset, specification="garch"),
                 _row("floor_physical_count", group["floor_physical"].sum(), asset=asset,
                      specification="three_halves")]
    nine = PAPER_SPX_SURFACES
    rows += [_row("quad_beta_negative_count", spx["beta_negative"].sum(), nine, "SPX", "quad_logsv"),
             _row("quad_c_q_zero_count", (spx["c_q"] <= BINDING_TOL).sum(), nine, "SPX", "quad_logsv"),
             _row("floor_physical_and_index_count", (spx["floor_physical"] & spx["floor_index"]).sum(), nine,
                  "SPX", "three_halves")]
    shape = spx["index_map_shape"]
    for name, value, paper in (("min", shape.min(), PAPER_SPX_SHAPE[0]), ("median", shape.median(), np.nan),
                               ("max", shape.max(), PAPER_SPX_SHAPE[1])):
        rows.append(_row(f"index_map_inverse_gamma_shape_{name}", value, paper, "SPX", "quad_logsv"))
    return rows


def panel_surfaces() -> list[tuple[str, str]]:
    """Panel surfaces with SPX, GLD or TLT underlying, and BTC surfaces with cached fits."""
    return [(a, d) for a, d in panel.all_surfaces() if a != "BTC" or pipeline.history_path(a, d).exists()]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    fits, samples = {}, {}
    for asset in config.ASSETS:
        samples[asset] = sample_description(asset)
        fits[asset] = pipeline.historical_estimates(asset, surface_date(asset))
        print(f"estimated {asset} {samples[asset]}", flush=True)

    table = pd.DataFrame([r for a in config.ASSETS for r in table14_rows(a, fits[a], samples[a])])
    table.to_csv(RESULTS / "exp4_table14.csv", index=False, float_format="%.6g")
    quantiles = pd.DataFrame([r for a in config.ASSETS for r in quantile_rows(a, fits[a])])
    quantiles.to_csv(RESULTS / "exp4_quantiles.csv", index=False, float_format="%.6g")
    figure3(fits, samples, RESULTS / "exp4_figure3_stationary.png")

    states = {s: binding(pipeline.historical_estimates(*s)) for s in panel_surfaces()}
    summary = pd.DataFrame(correlation_rows(fits) + spx_rows(fits["SPX"]) + panel_rows(states))
    summary.to_csv(RESULTS / "exp4_summary.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
