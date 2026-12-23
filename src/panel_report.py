"""Tables and statistics of the calibration study (Section 7.4, Tables 6-9)."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src import black, config, dependence, panel, pipeline
from src.specs import SVParams
from src.stationary import mean_variance

# specifications with a positive volatility state
POSITIVE_STATE = tuple(m for m in config.PANEL_MODELS if m != "signed_gaussian")
# specifications that end at zero leverage on surfaces with positive skew
ZERO_LEVERAGE_MODELS = ("exp_ou", "linear_logsv", "garch")
# relative distance from a box edge below which a parameter sits on that edge
EDGE_TOL = 0.02

# Table 6: (RMSE, relative RMSE) of each specification on the example surfaces, and quote counts
PAPER_TABLE6 = {
    "SPX": {"heston": (0.869, 6.09), "signed_gaussian": (0.606, 4.42), "exp_ou": (0.641, 5.38),
            "linear_logsv": (0.859, 6.54), "quad_logsv": (0.451, 3.77), "garch": (1.318, 9.34),
            "three_halves": (1.452, 12.36), "quotes": 83},
    "GLD": {"heston": (1.103, 6.83), "signed_gaussian": (0.779, 4.66), "exp_ou": (1.879, 12.25),
            "linear_logsv": (1.950, 12.41), "quad_logsv": (0.610, 4.04), "garch": (2.021, 12.69),
            "three_halves": (0.555, 3.93), "quotes": 56},
    "TLT": {"heston": (1.490, 7.74), "signed_gaussian": (1.235, 6.31), "exp_ou": (1.431, 7.47),
            "linear_logsv": (1.656, 8.54), "quad_logsv": (0.793, 4.45), "garch": (1.729, 8.88),
            "three_halves": (0.783, 4.47), "quotes": 76},
    "BTC": {"heston": (0.940, 1.27), "signed_gaussian": (0.498, 0.67), "exp_ou": (2.024, 2.70),
            "linear_logsv": (2.031, 2.72), "quad_logsv": (0.860, 1.17), "garch": (2.033, 2.72),
            "three_halves": (0.696, 0.95), "quotes": 62},
}
# Table 7: mean, median, first places among seven and among six, interior fits, limits that bind
PAPER_TABLE7 = {
    "heston": (0.877, 0.857, 0, 2, 2, "Feller 36"),
    "signed_gaussian": (0.615, 0.525, 16, None, 17, "level floor 21"),
    "exp_ou": (0.812, 0.568, 2, 5, 23, "zero leverage 14, level floor 3"),
    "linear_logsv": (0.981, 0.863, 0, 0, 1, "moment 36, zero leverage 13"),
    "quad_logsv": (0.594, 0.462, 15, 24, 38, "none"),
    "garch": (1.096, 0.952, 1, 1, 0, "moment 36, zero leverage 14"),
    "three_halves": (0.809, 0.658, 4, 6, 4, "shape floor 32, correlation floor 4"),
    "heston_no_feller": (0.563, 0.502, 11, 18, 34, "vol-of-vol cap 3, level floor 1"),
}
# Table 8: sigma0, theta, kappa1, kappa2, beta, eps, sigma_inf of quadratic LogSV
PAPER_TABLE8 = {
    "SPX": (0.095, 0.205, 4.20, 15.09, -2.507, 3.072, 0.215),
    "GLD": (0.152, 0.079, 1.22, 20.98, 1.229, 2.443, 0.074),
    "TLT": (0.184, 0.026, 0.50, 16.14, 0.755, 2.686, 0.028),
    "BTC": (0.764, 0.596, 2.99, 4.51, 0.567, 1.132, 0.598),
}
TABLE8_COLUMNS = ("sigma0", "theta", "kappa1", "kappa2", "beta", "eps", "sigma_inf")
# Table 9: median sigma0 (%), sigma_inf (%), rho and nu or v by specification for SPX, GLD, TLT, BTC
PAPER_TABLE9 = {
    "heston": ((14.9, 25.5, -0.83, 0.58), (15.1, 21.0, 0.05, 0.49), (18.2, 25.3, -0.06, 0.39), (61.5, 68.9, -0.02, 1.98)),
    "signed_gaussian": ((15.1, 22.7, -0.68, 0.42), (15.4, 18.2, 0.03, 0.40), (18.4, 23.1, -0.06, 0.34), (62.4, 69.5, 0.02, 1.88)),
    "exp_ou": ((14.8, 22.4, -0.63, 2.42), (15.1, 12.9, 0.00, 1.92), (18.6, 13.8, -0.06, 1.90), (59.2, 74.8, 0.00, 2.79)),
    "linear_logsv": ((14.9, 25.6, -0.89, 1.85), (15.7, 18.7, 0.00, 1.37), (18.7, 22.0, -0.07, 1.01), (61.1, 73.4, 0.00, 1.60)),
    "quad_logsv": ((14.7, 21.5, -0.63, 2.94), (15.2, 16.2, 0.03, 2.59), (18.6, 16.5, -0.05, 2.13), (58.3, 66.3, 0.02, 3.38)),
    "garch": ((15.2, 22.9, -0.98, 2.98), (15.3, 19.3, 0.00, 2.02), (18.6, 21.4, -0.08, 1.63), (61.4, 71.7, 0.00, 2.28)),
    "three_halves": ((14.9, 19.7, -0.98, 16.76), (15.1, 16.1, 0.04, 21.87), (18.4, 17.3, -0.06, 17.87), (57.7, 64.9, 0.02, 5.48)),
}


@dataclass
class Study:
    """Fits, quotes and historical estimates of the calibrated surfaces."""

    surfaces: list[tuple[str, str]]
    fits: dict[tuple[str, str, str], dict]
    no_feller: dict[tuple[str, str, str], dict]
    free: dict[tuple[str, str, str], dict]
    quotes: dict[tuple[str, str], pd.DataFrame]
    history: dict[tuple[str, str], dict]

    def params(self, surface: tuple[str, str], model: str) -> SVParams:
        return SVParams(**self.fits[(*surface, model)]["params"])

    def wide(self, column: str = "rmse") -> pd.DataFrame:
        """Metric by surface (rows) and specification (columns)."""
        return pd.DataFrame([[self.fits[(*s, m)][column] for m in config.PANEL_MODELS] for s in self.surfaces],
                            index=pd.MultiIndex.from_tuples(self.surfaces), columns=list(config.PANEL_MODELS))


def load_study(surfaces: list[tuple[str, str]]) -> Study:
    """Read every cached fit of the surfaces."""
    return Study(surfaces, pipeline.load_fits(surfaces), pipeline.load_fits(surfaces, "no_feller"),
                 pipeline.load_fits(surfaces, "free_speeds"),
                 {s: panel.load_surface(*s) for s in surfaces},
                 {s: json.loads(pipeline.history_path(*s).read_text()) for s in surfaces})


def limit_labels(fit: dict) -> list[str]:
    """Names, in the sense of Table 7, of the limits on which one fit ends."""
    p, model = fit["params"], fit["setting"]["model"]
    labels = []
    for name, kind in fit["binding"].items():
        if kind == "feller":
            labels.append("Feller")
        elif kind == "moment":
            labels.append("moment")
        elif kind == "shape":
            labels.append("shape floor")
        elif name == "dependence":
            if abs(p["dep"]) < EDGE_TOL and model in ZERO_LEVERAGE_MODELS:
                labels.append("zero leverage")
            elif kind == "martingale":
                labels.append("martingale bound")
            else:
                low, high = config.BOX_DEPENDENCE[model]
                side = "floor" if p["dep"] - low < high - p["dep"] else "cap"
                labels.append(f"{'correlation' if 'logsv' not in model else 'beta'} {side}")
        elif name in ("kappa1", "kappa2"):
            labels.append(f"{name} limit")
        elif name == "level" and model == "three_halves":
            labels.append("level floor" if kind == "box" else "martingale bound")
        else:
            if name == "level":
                low, high = config.BOX_LEVEL[model]
                value = {"heston": np.sqrt, "garch": np.sqrt, "exp_ou": np.exp}.get(model, float)(p["theta"])
            elif name == "volvol":
                low, high = config.BOX_VOLVOL[model]
                value = p["volvol"]
            else:
                labels.append(f"{name} limit")
                continue
            side = "floor" if value < np.sqrt(low * high) else "cap"
            labels.append(f"{'vol-of-vol' if name == 'volvol' else name} {side}")
    return sorted(set(labels))


def _limits_text(fits: list[dict]) -> str:
    counts = pd.Series([label for fit in fits for label in limit_labels(fit)], dtype=object).value_counts()
    return ", ".join(f"{label} {n}" for label, n in counts.iloc[:2].items()) or "none"


def table6(study: Study) -> pd.DataFrame:
    """RMSE, relative RMSE and ranks of the example surfaces."""
    rows = []
    for asset, date in config.EXAMPLE_SURFACES:
        if (asset, date) not in study.surfaces:
            continue
        rmse = pd.Series({m: study.fits[(asset, date, m)]["rmse"] for m in config.PANEL_MODELS})
        relative = pd.Series({m: study.fits[(asset, date, m)]["relative_rmse"] for m in config.PANEL_MODELS})
        paper = PAPER_TABLE6[asset]
        paper_rmse = pd.Series({m: paper[m][0] for m in config.PANEL_MODELS})
        for m in config.PANEL_MODELS:
            rows.append({"surface": asset, "specification": m, "rmse": rmse[m],
                         "rank": int(rmse.rank(method="min")[m]), "relative_rmse": relative[m],
                         "quotes": study.fits[(asset, date, m)]["quotes"], "paper_rmse": paper[m][0],
                         "paper_rank": int(paper_rmse.rank(method="min")[m]), "paper_relative_rmse": paper[m][1],
                         "paper_quotes": paper["quotes"]})
    return pd.DataFrame(rows)


def table7(study: Study) -> pd.DataFrame:
    """Panel summary, with the Heston row without the Feller condition."""
    wide = study.wide()
    best = wide.idxmin(axis=1).value_counts()
    best_six = wide[list(POSITIVE_STATE)].idxmin(axis=1).value_counts()
    free = wide.copy()
    free["heston"] = [study.no_feller[(*s, "heston")]["rmse"] for s in study.surfaces]
    rows = []
    for name in (*config.PANEL_MODELS, "heston_no_feller"):
        if name == "heston_no_feller":
            fits = [study.no_feller[(*s, "heston")] for s in study.surfaces]
            values = free["heston"]
            seven = int((free.idxmin(axis=1) == "heston").sum())
            six = int((free[list(POSITIVE_STATE)].idxmin(axis=1) == "heston").sum())
        else:
            fits = [study.fits[(*s, name)] for s in study.surfaces]
            values, seven = wide[name], int(best.get(name, 0))
            six = int(best_six.get(name, 0)) if name in POSITIVE_STATE else None
        paper = PAPER_TABLE7[name]
        rows.append({"specification": name, "n_surfaces": len(study.surfaces), "mean_rmse": values.mean(),
                     "median_rmse": values.median(), "first_of_seven": seven, "first_of_six": six,
                     "interior_fits": sum(not fit["binding"] for fit in fits), "binding_limits": _limits_text(fits),
                     "paper_mean_rmse": paper[0], "paper_median_rmse": paper[1], "paper_first_of_seven": paper[2],
                     "paper_first_of_six": paper[3], "paper_interior_fits": paper[4],
                     "paper_binding_limits": paper[5]})
    frame = pd.DataFrame(rows)
    return frame.astype({"first_of_six": "Int64", "paper_first_of_six": "Int64"})


def table8(study: Study) -> pd.DataFrame:
    """Quadratic LogSV parameters fitted to the example surfaces."""
    rows = []
    for asset, date in config.EXAMPLE_SURFACES:
        if (asset, date) not in study.surfaces:
            continue
        p = study.params((asset, date), "quad_logsv")
        values = (p.x0, p.theta, p.kappa, p.kappa2, p.dep, p.volvol, np.sqrt(mean_variance(p)))
        row = {"surface": asset} | dict(zip(TABLE8_COLUMNS, values))
        rows.append(row | {f"paper_{c}": v for c, v in zip(TABLE8_COLUMNS, PAPER_TABLE8[asset])})
    return pd.DataFrame(rows)


def table9(study: Study) -> pd.DataFrame:
    """Median initial volatility, stationary volatility, correlation and vol-of-vol by asset."""
    rows = []
    for j, asset in enumerate(config.ASSETS):
        surfaces = [s for s in study.surfaces if s[0] == asset]
        for model in config.PANEL_MODELS:
            params = [study.params(s, model) for s in surfaces]
            paper = PAPER_TABLE9[model][j]
            rows.append({
                "asset": asset, "specification": model, "n_surfaces": len(surfaces),
                "sigma0_pct": 100 * np.median([p.initial_volatility for p in params]),
                "sigma_inf_pct": 100 * np.median([np.sqrt(mean_variance(p)) for p in params]),
                "rho": np.median([p.rho for p in params]), "volvol": np.median([p.v for p in params]),
                "paper_sigma0_pct": paper[0], "paper_sigma_inf_pct": paper[1], "paper_rho": paper[2],
                "paper_volvol": paper[3]})
    return pd.DataFrame(rows)


def positive_skew(quotes: pd.DataFrame) -> bool:
    """Whether the 25-delta call volatility exceeds the put volatility at every expiry.

    The call and put closest to 0.25 in absolute forward delta are taken among the screened quotes
    (Section 7.2), whose strikes need not reach that delta at high volatility.
    """
    signs = []
    for _, rows in quotes.groupby("expiry"):
        is_call = rows["is_call"].to_numpy(bool)
        delta = black.forward_delta(rows["k"].to_numpy(float), rows["ttm"].to_numpy(float),
                                    rows["iv_mid"].to_numpy(float), is_call)
        side = pd.DataFrame({"iv": rows["iv_mid"].to_numpy(float), "delta": np.abs(delta), "is_call": is_call})
        call, put = (dependence.nearest_delta(side[side["is_call"] == flag], np.inf) for flag in (True, False))
        signs.append(None if call is None or put is None else call[0] - put[0])
    return dependence.skew_sign(signs) is True


def statistics(study: Study) -> pd.DataFrame:
    """Aggregate statistics quoted in the text of Section 7.4."""
    wide, n = study.wide(), len(study.surfaces)
    s_list = study.surfaces
    heston_free = np.array([study.no_feller[(*s, "heston")]["rmse"] for s in s_list])
    feller_cost = wide["heston"].to_numpy() - heston_free
    quad = [study.params(s, "quad_logsv") for s in s_list]
    hist = [study.history[s]["quad_logsv"]["parameters"] for s in s_list]
    ratio = np.array([p.v / np.hypot(h["beta"], h["eps"]) for p, h in zip(quad, hist)])
    margin = [p.kappa2 - p.dep for p in quad]
    free_fits = [study.free[(*s, "quad_logsv")] for s in s_list]
    at_floor = [f for f in free_fits if f["params"]["kappa2"] - max(f["params"]["dep"], 0.0) < EDGE_TOL]
    gap = wide["quad_logsv"] - wide.min(axis=1)
    is_btc = np.array([s[0] == "BTC" for s in s_list])
    negative = [stats.norm.cdf(-p.theta * np.sqrt(2 * p.kappa) / p.volvol)
                for p in (study.params(s, "signed_gaussian") for s in wide.index[wide.idxmin(axis=1) == "signed_gaussian"])]
    skew = np.array([positive_skew(study.quotes[s]) for s in s_list])
    positive = wide[skew]
    others = [m for m in config.PANEL_MODELS if m not in ZERO_LEVERAGE_MODELS]
    difference = wide["quad_logsv"] - wide["signed_gaussian"]

    def fits_with(model: str, label: str) -> int:
        return sum(label in limit_labels(study.fits[(*s, model)]) for s in s_list)

    rows = [
        ("surfaces", n, 38), ("quotes", sum(len(q) for q in study.quotes.values()), 2650),
        ("fits", n * len(config.PANEL_MODELS), 266),
        ("heston_feller_binds", fits_with("heston", "Feller"), 36),
        ("linear_logsv_moment_binds", fits_with("linear_logsv", "moment"), 36),
        ("garch_moment_binds", fits_with("garch", "moment"), 36),
        ("three_halves_shape_floor_binds", fits_with("three_halves", "shape floor"), 32),
        ("feller_cost_median", np.median(feller_cost), 0.301), ("feller_cost_max", feller_cost.max(), 1.220),
        ("quad_below_heston", int((wide["quad_logsv"] < wide["heston"]).sum()), 36),
        ("quad_below_heston_no_feller", int((wide["quad_logsv"].to_numpy() < heston_free).sum()), 20),
        ("quad_below_signed_gaussian", int((difference < 0).sum()), 22),
        ("quad_signed_gaussian_difference_se", difference.std() / np.sqrt(n), 0.033),
        ("quad_martingale_margin_min", min(margin), 3.93),
        ("volvol_ratio_fitted_to_historical_min", ratio.min(), 0.97),
        ("volvol_ratio_fitted_to_historical_median", np.median(ratio), 2.79),
        ("volvol_ratio_fitted_to_historical_max", ratio.max(), 4.75),
        ("beta_sign_agrees_with_historical", sum(np.sign(p.dep) == np.sign(h["beta"]) for p, h in zip(quad, hist)), 22),
        ("quad_gaps_above_0.1", int((gap > 0.1).sum()), 7),
        ("quad_gaps_above_0.1_on_btc", int(((gap > 0.1).to_numpy() & is_btc).sum()), 7),
        ("quad_gap_max_outside_btc", gap.to_numpy()[~is_btc].max(), 0.061),
        ("signed_gaussian_negative_prob_min_pct", 100 * min(negative, default=np.nan), 28),
        ("signed_gaussian_negative_prob_max_pct", 100 * max(negative, default=np.nan), 49),
        ("positive_skew_surfaces", int(skew.sum()), 11),
        ("positive_skew_mean_rmse_exp_ou", positive["exp_ou"].mean(), 1.34),
        ("positive_skew_mean_rmse_linear_logsv", positive["linear_logsv"].mean(), 1.46),
        ("positive_skew_mean_rmse_garch", positive["garch"].mean(), 1.53),
        ("positive_skew_mean_rmse_best_of_other_four", positive[others].min(axis=1).mean(), 0.63),
        ("free_speeds_mean_rmse", np.mean([f["rmse"] for f in free_fits]), 0.426),
        ("free_speeds_interior_fits", sum(not f["binding"] for f in free_fits), 2),
        ("free_speeds_kappa2_at_floor", len(at_floor), 24),
        ("free_speeds_kappa2_at_martingale_bound", sum(f["params"]["dep"] > 0 for f in at_floor), 9),
    ]
    if ("SPX", "2026-07-15") in s_list:
        i = s_list.index(("SPX", "2026-07-15"))
        share = 100 * feller_cost[i] / (wide["heston"].iloc[i] - wide["quad_logsv"].iloc[i])
        rows.append(("spx_example_feller_share_of_gap_pct", share, 60))
    return pd.DataFrame(rows, columns=["quantity", "value", "paper"])
