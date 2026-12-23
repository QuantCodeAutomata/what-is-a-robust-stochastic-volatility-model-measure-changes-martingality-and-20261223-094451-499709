"""Experiment 3: validation of the spectral method against independent references (Table 5,
Appendix C.6) and diagnostics of the transform for processes without the martingale property.

Table 5 reprices the calibrations of experiment 6, so run that experiment first. The largest
gaps are also reported on a fixed grid of parameter sets and contracts.

Run as ``OMP_NUM_THREADS=1 python -m exp.exp3``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from src import black, config, panel, pipeline, references, spectral
from src.specs import SVParams

RESULTS = Path(__file__).resolve().parents[1] / "results"
# gaps are volatility points (100 x implied volatility) reported in units of 1e-4
GAP_UNITS = 100.0 * 1e4


def quote_grid() -> pd.DataFrame:
    """Out-of-the-money validation quotes: maturities in years and k = log(K/F) = -log(S0/K)."""
    rows = [(days, days / 365.0, moneyness, -moneyness)
            for days in config.VALID_MATURITY_DAYS for moneyness in config.VALID_LOG_MONEYNESS]
    grid = pd.DataFrame(rows, columns=["days", "ttm", "log_moneyness", "k"])
    grid["is_call"] = grid["k"] >= 0
    return grid


def degree_of(p: SVParams) -> int:
    """Collocation degree of the final prices."""
    return config.CHEB_DEGREE_THREE_HALVES if p.model == "three_halves" else config.CHEB_DEGREE


def describe(p: SVParams) -> str:
    """Parameters as one text field."""
    text = f"x0={p.x0:.4g} theta={p.theta:.4g} dep={p.dep:.4g} volvol={p.volvol:.4g} kappa={p.kappa:.4g}"
    return text + (f" kappa2={p.kappa2:.4g}" if p.model == "quad_logsv" else "")


def is_martingale(p: SVParams) -> bool:
    """Whether the price is a true martingale under the pricing measure (Section 4)."""
    if p.model in ("heston", "signed_gaussian"):
        return True
    if p.model == "quad_logsv":
        return p.kappa2 >= p.dep
    if p.model == "three_halves":
        return p.theta >= p.dep * p.volvol - 0.5 * p.volvol**2
    return p.dep <= 0.0


def validate(p: SVParams, grid: pd.DataFrame) -> pd.DataFrame:
    """Implied volatilities of the spectral method and of the reference on the quote grid."""
    ttm, k, is_call = (grid[name].to_numpy() for name in ("ttm", "k", "is_call"))
    reference = references.reference_prices(p, ttm, k, is_call)
    method = spectral.prices(p, ttm, k, is_call, degree=degree_of(p))
    out = grid.assign(reference_price=reference, spectral_price=method,
                      reference_iv=black.implied_vol(reference, k, ttm, is_call),
                      spectral_iv=black.implied_vol(method, k, ttm, is_call))
    out = out[out["reference_price"] >= config.VALID_MIN_PRICE].copy()
    out["gap"] = GAP_UNITS * (out["spectral_iv"] - out["reference_iv"]).abs()
    if not np.isfinite(out["gap"]).all():
        raise FloatingPointError(f"undefined implied volatility for {p}")
    return out


def refine(p: SVParams, quote: pd.Series) -> dict[str, float]:
    """Cause of a large gap: refine the reference and, if the gap persists, also the method.

    The method is refined by the collocation degree and, for the 3/2 model, a wider domain.
    Values are NaN where the step is not needed.
    """
    gaps = {"gap_refined_reference": np.nan, "gap_refined_both": np.nan}
    if quote["gap"] <= config.REFINED_GAP_THRESHOLD:
        return gaps
    ttm, k, is_call = np.array([quote["ttm"]]), np.array([quote["k"]]), np.array([quote["is_call"]], bool)
    reference = black.implied_vol(
        references.reference_prices(p, ttm, k, is_call, config.REFINED_FD_MESHES,
                                    config.REFINED_QUAD_ORDER_CLOSED), k, ttm, is_call)[0]
    gaps["gap_refined_reference"] = GAP_UNITS * abs(quote["spectral_iv"] - reference)
    if gaps["gap_refined_reference"] <= config.REFINED_GAP_THRESHOLD:
        return gaps
    width = config.REFINED_WIDTH_THREE_HALVES if p.model == "three_halves" else None
    method = spectral.fourier_prices(
        lambda t, phi: spectral.transform(p, t, phi, config.REFINED_DEGREE, width), ttm, k, is_call)
    gaps["gap_refined_both"] = GAP_UNITS * abs(black.implied_vol(method, k, ttm, is_call)[0] - reference)
    return gaps


def summarise(p: SVParams, set_index: int, quotes: pd.DataFrame, total: int) -> dict[str, object]:
    """One row of the validation table."""
    worst = quotes.loc[quotes["gap"].idxmax()]
    return {"model": p.model, "set": set_index, "parameters": describe(p),
            "reference": references.reference_kind(p), "degree": degree_of(p),
            "quotes": len(quotes), "dropped": total - len(quotes),
            "max_gap_1e-4_vol_points": quotes["gap"].max(),
            "quotes_above_tolerance": int((quotes["gap"] > config.VALID_TOLERANCE).sum()),
            "median_gap_1e-4_vol_points": quotes["gap"].median(),
            "worst_days": int(worst["days"]), "worst_log_moneyness": worst["log_moneyness"],
            "paper_table5_1e-4_vol_points": config.TABLE5_GAPS[p.model],
            "within_tolerance": bool(quotes["gap"].max() <= config.VALID_TOLERANCE),
            "worst_reference_price": worst["reference_price"], **refine(p, worst)}


def run_validation() -> pd.DataFrame:
    """Table of the largest and median gaps of every specification and parameter set."""
    grid = quote_grid()
    rows, counts = [], {}
    for spec in config.VALID_PARAMS:
        p = SVParams(*spec)
        if not is_martingale(p):
            raise ValueError(f"validation parameters must satisfy the martingale condition: {p}")
        counts[p.model] = counts.get(p.model, 0) + 1
        rows.append(summarise(p, counts[p.model], validate(p, grid), len(grid)))
        print(f"{p.model} set {counts[p.model]}: max gap {rows[-1]['max_gap_1e-4_vol_points']:.4g}", flush=True)
    return pd.DataFrame(rows)


def diagnose(p: SVParams) -> dict[str, object]:
    """Identities E(0) = E(-1) = 1 and the bound |E| <= 1 of the spectral transform.

    For the 3/2 model the closed form at Phi = -1 gives E[S_tau]/S_0, the quantity the
    transform PDE with its end conditions cannot distinguish from one.
    """
    ttms = np.asarray(config.DIAG_MATURITIES)
    degree = degree_of(p)
    ends = spectral.transform(p, ttms, np.array([0.0, -1.0], complex), degree)
    u = np.asarray(config.DIAG_FREQUENCIES)
    phi = (np.asarray(config.DIAG_REAL_PARTS)[:, None] + 1j * u[None, :]).ravel()
    largest = np.abs(spectral.transform(p, ttms, phi, degree)).max()
    row: dict[str, object] = {
        "model": p.model, "parameters": describe(p), "martingale": is_martingale(p),
        "max_abs_E0_minus_1": np.abs(ends[:, 0] - 1).max(),
        "max_abs_Em1_minus_1": np.abs(ends[:, 1] - 1).max(),
        "max_abs_E_minus_1_on_strip": largest - 1.0,
        "years": ttms.max(), "spectral_E_at_minus_1": ends[-1, 1].real}
    row["closed_form_mean_of_S_over_S0"] = (
        references.three_halves_transform(p, ttms[-1:], np.array([-1.0 + 0j]))[0, 0].real
        if p.model == "three_halves" else np.nan)
    return row


def run_diagnostics() -> pd.DataFrame:
    """Diagnostics of the validation sets and of the sets without the martingale property."""
    specs = config.VALID_PARAMS + config.DIAG_STRICT_LOCAL_PARAMS
    table = pd.DataFrame([diagnose(SVParams(*spec)) for spec in specs])
    if table["max_abs_E_minus_1_on_strip"].max() > config.EIG_BOUND_TOL:
        raise spectral.TransformError("the transform exceeds one on the strip")
    return table


def calibrated_surfaces() -> list[tuple[str, str]]:
    """Surfaces for which every specification has a cached calibration."""
    return [s for s in panel.all_surfaces()
            if all(pipeline.fit_path(*s, m, "base").exists() for m in config.PANEL_MODELS)]


def calibration_gap(asset: str, date: str, model: str) -> dict[str, object]:
    """Gap between the reported implied volatilities of one calibration and the reference."""
    with threadpool_limits(1):
        fit = pipeline.load_fits([(asset, date)])[(asset, date, model)]
        quotes = panel.load_surface(asset, date)
        ttm, k = quotes["ttm"].to_numpy(float), quotes["k"].to_numpy(float)
        is_call = quotes["is_call"].to_numpy(bool)
        p = SVParams(**fit["params"])
        reference = black.implied_vol(references.reference_prices(p, ttm, k, is_call), k, ttm, is_call)
    gap = GAP_UNITS * np.abs(np.asarray(fit["iv"]) - reference)
    if not np.isfinite(gap).all():
        raise FloatingPointError(f"undefined implied volatility for {asset} {date} {model}")
    return {"model": model, "asset": asset, "reference": references.reference_kind(p),
            "quotes": len(gap), "max_gap": float(gap.max()),
            "at_shape_floor": "shape" in fit["binding"].values()}


def table5(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Largest gap per specification over all quotes of all calibrations (Table 5)."""
    fits = pd.DataFrame(rows)
    out = []
    for model in config.PANEL_MODELS:
        own = fits[fits["model"] == model]
        floor = own[own["at_shape_floor"]]
        out.append({"specification": model, "reference": own["reference"].iloc[0], "fits": len(own),
                    "quotes": int(own["quotes"].sum()),
                    "largest_gap_1e-4_vol_points": own["max_gap"].max(),
                    "paper_largest_gap_1e-4_vol_points": config.TABLE5_GAPS[model],
                    "median_of_fit_maxima": own["max_gap"].median(),
                    "fits_at_shape_floor": len(floor),
                    "median_at_shape_floor": floor["max_gap"].median(),
                    "largest_off_shape_floor": own.loc[~own["at_shape_floor"], "max_gap"].max(),
                    "within_tolerance": bool(own["max_gap"].max() <= config.VALID_TOLERANCE)})
    return pd.DataFrame(out)


def run_table5() -> pd.DataFrame:
    """Reprice every cached calibration with its independent reference."""
    jobs = [(a, d, m) for a, d in calibrated_surfaces() for m in config.PANEL_MODELS]
    if not jobs:
        raise FileNotFoundError("no cached calibrations; run python -m exp.exp6 first")
    with ProcessPoolExecutor(config.WORKERS) as pool:
        rows = list(pool.map(calibration_gap, *zip(*jobs)))
    return table5(rows)


def width_gaps(asset: str, date: str) -> dict[str, object]:
    """Largest 3/2 gap of one surface at every half-width of the sensitivity."""
    with threadpool_limits(1):
        fit = pipeline.load_fits([(asset, date)])[(asset, date, "three_halves")]
        quotes = panel.load_surface(asset, date)
        ttm, k = quotes["ttm"].to_numpy(float), quotes["k"].to_numpy(float)
        is_call = quotes["is_call"].to_numpy(bool)
        p = SVParams(**fit["params"])
        reference = black.implied_vol(references.reference_prices(p, ttm, k, is_call), k, ttm, is_call)
        row: dict[str, object] = {"at_shape_floor": "shape" in fit["binding"].values()}
        for width in config.SENSITIVITY_WIDTHS_THREE_HALVES:
            prices = spectral.fourier_prices(
                lambda t, phi: spectral.transform(p, t, phi, degree_of(p), width), ttm, k, is_call)
            gap = GAP_UNITS * np.abs(black.implied_vol(prices, k, ttm, is_call) - reference)
            if not np.isfinite(gap).all():
                raise FloatingPointError(f"undefined implied volatility for {asset} {date} width {width}")
            row[f"{width:g}"] = float(gap.max())
    return row


def run_width_sensitivity() -> pd.DataFrame:
    """Largest 3/2 gap over all calibrations against the half-width of the point set."""
    with ProcessPoolExecutor(config.WORKERS) as pool:
        fits = pd.DataFrame(list(pool.map(width_gaps, *zip(*calibrated_surfaces()))))
    floor = fits[fits["at_shape_floor"]]
    return pd.DataFrame([{
        "half_width": width, "fits": len(fits),
        "largest_gap_1e-4_vol_points": fits[f"{width:g}"].max(),
        "fits_at_shape_floor": len(floor),
        "median_at_shape_floor": floor[f"{width:g}"].median(),
        "paper_largest_gap_1e-4_vol_points": config.TABLE5_GAPS["three_halves"],
    } for width in config.SENSITIVITY_WIDTHS_THREE_HALVES])


def plot_gaps(table: pd.DataFrame, path: Path) -> None:
    """Largest gap of each specification and parameter set against Table 5 and the tolerance."""
    positions = np.arange(len(table))
    labels = [f"{model} {index}" for model, index in zip(table["model"], table["set"])]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(positions, table["max_gap_1e-4_vol_points"], label="largest gap")
    ax.plot(positions, table["paper_table5_1e-4_vol_points"], "kx", markersize=8, label="Table 5")
    ax.axhline(config.VALID_TOLERANCE, color="red", linestyle="--", label="tolerance")
    ax.set_yscale("log")
    ax.set_xticks(positions, labels, rotation=45, ha="right")
    ax.set_ylabel("implied volatility gap (1e-4 volatility points)")
    ax.set_title("Spectral method against closed-form and finite-difference references")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Write the validation table, the diagnostics and the chart."""
    RESULTS.mkdir(exist_ok=True)
    diagnostics = run_diagnostics()
    diagnostics.to_csv(RESULTS / "exp3_diagnostics.csv", index=False, float_format="%.8g")
    print(diagnostics.drop(columns="parameters").to_string(index=False), flush=True)
    calibrated = run_table5()
    calibrated.to_csv(RESULTS / "exp3_table5.csv", index=False, float_format="%.6g")
    print(calibrated.to_string(index=False), flush=True)
    sensitivity = run_width_sensitivity()
    sensitivity.to_csv(RESULTS / "exp3_three_halves_width.csv", index=False, float_format="%.6g")
    print(sensitivity.to_string(index=False), flush=True)
    validation = run_validation()
    validation.to_csv(RESULTS / "exp3_validation.csv", index=False, float_format="%.6g")
    plot_gaps(validation, RESULTS / "exp3_gaps.png")
    print(validation.drop(columns="parameters").to_string(index=False))


if __name__ == "__main__":
    main()
