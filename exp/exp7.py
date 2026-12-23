"""Experiment 7: conditional Monte Carlo validation of the spectral prices on all calibrations
(Section 7.5, Appendix E, Table 10).

Run as ``python -m exp.exp7`` from the repository root. Per-contract Monte Carlo results are
cached outside the repository, so that an interrupted run resumes.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader as dl
from src import black, calibration, conditional_mc, config, panel, pipeline
from src.specs import SVParams

RESULTS = Path(__file__).resolve().parents[1] / "results"
MC_DIR = dl.CACHE_DIR / "mc"
# each worker holds only running path accumulators; two keep the memory footprint small
MC_WORKERS = 2
EXCEEDANCE_SE = 3.0
# specifications with a positive volatility state
POSITIVE_STATE = tuple(m for m in config.PANEL_MODELS if m != "signed_gaussian")

# Table 10: price RMSE (bp), RMS MC standard error (bp), number of gaps above three standard errors
PAPER_TABLE10 = {"heston": (0.619, 0.915, 0), "signed_gaussian": (0.621, 1.128, 0),
                 "exp_ou": (0.639, 1.031, 0), "linear_logsv": (0.687, 0.960, 0),
                 "quad_logsv": (0.671, 0.982, 0), "garch": (0.789, 1.087, 56),
                 "three_halves": (0.762, 1.033, 38)}
# Section 7.5: (spectral, Monte Carlo, both); None where the paper gives no number
PAPER_COUNTS = {"surfaces": (38, 38, 38), "contracts": (2650, 2650, 2650),
                "comparisons": (18550, 18550, 18550), "same_best_specification": (None, None, 38),
                "quad_first_among_positive_state": (24, 23, None), "quad_beats_heston": (36, 35, None),
                "quad_mean_rmse": (0.594, 0.601, None)}


def available_surfaces() -> list[tuple[str, str]]:
    """Surfaces for which every specification has a cached calibration."""
    return [s for s in panel.all_surfaces()
            if all(pipeline.fit_path(*s, m, "base").exists() for m in config.PANEL_MODELS)]


def mc_path(asset: str, date: str, model: str, seed: int, refine: int) -> Path:
    """Cache file of one Monte Carlo run."""
    return MC_DIR / f"{asset}_{date}_{model}_s{seed}_r{refine}.json"


def price_calibration(asset: str, date: str, model: str, seed: int, refine: int) -> None:
    """Price all contracts of one surface at the calibrated parameters and cache the result."""
    fit = pipeline.load_fits([(asset, date)])[(asset, date, model)]
    params = SVParams(**fit["params"])
    setting = {"params": asdict(params), "pairs": config.MC_PAIRS, "step_base": config.MC_STEP_BASE,
               "step_rate": config.MC_STEP_RATE, "qe_psi": config.QE_PSI}
    path = mc_path(asset, date, model, seed, refine)
    if path.exists() and json.loads(path.read_text())["setting"] == setting:
        return
    quotes = panel.load_surface(asset, date)
    # independent streams across calibrations
    stream = [seed, zlib.crc32(f"{asset}_{date}_{model}".encode())]
    result = conditional_mc.mc_prices(params, quotes["ttm"].to_numpy(float), quotes["k"].to_numpy(float),
                                      quotes["is_call"].to_numpy(bool), config.MC_PAIRS, stream, refine)
    payload = {"setting": setting} | {name: value.tolist() for name, value in asdict(result).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload))
    temporary.rename(path)


def compare(fit: dict, quotes: pd.DataFrame, asset: str, date: str, model: str, seed: int,
            refine: int) -> tuple[pd.DataFrame, float]:
    """Per-contract gaps between Monte Carlo and spectral prices, and the Monte Carlo fit RMSE."""
    run = json.loads(mc_path(asset, date, model, seed, refine).read_text())
    mc, se, spectral = (np.array(x, float) for x in (run["prices"], run["se"], fit["prices"]))
    if not len(mc) == len(spectral) == len(quotes):
        raise ValueError(f"contract counts differ for {asset} {date} {model}")
    k, ttm = quotes["k"].to_numpy(float), quotes["ttm"].to_numpy(float)
    is_call = quotes["is_call"].to_numpy(bool)
    scale = quotes["discount"].to_numpy(float) * 1e4
    iv_mc = black.implied_vol(mc, k, ttm, is_call)
    frame = pd.DataFrame({
        "model": model, "asset": asset, "date": date, "weight": quotes["weight"].to_numpy(float),
        "gap_bp": (mc - spectral) * scale, "se_bp": se * scale,
        "iv_gap": 100.0 * (iv_mc - black.implied_vol(spectral, k, ttm, is_call))})
    if not np.isfinite(frame["iv_gap"]).all():
        raise ValueError(f"price outside the no-arbitrage bounds for {asset} {date} {model}")
    frame["exceeds"] = frame["gap_bp"].abs() > EXCEEDANCE_SE * frame["se_bp"]
    return frame, calibration.rmse(iv_mc, quotes)[0]


def root_mean_square(values: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def table10(contracts: pd.DataFrame, fit_rmse: pd.DataFrame) -> pd.DataFrame:
    """Aggregates per specification; the IV gap weights quotes by (59) and surfaces equally."""
    rows = []
    for model in config.PANEL_MODELS:
        c = contracts[contracts["model"] == model]
        weighted = (c["weight"] * c["iv_gap"] ** 2).groupby([c["asset"], c["date"]]).sum()
        means = fit_rmse[fit_rmse["model"] == model][["spectral", "mc"]].mean()
        paper = PAPER_TABLE10[model]
        rows.append({
            "specification": model, "n_surfaces": len(weighted), "n_contracts": len(c),
            "price_rmse_bp": root_mean_square(c["gap_bp"]), "rms_se_bp": root_mean_square(c["se_bp"]),
            "n_above_3se": int(c["exceeds"].sum()), "iv_gap_rmse": float(np.sqrt(weighted.mean())),
            "mean_rmse_spectral": means["spectral"], "mean_rmse_mc": means["mc"],
            "paper_price_rmse_bp": paper[0], "paper_rms_se_bp": paper[1], "paper_n_above_3se": paper[2]})
    return pd.DataFrame(rows)


def ranking(fit_rmse: pd.DataFrame, n_contracts: int) -> pd.DataFrame:
    """Aggregate agreement of the two methods on the ranking of the specifications."""
    wide = {method: fit_rmse.pivot(index=["asset", "date"], columns="model", values=method)
            for method in ("spectral", "mc")}
    n_surfaces = len(wide["spectral"])
    quad_first = {m: w[list(POSITIVE_STATE)].idxmin(axis=1) == "quad_logsv" for m, w in wide.items()}
    beats_heston = {m: w["quad_logsv"] < w["heston"] for m, w in wide.items()}
    same_best = wide["spectral"].idxmin(axis=1) == wide["mc"].idxmin(axis=1)
    comparisons = n_contracts * len(config.PANEL_MODELS)
    values = {
        "surfaces": (n_surfaces, n_surfaces, n_surfaces),
        "contracts": (n_contracts, n_contracts, n_contracts),
        "comparisons": (comparisons, comparisons, comparisons),
        "same_best_specification": (None, None, int(same_best.sum())),
        "quad_first_among_positive_state": (
            int(quad_first["spectral"].sum()), int(quad_first["mc"].sum()),
            int((quad_first["spectral"] & quad_first["mc"]).sum())),
        "quad_beats_heston": (
            int(beats_heston["spectral"].sum()), int(beats_heston["mc"].sum()),
            int((beats_heston["spectral"] & beats_heston["mc"]).sum()))}
    for method in ("spectral", "mc"):
        best = wide[method].idxmin(axis=1).value_counts()
        for model in config.PANEL_MODELS:
            row = values.setdefault(f"best_count_{model}", [None, None, None])
            row[("spectral", "mc").index(method)] = int(best.get(model, 0))
    means = {m: w.mean() for m, w in wide.items()}
    ranks = {m: s.rank(method="min").astype(int) for m, s in means.items()}
    for model in config.PANEL_MODELS:
        same_rank = int(ranks["spectral"][model] == ranks["mc"][model])
        values[f"{model}_mean_rmse"] = (means["spectral"][model], means["mc"][model], None)
        values[f"{model}_mean_rmse_rank"] = (ranks["spectral"][model], ranks["mc"][model], same_rank)
    rows = [[quantity, *map(_cell, (*triple, *PAPER_COUNTS.get(quantity, (None, None, None))))]
            for quantity, triple in values.items()]
    columns = ["quantity", "spectral", "mc", "both", "paper_spectral", "paper_mc", "paper_both"]
    return pd.DataFrame(rows, columns=columns)


def _cell(value: float | int | None) -> str:
    """Text of one table entry: counts stay integral next to the fractional mean errors."""
    if value is None:
        return ""
    return f"{value:.4f}" if isinstance(value, float) else str(int(value))


def refinement(base: pd.DataFrame, refined: pd.DataFrame) -> pd.DataFrame:
    """Gaps of the affected calibrations before and after refining the time step."""
    columns = ["specification", "asset", "seed", "refine", "n_surfaces", "n_contracts",
               "n_above_3se_base", "n_above_3se", "price_rmse_bp_base", "price_rmse_bp",
               "rms_se_bp_base", "rms_se_bp"]
    rows = []
    for (model, asset, seed), r in refined.groupby(["model", "asset", "seed"], sort=False):
        b = base[(base["model"] == model) & (base["asset"] == asset) & base["date"].isin(r["date"])]
        rows.append([model, asset, seed, config.MC_REFINE, r["date"].nunique(), len(r),
                     int(b["exceeds"].sum()), int(r["exceeds"].sum()),
                     root_mean_square(b["gap_bp"]), root_mean_square(r["gap_bp"]),
                     root_mean_square(b["se_bp"]), root_mean_square(r["se_bp"])])
    return pd.DataFrame(rows, columns=columns)


def plot(table: pd.DataFrame, path: Path) -> None:
    """Price RMSE against the Monte Carlo standard error, and exceedance counts, per specification."""
    x = np.arange(len(table))
    figure, (left, right) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    left.bar(x - 0.2, table["price_rmse_bp"], 0.4, label="price RMSE")
    left.bar(x + 0.2, table["rms_se_bp"], 0.4, label="RMS MC standard error")
    left.plot(x - 0.2, table["paper_price_rmse_bp"], "kx", label="paper")
    left.plot(x + 0.2, table["paper_rms_se_bp"], "kx")
    left.set_ylabel("bp of forward")
    left.set_ylim(0, 1.3 * table[["price_rmse_bp", "rms_se_bp", "paper_rms_se_bp"]].to_numpy().max())
    left.legend(ncol=3, fontsize=8)
    left.set_title(f"Conditional Monte Carlo vs spectral prices: {table['n_surfaces'].iloc[0]} surfaces, "
                   f"{table['n_contracts'].iloc[0]} contracts per specification")
    right.bar(x - 0.2, table["n_above_3se"], 0.4, label="this run")
    right.bar(x + 0.2, table["paper_n_above_3se"], 0.4, label="paper")
    right.set_ylabel("contracts with gap > 3 SE")
    right.set_xticks(x, table["specification"], rotation=20)
    right.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    surfaces = available_surfaces()
    fits = pipeline.load_fits(surfaces)
    quotes = {s: panel.load_surface(*s) for s in surfaces}
    n_contracts = sum(len(q) for q in quotes.values())
    print(f"{len(surfaces)} surfaces, {n_contracts} contracts", flush=True)

    seed = config.MC_SEEDS[0]
    keys = [(*s, m) for s in surfaces for m in config.PANEL_MODELS]
    pipeline.run_parallel(price_calibration, [(*key, seed, 1) for key in keys], MC_WORKERS)

    frames, errors = [], []
    for asset, date, model in keys:
        fit = fits[(asset, date, model)]
        frame, mc_rmse = compare(fit, quotes[(asset, date)], asset, date, model, seed, 1)
        frames.append(frame)
        errors.append({"asset": asset, "date": date, "model": model, "spectral": fit["rmse"], "mc": mc_rmse})
    contracts, fit_rmse = pd.concat(frames, ignore_index=True), pd.DataFrame(errors)

    table = table10(contracts, fit_rmse)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp7_table10.csv", index=False, float_format="%.4f")
    ranks = ranking(fit_rmse, n_contracts)
    ranks.to_csv(RESULTS / "exp7_ranking.csv", index=False)
    plot(table, RESULTS / "exp7_price_gap.png")
    print(table.to_string(index=False), ranks.to_string(index=False), sep="\n", flush=True)

    affected = sorted({(r.asset, r.date, r.model) for r in contracts[contracts["exceeds"]].itertuples()})
    jobs = [(*key, s, config.MC_REFINE) for s in config.MC_SEEDS for key in affected]
    pipeline.run_parallel(price_calibration, jobs, MC_WORKERS)
    refined = [compare(fits[(a, d, m)], quotes[(a, d)], a, d, m, s, refine)[0].assign(seed=s)
               for a, d, m, s, refine in jobs]
    summary = refinement(contracts, pd.concat(refined, ignore_index=True) if refined
                         else contracts.iloc[:0].assign(seed=0))
    summary.to_csv(RESULTS / "exp7_refinement.csv", index=False, float_format="%.4f")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
