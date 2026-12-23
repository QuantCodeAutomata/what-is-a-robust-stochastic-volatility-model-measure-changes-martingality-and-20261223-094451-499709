"""Shared runs of the empirical study: historical speeds per surface and the calibrations.

Every result is cached outside the repository, so that the experiments share one set of fits and
an interrupted run resumes.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np
from threadpoolctl import threadpool_limits

from data import data_loader as dl
from src import calibration, config, historical, history, panel

RUN_DIR = dl.CACHE_DIR / "runs"
# (model, variant) of every fit made on each surface
FITS = tuple((m, "base") for m in config.PANEL_MODELS) + (("heston", "no_feller"), ("quad_logsv", "free_speeds"))


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload))
    temporary.rename(path)


def history_path(asset: str, date: str) -> Path:
    """Cache file of the historical estimates that precede one surface."""
    return RUN_DIR / "history" / f"{asset}_{date}.json"


def fit_path(asset: str, date: str, model: str, variant: str) -> Path:
    """Cache file of one calibration."""
    return RUN_DIR / "fits" / f"{asset}_{date}_{model}_{variant}.json"


def historical_estimates(asset: str, date: str) -> dict[str, dict]:
    """Physical parameters of the seven specifications on the sample before ``date``."""
    path = history_path(asset, date)
    if path.exists():
        return _read(path)
    arrays_frame = history.sample_before(asset, date)
    arrays = history.filter_arrays(arrays_frame)
    median = float(np.median(arrays_frame["iv"].dropna()))
    out = {}
    for model in config.PANEL_MODELS:
        estimate = historical.estimate(asset, model, arrays, median)
        out[model] = {"parameters": estimate.parameters, "score": estimate.mean_score,
                      "converged": estimate.converged, "scored": estimate.scored}
    _write(path, out)
    return out


def fit_setting(asset: str, date: str, model: str, variant: str) -> calibration.FitSetting:
    """Fixed inputs of one calibration from the historical estimates of the surface."""
    estimates = historical_estimates(asset, date)
    kappa, kappa2 = calibration.historical_speeds(model, estimates[model]["parameters"])
    level = calibration.historical_level(estimates["quad_logsv"]["parameters"])
    return calibration.FitSetting(model, asset, date, kappa, kappa2, level, variant)


def calibrate(asset: str, date: str, model: str, variant: str) -> dict:
    """One calibration of the panel, read from the cache when present."""
    path = fit_path(asset, date, model, variant)
    if path.exists():
        return _read(path)
    result = calibration.fit(fit_setting(asset, date, model, variant), panel.load_surface(asset, date))
    _write(path, result)
    return result


def _single_thread() -> None:
    threadpool_limits(1)


def run_parallel(function: Callable, jobs: list[tuple], workers: int = config.WORKERS) -> None:
    """Run ``function(*job)`` over worker processes with one linear-algebra thread each."""
    with ProcessPoolExecutor(workers, initializer=_single_thread) as pool:
        futures = {pool.submit(function, *job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"{function.__name__} {done}/{len(jobs)} {futures[future]}", flush=True)


def run_panel(surfaces: list[tuple[str, str]], workers: int = config.WORKERS) -> None:
    """Historical estimates, then all calibrations, of the given surfaces."""
    for asset, date in surfaces:
        panel.load_surface(asset, date)
    run_parallel(historical_estimates, surfaces, workers)
    jobs = [(asset, date, model, variant) for asset, date in surfaces for model, variant in FITS]
    run_parallel(calibrate, jobs, workers)


def load_fits(surfaces: list[tuple[str, str]], variant: str = "base"
              ) -> dict[tuple[str, str, str], dict]:
    """Cached fits keyed by (asset, date, model); every requested fit must exist."""
    models = [m for m, v in FITS if v == variant]
    return {(a, d, m): _read(fit_path(a, d, m, variant)) for a, d in surfaces for m in models}
