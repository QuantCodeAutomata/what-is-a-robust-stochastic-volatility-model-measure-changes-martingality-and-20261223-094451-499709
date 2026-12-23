"""Experiment 6: calibration of the seven specifications to the option panel (Section 7.4,
equation (59), Tables 6-9).

Run as ``python -m exp.exp6`` from the repository root. Historical estimates and calibrations are
cached outside the repository and shared with experiments 4 and 7, so that an interrupted run
resumes. Only aggregate tables and a static figure are written to ``results/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import data_loader as dl
from src import config, panel, panel_report, pipeline

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def servable_surfaces() -> list[tuple[str, str]]:
    """Panel surfaces whose option quotes are cached or can be downloaded."""
    out = []
    for asset, date in panel.all_surfaces():
        cached = (dl.CACHE_DIR / "surfaces" / f"{asset}_{date}.csv").exists()
        if cached or asset != "BTC" or dl.btc_snapshot_available(date):
            out.append((asset, date))
        else:
            print(f"no quotes available for {asset} {date}; surface left out", flush=True)
    return out


def plot(table: pd.DataFrame, path: Path) -> None:
    """Mean and median RMSE per specification against the paper's Table 7."""
    x = np.arange(len(table))
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ax, column, label in zip(axes, ("mean_rmse", "median_rmse"), ("mean", "median")):
        ax.bar(x - 0.2, table[column], 0.4, label="this run")
        ax.bar(x + 0.2, table[f"paper_{column}"], 0.4, label="paper (Table 7)")
        ax.set_ylabel(f"{label} RMSE, volatility points")
        ax.legend()
    axes[0].set_title(f"Vega-weighted RMSE over {table['n_surfaces'].iloc[0]} option surfaces")
    axes[1].set_xticks(x, table["specification"], rotation=20)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    surfaces = servable_surfaces()
    with threadpool_limits(1):
        pipeline.run_panel(surfaces)
    study = panel_report.load_study(surfaces)
    tables = {
        "table6_examples": panel_report.table6(study),
        "table7_panel": panel_report.table7(study),
        "table8_quad_parameters": panel_report.table8(study),
        "table9_medians": panel_report.table9(study),
        "statistics": panel_report.statistics(study),
    }
    RESULTS.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(RESULTS / f"exp6_{name}.csv", index=False, float_format="%.4f")
        print(f"\n{name}\n{table.to_string(index=False)}", flush=True)
    plot(tables["table7_panel"].query("specification in @config.PANEL_MODELS"), RESULTS / "exp6_rmse.png")


if __name__ == "__main__":
    main()
