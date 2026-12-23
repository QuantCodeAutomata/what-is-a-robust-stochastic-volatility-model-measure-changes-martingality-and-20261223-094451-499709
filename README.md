# What is a robust stochastic volatility model? Measure changes, martingality and a common pricing method

Artur Sepp and Parviz Rakhmonov, 2026. arXiv:2612.36323v1 [q-fin.MF].
Authors' code: <https://github.com/ArturSepp/StochVolModels> (directory `papers/robust_volatility_models_2026/replication`).

This repository replicates the paper for seven one-factor stochastic-volatility specifications
(signed Gaussian, exponential OU, Heston, linear LogSV, quadratic LogSV, GARCH diffusion, 3/2).
Findings, verdicts, deviations and missing items are in [results/RESULTS.md](results/RESULTS.md).

## Experiments

| module | content | paper |
|---|---|---|
| `exp.exp1` | closure of drift families under Girsanov kernel types | Propositions 2.3, 2.6, Table 1, equation (15) |
| `exp.exp2` | martingale condition, density validity, invariant laws | Section 4, Appendix B |
| `exp.exp3` | validation of the spectral pricing method | Section 5, Appendix C, Table 5 |
| `exp.exp4` | historical estimation and stationary laws | Section 7.3, Appendix D, Table 14, Figure 3 |
| `exp.exp5` | observed return-volatility dependence signs | Section 7.2, equation (58), Figure 1 |
| `exp.exp6` | calibration to option surfaces | Section 7.4, equation (59), Tables 6-9 |
| `exp.exp7` | conditional Monte Carlo validation | Section 7.5, Appendix E, Table 10 |

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

## Tests

```bash
python -m pytest                        # all tests; market-data tests need the API keys
python -m pytest -m "not market_data"   # tests on synthetic inputs only
```

## Experiments on the full configuration

Run from the repository root, in this order. Experiment 3 reprices the calibrations of experiment 6,
and experiment 7 uses all of them.

```bash
python -m exp.exp1
python -m exp.exp2
python -m exp.exp4
python -m exp.exp5
OMP_NUM_THREADS=1 python -m exp.exp6
OMP_NUM_THREADS=1 python -m exp.exp3
OMP_NUM_THREADS=1 python -m exp.exp7
```

`./reproduce.sh` runs the tests and these commands. Approximate run times on 4 CPUs: experiment 2
15 minutes; experiment 5 35 minutes, mostly option downloads; experiment 6 1.5 hours once the
surfaces are downloaded; experiment 7 15 minutes. Downloads come on top of the other experiments.

Downloads and intermediate results are cached in `<system temp dir>/sv_robust_cache`, outside the
repository, so an interrupted run resumes.

## Data sources

- OHLCV bars: QuantX Dataloader REST API.
- Option contracts, aggregates, quotes, trades, dividends, intraday bars and Treasury yields:
  Massive REST API.
- Volatility indices VIX, GVZ, VXTLT: Yahoo Finance.
- Bitcoin volatility index: Deribit public API. Bitcoin option chains: the free first-of-month
  files of Tardis, which have a download quota.

The differences from the paper's data are listed in [results/RESULTS.md](results/RESULTS.md).

## Layout

`src/` library modules (parameters in `src/config.py`), `data/data_loader.py` data access,
`exp/` experiment scripts, `tests/` pytest suite, `results/` tables and figures.
