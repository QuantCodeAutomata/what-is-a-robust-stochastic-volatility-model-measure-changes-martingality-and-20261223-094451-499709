"""Experiment parameters (Sepp and Rakhmonov, "What is a robust stochastic volatility model?").

Every value is taken from the paper; values the paper does not specify are marked as such.
"""

# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------
# Specification identifiers in the order of Table 1; unit: none; Section 3.
MODELS = ("signed_gaussian", "exp_ou", "heston", "linear_logsv", "garch", "three_halves", "quad_logsv")
# Order used by the empirical tables (Tables 7 and 10); unit: none; Section 7.4.
PANEL_MODELS = ("heston", "signed_gaussian", "exp_ou", "linear_logsv", "quad_logsv", "garch", "three_halves")
# Asset identifiers; unit: none; Section 7.
ASSETS = ("SPX", "GLD", "TLT", "BTC")
# Random seed for all simulations; unit: none; not specified in the paper.
SEED = 20260715
# Numerical floor for |g| of signed states and square roots; unit: volatility; Appendix D.
G_FLOOR = 1e-6

# ---------------------------------------------------------------------------
# Experiment 1: closure of drift families
# ---------------------------------------------------------------------------
# Number of points of the numerical rank check of monomial independence; unit: points; not specified in the paper.
CLOSURE_TEST_POINTS = 50

# ---------------------------------------------------------------------------
# Experiment 2: martingale condition of quadratic-drift lognormal volatility
# ---------------------------------------------------------------------------
# Initial volatility; unit: annual volatility; not specified in the paper.
MART_SIGMA0 = 1.0
# Counterexample loading beta = rho with v = 1; unit: none; Section 4.
MART_RHO = 0.5
# Total volatility of volatility v = sqrt(beta^2 + eps^2); unit: annual; counterexample normalisation.
MART_V = 1.0
# Horizons for E[S_T]/S_0; unit: years; not specified in the paper.
MART_HORIZONS = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
# Antithetic path pairs; unit: pairs; not specified in the paper.
MART_PAIRS = 500_000
# Time steps per year of the log-coordinate Euler scheme; unit: 1/year; not specified in the paper.
MART_STEPS_PER_YEAR = 500
# Explosion cap for sigma; unit: annual volatility; not specified in the paper.
MART_CAP = 1e6
# Levels n of the stopped density (sigma reaching n); unit: annual volatility; Corollary 4.2.
MART_LEVELS = (4.0, 8.0, 16.0, 32.0, 64.0)
# Paths for stationary-law simulation; unit: paths; not specified in the paper.
STATIONARY_PATHS = 100_000
# Burn-in time for stationary-law simulation; unit: years; not specified in the paper.
STATIONARY_YEARS = 20.0
# Time step for stationary-law simulation; unit: years; not specified in the paper.
STATIONARY_DT = 1.0 / 500.0
# Stationary-law parameter sets (A, B, C, v): GIG, inverse-gamma, gamma; unit: annual; not specified.
STATIONARY_CASES = ((0.5, 0.0, 2.0, 1.0), (0.5, -1.0, 0.0, 1.0), (0.0, 2.0, 2.0, 1.0))

# ---------------------------------------------------------------------------
# Spectral pricing method (experiments 3, 6, 7)
# ---------------------------------------------------------------------------
# Edges of the Fourier quadrature panels; unit: frequency; Appendix C.
PANEL_EDGES = (0.0, 1.0, 4.0, 16.0, 64.0, 256.0, 512.0, 1024.0, 2048.0)
# Gauss-Legendre points per panel of the method; unit: points; Appendix C.
QUAD_ORDER = 44
# Gauss-Legendre points per panel of closed-form references; unit: points; Appendix C.
QUAD_ORDER_CLOSED = 72
# Gauss-Legendre points per panel of finite-difference references; unit: points; Appendix C.
QUAD_ORDER_FD = 48
# Collocation degree of final prices; unit: polynomial degree; Section 7 (80-98).
CHEB_DEGREE = 88
# Collocation degree for the 3/2 model; unit: polynomial degree; Section 7 (80-98).
CHEB_DEGREE_THREE_HALVES = 98
# The Fourier integral stops after a panel whose largest |E|/(u^2+1/4) falls below this value;
# unit: none; numerical tolerance not specified in the paper.
FOURIER_TAIL_TOL = 1e-12
# Eigendecomposition acceptance tolerances (row-sum identity, Re(eigenvalue), |E| - 1); unit: none;
# Appendix C (checks), thresholds not specified in the paper.
EIG_SUM_TOL = 1e-7
EIG_REAL_TOL = 1e-6
EIG_BOUND_TOL = 1e-7
# Half-width of the linear LogSV log coordinate; unit: log volatility; Appendix C.
WIDTH_LINEAR = 4.0
# Range of the quadratic LogSV half-width; unit: log volatility; Appendix C.
WIDTH_QUAD_MIN = 2.6
WIDTH_QUAD_MAX = 4.5
# Quadratic LogSV half-width per unit of v within the range; unit: none; authors' code.
WIDTH_QUAD_SLOPE = 1.65
# GARCH half-width range; unit: log variance; Appendix C (5 or 6).
WIDTH_GARCH_LOW = 5.0
WIDTH_GARCH_HIGH = 6.0
# 3/2 half-width; unit: log variance; Appendix C (6-9).
WIDTH_THREE_HALVES = 6.0
# Cap of the exponential OU half-width; unit: log volatility; Appendix C.
WIDTH_EXPOU_CAP = 6.0
# Initial parameter chi of the Heston rational map; unit: none; Appendix C.
HESTON_CHI = 0.25

# ---------------------------------------------------------------------------
# Experiment 3: validation of the spectral method
# ---------------------------------------------------------------------------
# Maturities of the validation grid; unit: days; Section 7.1 (12-93 days).
VALID_MATURITY_DAYS = (12, 30, 60, 93)
# Log-moneyness log(S0/K) of validation strikes; unit: none; Section 7.1 (|k| <= 0.15).
VALID_LOG_MONEYNESS = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
# Finite-difference meshes (space intervals, time steps); unit: counts; Appendix C.
FD_MESHES = ((900, 144), (1800, 288))
# FD mesh bounds in log state relative to the initial volatility; unit: log volatility; Appendix C.
FD_LOG_VOL_BOUNDS = (-7.0, 8.0)
# Black volatility of the control variate of reference inversions; unit: annual; Appendix C.
CONTROL_VARIATE_VOL = 0.20
# Table 5 largest implied-volatility gaps; unit: 1e-4 volatility points; Table 5.
TABLE5_GAPS = {"heston": 0.01, "signed_gaussian": 0.24, "exp_ou": 0.29, "linear_logsv": 0.01,
               "quad_logsv": 0.10, "garch": 0.01, "three_halves": 10.87}

# ---------------------------------------------------------------------------
# Experiment 4: historical filter (Appendix D)
# ---------------------------------------------------------------------------
# Trading-day clocks per year; unit: days; Appendix D.
DAYS_PER_YEAR = {"SPX": 252, "GLD": 252, "TLT": 252, "BTC": 365}
# Estimation samples of the four example surfaces; unit: date; Table 14 caption.
FILTER_SAMPLES = {"SPX": ("2003-09-22", "2026-07-14"), "GLD": ("2009-01-02", "2024-03-27"),
                  "TLT": ("2015-04-22", "2024-08-01"), "BTC": ("2021-03-25", "2024-03-03")}
# Price series of each asset (SPY stands in for the S&P 500 index); unit: ticker; Section 7.
PRICE_TICKERS = {"SPX": "SPY", "GLD": "GLD", "TLT": "TLT", "BTC": "X:BTCUSD"}
# Volatility index of each equity-type asset; unit: Yahoo symbol; Section 7 (BTC uses Deribit DVOL).
VOL_INDEX = {"SPX": "^VIX", "GLD": "^GVZ", "TLT": "^VXTLT"}
# Last date of each loaded history; unit: date; the last surface of each asset.
HISTORY_END = {"SPX": "2026-07-15", "GLD": "2026-07-15", "TLT": "2026-07-15", "BTC": "2024-03-01"}
# Warm-up observations excluded from the likelihood; unit: observations; Appendix D.
FILTER_WARMUP = 21
# Initial filter standard deviation of log sigma; unit: log volatility; Appendix D.
FILTER_SD0 = 0.35
# Gauss-Hermite nodes for filter expectations; unit: nodes; Appendix D.
FILTER_NODES = 7
# Index-map horizon; unit: years; equation (54).
INDEX_TAU = 30.0 / 365.0
# Index-map PDE grid: nodes, time steps, volatility limits; Appendix D.
MAP_NODES = 301
MAP_STEPS = 48
MAP_LIMITS = (0.004, 5.0)
# Lower bound of the 3/2 stationary shape alpha = 2 + 2c/nu^2; unit: none; Section 7.
SHAPE_FLOOR = 2.01
# L-BFGS-B options; unit: none; not specified in the paper (authors' code values).
FILTER_OPTIONS = {"maxiter": 240, "ftol": 3e-11, "gtol": 1e-6, "maxls": 35}

# ---------------------------------------------------------------------------
# Experiment 5: observed leverage signs (Section 7.2)
# ---------------------------------------------------------------------------
# Data window of daily closes; unit: date; Section 7.
OBS_START = "2000-01-01"
OBS_END = "2026-10-28"
# Exponential spans; unit: observations; Section 7.2.
SPANS = (65, 260)
# Window length in multiples of the span; unit: spans; Section 7.2.
SPAN_WINDOWS = 5
# Newey-West lags; unit: observations; Section 7.2.
NW_LAGS = 5
# Normal quantile of the pointwise 95% band; unit: none; Section 7.2.
BAND_Z = 1.959963984540054
# Target expiries of the skew; unit: days; Section 7.2.
SKEW_EXPIRY_DAYS = (12, 30, 60, 90)
# Absolute forward delta of the skew strikes; unit: none; Section 7.2.
SKEW_DELTA = 0.25
# First month of the option-skew month-ends; unit: date; Section 7.2.
SKEW_START = {"SPX": "2016-01-01", "GLD": "2016-01-01", "TLT": "2016-01-01", "BTC": "2021-12-01"}
# Last month-end of the skew counts; unit: date; Section 7.2.
SKEW_END = {"SPX": "2026-10-28", "GLD": "2026-10-28", "TLT": "2026-10-28", "BTC": "2024-04-30"}
# First date with NBBO option quotes; earlier months use daily closing prices; unit: date;
# data-provider coverage.
QUOTES_FROM = "2022-03-07"

# ---------------------------------------------------------------------------
# Experiments 6 and 7: option panel (Sections 7.4 and 7.5)
# ---------------------------------------------------------------------------
# Quarterly surface dates for SPX, GLD and TLT; unit: date; Section 7.4 (June 2022 - March 2024).
PANEL_DATES = ("2022-06-30", "2022-09-30", "2022-12-30", "2023-03-31",
               "2023-06-30", "2023-09-29", "2023-12-29", "2024-03-28")
# Single-date surfaces; unit: date; Section 7.4.
SINGLE_SURFACES = {"SPX": ("2026-07-15",), "GLD": ("2026-07-15",), "TLT": ("2026-07-15", "2024-08-02")}
# BTC surface snapshots at 08:00 UTC: first days of the month after each quarter end, and the
# month starts nearest 29 November 2023 and 4 March 2024; unit: date; data-provider coverage.
BTC_DATES = ("2022-07-01", "2022-10-01", "2022-12-01", "2023-04-01", "2023-07-01", "2023-10-01",
             "2024-01-01", "2024-04-01", "2023-12-01", "2024-03-01")
# Surfaces of Table 6 (asset, date); unit: date; Table 6.
EXAMPLE_SURFACES = (("SPX", "2026-07-15"), ("GLD", "2024-03-28"), ("TLT", "2024-08-02"), ("BTC", "2024-03-01"))
# Target expiries of each surface; unit: days; Section 7.1.
PANEL_EXPIRY_DAYS = (12, 30, 60, 90)
# New York time of the end-of-day quote snapshot of equity options; the paper does not specify it
QUOTE_TIME = "15:45"
# Quote screen: maximum |log(K/F)|; unit: none; Section 7.1.
MAX_LOG_MONEYNESS = 0.15
# Quote screen: maximum bid-ask spread in implied volatility; unit: volatility; Section 7.1.
MAX_SPREAD_VOL = 0.03
# Quote screen: maximum evenly spaced strikes per expiry; unit: strikes; Section 7.1.
MAX_STRIKES = 25
# Quote screen: minimum absolute forward Black delta; unit: none; Section 7.4.
MIN_DELTA = 0.05
# Strikes used for put-call parity of American options; unit: relative to forward; Section 7.1.
DEAMERICAN_BAND = 0.02
# Finite-difference grid (space, time) of the American-premium removal; unit: counts; not specified.
AMERICAN_GRID = (200, 100)
# Search box per model: level, dependence, volatility of volatility; level in annual volatility; Table 13.
BOX_LEVEL = {"heston": (0.02, 1.0), "signed_gaussian": (0.01, 1.0), "exp_ou": (0.01, 1.0),
             "linear_logsv": (0.01, 1.0), "quad_logsv": (0.01, 1.0), "garch": (0.01, 1.0),
             "three_halves": (0.01, 3.0)}
BOX_DEPENDENCE = {"heston": (-0.98, 0.8), "signed_gaussian": (-0.98, 0.8), "exp_ou": (-0.98, 0.0),
                  "linear_logsv": (-3.0, 0.0), "quad_logsv": (-3.0, 3.0), "garch": (-0.98, 0.0),
                  "three_halves": (-0.98, 0.8)}
BOX_VOLVOL = {"heston": (0.03, 5.0), "signed_gaussian": (0.01, 5.0), "exp_ou": (0.2, 5.0),
              "linear_logsv": (0.2, 5.0), "quad_logsv": (0.2, 5.0), "garch": (0.4, 12.0),
              "three_halves": (0.4, None)}
# 3/2 vol-of-vol cap: numerator / historical level; unit: none; authors' code.
THREE_HALVES_VOLVOL_NUM = 12.0
# Initial volatility bounds; unit: annual volatility; Appendix C.
BOX_INITIAL_VOL = (0.025, 0.80)
BOX_INITIAL_VOL_BTC = (0.025, 1.50)
# Heston initial variance bounds; unit: variance; Appendix C.
BOX_HESTON_V0 = (0.0004, 0.5)
BOX_HESTON_V0_BTC = (0.0004, 2.25)
BOX_HESTON_V0_BTC_MARCH = (0.0004, 0.64)
# Collocation degree and quadrature order of the calibration search (final values use CHEB_DEGREE
# and QUAD_ORDER); unit: degree, points; not specified in the paper.
SEARCH_DEGREE = 40
SEARCH_QUAD_ORDER = 16
# Fourier tail tolerance of the calibration search; unit: none; not specified.
SEARCH_TAIL_TOL = 1e-8
# Maximum residual evaluations of search and polishing stages; unit: evaluations; not specified.
SEARCH_MAX_NFEV = 40
POLISH_MAX_NFEV = 6
# Worker processes; unit: processes; hardware choice.
WORKERS = 4

# ---------------------------------------------------------------------------
# Experiment 7: conditional Monte Carlo (Section 7.5, Appendix E)
# ---------------------------------------------------------------------------
# Antithetic pairs; unit: pairs; equation (85).
MC_PAIRS = 32_768
# Time steps per interval of length Delta: MC_STEP_BASE * (floor(MC_STEP_RATE * Delta) + 1); equation (85).
MC_STEP_BASE = 8
MC_STEP_RATE = 360
# Refinement factor of the repeated runs; unit: none; Section 7.5.
MC_REFINE = 4
# First and second seeds; unit: none; not specified in the paper.
MC_SEEDS = (SEED, SEED + 1)
# Andersen quadratic-exponential switching threshold; unit: none; Appendix E.
QE_PSI = 1.5
