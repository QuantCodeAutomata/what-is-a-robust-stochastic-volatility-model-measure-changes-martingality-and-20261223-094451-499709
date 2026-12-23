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
# Orthogonal loading eps = sqrt(v^2 - beta^2) of the normalised examples; unit: annual volatility.
MART_EPS = (MART_V**2 - MART_RHO**2) ** 0.5
# Parameter sets (name, A, B, C, beta, eps) of the defect table: counterexample of Section 4 at
# C in {0, rho/2, rho, 2 rho}, sets with A > 0, and a historical-calibration regime; unit: annual.
MART_DEFECT_CASES = (
    ("counter_C0", 0.0, 0.0, 0.0, MART_RHO, MART_EPS),
    ("counter_C_half_rho", 0.0, 0.0, 0.5 * MART_RHO, MART_RHO, MART_EPS),
    ("counter_C_rho", 0.0, 0.0, MART_RHO, MART_RHO, MART_EPS),
    ("counter_C_2rho", 0.0, 0.0, 2.0 * MART_RHO, MART_RHO, MART_EPS),
    ("drift_C0", 0.5, -1.0, 0.0, MART_RHO, MART_EPS),
    ("drift_C_beta", 0.5, -1.0, MART_RHO, MART_RHO, MART_EPS),
    ("historical", 0.75, -4.0, 15.0, -1.2, 0.8),
)
# W1 kernels of Corollary 4.3 (name, C, d1, h1, k1) applied to (A, B, beta, eps) = MART_COR43_BASE;
# d1, h1, k1 are the deterministic, proportional and inverse loadings; unit: annual; not specified.
MART_COR43_BASE = (0.5, 0.0, MART_RHO, MART_EPS)
MART_COR43_CASES = (
    ("prop_true_to_strict", 1.0, 0.0, 0.8 / MART_EPS, 0.0),
    ("prop_strict_to_true", 0.2, 0.0, -0.8 / MART_EPS, 0.0),
    ("prop_true_to_true", 1.0, 0.0, 0.25 / MART_EPS, 0.0),
    ("prop_strict_to_strict", 0.25, 0.0, 0.15 / MART_EPS, 0.0),
    ("deterministic_strict", 0.2, -1.0, 0.0, 0.0),
    ("deterministic_true", 1.0, -1.0, 0.0, 0.0),
    ("inverse_strict", 0.2, 0.0, 0.0, -0.3),
    ("inverse_true", 1.0, 0.0, 0.0, -0.3),
)
# Kernel-validity cases (A, B, C, beta, eps) under P and target Q-drift constants: C_Q of the
# proportional kernel (Corollary 4.2) and A_N of the inverse kernel (Appendix B.3); not specified.
MART_PROPORTIONAL_BASE = (0.5, -1.0, 0.25, MART_RHO, MART_EPS)
MART_PROPORTIONAL_TARGETS = (-1.0, -0.5, 0.0, 0.5)
MART_INVERSE_BASE = (0.5, -1.0, 0.5, MART_RHO, MART_EPS)
MART_INVERSE_TARGETS = (-0.5, -0.25, 0.0, 0.25)
# Horizon and antithetic pairs of the kernel-validity table; unit: years, pairs; not specified.
MART_KERNEL_HORIZON = 1.0
MART_KERNEL_PAIRS = 100_000
# Importance sampling of short-horizon explosion probabilities: paths, time steps per horizon and
# horizons; unit: paths, steps, years; not specified in the paper.
MART_IS_PATHS = 100_000
MART_IS_STEPS = 1000
MART_IS_HORIZONS = (0.1, 0.25, 0.5, 1.0)
# Time-step refinement check: set name, refinement factor, pairs and horizons; not specified.
MART_REFINE_CASE = "counter_C0"
MART_REFINE = 4
MART_REFINE_PAIRS = 100_000
MART_REFINE_HORIZONS = (0.5, 1.0)
# Upper limits of the numerical Feller test (62)-(64); unit: annual volatility; not specified.
MART_FELLER_POINTS = (5.0, 10.0, 20.0, 40.0)
# Orders m of the invariant moments (45) compared with quadrature; unit: none; not specified.
STATIONARY_MOMENTS = (-2.0, -0.5, 0.5, 1.0, 2.0, 2.5)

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
# Stated tolerance of the validation; unit: 1e-4 volatility points; Table 5.
VALID_TOLERANCE = 50.0
# Quotes with a reference price over the forward below this value are dropped; unit: none;
# threshold not specified in the paper.
VALID_MIN_PRICE = 1e-10
# Decimal digits of the confluent hypergeometric function of the 3/2 closed form; unit: digits;
# not specified in the paper.
HYP1F1_DIGITS = 25
# Validation parameter sets (model, x0, theta, dep, volvol, kappa[, kappa2]) in the coordinates of
# specs.SVParams; unit: annual; not specified in the paper except the first quad_logsv set (Table 8).
VALID_PARAMS = (
    ("heston", 0.01, 0.042, -0.85, 0.5, 3.5),
    ("heston", 0.04, 0.04, -0.7, 1.0, 2.0),
    ("signed_gaussian", 0.10, 0.06, -0.74, 0.5, 2.7),
    ("signed_gaussian", 0.20, 0.18, -0.5, 0.3, 4.0),
    ("exp_ou", 0.10, -1.8971199848858813, -0.7, 1.2, 3.0),
    ("exp_ou", 0.25, -1.6094379124341003, -0.8, 2.0, 5.0),
    ("linear_logsv", 0.10, 0.15, -1.0, 0.8, 4.0),
    ("linear_logsv", 0.20, 0.18, -0.5, 1.5, 2.0),
    ("quad_logsv", 0.095, 0.205, -2.5, 3.07, 4.2, 15.09),
    ("quad_logsv", 0.095, 0.178, -1.21, 0.8, 4.2, 15.09),
    ("garch", 0.01, 0.04, -0.75, 1.8, 4.0),
    ("garch", 0.04, 0.0324, -0.6, 3.0, 6.0),
    ("three_halves", 0.01, 100.0, -0.7, 10.0, 4.0),
    # stationary shape 2 + 2c/nu^2 = 2.01, the floor of the search
    ("three_halves", 0.01, 2.0, -0.7, 20.0, 0.08),
)
# Parameter sets without the martingale property, for the diagnostics; unit: annual; not specified.
DIAG_STRICT_LOCAL_PARAMS = (
    ("exp_ou", 0.20, -1.6094379124341003, 0.7, 1.2, 3.0),
    ("linear_logsv", 0.20, 0.18, 1.0, 0.8, 4.0),
    ("quad_logsv", 0.20, 0.18, 2.0, 1.0, 4.0, 0.5),
    ("garch", 0.04, 0.04, 0.7, 1.8, 4.0),
    ("three_halves", 1.0, 0.05, 0.9, 1.0, 0.04),
)
# Maturities of the diagnostics; unit: years; not specified in the paper.
DIAG_MATURITIES = (12.0 / 365.0, 93.0 / 365.0, 1.0)
# Frequencies and real parts of Phi of the bound |E| <= 1; unit: none; not specified in the paper.
DIAG_FREQUENCIES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
DIAG_REAL_PARTS = (-1.0, -0.75, -0.5, -0.25, 0.0)
# A largest gap above this value is investigated by refining the reference and, if it persists,
# the method; unit: 1e-4 volatility points; not specified in the paper.
REFINED_GAP_THRESHOLD = 1.0
# Refined finite-difference meshes, quadrature order of closed forms, collocation degree and 3/2
# half-width (upper end of the range of Appendix C); unit: counts, points, degree, log variance;
# not specified in the paper.
REFINED_FD_MESHES = ((1800, 144), (3600, 288))
REFINED_QUAD_ORDER_CLOSED = 96
REFINED_DEGREE = 130
REFINED_WIDTH_THREE_HALVES = 9.0
# Half-widths of the 3/2 sensitivity of the Table 5 gaps, spanning the range 6-9 of Appendix C.3;
# unit: log variance.
SENSITIVITY_WIDTHS_THREE_HALVES = (6.0, 7.0, 8.0, 9.0)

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
HISTORY_END = {"SPX": "2026-07-15", "GLD": "2026-07-15", "TLT": "2026-07-15", "BTC": "2024-04-01"}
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
# Smallest window of the regression in spans while fewer than SPAN_WINDOWS spans exist;
# unit: spans; not specified in the paper.
MIN_WINDOW_SPANS = 1
# First DVOL observation; unit: date; Section 7.1.
DVOL_START = "2021-03-24"
# Launch of VXTLT, whose earlier values are back-calculated; unit: date; Section 7.3.
VXTLT_LAUNCH = "2015-04-22"
# Largest distance of the chosen strike's absolute delta from SKEW_DELTA; unit: none;
# not specified in the paper.
SKEW_DELTA_TOL = 0.10
# Half-width of the listed-strike request: width * index * sqrt(100/365) + margin;
# unit: log moneyness; not specified.
SKEW_STRIKE_WIDTH = 2.0
SKEW_STRIKE_MARGIN = 0.03
# First-pass strike range, |log(K/F)| / (index * sqrt(T)); unit: none; not specified.
SKEW_SEARCH_RANGE = (0.15, 1.7)
# Strikes per expiry: first pass and second pass (per type), put-call parity pairs, by price source
# (more for closing prices, where many strikes did not trade); unit: strikes; not specified.
SKEW_STRIKES = {"nbbo": (8, 8, 7), "close": (30, 16, 15)}
# An expiry is eligible if it lists SKEW_MIN_STRIKES strikes within SKEW_NEAR_BAND of spot;
# unit: strikes, relative distance; not specified.
SKEW_MIN_STRIKES = 4
SKEW_NEAR_BAND = 0.05
# Largest maturity distance of the replacement of an expiry without usable prices; unit: days;
# not specified.
SKEW_SUBSTITUTE_DAYS = 15
# Largest relative distance of the parity forward from spot carried forward; unit: none; not specified.
SKEW_FORWARD_TOL = 0.04
# Waiting time and attempts when the bar service limits the request rate; unit: seconds, attempts.
SKEW_RETRY_SECONDS = 30
SKEW_RETRIES = 40
# BTC months without a quote file: trade window before 08:00 UTC and largest number of strikes
# requested per expiry; unit: hours, strikes; not specified.
BTC_TRADE_HOURS = 24
BTC_TRADE_STRIKES = 40
# Sub-period of the gold counts; unit: date; Section 7.2.
GOLD_SUBPERIOD = ("2023-01-01", "2025-12-31")
# Month-ends downloaded concurrently; unit: month-ends; hardware choice.
SKEW_THREADS = 4
# Published sign counts: months, beta > 0, skew > 0, both, both with band above zero
# (None where the paper gives no number); unit: months; Section 7.2.
PAPER_SIGN_COUNTS = {"SPX": (111, 0, 0, 0, 0), "GLD": (129, 86, 84, 69, 54), "TLT": (127, 50, None, 26, 8),
                     "BTC": (26, None, None, 7, 7), "GLD 2023-2025": (36, 36, None, 23, 23)}
# Published share of days with the span-65 band above and below zero; unit: percent; Section 7.2.
PAPER_BAND_COVERAGE = {"SPX": (0.0, 100.0), "GLD": (31.2, 21.3), "TLT": (16.1, 24.0), "BTC": (14.5, 42.9)}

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
             "three_halves": (0.01, 5.0)}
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
# Longest Retry-After the data loader waits for before it fails; unit: seconds; network choice.
MAX_RETRY_WAIT = 600.0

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
