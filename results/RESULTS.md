# Results

**What is a robust stochastic volatility model? Measure changes, martingality and a common pricing method**, Artur Sepp and Parviz Rakhmonov.

Verdicts: *reproduced* = within the paper's stated range, or within 10% of its value with the same sign; *not reproduced* = opposite sign, more than 50% away, or a qualitative or exact statement of the paper does not hold; otherwise *partially reproduced*. All numbers come from the files in `results/`.

## Algebraic verification of drift-family closure under Girsanov kernel types

Symbolic check of Propositions 2.3 and 2.6, the inverse-kernel rule, the coefficient map (15) and the changes of Table 2. Files: `exp1_table1.csv`, `exp1_coefficient_maps.csv`. No market data.

| specification | r | gamma | 2 gamma - r | proportional | deterministic | inverse | verdict |
|---|---|---|---|---|---|---|---|
| signed_gaussian | 1 | 0 | -1 | yes | yes | no | reproduced |
| exp_ou | 2 | 1 | 0 | no | yes (through the OU mean) | no | reproduced |
| heston | 1 | 1/2 | 0 | yes | no | yes | reproduced |
| linear_logsv | 2 | 1 | 0 | no | yes | yes | reproduced |
| garch | 3/2 | 1 | 1/2 | no | yes | no | reproduced |
| three_halves | 2 | 3/2 | 1 | yes | no | yes | reproduced |
| quad_logsv | 2 | 1 | 0 | yes | yes | yes | reproduced |

All 7 of 7 rows of Table 1 agree; quadratic LogSV is the only specification closed under all three kernel types.

## Finite-horizon martingale condition and density validity (Proposition 4.1, Corollaries 4.2-4.3)

Monte Carlo and boundary analysis; parameter sets, sample sizes and step counts are in `src/config.py`. Files: `exp2_expectation_defect.csv`, `exp2_kernel_validity.csv`, `exp2_stationary.csv`, `exp2_feller.csv`, `exp2_expectation_defect.png`, `exp2_stationary.png`. No market data.

`E[S_T]/S_0` is estimated in two ways: by the stopped-density identity (probability that the auxiliary diffusion (60) has not exploded) and by the direct average of simulated `S_T`.

| set (A = B = 0, beta = 0.5, v = 1) | identity, T=1 | identity, T=5 | direct, T=5 (s.e.) |
|---|---|---|---|
| C = 0 | 0.9325 | 0.4491 | 0.438 (0.003) |
| C = 0.25 | 0.9944 | 0.7085 | 0.741 (0.063) |
| C = 0.5 | 1 | 1 | 0.881 (0.017) |
| C = 1.0 | 1 | 1 | 0.994 (0.010) |

| statement of the paper | result | verdict |
|---|---|---|
| E[S_T] = S_0 for C - beta >= 0 | identity estimator equals 1 in every such set; direct average within 2 s.e. of 1 in the calibration-like set, but 0.881 at C = beta, T = 5 | partially reproduced |
| E[S_T] < S_0 for every T > 0 when C - beta < 0 | defect positive at all horizons; importance sampling gives 1.7e-42 at T = 0.1, C = 0 | reproduced |
| defect grows with T and with beta - C | at T = 5: 0.551 (beta - C = 0.5) against 0.291 (0.25) | reproduced |
| proportional kernel valid iff C_Q >= 0 | stopped-density limit: 0.792 at C_Q = -1.0, 0.975 at C_Q = -0.5, 1.001 at C_Q = 0.0, 1.000 at C_Q = 0.5 | reproduced |
| inverse kernel valid iff A_N >= 0 | stopped-density limit: 0.188 at A_N = -0.5, 0.481 at A_N = -0.25, 0.904 at A_N = 0.0, 1.004 at A_N = 0.25 (s.e. 0.035 at A_N = 0, survival under Q equal to 1) | reproduced |
| deterministic and inverse kernels keep the true-martingale property; a W1 proportional kernel changes it when C - beta and C - eps h1 - beta differ in sign (Corollary 4.3) | all eight kernel cases classified as stated | reproduced |
| invariant laws GIG, inverse-Gamma, Gamma, none (Proposition 4.4, moments (45)) | closed form equals quadrature; long-run simulated moments within 2.9% | reproduced |

At C = beta and initial volatility 1 the direct average of `S_T` falls below 1 while the identity estimator gives exactly 1. The stock price is heavy-tailed in this regime, so the sample mean is a poor estimator; the identity estimator is the one used for the classification.

## Spectral Chebyshev-collocation pricing method (Section 5, Table 5)

The method is compared with closed-form transforms (Heston, signed Gaussian, 3/2) and a Richardson-extrapolated Crank-Nicolson solver (other four). Table 5 is computed on the calibrated parameters and contracts of the option-panel experiment (34 surfaces, 2,367 quotes). Files: `exp3_table5.csv`, `exp3_validation.csv` (fixed parameter grid), `exp3_diagnostics.csv`, `exp3_gaps.png`.

Largest implied-volatility gap in units of 1e-4 volatility points. The paper states at most 0.29 for six specifications and 10.87 for the 3/2 model.

| specification | reference | largest gap | paper | verdict |
|---|---|---|---|---|
| heston | closed form | 1.01e-06 | < 0.01 | reproduced |
| signed_gaussian | closed form | 0.0332 | 0.24 | reproduced |
| exp_ou | finite difference | 0.166 | 0.29 | reproduced |
| linear_logsv | finite difference | 0.0107 | 0.01 | reproduced |
| quad_logsv | finite difference | 0.00229 | 0.1 | reproduced |
| garch | finite difference | 0.0116 | < 0.01 | partially reproduced |
| three_halves | closed form | 94.8 | 10.87 | not reproduced |

The GARCH gap is 16% above its Table 5 entry and stays within the bound of 0.29e-4 that the paper states for the six specifications.

3/2 model: 28 of 34 fits are at the shape floor (paper: 32 of 38); the median of their largest gaps is 38.7e-4 (paper: 5.47e-4, not reproduced) and the largest gap away from the floor is 1.25e-4. The largest gap, 94.8e-4, exceeds the paper's 10.87e-4 and the 50e-4 tolerance. It comes from the half-width of the point set: Appendix C.3 gives the range 6-9, and the run takes |log(a/(c V_0))| + 2 clipped to that range. With one half-width for all fits (`exp3_three_halves_width.csv`) the largest gap is 197.7e-4, 68.0e-4, 23.5e-4 and 8.2e-4 at 6, 7, 8 and 9, so the upper end of the range meets the paper's bound. Table 5 above and the calibrations use the rule as run.

On the fixed parameter grid (`exp3_validation.csv`, not reported in the paper) 12 of 14 sets are within the 50e-4 tolerance. The exceptions are one exponential OU set and one 3/2 set at the shape floor.

Diagnostics (`exp3_diagnostics.csv`): `E(tau, y; 0) = E(tau, y; -1) = 1` and `|E| <= 1` on the strip hold for all parameter sets, including those without the martingale property (reproduced).

## Historical estimation by Gaussian-filter quasi-maximum likelihood (Section 7.3, Appendix D, Figure 3)

Seven specifications on the four samples of Table 14 (SPY for SPX, GLD, TLT, BTC). Files: `exp4_table14.csv` (every estimate next to the published one), `exp4_summary.csv`, `exp4_quantiles.csv`, `exp4_figure3_stationary.png`.

Table 14, verdicts per published estimate:

| asset | estimates | reproduced | partially | not reproduced | median abs. relative difference |
|---|---|---|---|---|---|
| SPX | 31 | 31 | 0 | 0 | 0.3% |
| GLD | 31 | 20 | 4 | 7 | 3.1% |
| TLT | 31 | 28 | 3 | 0 | 0.8% |
| BTC | 31 | 31 | 0 | 0 | 0.5% |

Estimates that are not reproduced within 10%:

| asset | specification | parameter | estimate | paper | verdict |
|---|---|---|---|---|---|
| GLD | heston | rho | 0.0307 | 0.013 | not reproduced |
| GLD | signed_gaussian | rho | 0.02455 | 0.007 | not reproduced |
| GLD | exp_ou | rho | 0.03161 | 0.016 | not reproduced |
| GLD | linear_logsv | rho | 0.03769 | 0.02371 | not reproduced |
| GLD | linear_logsv | beta | 0.03075 | 0.019 | not reproduced |
| GLD | quad_logsv | kappa1 | 1.513 | 1.22 | partially reproduced |
| GLD | quad_logsv | beta | 0.02408 | 0.012 | not reproduced |
| GLD | quad_logsv | rho | 0.03092 | 0.01579 | not reproduced |
| GLD | garch | rho | 0.04583 | 0.031 | partially reproduced |
| GLD | garch | kappa | 2.456 | 2.17 | partially reproduced |
| GLD | three_halves | rho | 0.04635 | 0.034 | partially reproduced |
| TLT | quad_logsv | kappa1 | 0.5652 | 0.5 | partially reproduced |
| TLT | quad_logsv | beta | 0.002223 | 0.002 | partially reproduced |
| TLT | quad_logsv | rho | 0.002844 | 0.002545 | partially reproduced |

| statement of the paper | paper | this replication | verdict |
|---|---|---|---|
| GLD and TLT return-volatility correlation within 0.04 of zero | all specifications | GLD up to 0.046; TLT near zero | not reproduced |
| SPX 99.9% quantile of sigma, quadratic LogSV | 50.6% | 49.9% | reproduced |
| same, GARCH at its moment bound | 80.2% | 79.7% | reproduced |
| same, 3/2 at the shape floor | 104.1% | 103.9% | reproduced |
| SPX 0.1% quantile under Heston | 1.1% | 1.05% | reproduced |
| SPX dates with beta < 0 and C_Q = 0 (quadratic LogSV) | 9 of 9 | 9 and 9 of 9 | reproduced |
| 3/2 shape floor binds on SPX dates | 9 of 9 | 9 of 9 | reproduced |
| SPX inverse-Gamma shape of the index map | 2.4 to 2.5 | 2.07 to 2.21 | not reproduced |
| SPX return-volatility correlation between -0.86 and -0.83 | all specifications | -0.859 to -0.830 | reproduced |
| GARCH moment bound binds | 19 of 38 fits | 19 of 34 fits | partially reproduced |
| index-map coefficient at the lower end | 163 of 266 fits | 154 of 238 fits | reproduced |

## Observed return-volatility dependence signs (Section 7.2, equation (58), Figure 1)

Files: `exp5_sign_counts.csv`, `exp5_band_coverage.csv`, `figure1_leverage.png`. Counts are over month-ends.

| asset | count | this replication | paper | verdict |
|---|---|---|---|---|
| SPX | months | 129 | 111 | partially reproduced |
| SPX | beta > 0 | 0 | 0 | reproduced |
| SPX | skew > 0 | 0 | 0 | reproduced |
| SPX | both | 0 | 0 | reproduced |
| SPX | both, band above zero | 0 | 0 | reproduced |
| GLD | months | 128 | 129 | reproduced |
| GLD | beta > 0 | 86 | 86 | reproduced |
| GLD | skew > 0 | 74 | 84 | partially reproduced |
| GLD | both | 62 | 69 | partially reproduced |
| GLD | both, band above zero | 47 | 54 | partially reproduced |
| TLT | months | 129 | 127 | reproduced |
| TLT | beta > 0 | 52 | 50 | reproduced |
| TLT | both | 18 | 26 | partially reproduced |
| TLT | both, band above zero | 7 | 8 | partially reproduced |
| BTC | months | 20 | 26 | partially reproduced |
| BTC | both | 5 | 7 | partially reproduced |
| BTC | both, band above zero | 5 | 7 | partially reproduced |
| GLD 2023-2025 | months | 36 | 36 | reproduced |
| GLD 2023-2025 | beta > 0 | 36 | 36 | reproduced |
| GLD 2023-2025 | both | 23 | 23 | reproduced |
| GLD 2023-2025 | both, band above zero | 23 | 23 | reproduced |

Share of days (percent) with the span-65 band above / below zero:

| asset | side | this replication | paper | verdict |
|---|---|---|---|---|
| SPX | above | 0.0 | 0.0 | reproduced |
| SPX | below | 100.0 | 100.0 | reproduced |
| GLD | above | 31.4 | 31.2 | reproduced |
| GLD | below | 20.8 | 21.3 | reproduced |
| TLT | above | 17.9 | 16.1 | partially reproduced |
| TLT | below | 21.6 | 24.0 | reproduced |
| BTC | above | 14.5 | 14.5 | reproduced |
| BTC | below | 43.0 | 42.9 | reproduced |

Figure 1 uses the full volatility-index histories and dates DVOL by the start of its daily candle. Sensitivity checks (same file): restricting VXTLT to the period from its launch gives 8.6% / 24.2% for TLT; closing bitcoin and DVOL at 08:00 UTC gives 8.7% / 45.5% for BTC.

The level beta is a slope of the volatility index on returns in decimal volatility per unit log return; it is not the coefficient beta of the martingale condition.

## Calibration to option surfaces (Section 7.4, equation (59), Tables 6-9)

34 of the paper's 38 surfaces (9 SPX, 9 GLD, 10 TLT, 6 BTC), 2,367 screened quotes, 238 fits. Files: `exp6_table6_examples.csv`, `exp6_table7_panel.csv`, `exp6_table8_quad_parameters.csv`, `exp6_table9_medians.csv`, `exp6_statistics.csv`, `exp6_rmse.png`.

### Table 6: example surfaces (RMSE in volatility points)

| surface | specification | RMSE | paper | rank | paper rank | quotes (paper) | verdict |
|---|---|---|---|---|---|---|---|
| SPX | heston | 0.873 | 0.869 | 5 | 5 | 84 (83) | reproduced |
| SPX | signed_gaussian | 0.609 | 0.606 | 2 | 2 | 84 (83) | reproduced |
| SPX | exp_ou | 0.638 | 0.641 | 3 | 3 | 84 (83) | reproduced |
| SPX | linear_logsv | 0.867 | 0.859 | 4 | 4 | 84 (83) | reproduced |
| SPX | quad_logsv | 0.446 | 0.451 | 1 | 1 | 84 (83) | reproduced |
| SPX | garch | 1.313 | 1.318 | 6 | 6 | 84 (83) | reproduced |
| SPX | three_halves | 1.429 | 1.452 | 7 | 7 | 84 (83) | reproduced |
| GLD | heston | 0.725 | 1.103 | 4 | 4 | 47 (56) | partially reproduced |
| GLD | signed_gaussian | 0.466 | 0.779 | 2 | 3 | 47 (56) | partially reproduced |
| GLD | exp_ou | 1.484 | 1.879 | 5 | 5 | 47 (56) | partially reproduced |
| GLD | linear_logsv | 1.505 | 1.950 | 6 | 6 | 47 (56) | partially reproduced |
| GLD | quad_logsv | 0.457 | 0.610 | 1 | 2 | 47 (56) | partially reproduced |
| GLD | garch | 1.532 | 2.021 | 7 | 7 | 47 (56) | partially reproduced |
| GLD | three_halves | 0.478 | 0.555 | 3 | 1 | 47 (56) | partially reproduced |
| TLT | heston | 1.464 | 1.490 | 5 | 5 | 76 (76) | reproduced |
| TLT | signed_gaussian | 1.214 | 1.235 | 3 | 3 | 76 (76) | reproduced |
| TLT | exp_ou | 1.413 | 1.431 | 4 | 4 | 76 (76) | reproduced |
| TLT | linear_logsv | 1.624 | 1.656 | 6 | 6 | 76 (76) | reproduced |
| TLT | quad_logsv | 0.795 | 0.793 | 2 | 2 | 76 (76) | reproduced |
| TLT | garch | 1.692 | 1.729 | 7 | 7 | 76 (76) | reproduced |
| TLT | three_halves | 0.789 | 0.783 | 1 | 1 | 76 (76) | reproduced |
| BTC | heston | 0.598 | 0.940 | 2 | 4 | 64 (62) | partially reproduced |
| BTC | signed_gaussian | 0.392 | 0.498 | 1 | 1 | 64 (62) | partially reproduced |
| BTC | exp_ou | 1.313 | 2.024 | 7 | 5 | 64 (62) | partially reproduced |
| BTC | linear_logsv | 1.277 | 2.031 | 5 | 6 | 64 (62) | partially reproduced |
| BTC | quad_logsv | 0.702 | 0.860 | 3 | 3 | 64 (62) | partially reproduced |
| BTC | garch | 1.293 | 2.033 | 6 | 7 | 64 (62) | partially reproduced |
| BTC | three_halves | 0.869 | 0.696 | 4 | 2 | 64 (62) | partially reproduced |

### Table 7: panel summary (mean and median RMSE over surfaces)

| specification | mean | paper | verdict | median | paper | verdict | first of seven (paper) | binding limits | paper |
|---|---|---|---|---|---|---|---|---|---|
| heston | 0.732 | 0.877 | partially reproduced | 0.622 | 0.857 | partially reproduced | 0 (0) | Feller 33 | Feller 36 |
| signed_gaussian | 0.497 | 0.615 | partially reproduced | 0.427 | 0.525 | partially reproduced | 16 (16) | level floor 18 | level floor 21 |
| exp_ou | 0.683 | 0.812 | partially reproduced | 0.524 | 0.568 | reproduced | 2 (2) | zero leverage 11, level floor 1 | zero leverage 14, level floor 3 |
| linear_logsv | 0.814 | 0.981 | partially reproduced | 0.747 | 0.863 | partially reproduced | 0 (0) | moment 33, zero leverage 11 | moment 36, zero leverage 13 |
| quad_logsv | 0.495 | 0.594 | partially reproduced | 0.397 | 0.462 | partially reproduced | 14 (15) | none | none |
| garch | 0.916 | 1.096 | partially reproduced | 0.837 | 0.952 | partially reproduced | 1 (1) | moment 33, zero leverage 11 | moment 36, zero leverage 14 |
| three_halves | 0.684 | 0.809 | partially reproduced | 0.586 | 0.658 | partially reproduced | 1 (4) | shape floor 28, correlation floor 9 | shape floor 32, correlation floor 4 |
| heston_no_feller | 0.470 | 0.563 | partially reproduced | 0.429 | 0.502 | partially reproduced | 8 (11) | vol-of-vol cap 2, level floor 1 | vol-of-vol cap 3, level floor 1 |

Counts over surfaces are out of 34 here and 38 in the paper; verdicts on counts compare shares of the panel.

First places and binding limits:

| specification | count | this replication (of 34) | paper (of 38) | verdict |
|---|---|---|---|---|
| heston | first of seven | 0 | 0 | reproduced |
| heston | Feller | 33 | 36 | reproduced |
| signed_gaussian | first of seven | 16 | 16 | partially reproduced |
| signed_gaussian | level floor | 18 | 21 | reproduced |
| exp_ou | first of seven | 2 | 2 | partially reproduced |
| exp_ou | zero leverage | 11 | 14 | partially reproduced |
| exp_ou | level floor | 1 | 3 | not reproduced |
| linear_logsv | first of seven | 0 | 0 | reproduced |
| linear_logsv | moment | 33 | 36 | reproduced |
| linear_logsv | zero leverage | 11 | 13 | reproduced |
| quad_logsv | first of seven | 14 | 15 | reproduced |
| garch | first of seven | 1 | 1 | partially reproduced |
| garch | moment | 33 | 36 | reproduced |
| garch | zero leverage | 11 | 14 | partially reproduced |
| three_halves | first of seven | 1 | 4 | not reproduced |
| three_halves | shape floor | 28 | 32 | reproduced |
| three_halves | correlation floor | 9 | 4 | not reproduced |
| heston_no_feller | first places | 8 | 11 | partially reproduced |
| heston_no_feller | vol-of-vol cap | 2 | 3 | partially reproduced |
| heston_no_feller | level floor | 1 | 1 | partially reproduced |

Lowest RMSE on each example surface, and relative RMSE (all 28 values are in `exp6_table6_examples.csv`):

| surface | lowest here | lowest in paper | verdict |
|---|---|---|---|
| SPX | quad_logsv | quad_logsv | reproduced |
| GLD | quad_logsv | three_halves | not reproduced |
| TLT | three_halves | three_halves | reproduced |
| BTC | signed_gaussian | signed_gaussian | reproduced |

Relative RMSE verdicts: 17 reproduced, 11 partially reproduced.


### Other statements of Section 7.4

| quantity | this replication | paper | verdict |
|---|---|---|---|
| heston feller binds | 33 | 36 | reproduced |
| linear logsv moment binds | 33 | 36 | reproduced |
| garch moment binds | 33 | 36 | reproduced |
| three halves shape floor binds | 28 | 32 | reproduced |
| feller cost median | 0.2235 | 0.301 | partially reproduced |
| feller cost max | 0.5905 | 1.22 | not reproduced |
| quad below heston | 31 | 36 | reproduced |
| quad below heston no feller | 17 | 20 | reproduced |
| quad below signed gaussian | 18 | 22 | reproduced |
| quad signed gaussian difference se | 0.0336 | 0.033 | reproduced |
| quad martingale margin min | 4.101 | 3.93 | reproduced |
| volvol ratio fitted to historical min | 0.9655 | 0.97 | reproduced |
| volvol ratio fitted to historical median | 2.791 | 2.79 | reproduced |
| volvol ratio fitted to historical max | 4.01 | 4.75 | partially reproduced |
| beta sign agrees with historical | 21 | 22 | reproduced |
| quad gaps above 0.1 | 6 | 7 | partially reproduced |
| quad gaps above 0.1 on btc | 5 | 7 | partially reproduced |
| quad gap max outside btc | 0.1271 | 0.061 | not reproduced |
| signed gaussian negative prob min pct | 23.34 | 28 | partially reproduced |
| signed gaussian negative prob max pct | 49.42 | 49 | reproduced |
| positive skew surfaces | 9 | 11 | partially reproduced |
| positive skew mean rmse exp ou | 1.165 | 1.34 | partially reproduced |
| positive skew mean rmse linear logsv | 1.273 | 1.46 | partially reproduced |
| positive skew mean rmse garch | 1.326 | 1.53 | partially reproduced |
| positive skew mean rmse best of other four | 0.5088 | 0.63 | partially reproduced |
| free speeds mean rmse | 0.3373 | 0.426 | partially reproduced |
| free speeds interior fits | 2 | 2 | reproduced |
| free speeds kappa2 at floor | 21 | 24 | reproduced |
| free speeds kappa2 at martingale bound | 7 | 9 | partially reproduced |
| spx example feller share of gap pct | 59.46 | 60 | reproduced |

### Table 8: quadratic LogSV parameters on the example surfaces (this replication / paper)

| surface | sigma0 | theta | kappa1 | kappa2 | beta | eps | sigma_inf |
|---|---|---|---|---|---|---|---|
| SPX | 0.094 / 0.095 | 0.207 / 0.205 | 4.053 / 4.200 | 15.937 / 15.090 | -2.519 / -2.507 | 3.081 / 3.072 | 0.214 / 0.215 |
| GLD | 0.148 / 0.152 | 0.090 / 0.079 | 1.513 / 1.220 | 20.972 / 20.980 | 1.032 / 1.229 | 2.078 / 2.443 | 0.087 / 0.074 |
| TLT | 0.185 / 0.184 | 0.026 / 0.026 | 0.565 / 0.500 | 15.259 / 16.140 | 0.723 / 0.755 | 2.636 / 2.686 | 0.029 / 0.028 |
| BTC | 0.598 / 0.764 | 0.654 / 0.596 | 2.920 / 2.990 | 4.503 / 4.510 | 0.402 / 0.567 | 2.155 / 1.132 | 0.653 / 0.598 |

Table 8 verdicts: 19 reproduced, 8 partially reproduced, 1 not reproduced. The not-reproduced entries are: BTC eps.

### Table 9: median fitted parameters by asset

Verdicts over the seven specifications; all values are in `exp6_table9_medians.csv`. A correlation the paper rounds to two decimals near zero is reproduced when it agrees within that rounding.

| asset | median | reproduced | partially | not reproduced |
|---|---|---|---|---|
| SPX | sigma0 (%) | 7 | 0 | 0 |
| SPX | sigma inf (%) | 7 | 0 | 0 |
| SPX | rho | 7 | 0 | 0 |
| SPX | volvol | 6 | 1 | 0 |
| GLD | sigma0 (%) | 7 | 0 | 0 |
| GLD | sigma inf (%) | 7 | 0 | 0 |
| GLD | rho | 4 | 3 | 0 |
| GLD | volvol | 7 | 0 | 0 |
| TLT | sigma0 (%) | 7 | 0 | 0 |
| TLT | sigma inf (%) | 7 | 0 | 0 |
| TLT | rho | 0 | 7 | 0 |
| TLT | volvol | 7 | 0 | 0 |
| BTC | sigma0 (%) | 7 | 0 | 0 |
| BTC | sigma inf (%) | 7 | 0 | 0 |
| BTC | rho | 0 | 0 | 7 |
| BTC | volvol | 3 | 4 | 0 |

| statement of the paper | this replication | verdict |
|---|---|---|
| median SPX correlation between -0.98 and -0.63 | -0.98 to -0.67 | reproduced |
| median GLD correlation within 0.1 of zero | largest magnitude 0.04 | reproduced |
| median TLT correlation within 0.1 of zero | largest magnitude 0.11 | not reproduced |
| median BTC correlation within 0.1 of zero | largest magnitude 0.33 | not reproduced |

## Conditional Monte Carlo validation (Section 7.5, Appendix E, Table 10)

All 238 calibrations repriced on 2,367 contracts (16,569 comparisons) with 32,768 antithetic pairs. Files: `exp7_table10.csv`, `exp7_ranking.csv`, `exp7_refinement.csv`, `exp7_price_gap.png`.

Price RMSE and root-mean-square standard error in basis points of the forward; implied-volatility gap RMSE in volatility points (paper: 0.070-0.088).

| specification | price RMSE (paper) | verdict | RMS s.e. (paper) | verdict | > 3 s.e. (paper) | verdict | IV gap | verdict |
|---|---|---|---|---|---|---|---|---|
| heston | 0.840 (0.619) | partially reproduced | 0.795 (0.915) | partially reproduced | 21 (0) | not reproduced | 0.069 | not reproduced |
| signed_gaussian | 0.666 (0.621) | reproduced | 0.906 (1.128) | partially reproduced | 0 (0) | reproduced | 0.057 | not reproduced |
| exp_ou | 0.728 (0.639) | partially reproduced | 0.832 (1.031) | partially reproduced | 34 (0) | not reproduced | 0.067 | not reproduced |
| linear_logsv | 0.680 (0.687) | reproduced | 0.865 (0.960) | reproduced | 18 (0) | not reproduced | 0.054 | not reproduced |
| quad_logsv | 0.632 (0.671) | reproduced | 0.790 (0.982) | partially reproduced | 0 (0) | reproduced | 0.059 | not reproduced |
| garch | 1.310 (0.789) | not reproduced | 0.940 (1.087) | partially reproduced | 15 (56) | not reproduced | 0.104 | not reproduced |
| three_halves | 1.240 (0.762) | not reproduced | 0.989 (1.033) | reproduced | 32 (38) | partially reproduced | 0.138 | not reproduced |

| statement of the paper | paper | this replication | verdict |
|---|---|---|---|
| same best specification with both methods | 38 of 38 surfaces | 30 of 34 | not reproduced |
| price RMSE below the RMS standard error for every specification | 7 of 7 | 4 of 7 | not reproduced |
| mean RMSE against market within 0.01 points of the spectral value | all | largest difference 0.0090 | reproduced |
| quadratic LogSV lowest mean RMSE, signed Gaussian second | both methods | both methods | reproduced |
| quadratic LogSV first among the positive-state specifications | 24 spectral, 23 MC of 38 | 23 and 23 of 34 | reproduced |
| quadratic LogSV beats Heston under the Feller condition | 36 spectral, 35 MC of 38 | 31 and 31 of 34 | reproduced |

Repeated runs with four times as many time steps on the specification-surface groups with the largest numbers of differences above three standard errors:

| specification | asset | seed | contracts | > 3 s.e. base | > 3 s.e. refined | price RMSE base | refined |
|---|---|---|---|---|---|---|---|
| three_halves | BTC | 20260715 | 82 | 28 | 0 | 0.875 | 0.179 |
| linear_logsv | GLD | 20260715 | 59 | 18 | 13 | 0.345 | 0.171 |
| garch | SPX | 20260715 | 90 | 15 | 16 | 5.333 | 2.869 |
| heston | SPX | 20260715 | 84 | 21 | 0 | 2.099 | 1.145 |
| exp_ou | TLT | 20260715 | 83 | 34 | 0 | 0.363 | 0.056 |
| three_halves | TLT | 20260715 | 152 | 4 | 0 | 0.071 | 0.077 |
| three_halves | BTC | 20260716 | 82 | 28 | 0 | 0.875 | 0.245 |
| linear_logsv | GLD | 20260716 | 59 | 18 | 1 | 0.345 | 0.309 |
| garch | SPX | 20260716 | 90 | 15 | 0 | 5.333 | 1.800 |
| heston | SPX | 20260716 | 84 | 21 | 0 | 2.099 | 1.271 |
| exp_ou | TLT | 20260716 | 83 | 34 | 0 | 0.363 | 0.045 |
| three_halves | TLT | 20260716 | 152 | 4 | 0 | 0.071 | 0.089 |

The differences above three standard errors fall from 120 to 29 with the original seed and 1 with the second seed on these groups, and price RMSE falls in every group except TLT 3/2, so most of the excess comes from time discretisation. The paper's statement that every difference is within three standard errors after refinement is not reproduced.

## Deviations from the paper

Data

- Volatility indices: the paper uses Bloomberg closes of VIX, GVZ and VXTLT; here the Cboe series `^VIX`, `^GVZ`, `^VXTLT` from Yahoo Finance.
- Reference assets: SPY stands in for the S&P 500 index. Daily bars of SPY, GLD and TLT come from the QuantX Dataloader, which serves these series from its Yahoo Finance source; intraday bars and BTC come from its Massive source.
- Realised variance: the paper uses the five-minute realised volatility of the Chicago Booth Risk Lab, whose site did not serve automated requests. It is replaced by the sum of squared five-minute returns over the regular session, from Massive bars. Sessions without enough bars have no realised-variance measurement (110 of 5,739 SPY sessions, none for GLD and TLT).
- SPX, GLD and TLT options: Massive quotes at 15:45 New York time instead of ThetaData end-of-day chains. SPX uses SPXW contracts. Forwards come from put-call parity and discount factors from the last US Treasury par curve.
- BTC options: the free first-of-month Deribit files of Tardis at 08:00 UTC, so BTC surfaces are dated on the first day of the month after each quarter end (2024-03-01 for 4 March 2024).
- Panel: 34 of 38 surfaces. The BTC surfaces of 2023-10-01, 2023-12-01 (for 29 November 2023), 2024-01-01 and 2024-04-01 are missing because the download quota of the free files was exhausted. The panel therefore has 2,367 quotes (paper: 2,650), and the historical counts of Section 7.3 are over 34 surface dates.
- Screened quote counts differ on the example surfaces, most on GLD (47 against 56); the GLD and BTC RMSE levels are lower than published. The cause was not identified; quote source, snapshot time and date conventions differ.
- Leverage signs (Section 7.2): option implied volatilities before 7 March 2022 use daily closing prices because quotes are not available earlier; BTC months without a quote file use trades of the preceding 24 hours. All month-ends of 2016-2026 are counted (129 for SPX against 111 published).

Choices the paper leaves open

- Monte Carlo parameter sets, sample sizes, step counts and seeds of the martingale experiment (`src/config.py`).
- The fixed parameter grid of the pricing validation. The Heston vol-of-vol, half-widths of the point sets and band rule follow the ranges of Appendix C, with the quadratic LogSV half-width rule taken from the authors' code.
- The rule that selects the 3/2 half-width within 6-9: it covers the level a/c plus a margin of 2, a suggestion of the authors' package (which uses at least 8 for stand-alone pricing).
- Newey-West weights under exponential decay, tie-breaking of expiries and strikes, and the minimum window of the trailing regression.
- Starting points, bounds and optimiser settings of the historical filter follow the authors' code.
- Calibration: the paper does not name the optimiser. A bounded least-squares search at collocation degree 40 with 16 quadrature points per panel is followed by polishing at the final degree (88, or 98 for 3/2) and 44 points.
- The 3/2 vol-of-vol cap is 12 divided by the historical level, as in the authors' code.

Gaps to the published results

- GLD historical correlations are about 0.01-0.02 above the published values, and two exceed the 0.04 bound. The cause was not identified.
- The SPX inverse-Gamma shape of the index map is 2.07-2.21 against 2.4-2.5. The cause was not identified.
- The 3/2 pricing gap at the shape floor is larger than published because of the half-width of the point set within the range of Appendix C.3 (at most 8.2e-4 at half-width 9, `exp3_three_halves_width.csv`).
- TLT has fewer month-ends with both signs positive than published (18 against 26), and BTC has fewer month-ends with a level beta and four eligible skews (20 against 26). The cause was not identified.
- The largest cost of the Feller condition (0.59 against 1.22 points), the largest quadratic LogSV gap outside BTC (0.127 against 0.061) and the BTC value of eps in Table 8 differ materially. The cause was not identified.
- The median fitted BTC correlations are -0.15 to -0.33, against within 0.1 of zero in the paper. This replication has 6 BTC surfaces against 10, and the four missing ones are dated October 2023 to April 2024; whether they account for the difference was not tested.
- Implied-volatility gaps between the two pricing methods fall outside the published range of 0.070-0.088 points for most specifications: below it for five, above it for GARCH and 3/2. The cause was not identified.
- The 3/2 model is first on fewer surfaces than published (1 against 4) and has more fits at the correlation floor (9 against 4); on the GLD example quadratic LogSV rather than 3/2 has the lowest RMSE. The cause was not identified.
- Conditional Monte Carlo differences above three standard errors are more numerous than published for several specifications, and the price RMSE of GARCH (1.31 against 0.79 basis points) and 3/2 (1.24 against 0.76) differs materially; refinement of the time step removes most of the excess differences (see above).
- The median fitted TLT correlation of GARCH is -0.11, just outside the published 0.1 bound, and one exponential OU fit ends at the level floor against three published. The cause was not identified.

## Not reproduced

- The four BTC surfaces listed above, and therefore the panel totals of Tables 7, 9 and 10 over 38 surfaces and 266 fits.
- Exact statements that did not hold: the same best specification on every surface with both pricing methods, and all Monte Carlo differences within three standard errors after refinement.
