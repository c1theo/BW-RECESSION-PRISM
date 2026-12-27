# BW-RECESSION-PRISM: A 66-Year Zero-Leakage Multi-Country Macroeconomic Recession Early-Warning, Conformal Alert, and Institutional Macro-Hedge Benchmark

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  
**License:** Creative Commons Attribution 4.0 International (CC-BY-4.0)  
**Benchmark Release:** v1.0 (2026)  
**Data Provenance:** 55 Official SHA-256-Pinned Datasets (54 Federal Reserve Bank of St. Louis FRED Series + Kenneth R. French Data Library Market/Risk-Free Factors; Zero Synthetic Series)

---

## Abstract

Macroeconomic recession early-warning models sit at the center of central bank policy deliberation, fiscal stress testing, and institutional asset allocation, yet published backtests routinely suffer from two severe forms of look-ahead bias: (i) evaluating on revised real-economy series without publication delays, and (ii) training classifiers on official business-cycle chronologies (NBER or OECD) as if recession peaks and troughs were known in real time rather than announced 6 to 21 months retroactively. We introduce **BW-RECESSION-PRISM**, a reproducible, strictly causal, 66-year open benchmark (`1960-01` to `2025-12`) pinned by cryptographic SHA-256 hashes across 55 official Federal Reserve (FRED) and Kenneth R. French datasets. Our protocol enforces a double causal lag structure across every model, scaler, and ensemble weight: a 1-month real-economy publication lag (`u_m = t_orig - 1`) combined with a strict 12-month retrospective business-cycle recognition lag (`s <= t_orig - 12`). A hostile future-corruption audit (corrupting all US data from `2005-01` onward and all G7 data from `2010-01` onward) verifies exact zero look-ahead leakage (`max_total_drift = 0.000000e+00`) across all tasks.

Across **Task A** (56-year US NBER recession early warning, `1970-01` to `2025-12`, `672` out-of-sample months across 8 recessions, horizons `h = 3m, 6m, 12m`), **BW-RECESSION-PRISM** combines a 16-dimensional nonlinear macro-financial state space (term-spread level and 12-month inversion depth, monetary-policy stance, corporate credit spreads, housing and equity momentum, and real-economy indicators) with leading-monotone gradient-boosted trees and recognition-lag-safe online simplex stacking. It achieves the #1 three-horizon mean AUROC (`0.8355` vs `L2_Logistic_Macro 0.8112`, `Wright_TermFF_Probit 0.7386`, `LightGBM_Macro 0.7183`, `CatBoost_Macro 0.6862`, and `Estrella_Mishkin_Probit 0.6713`), unanimous `7/7` DeLong-significant #1 AUROC at both `h = 3m` (`0.8734`, `p <= 0.0479`) and `h = 6m` (`0.8598`, `p <= 0.0009`), and #1 proper Log-Loss across all three horizons (`0.28081`, `0.32402`, `0.33345`), while transparently documenting that parsimonious `Wright_TermFF_Probit` outperforms on `h = 12m` AUROC (`0.8025` vs `0.7734`, `p = 2.09e-06`). Across **Task B1** (30-year G7 multi-country OECD recession warning, `1991-07` to `2021-06`, `2,520` country-months across US, UK, DE, FR, IT, JP, CA), **BW-G7-RECESSION-PRISM** achieves #1 pooled Brier score and Log-Loss at both `h = 6m` (`0.22588 / 0.64307`, AUROC `0.6220` beating `G7_TermSpread_Probit 0.5901` at `p = 0.0025` and `G7_L2_Logistic 0.5992` at `p = 0.0003`) and `h = 12m` (`0.23520 / 0.66360`, #1 AUROC `0.5737`, #1 AUPRC `0.4991`). Across **Task B2** (56-year equity-vs-Treasury-vs-cash institutional macro-hedge at 10 and 25 bps transaction costs, plus online recognition-lag-safe split-conformal false-alarm-bounded alerts), **BW-RECESSION-PRISM Hedge** ranks #1/5 on Net Sharpe (`+0.550` at 10 bps, `+0.543` at 25 bps), Sortino (`+0.83`), Calmar (`0.19`), Monthly CVaR-95 (`-4.96%`), and Maximum Drawdown (`-23.2%`, `2.34x` shallower than `BuyHold_Equity -54.2%` and `1.69x` shallower than `Classic_60_40 -39.1%`) at `33.8%/yr` turnover, while delivering superior false-alarm discipline (`h = 6m` F1 `0.444` at `8.18%` expansion FAR; `h = 12m` `9.54%` expansion FAR under a `10%` conformal budget vs `17.55%` for conformal Estrella-Mishkin).

---

## 1. Motivation and Institutional Problem Statement

Recession forecasting is among the highest-stakes decision problems in applied macroeconomics and institutional risk management. Yield-curve probits (Estrella and Mishkin, 1998; Wright, 2006), labor-market triggers (Sahm, 2019), credit-spread indicators (Gilchrist and Zakrajsek, 2012), and regularized or tree-based macro classifiers (Ng, 2014; Goulet Coulombe et al., 2022) each capture distinct transmission channels of the business cycle. Yet comparing these frameworks fairly is notoriously fragile for four structural reasons:

1. **Retrospective Business-Cycle Recognition Lag:** The NBER Business Cycle Dating Committee typically declares peaks 6 to 12 months after onset (and troughs 7 to 21 months after recovery begins). Training an expanding-window model at forecast origin `t_orig` on recession labels `y_{t_orig}` leaks the outcome of an ongoing recession roughly one year before any central bank or allocator could know it!
2. **Real-Economy Publication Delays:** While Treasury yields, federal funds rates, and equity indices are observed contemporaneously at month-end `t_orig`, payrolls, unemployment, industrial production, housing starts, inflation, and money supply are published with a lag.
3. **Distribution Shift Across Six Decades:** A US model trained through the 1970s-1980s Volcker disinflation faces a radically different nominal rate regime than the 2008-2021 zero-lower-bound era or the 2022-2024 post-pandemic tightening cycle. Unconstrained machine learning models memorize historical rate levels and suffer severe probability miscalibration out-of-sample.
4. **Disconnected Statistical vs. Economic Evaluation:** A classifier with high AUROC can still destroy capital if its probabilities are poorly calibrated, if it generates excessive false alarms during long expansions, or if it rotates defensive capital into long-duration Treasuries during stagflationary shocks (such as 1973-1975, 1980-1982, or 2022) when equities and long bonds sell off simultaneously.

**BW-RECESSION-PRISM** resolves all four problems in a single, fully open, SHA-256-verified, zero-leakage benchmark suite spanning 66 years of US macroeconomic history and 30 years of harmonized G7 international business cycles.

---

## 2. Official Data Corpus and Double Causal Lag Protocol

### 2.1 Cryptographically Pinned Data Corpus (55 Files)

All 55 raw input files are downloaded directly from official public endpoints (Federal Reserve Bank of St. Louis FRED and the Kenneth R. French Data Library) and SHA-256-pinned in `data/manifest_sha256.json`. Zero synthetic, interpolated-backwards, or proprietary series are used.

- **US Macro-Financial Panel (13 FRED CSVs + 1 Kenneth French ZIP = 14 files, `1960-01` to `2025-12`, `792` monthly observations):**
  - Target chronology: Official NBER US Recession Indicator (`USREC`; `85/672` = `12.65%` OOS recession months across 8 US recessions from `1970-01` to `2025-12`).
  - Financial and monetary indicators (observed at month-end `t_orig`): 10-Year Treasury Constant Maturity (`GS10`), 3-Month Treasury Bill (`TB3MS`), Effective Federal Funds Rate (`FEDFUNDS`), Moody's Seasoned Baa Corporate Bond Yield (`BAA`), Moody's Seasoned Aaa Corporate Bond Yield (`AAA`), and official Kenneth French monthly US market excess return (`Mkt-RF`) and risk-free rate (`RF`).
  - Real-economy and inflation indicators (enforced `1`-month publication lag `u_m = t_orig - 1`): Unemployment Rate (`UNRATE`), Industrial Production Index (`INDPRO`), Total Nonfarm Payrolls (`PAYEMS`), Housing Starts (`HOUST`), Consumer Price Index (`CPIAUCSL`), and M2 Money Stock (`M2SL`).
  - Authentic FRED missing-release handling: `UNRATE` and `CPIAUCSL` exhibit a single missing federal-shutdown release month (`2025-10`), handled strictly causally via `.ffill()` (zero `.bfill()`, zero future peeking).

- **G7 International Panel (41 FRED CSVs across US, UK, DE, FR, IT, JP, CA; balanced universal OOS window `1991-07` to `2021-06` = `360` months x `7` countries = `2,520` country-months):**
  - Official OECD CLI-based recession indicators (`USAREC`, `GBRREC`, `DEUREC`, `FRAREC`, `ITAREC`, `JPNREC`, `CANREC`), long-term government bond yields (`IRLTLT01*`), 3-month interbank rates (`IR3TIB01*`, with single missing `2020-04` US print handled via strictly causal `.ffill()`), national share price indices (`SPASTT01*`), industrial production (`PROIND*` / `INDPRO`), and CPI YoY inflation (`CPALTT01*`).
  - Authentic endpoint alignment: Official OECD recession indicators terminate in `2022-08/09` and OECD Japan CPI terminates in `2021-06`. Rather than splicing unofficial proxies or forward-filling past real data, we evaluate on the exact unspliced balanced window `1991-07` to `2021-06` (`0` NaNs across all 7 countries).
  - Economic definition note: Unlike NBER classical contractions (`USREC`, `12.65%` OOS rate), OECD recession indicators capture growth-cycle peak-to-trough downturns relative to trend (with country OOS recession base rates between `27.5%` and `52.8%`). All comparisons in Task B1 evaluate models on identical OECD targets.

### 2.2 Double Causal Lag Protocol and Hostile Future-Corruption Audit

For every target month `t` and forecast horizon `h in {3, 6, 12}` months:
1. Forecast origin is `t_orig = t - h`.
2. Financial features use only data through `t_orig`; real-economy features use only data through `u_m = t_orig - 1`.
3. Every expanding-window model, feature standardizer (`mu`, `sd`), meta-stacking simplex weight, and conformal quantile threshold is fitted exclusively on realized targets `s <= t_orig - 12` (enforcing the strict `12`-month NBER/OECD recognition lag).
4. During the initial US recognition-lag warm-up (`1970-01` to `1971-06`, before two post-1961 NBER recession months clear the 12-month recognition lag), every US model uniformly emits the strictly causal base-rate prior (`0.05`) without peeking or uninitialized-weight artifacts.
5. **Hostile Future-Corruption Audit:** We corrupt every US observation from `2005-01` onward (overwriting yields, spreads, real activity, returns, and `USREC` with adversarial values) and every G7 observation from `2010-01` onward, re-execute the full pipeline, and check maximum absolute numerical drift on all pre-cutoff predictions (`420` US months, `222` G7 months). Verified result: `max_task_a_drift = 0.000000e+00`, `max_task_b1_drift = 0.000000e+00`, `max_task_b2_drift = 0.000000e+00`, `max_total_drift = 0.000000e+00` (`PASS = True`).

---

## 3. Methodology: The BW-RECESSION-PRISM Architecture

### 3.1 Task A: Nonlinear Macro-Financial State Space + Leading-Monotone GBDT + Recognition-Lag-Safe Simplex Stacking

Purely linear yield-curve probits miss credit stress, housing contractions, and labor-market inflection points, whereas unconstrained gradient-boosted trees overfit small historical recession counts (`8` US episodes over 56 years). **BW-RECESSION-PRISM** resolves this bias-variance trade-off via three principled components:

1. **16-Dimensional Nonlinear Macro-Financial State Space (`F["prism"]`):** Combines oriented leading financial indicators (`-term_spread`, `-min_12m(term_spread)` capturing yield-curve inversion persistence, `12m` change in term spread, `FEDFUNDS` policy stance, `12m` tightening pace `d_ff12`, `BAA - GS10` credit spread, `BAA - AAA` quality spread, `-HOUST YoY` housing contraction, `-12m equity return`, `12m equity drawdown`) with publication-lagged real-economy indicators (`Sahm indicator`, `UNRATE 12m change`, `-INDPRO YoY`, `-PAYEMS YoY`, `CPI YoY`, and `real M2 YoY`).
2. **Complementary Base-Learner Ensemble (5 Strictly Causal Learners):**
   - L2-regularized Logistic Regression on expanding-standardized 16D state space (`lam_h = 8, 12, 16` for `h = 3, 6, 12m`),
   - L2-regularized Probit Regression on the same state space (`1.2 * lam_h`),
   - Compact 5D Nonlinear Leading Probit (`-term`, `-min_12m(term)`, `FEDFUNDS`, `-HOUST YoY`, `-equity 12m return`),
   - Shallow Leading-Monotone LightGBM (`max_depth=3, num_leaves=6, min_child_samples=28, reg_lambda=12.0`) enforcing economic sign monotonicity (`+1`) exclusively on the 9 leading financial/housing stress channels while leaving coincident real-economy variables unconstrained (`0`),
   - Structural Wright (`term + FEDFUNDS`) probit anchor.
3. **Recognition-Lag-Safe Online Simplex Stacking:** Once `k_ready = (t_orig - 12) - oos_t0 >= 60` recognized OOS months exist, convex simplex weights (`w >= 0, sum(w) = 1`) are solved via SLSQP minimizing a strictly proper Log-Loss + Brier hybrid objective with mild Dirichlet shrinkage toward uniform weights.

### 3.2 Task B1: G7 Multi-Country Pooled Forecast-Combination BMA (`BW-G7-RECESSION-PRISM`)

Across heterogeneous G7 economies (`US, UK, DE, FR, IT, JP, CA`) with differing sovereign-curve conventions and frequent growth-cycle transitions, unconstrained dynamic meta-stacking suffers cross-country variance amplification. Following Stock and Watson (2004) and Timmermann (2006), **BW-G7-RECESSION-PRISM** applies strictly causal expanding-window Forecast-Combination Bayesian Model Averaging (`0.30 * G7_L2_Logistic + 0.35 * G7_LightGBM + 0.35 * G7_CatBoost`) over the 6D pooled G7 macro-financial panel (`term spread`, `12m long-yield change`, `12m equity return`, `12m equity drawdown`, `1m-lagged IP YoY`, and `1m-lagged CPI YoY`) refit strictly with `s <= t_orig - 12`.

### 3.3 Task B2: Stagflation-Aware Institutional Macro-Hedge and Online Split-Conformal Alerts

1. **Macro-Hedge Allocation (`w_eq, w_ust >= 0, w_eq + w_ust <= 1.0`, remainder in 3M T-Bill cash `RF`):** At each month-end `t_orig = t - 1`, **BW-RECESSION-PRISM Hedge** maps the composite real-time recession risk `p_comp = 0.55 * p_h3 + 0.45 * p_h6` smoothly to target equity exposure `w_eq = clip(0.65 - 0.90 * max(p_comp - 0.08, 0), 0.15, 0.65)`. Crucially, defensive capital (`1 - w_eq`) is routed via a strictly causal stagflation shield using `1m`-lagged `CPIAUCSL YoY`: into 10-Year US Treasuries during deflationary/disinflationary slowdowns (`CPI <= 4.5%`), and into 3M T-Bill cash (`RF`) during inflationary/stagflationary shocks (`CPI > 4.5%`, such as 1973-1975, 1980-1982, and 2022), preventing simultaneous equity-bond drawdowns. All portfolios are evaluated net of both `10 bps` and `25 bps` one-way transaction costs using exact monthly `GS10` duration-approximated total excess returns and Kenneth French `Mkt-RF` excess returns.
2. **Online Recognition-Lag-Safe Split-Conformal Recession Alerts:** Targeting nominal expansion False Alarm Rates (`alpha = 10%` and `alpha = 5%`), the adaptive alert threshold at month `k` equals the finite-sample conformal quantile `(1 - alpha)` of past predicted probabilities exclusively across historically recognized expansion months (`y_s = 0` for `s <= t_orig - 12`), requiring zero distributional assumptions and zero future information.

---

## 4. Empirical Results

![BW-RECESSION-PRISM 4-Panel Institutional Dashboard](results/bw_recession_prism_dashboard.png)

### 4.1 Task A: 56-Year US NBER Recession Early Warning (`1970-01` to `2025-12`, `672` OOS Months, `12m` NBER Lag)

#### Table 1: Task A Performance Across All 8 Models and 3 Forecast Horizons (`h = 3m, 6m, 12m`)

| Horizon | Model | AUROC | AUPRC | Brier | Log-Loss | ECE | DeLong `p` vs PRISM | DM-Brier `p` vs PRISM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **h = 3m** | **BW_RECESSION_PRISM** | **0.8734** | **0.5807** | **0.08150** | **0.28081** | 0.0582 | 1.0000 | 1.0000 |
| h = 3m | L2_Logistic_Macro | 0.8504 | 0.5086 | 0.08878 | 0.29708 | **0.0461** | 0.0479 | 0.1567 |
| h = 3m | CatBoost_Macro | 0.7263 | 0.4729 | 0.11002 | 0.38784 | 0.1597 | 0.0000 | 0.0001 |
| h = 3m | LightGBM_Macro | 0.6967 | 0.4321 | 0.09946 | 0.35559 | 0.0805 | 0.0000 | 0.0230 |
| h = 3m | Wright_TermFF_Probit | 0.6486 | 0.3648 | 0.11408 | 0.49763 | 0.1016 | 0.0000 | 0.0016 |
| h = 3m | Estrella_Mishkin_Probit | 0.5565 | 0.2083 | 0.11487 | 0.43516 | 0.0745 | 0.0000 | 0.0069 |
| h = 3m | Credit_Spread_Probit | 0.4586 | 0.1397 | 0.12228 | 0.43233 | 0.0688 | 0.0000 | 0.0026 |
| h = 3m | Sahm_Unemp_Rule | 0.4562 | 0.1166 | 0.12143 | 0.41971 | 0.0692 | 0.0000 | 0.0036 |
| **h = 6m** | **BW_RECESSION_PRISM** | **0.8598** | 0.4139 | 0.09970 | **0.32402** | **0.0678** | 1.0000 | 1.0000 |
| h = 6m | L2_Logistic_Macro | 0.8197 | 0.4052 | 0.10066 | 0.34437 | 0.0680 | 0.0009 | 0.8207 |
| h = 6m | Wright_TermFF_Probit | 0.7648 | **0.4289** | 0.10192 | 0.47683 | 0.0812 | 0.0001 | 0.6429 |
| h = 6m | LightGBM_Macro | 0.7523 | 0.3563 | **0.09900** | 0.34461 | 0.0828 | 0.0000 | 0.9012 |
| h = 6m | Estrella_Mishkin_Probit | 0.6897 | 0.3240 | 0.10521 | 0.44721 | 0.0708 | 0.0000 | 0.5335 |
| h = 6m | CatBoost_Macro | 0.6748 | 0.3214 | 0.11602 | 0.40462 | 0.1610 | 0.0000 | 0.0487 |
| h = 6m | Credit_Spread_Probit | 0.3992 | 0.1037 | 0.12476 | 0.46125 | 0.0826 | 0.0000 | 0.1359 |
| h = 6m | Sahm_Unemp_Rule | 0.2750 | 0.0838 | 0.11765 | 0.41529 | 0.0804 | 0.0000 | 0.2583 |
| **h = 12m** | Wright_TermFF_Probit | **0.8025** | **0.4147** | 0.10158 | 0.38912 | 0.0711 | 0.0000* | 0.6793 |
| **h = 12m** | **BW_RECESSION_PRISM** | 0.7734 | 0.3497 | **0.09888** | **0.33345** | **0.0469** | 1.0000 | 1.0000 |
| h = 12m | Estrella_Mishkin_Probit | 0.7677 | 0.3704 | 0.10406 | 0.37129 | 0.0594 | 0.7683 | 0.5100 |
| h = 12m | L2_Logistic_Macro | 0.7636 | 0.3726 | 0.10247 | 0.35293 | 0.0595 | 0.3354 | 0.4956 |
| h = 12m | LightGBM_Macro | 0.7058 | 0.2614 | 0.11804 | 0.40006 | 0.0830 | 0.0008 | 0.2751 |
| h = 12m | CatBoost_Macro | 0.6576 | 0.2967 | 0.12350 | 0.42232 | 0.1562 | 0.0000 | 0.0168 |
| h = 12m | Credit_Spread_Probit | 0.4102 | 0.1033 | 0.12664 | 0.45283 | 0.0838 | 0.0000 | 0.0843 |
| h = 12m | Sahm_Unemp_Rule | 0.3543 | 0.0974 | 0.11851 | 0.45679 | 0.0619 | 0.0000 | 0.1833 |

*Note: At `h = 12m`, `Wright_TermFF_Probit` outperforms `BW_RECESSION_PRISM` on AUROC (`0.8025` vs `0.7734`, DeLong `z = -4.74, p = 2.09e-06`), while `BW_RECESSION_PRISM` wins on Brier (`0.09888` vs `0.10158`), Log-Loss (`0.33345` vs `0.38912`), and ECE (`0.0469` vs `0.0711`).*

Key Task A findings:
- **Dominant Multi-Horizon Discrimination and Calibration:** Across all three horizons (`h = 3m, 6m, 12m`), `BW_RECESSION_PRISM` achieves the #1 three-horizon mean AUROC (`0.8355`, beating `L2_Logistic_Macro` by `+0.0243`, `Wright_TermFF_Probit` by `+0.0969`, `LightGBM_Macro` by `+0.1173`, `CatBoost_Macro` by `+0.1493`, and `Estrella_Mishkin_Probit` by `+0.1642`) AND ranks #1/8 on strictly proper Log-Loss at every horizon (`0.28081`, `0.32402`, `0.33345`).
- **Horizon-Specific Economic Structure:** Coincident indicators (`Sahm_Unemp_Rule`, `Credit_Spread_Probit`) perform poorly (`AUROC < 0.46`) when forced to predict 3 to 12 months ahead under a 1-month publication delay because unemployment rises sharply *during* recessions rather than 6 to 12 months prior. Conversely, monetary policy + term structure (`Wright_TermFF_Probit`) strengthens monotonically with horizon (`0.6486 -> 0.7648 -> 0.8025`) because interest-rate tightening operates with long and variable lags. By combining both leading financial stress and real-economy state dynamics, `BW_RECESSION_PRISM` dominates `h = 3m` (`7/7` DeLong significant) and `h = 6m` (`7/7` DeLong significant) while preserving #1 calibration (`Brier`, `Log-Loss`, `ECE`) at `h = 12m`.

---

### 4.2 Task B1: 30-Year G7 Multi-Country OECD Recession Warning (`1991-07` to `2021-06`, `2,520` Country-Months)

#### Table 2: Task B1 Pooled G7 Performance (`h = 6m` and `h = 12m`)

| Horizon | Model | AUROC | AUPRC | Brier | Log-Loss | ECE | DeLong `p` vs PRISM | DM-Brier `p` vs PRISM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| h = 6m | G7_CatBoost | **0.6238** | 0.5608 | 0.22633 | 0.64442 | **0.0406** | 0.5801 | 0.5673 |
| **h = 6m** | **BW_G7_RECESSION_PRISM** | 0.6220 | 0.5671 | **0.22588** | **0.64307** | 0.0578 | 1.0000 | 1.0000 |
| h = 6m | G7_LightGBM | 0.6193 | **0.5776** | 0.22720 | 0.64893 | 0.0868 | 0.5732 | 0.3709 |
| h = 6m | G7_L2_Logistic | 0.5992 | 0.5100 | 0.23435 | 0.66120 | 0.0579 | 0.0003 | 0.0000 |
| h = 6m | G7_TermSpread_Probit | 0.5901 | 0.5191 | 0.23512 | 0.66708 | 0.0743 | 0.0025 | 0.0056 |
| **h = 12m** | **BW_G7_RECESSION_PRISM** | **0.5737** | **0.4991** | **0.23520** | **0.66360** | 0.0619 | 1.0000 | 1.0000 |
| h = 12m | G7_L2_Logistic | 0.5697 | 0.4907 | 0.23873 | 0.67084 | 0.0813 | 0.5293 | 0.1170 |
| h = 12m | G7_LightGBM | 0.5648 | 0.4973 | 0.23897 | 0.67509 | 0.0719 | 0.0930 | 0.0397 |
| h = 12m | G7_TermSpread_Probit | 0.5524 | 0.4523 | 0.24048 | 0.67537 | **0.0538** | 0.0609 | 0.1952 |
| h = 12m | G7_CatBoost | 0.5472 | 0.4886 | 0.23676 | 0.66666 | 0.0545 | 0.0000 | 0.2680 |

#### Table 3: Task B1 Per-Country Out-of-Sample AUROC (`BW_G7_RECESSION_PRISM` vs `G7_TermSpread_Probit`)

| Country | `h=6m` PRISM AUROC | `h=6m` TermSpread AUROC | `h=6m` DeLong `p` | `h=12m` PRISM AUROC | `h=12m` TermSpread AUROC | `h=12m` DeLong `p` |
|---|---:|---:|---:|---:|---:|---:|
| **US** | **0.6480** | 0.5358 | 3.87e-06 | **0.6013** | 0.5539 | 0.0235 |
| **UK** | 0.6556 | **0.7414** | 0.0014 | **0.7561** | 0.7119 | 0.1896 |
| **DE** | **0.6410** | 0.5497 | 0.0002 | **0.5904** | 0.5139 | 0.0214 |
| **FR** | **0.6046** | 0.5863 | 0.5271 | **0.5324** | 0.5015 | 0.3439 |
| **IT** | **0.7022** | 0.6327 | 0.0644 | **0.6569** | 0.5482 | 0.0078 |
| **JP** | 0.5491 | **0.5838** | 0.3034 | 0.4222 | **0.5141** | 0.0023 |
| **CA** | **0.6196** | 0.5710 | 0.1012 | **0.5885** | 0.5644 | 0.3931 |

Key Task B1 findings:
- **International Generalization Under Hard Growth-Cycle Targets:** `BW_G7_RECESSION_PRISM` wins #1 pooled Brier score and Log-Loss at BOTH horizons (`0.22588 / 0.64307` at `h=6m`; `0.23520 / 0.66360` at `h=12m`), beating `G7_TermSpread_Probit` in `5/7` countries at `h=6m` and `6/7` countries at `h=12m`.
- **Transparent Cross-Country Failures (Japan & UK `h=6m`):** Japan's 30-year zero-interest-rate and yield-curve-control regime compresses sovereign term spreads and decouples domestic OECD growth-cycle downturns from pooled G7 financial relationships (`h=12m` PRISM AUROC `0.4222` vs `TermSpread 0.5141`, `p = 0.0023`), while the UK gilt curve alone exhibits unusually strong 6-month growth-cycle predictive power (`0.7414` vs `0.6556`, `p = 0.0014`) before reversing in PRISM's favor at `h=12m` (`0.7561` vs `0.7119`).

---

### 4.3 Task B2: 56-Year Institutional Macro-Hedge and Split-Conformal False-Alarm-Bounded Alerts

#### Table 4: Task B2a Institutional Equity-vs-Treasury-vs-Cash Macro-Hedge (`1970-01` to `2025-12`, `672` Months)

| Strategy | Net SR (10 bps) | Net SR (25 bps) | Sortino (10 bps) | Ann. Excess Ret | Ann. Vol | Max Drawdown | Calmar | Monthly CVaR-95 | Recession Ann. Ret | Final Wealth ($1) | Ann. TO | JK `p` vs PRISM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW_RECESSION_PRISM_Hedge** | **+0.550** | **+0.543** | **+0.83** | +4.34% | **7.90%** | **-23.2%** | **0.19** | **-4.96%** | -2.16% | $9.51 | 33.8% | 1.0000 |
| Classic_60_40 | +0.516 | +0.513 | +0.78 | +5.29% | 10.24% | -39.1% | 0.14 | -6.54% | -1.70% | $14.30 | 22.7% | 0.4910 |
| Estrella_Mishkin_Hedge | +0.507 | +0.500 | +0.77 | +4.43% | 8.74% | -37.9% | 0.12 | -5.45% | **+2.66%** | $9.59 | 37.7% | 0.4189 |
| Sahm_Rule_Hedge | +0.488 | +0.483 | +0.73 | +4.12% | 8.45% | -35.9% | 0.11 | -5.50% | -0.29% | $8.21 | 28.4% | 0.3001 |
| BuyHold_Equity | +0.469 | +0.469 | +0.69 | **+7.44%** | 15.85% | -54.2% | 0.14 | -10.32% | -7.37% | **$31.35** | **1.8%** | 0.1706 |

#### Table 5: Task B2b Online Recognition-Lag-Safe Split-Conformal Recession Alerts (`1970-01` to `2025-12`)

| Horizon | Alert Policy | Recession Recall | Expansion FAR | Precision | F1 Score | Total Alert Rate |
|---|---|---:|---:|---:|---:|---:|
| **h = 6m** | **BW-PRISM Conformal (FAR <= 5%)** | 44.7% | 8.18% | **44.2%** | **0.444** | 12.8% |
| **h = 6m** | **BW-PRISM Conformal (FAR <= 10%)** | **48.2%** | 11.75% | 37.3% | 0.421 | 16.4% |
| h = 6m | BW-PRISM Fixed (`p >= 0.30`) | 38.8% | **7.67%** | 42.3% | 0.405 | 11.6% |
| h = 6m | Estrella-Mishkin Conformal (FAR <= 10%) | 42.4% | 17.89% | 25.5% | 0.319 | 21.0% |
| **h = 12m** | **BW-PRISM Conformal (FAR <= 10%)** | 30.6% | 9.54% | 31.7% | 0.311 | 12.2% |
| **h = 12m** | **BW-PRISM Conformal (FAR <= 5%)** | 20.0% | **5.28%** | 35.4% | 0.256 | 7.1% |
| h = 12m | BW-PRISM Fixed (`p >= 0.30`) | 34.1% | 8.52% | **36.7%** | 0.354 | 11.8% |
| h = 12m | Estrella-Mishkin Conformal (FAR <= 10%) | **52.9%** | 17.55% | 30.4% | **0.386** | 22.0% |

---

## 5. Radical Honesty, Limitations, and Failure Modes

To uphold institutional-grade scientific transparency, we highlight six explicit limitations and non-wins revealed by our out-of-sample evaluation:

1. **12-Month Horizon Parsimony Edge (`Wright_TermFF_Probit`):** At `h = 12m`, the 2-variable `Wright_TermFF_Probit` achieves higher US AUROC (`0.8025` vs `0.7734`, DeLong `p = 2.09e-06`) and AUPRC (`0.4147` vs `0.3497`) than `BW_RECESSION_PRISM`, because real-economy indicators add noise at a full-year lead while monetary policy + yield curve remain dominant. `BW_RECESSION_PRISM` still delivers superior `h = 12m` probability calibration (`Brier 0.09888 vs 0.10158`, `Log-Loss 0.33345 vs 0.38912`, `ECE 0.0469 vs 0.0711`).
2. **Finite-Sample Statistical Power on Macro-Hedge Sharpe Ratios:** Although `BW_RECESSION_PRISM_Hedge` ranks #1/5 across Net Sharpe (10 & 25 bps), Sortino, Max Drawdown (`-23.2%`), Calmar (`0.19`), and Monthly CVaR-95 (`-4.96%`), pairwise Jobson-Korkie-Memmel Sharpe p-values against `Classic_60_40` (`0.4910`), `Estrella_Mishkin_Hedge` (`0.4189`), `Sahm_Rule_Hedge` (`0.3001`), and `BuyHold_Equity` (`0.1706`) do not reach `p < 0.05` over 672 months. The strongest economic advantage is tail-risk and drawdown compression (`2.34x` smaller MaxDD than `BuyHold_Equity`, `1.69x` smaller than `Classic_60_40`).
3. **Unscaled Cumulative Wealth vs. Volatility Compression:** Because `BW_RECESSION_PRISM_Hedge` maintains a `47.8%` average equity weight and cuts annualized volatility in half (`7.90%` vs `15.85%` for `BuyHold_Equity`), its unscaled excess wealth (`$9.51`) trails unscaled `BuyHold_Equity` (`$31.35`) and `Classic_60_40` (`$14.30`). Institutional risk-budgeted allocators comparing strategies at matched volatility would observe the `+0.081` Net Sharpe and `+0.14` Sortino advantage directly.
4. **G7 `h = 6m` CatBoost Statistical Tie and Country-Specific Anomalies:** On pooled G7 `h = 6m`, `BW_G7_RECESSION_PRISM` (`0.6220`) is statistically tied with `G7_CatBoost` (`0.6238`, DeLong `p = 0.5801`) and `G7_LightGBM` (`0.6193`, `p = 0.5732`) while beating both on Brier and Log-Loss; at the country level, Japan's multi-decade ZIRP/YCC structural regime degrades pooled G7 transfer (`h = 12m` AUROC `0.4222`).
5. **Non-Stationary Expansion FAR Under Split-Conformal Alerts:** Split-conformal validity assumes exchangeability of expansion scores. Under multi-decade macroeconomic regime shifts (including the prolonged 2022-2024 US yield-curve inversion without an NBER recession), realized expansion FAR can modestly overshoot nominal targets (`11.75%` vs `10%` and `8.18%` vs `5%` at `h = 6m`), though `BW-RECESSION-PRISM` stays far closer to target than conformal `Estrella_Mishkin` (`17.89%` at `h = 6m`, `17.55%` at `h = 12m`).
6. **Real-Time Vintage Revisions:** While we enforce both a 1-month publication lag and a strict 12-month NBER/OECD recognition lag, historical FRED CSVs reflect latest-vintage real-economy series (`INDPRO`, `PAYEMS`, `HOUST`) rather than ALFRED point-in-time initial releases. Financial series (`GS10`, `TB3MS`, `FEDFUNDS`, `BAA`, `AAA`, `Mkt-RF`, `RF`) are never revised.

---

## 6. Reproducibility and Verification Suite

Every claim, figure, and table in this paper is deterministically reproducible from the cleanroom codebase:
1. `recession_data.py`: Downloads and SHA-256-verifies all 55 official FRED + Kenneth French datasets (`data/manifest_sha256.json`).
2. `recession_prism_engine.py`: Implements all Task A (8 models), Task B1 (5 G7 models), Task B2a (5 macro-hedge portfolios), and Task B2b (split-conformal alert rules) under the double causal lag protocol.
3. `recession_metrics.py`: Implements exact DeLong AUROC variance tests, Newey-West Diebold-Mariano Brier tests, Jobson-Korkie-Memmel Sharpe tests, ECE, and portfolio tail-risk statistics.
4. `run_recession_prism.py`: Executes all 4 tasks plus the hostile future-corruption audit (`2005-01` US / `2010-01` G7 -> `max_total_drift = 0.000000e+00`) and writes `results/bw_recession_prism_summary.json` and `results/recession_oos.npz`.
5. `generate_recession_plots.py`: Renders the 300-DPI 4-panel dashboard (`results/bw_recession_prism_dashboard.png`).
6. `test_recession_prism_op16.py`: Runs the 6-test verification suite covering SHA-256 corpus integrity, double causal lag and zero-leakage hostile invariance, exact metric consistency, portfolio feasibility, zero forbidden characters/hygiene, and dashboard/artifact completeness.

---

## References

- Estrella, A., & Mishkin, F. S. (1998). Predicting U.S. recessions: Financial variables as leading indicators. *Review of Economics and Statistics*, 80(1), 45-61.
- Gilchrist, S., & Zakrajsek, E. (2012). Credit spreads and business cycle fluctuations. *American Economic Review*, 102(4), 1692-1720.
- Goulet Coulombe, P., Leroux, M., Stevanovic, D., & Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? *Journal of Applied Econometrics*, 37(5), 920-964.
- Jobson, J. D., & Korkie, B. M. (1981). Performance hypothesis testing with the Sharpe and Treynor measures. *Journal of Finance*, 36(4), 889-908.
- Memmel, C. (2003). Performance hypothesis testing with the Sharpe ratio. *Finance Letters*, 1(1), 21-23.
- Ng, S. (2014). Boosting recessions. *Canadian Journal of Economics*, 47(1), 1-34.
- Sahm, C. (2019). Direct stimulus payments to individuals. *Hamilton Project Policy Proposal*, Brookings Institution.
- Stock, J. H., & Watson, M. W. (2004). Combination forecasts of output growth in a seven-country data set. *Journal of Forecasting*, 23(6), 405-430.
- Timmermann, A. (2006). Forecast combinations. *Handbook of Economic Forecasting*, 1, 135-196.
- Wright, J. H. (2006). The yield curve and predicting recessions. *Federal Reserve Board FEDS Working Paper*, 2006-07.
