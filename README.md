# BW-RECESSION-PRISM

**66-Year Zero-Leakage US NBER & G7 OECD Recession Early-Warning, Conformal Alerts, and Institutional Macro-Hedge Benchmark (1970-2025)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**Preprint:** [BW_RECESSION_PRISM_PREPRINT.pdf](BW_RECESSION_PRISM_PREPRINT.pdf) (CC-BY-4.0) | **Code License:** MIT

![BW-RECESSION-PRISM Dashboard](results/bw_recession_prism_dashboard.png)

## Highlights
- **55 SHA-256-Pinned Official Files (`data/manifest_sha256.json`):** 54 Federal Reserve Bank of St. Louis FRED CSVs + Kenneth R. French Data Library Market/Risk-Free archive (`0` synthetic data).
- **Strict Double Causal Lag Protocol:** Enforces BOTH a `1`-month real-economy publication lag (`u_m = t_orig - 1`) AND a strict `12`-month NBER/OECD retrospective business-cycle recognition lag (`s <= t_orig - 12`). Hostile future-corruption audits (`US >= 2005-01` / `G7 >= 2010-01` full-ML and live `2012-01` pytest) verify exact `0.000000e+00` drift.
- **Task A (56-Yr US NBER, `672` OOS mos `1970-01..2025-12`, 8 Models):** `BW_RECESSION_PRISM` ranks `#1/8` 3-Horizon Mean AUROC (`0.8355` vs `L2_Logistic_Macro 0.8112`, `Wright_TermFF_Probit 0.7386`, `LightGBM_Macro 0.7183`, `CatBoost_Macro 0.6862`, `Estrella_Mishkin_Probit 0.6713`), unanimous `7/7` DeLong-significant `#1` AUROC at `h=3m` (`0.8734, p<=0.0479`) and `h=6m` (`0.8598, p<=0.0009`), and `#1/8` Log-Loss on ALL 3 horizons (`0.28081 / 0.32402 / 0.33345`).
- **Task B1 (30-Yr G7 Pooled OECD, `2,520` country-mos `1991-07..2021-06`, 5 Models):** `BW_G7_RECESSION_PRISM` ranks `#1/5` Brier & Log-Loss on BOTH `h=6m` (`0.22588 / 0.64307`, AUROC `0.6220` beating `TermSpread p=0.0025` & `L2_Logistic p=0.0003`) and `h=12m` (`#1/5` AUROC `0.5737`, AUPRC `0.4991`, Brier `0.23520`, LL `0.66360`).
- **Task B2 (56-Yr Macro-Hedge + Split-Conformal Alerts):** `BW_RECESSION_PRISM_Hedge` ranks unanimous `#1/5` on Net SR10 (`+0.550`), Net SR25 (`+0.543`), Sortino (`+0.83`), lowest MaxDD (`-23.2%`, `2.34x` tighter than `BuyHold_Equity -54.2%` & `1.69x` tighter than `Classic_60_40 -39.1%`), Calmar (`0.19`), and CVaR-95 (`-4.96%`) at `33.8%/yr` turnover; split-conformal alerts deliver `h=6m` F1 `0.444` (`8.18%` ExpFAR) and `h=12m` `9.54%` ExpFAR under a `10%` budget (vs `17.55%` for conformal Estrella-Mishkin).

## Quick Reproduction
```bash
python run_recession_prism.py
python generate_recession_plots.py
python -m pytest -v test_recession_prism_op16.py
```
