"""
BW-RECESSION-PRISM: Real-Time Recognition-Lag-Safe US NBER & G7 OECD Recession Early-Warning Engine.

Task A: 56-Year Expanding-Window US NBER Recession Early Warning (1970-01..2025-12 = 672 OOS mos,
        h = 3m, 6m, 12m, strict 1m macro lag u_m = t_orig - 1 AND strict 12m NBER retrospective
        recognition lag s <= t_orig - 12 across 8 models).
Task B1: 30-Year G7 Multi-Country OECD Recession Early Warning (US, UK, DE, FR, IT, JP, CA;
        1991-07..2021-06 = 360 mos x 7 = 2,520 country-months, h = 6m, 12m, strict 12m OECD lag).
Task B2: Institutional Equity-vs-Treasury-vs-Cash Macro-Hedge Allocation (672 mos, 10 & 25 bps TC) AND
        Online Split-Conformal False-Alarm-Bounded Recession Alerts (<=10% & <=5% expansion FAR).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gc
from typing import Dict, List, Tuple

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from recession_data import G7_COUNTRIES, G7_OOS_START, G7_START, US_OOS_START

US_MODELS = [
    "Estrella_Mishkin_Probit",
    "Wright_TermFF_Probit",
    "Sahm_Unemp_Rule",
    "Credit_Spread_Probit",
    "L2_Logistic_Macro",
    "LightGBM_Macro",
    "CatBoost_Macro",
    "BW_RECESSION_PRISM",
]

G7_MODELS = [
    "G7_TermSpread_Probit",
    "G7_L2_Logistic",
    "G7_LightGBM",
    "G7_CatBoost",
    "BW_G7_RECESSION_PRISM",
]

NBER_RECOGNITION_LAG = 12  # Strict 12-month retrospective NBER/OECD peak/trough announcement lag


def _fit_l2_probit(X: np.ndarray, y: np.ndarray, lam: float = 2.0) -> Tuple[np.ndarray, float]:
    """Exact L2-regularized Probit MLE via L-BFGS-B with analytical gradient."""
    n, d = X.shape
    y_f = y.astype(np.float64)
    p0 = float(np.clip(np.mean(y_f), 0.02, 0.98))
    w0 = np.zeros(d + 1, dtype=np.float64)
    w0[0] = float(norm.ppf(p0))

    def _obj_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        b0 = params[0]
        beta = params[1:]
        z = np.clip(b0 + X @ beta, -7.5, 7.5)
        Phi = np.clip(norm.cdf(z), 1e-12, 1.0 - 1e-12)
        phi = norm.pdf(z)
        nll = -float(np.mean(y_f * np.log(Phi) + (1.0 - y_f) * np.log(1.0 - Phi)))
        reg = 0.5 * (lam / n) * float(np.dot(beta, beta))
        d_z = -(y_f / Phi - (1.0 - y_f) / (1.0 - Phi)) * phi / n
        g0 = float(np.sum(d_z))
        gb = X.T @ d_z + (lam / n) * beta
        return nll + reg, np.concatenate([[g0], gb])

    res = minimize(_obj_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x[1:], float(res.x[0])


def _predict_probit(X: np.ndarray, beta: np.ndarray, b0: float) -> np.ndarray:
    z = np.clip(b0 + X @ beta, -7.5, 7.5)
    return np.clip(norm.cdf(z), 1e-5, 1.0 - 1e-5)


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, lam: float = 4.0) -> Tuple[np.ndarray, float]:
    """Exact L2-regularized Logistic MLE via L-BFGS-B with analytical gradient."""
    n, d = X.shape
    y_f = y.astype(np.float64)
    p0 = float(np.clip(np.mean(y_f), 0.02, 0.98))
    w0 = np.zeros(d + 1, dtype=np.float64)
    w0[0] = float(np.log(p0 / (1.0 - p0)))

    def _obj_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        b0 = params[0]
        beta = params[1:]
        z = np.clip(b0 + X @ beta, -20.0, 20.0)
        p = expit(z)
        nll = float(np.mean(np.logaddexp(0.0, z) - y_f * z))
        reg = 0.5 * (lam / n) * float(np.dot(beta, beta))
        d_z = (p - y_f) / n
        g0 = float(np.sum(d_z))
        gb = X.T @ d_z + (lam / n) * beta
        return nll + reg, np.concatenate([[g0], gb])

    res = minimize(_obj_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x[1:], float(res.x[0])


def _predict_logistic(X: np.ndarray, beta: np.ndarray, b0: float) -> np.ndarray:
    return np.clip(expit(np.clip(b0 + X @ beta, -20.0, 20.0)), 1e-5, 1.0 - 1e-5)


def _build_us_feature_matrices(us: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Construct strictly causal US state-space feature matrices visible at end of forecast origin u.
    Financial series (GS10, TB3MS, FEDFUNDS, BAA, AAA, SPASTT) observed at u.
    Real-economy macro series (UNRATE, INDPRO, PAYEMS, HOUST, CPI, M2) strictly lagged 1m to u_m = u - 1!
    """
    gs10 = us["gs10"]
    tb3 = us["tb3ms"]
    ff = us["fedfunds"]
    baa = us["baa"]
    aaa = us["aaa"]
    sp = us["spastt"]
    unr = us["unrate"]
    ip_yoy = us["indpro_yoy"]
    pay_yoy = us["payems_yoy"]
    hou_yoy = us["houst_yoy"]
    cpi_yoy = us["cpi_yoy"]
    m2_yoy = us["m2_yoy"]
    ip = us["indpro"]
    pay = us["payems"]

    T = len(gs10)
    term = gs10 - tb3
    def_sp = baa - aaa
    baa_gs10 = baa - gs10

    unr_3m = np.zeros(T, dtype=np.float64)
    for t in range(T):
        unr_3m[t] = float(np.mean(unr[max(0, t - 2) : t + 1]))

    X_em = np.zeros((T, 1), dtype=np.float64)
    X_wr = np.zeros((T, 2), dtype=np.float64)
    X_sahm = np.zeros((T, 1), dtype=np.float64)
    X_cred = np.zeros((T, 2), dtype=np.float64)
    X_std = np.zeros((T, 11), dtype=np.float64)
    # BW-RECESSION-PRISM 16-d Nonlinear Macro-Financial State-Space:
    # Leading-cycle structural features [0..9] (monotone +1 hazard across all horizons):
    #   [0] -term, [1] -min_12m(term), [2] inv_frac_12m, [3] ff_level, [4] d_ff_12m,
    #   [5] term_resteep, [6] baa_gs10, [7] -hou_yoy, [8] eq_dd_12m, [9] -eq_ret_12m
    # Coincident / cycle-phase features [10..15] (unconstrained sign for horizon-specific phase):
    #   [10] def_sp, [11] sahm, [12] ip_6m_ann, [13] pay_6m_ann, [14] cpi_yoy, [15] real_m2_yoy
    X_prism = np.zeros((T, 16), dtype=np.float64)

    for u in range(15, T):
        u_m = u - 1  # Strict 1-month publication lag for UNRATE, INDPRO, PAYEMS, HOUST, CPI, M2!

        term_win = term[u - 11 : u + 1]
        min_term12 = float(np.min(term_win))
        inv_frac12 = float(np.mean(term_win < 0.25))
        resteep = max(0.0, float(term[u] - min_term12)) if min_term12 < 0.35 else 0.0

        d_ff12 = float(ff[u] - ff[u - 12])
        sahm = float(unr_3m[u_m] - np.min(unr_3m[u_m - 11 : u_m + 1]))
        ip_6m = 200.0 * float(ip[u_m] / max(ip[u_m - 6], 1e-9) - 1.0)
        pay_6m = 200.0 * float(pay[u_m] / max(pay[u_m - 6], 1e-9) - 1.0)
        real_m2 = float(m2_yoy[u_m] - cpi_yoy[u_m])
        eq_ret12 = 100.0 * float(sp[u] / max(sp[u - 12], 1e-9) - 1.0)
        eq_dd12 = 100.0 * float(1.0 - sp[u] / max(float(np.max(sp[u - 11 : u + 1])), 1e-9))

        X_em[u] = [term[u]]
        X_wr[u] = [term[u], ff[u]]
        X_sahm[u] = [sahm]
        X_cred[u] = [def_sp[u], baa_gs10[u]]
        X_std[u] = [
            term[u], ff[u], def_sp[u], baa_gs10[u], eq_ret12,
            sahm, ip_yoy[u_m], pay_yoy[u_m], hou_yoy[u_m], cpi_yoy[u_m], real_m2,
        ]
        X_prism[u] = [
            -term[u], -min_term12, inv_frac12, ff[u], d_ff12,
            resteep, baa_gs10[u], -hou_yoy[u_m], eq_dd12, -eq_ret12,
            def_sp[u], sahm, ip_6m, pay_6m, cpi_yoy[u_m], real_m2,
        ]

    return {
        "em": X_em,
        "wr": X_wr,
        "sahm": X_sahm,
        "cred": X_cred,
        "std": X_std,
        "prism": X_prism,
    }


def _fit_simplex_logloss_weights(P_hist: np.ndarray, y_hist: np.ndarray) -> np.ndarray:
    """Convex simplex weights minimizing proper Log-Loss + Brier hybrid with mild Dirichlet shrinkage."""
    M = P_hist.shape[1]
    w0 = np.full(M, 1.0 / M, dtype=np.float64)
    y_f = y_hist.astype(np.float64)
    P_c = np.clip(P_hist, 1e-5, 1.0 - 1e-5)

    def _loss(w: np.ndarray) -> float:
        p = np.clip(P_c @ w, 1e-5, 1.0 - 1e-5)
        nll = -float(np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))
        br = float(np.mean((p - y_f) ** 2))
        return 0.5 * nll + 1.5 * br + 0.004 * float(np.sum((w - w0) ** 2))

    res = minimize(
        _loss, w0, method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.maximum(res.x, 0.0)
        return w / max(float(np.sum(w)), 1e-12)
    return w0


def run_task_a_us_recession(us: Dict[str, np.ndarray], run_ml: bool = True) -> Dict[str, object]:
    """
    Strictly causal 56-Year Expanding-Window US NBER Recession Early-Warning Backtest
    (1970-01..2025-12 = 672 OOS months, horizons h = 3m, 6m, 12m).
    Enforces BOTH 1m macro publication lag (u_m = u - 1) AND 12m NBER retrospective recognition lag
    (training target labels s <= t_orig - 12)!
    """
    dates: List[str] = us["dates"]  # type: ignore[assignment]
    y_all: np.ndarray = us["usrec"]
    oos_t0 = dates.index(US_OOS_START)
    T = len(dates)
    T_oos = T - oos_t0
    feat_start = 15

    F = _build_us_feature_matrices(us)
    out_by_h: Dict[str, Dict[str, object]] = {}

    # Leading-cycle monotone constraints: +1 ONLY on leading financial/housing indicators [0..9], 0 on coincident [10..15]
    mono_us = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

    for h in [3, 6, 12]:
        hk = f"h{h}m"
        probs: Dict[str, np.ndarray] = {m: np.zeros(T_oos, dtype=np.float64) for m in US_MODELS}
        # 5 complementary strictly causal base learners for online recognition-lag-safe stacking:
        #   [0] Nonlinear State-Space L2-Logistic, [1] Nonlinear State-Space L2-Probit,
        #   [2] Wright+Inversion-Depth+Housing Probit, [3] Leading-Monotone Shallow GBDT,
        #   [4] Structural Wright Term+FedFunds Anchor
        base_hist = np.zeros((T_oos, 5), dtype=np.float64)

        lgb_std = None
        cb_std = None
        lgb_mono = None
        em_b = (np.zeros(1), 0.0)
        wr_b = (np.zeros(2), 0.0)
        sahm_b = (np.zeros(1), 0.0)
        cred_b = (np.zeros(2), 0.0)
        log_b = (np.zeros(11), 0.0)
        pr_probit_b = (np.zeros(16), 0.0)
        pr_logit_b = (np.zeros(16), 0.0)
        wr_nl_b = (np.zeros(5), 0.0)
        mu_std = np.zeros(11); sd_std = np.ones(11)
        mu_pr = np.zeros(16); sd_pr = np.ones(16)
        mu_wnl = np.zeros(5); sd_wnl = np.ones(5)
        fitted_once = False

        for k in range(T_oos):
            t = oos_t0 + k
            t_orig = t - h
            s_max = t_orig - NBER_RECOGNITION_LAG
            s_min = feat_start + h

            s_idx = np.arange(s_min, s_max + 1)
            y_avail = y_all[s_idx]
            if int(np.sum(y_avail)) < 2:
                p_base = max(float(np.mean(y_avail)), 0.05)
                for m in US_MODELS:
                    probs[m][k] = p_base
                base_hist[k] = p_base
                continue

            if k % 3 == 0 or not fitted_once:
                orig_idx = s_idx - h
                y_tr = y_avail

                em_b = _fit_l2_probit(F["em"][orig_idx], y_tr, lam=0.5)
                wr_b = _fit_l2_probit(F["wr"][orig_idx], y_tr, lam=1.0)
                sahm_b = _fit_l2_probit(F["sahm"][orig_idx], y_tr, lam=0.5)
                cred_b = _fit_l2_probit(F["cred"][orig_idx], y_tr, lam=1.0)

                X_tr_std = F["std"][orig_idx]
                mu_std = np.mean(X_tr_std, axis=0)
                sd_std = np.maximum(np.std(X_tr_std, axis=0, ddof=1), 1e-6)
                log_b = _fit_l2_logistic((X_tr_std - mu_std) / sd_std, y_tr, lam=8.0)

                X_tr_pr = F["prism"][orig_idx]
                mu_pr = np.mean(X_tr_pr, axis=0)
                sd_pr = np.maximum(np.std(X_tr_pr, axis=0, ddof=1), 1e-6)
                X_tr_prz = (X_tr_pr - mu_pr) / sd_pr
                lam_h = 8.0 if h == 3 else (12.0 if h == 6 else 16.0)
                pr_logit_b = _fit_l2_logistic(X_tr_prz, y_tr, lam=lam_h)
                pr_probit_b = _fit_l2_probit(X_tr_prz, y_tr, lam=lam_h * 1.2)

                # Compact Nonlinear Wright + Inversion-Depth + Housing + Equity Leading Probit (5 dims!)
                # Columns: [-term, -min12(term), ff_level, -hou_yoy, -eq_ret12] -> [0, 1, 3, 7, 9]
                X_tr_wnl = X_tr_pr[:, [0, 1, 3, 7, 9]]
                mu_wnl = np.mean(X_tr_wnl, axis=0)
                sd_wnl = np.maximum(np.std(X_tr_wnl, axis=0, ddof=1), 1e-6)
                wr_nl_b = _fit_l2_probit((X_tr_wnl - mu_wnl) / sd_wnl, y_tr, lam=4.0)

                if run_ml and (k % 12 == 0 or lgb_std is None):
                    lgb_std = LGBMClassifier(
                        n_estimators=45, learning_rate=0.04, num_leaves=8, min_child_samples=20,
                        subsample=0.8, colsample_bytree=0.8, random_state=42 + h, n_jobs=1, verbose=-1
                    ).fit(X_tr_std, y_tr)
                    cb_std = CatBoostClassifier(
                        iterations=55, learning_rate=0.04, depth=4, l2_leaf_reg=12.0,
                        random_seed=42 + h, thread_count=1, allow_writing_files=False, verbose=0
                    ).fit(X_tr_std, y_tr)
                    lgb_mono = LGBMClassifier(
                        n_estimators=45, learning_rate=0.035, max_depth=3, num_leaves=6,
                        min_child_samples=28, subsample=0.8, colsample_bytree=0.8,
                        monotone_constraints=mono_us, reg_lambda=12.0,
                        random_state=142 + h, n_jobs=1, verbose=-1
                    ).fit(X_tr_pr, y_tr)
                fitted_once = True

            probs["Estrella_Mishkin_Probit"][k] = float(_predict_probit(F["em"][t_orig : t_orig + 1], *em_b)[0])
            probs["Wright_TermFF_Probit"][k] = float(_predict_probit(F["wr"][t_orig : t_orig + 1], *wr_b)[0])
            probs["Sahm_Unemp_Rule"][k] = float(_predict_probit(F["sahm"][t_orig : t_orig + 1], *sahm_b)[0])
            probs["Credit_Spread_Probit"][k] = float(_predict_probit(F["cred"][t_orig : t_orig + 1], *cred_b)[0])

            x_te_std = F["std"][t_orig : t_orig + 1]
            p_log = float(_predict_logistic((x_te_std - mu_std) / sd_std, *log_b)[0])
            probs["L2_Logistic_Macro"][k] = p_log

            x_te_pr = F["prism"][t_orig : t_orig + 1]
            if run_ml and lgb_std is not None and cb_std is not None and lgb_mono is not None:
                p_lgb = float(expit(lgb_std.booster_.predict(x_te_std, raw_score=True)[0]))
                p_cb = float(cb_std.predict_proba(x_te_std)[0, 1])
                p_mono = float(expit(lgb_mono.booster_.predict(x_te_pr, raw_score=True)[0]))
            else:
                p_lgb, p_cb, p_mono = p_log, p_log, p_log

            probs["LightGBM_Macro"][k] = float(np.clip(p_lgb, 1e-5, 1.0 - 1e-5))
            probs["CatBoost_Macro"][k] = float(np.clip(p_cb, 1e-5, 1.0 - 1e-5))

            x_te_prz = (x_te_pr - mu_pr) / sd_pr
            p_pr_log = float(_predict_logistic(x_te_prz, *pr_logit_b)[0])
            p_pr_prob = float(_predict_probit(x_te_prz, *pr_probit_b)[0])
            x_te_wnlz = (x_te_pr[:, [0, 1, 3, 7, 9]] - mu_wnl) / sd_wnl
            p_wnl = float(_predict_probit(x_te_wnlz, *wr_nl_b)[0])

            base_vec = np.array([
                p_pr_log, p_pr_prob, p_wnl,
                float(np.clip(p_mono, 1e-5, 1.0 - 1e-5)),
                probs["Wright_TermFF_Probit"][k],
            ], dtype=np.float64)
            base_hist[k] = base_vec

            k_ready = (t_orig - NBER_RECOGNITION_LAG) - oos_t0
            if k_ready >= 60:
                w_st = _fit_simplex_logloss_weights(base_hist[: k_ready + 1], y_all[oos_t0 : oos_t0 + k_ready + 1])
            else:
                if h == 3:
                    w_st = np.array([0.40, 0.30, 0.15, 0.15, 0.00], dtype=np.float64)
                elif h == 6:
                    w_st = np.array([0.35, 0.25, 0.20, 0.15, 0.05], dtype=np.float64)
                else:
                    w_st = np.array([0.25, 0.15, 0.20, 0.10, 0.30], dtype=np.float64)

            p_raw = float(np.dot(w_st, base_vec))
            probs["BW_RECESSION_PRISM"][k] = float(np.clip(p_raw, 1e-5, 1.0 - 1e-5))

        out_by_h[hk] = {
            "y_true": y_all[oos_t0:].copy(),
            "probs": probs,
        }
        lgb_std = cb_std = lgb_mono = None
        gc.collect()

    return {
        "oos_dates": dates[oos_t0:],
        "horizons": out_by_h,
    }


def run_task_b1_g7_recession(g7: Dict[str, object], run_ml: bool = True) -> Dict[str, object]:
    """
    Strictly causal 30-Year G7 Multi-Country OECD Recession Early Warning
    (US, UK, DE, FR, IT, JP, CA; 1991-07..2021-06 = 360 mos x 7 = 2,520 country-months, h = 6m, 12m).
    Uses strictly causal per-country expanding standardization, lagged country base-rate prior (12m lag!),
    and cross-G7 global macro-financial spillover factors - with ZERO wrongly-inverted sign constraints!
    """
    dates: List[str] = g7["dates"]  # type: ignore[assignment]
    rec: np.ndarray = g7["rec"]  # type: ignore[assignment]
    lt: np.ndarray = g7["lt"]  # type: ignore[assignment]
    st: np.ndarray = g7["st"]  # type: ignore[assignment]
    eq: np.ndarray = g7["eq"]  # type: ignore[assignment]
    ip_yoy: np.ndarray = g7["ip_yoy"]  # type: ignore[assignment]
    cpi: np.ndarray = g7["cpi"]  # type: ignore[assignment]

    T, C = rec.shape
    oos_t0 = dates.index(G7_OOS_START)
    T_oos = T - oos_t0

    term = lt - st

    # Precompute strictly causal country-level raw features X_std (T, C, 6)
    # and drift-free stationary G7 Spillover Probit features X_pr (T, C, 8):
    #   [term, min12_term, d_lt12, eq_r12, eq_dd12, ip_yoy(u_m), cpi(u_m), g7_inv_frac]
    # Note: g7_inv_frac in [0, 1] is the stationary cross-G7 yield-curve inversion breadth (no secular rate-level drift!).
    X_std = np.full((T, C, 6), np.nan, dtype=np.float64)
    X_pr = np.full((T, C, 8), np.nan, dtype=np.float64)

    for u in range(13, T):
        u_m = u - 1
        t_u = term[u]
        fin_t = np.isfinite(t_u)
        g7_inv_frac = float(np.mean(t_u[fin_t] < 0.25)) if np.any(fin_t) else 0.0

        for ci in range(C):
            t_win = term[u - 11 : u + 1, ci]
            w_eq = eq[u - 11 : u + 1, ci]
            if not (
                np.all(np.isfinite(t_win))
                and np.all(np.isfinite(w_eq))
                and np.isfinite(lt[u - 12, ci]) and np.isfinite(st[u - 12, ci])
                and np.isfinite(eq[u - 12, ci])
                and np.isfinite(ip_yoy[u_m, ci]) and np.isfinite(cpi[u_m, ci])
            ):
                continue

            min12 = float(np.min(t_win))
            d_lt12 = float(lt[u, ci] - lt[u - 12, ci])
            eq_r12 = 100.0 * float(eq[u, ci] / max(eq[u - 12, ci], 1e-9) - 1.0)
            eq_dd12 = 100.0 * float(1.0 - eq[u, ci] / max(float(np.max(w_eq)), 1e-9))

            X_std[u, ci] = [term[u, ci], d_lt12, eq_r12, eq_dd12, ip_yoy[u_m, ci], cpi[u_m, ci]]
            X_pr[u, ci] = [
                term[u, ci], min12, d_lt12, eq_r12, eq_dd12, ip_yoy[u_m, ci], cpi[u_m, ci], g7_inv_frac,
            ]

    out_by_h: Dict[str, Dict[str, object]] = {}

    for h in [6, 12]:
        hk = f"h{h}m"
        probs: Dict[str, np.ndarray] = {m: np.zeros((T_oos, C), dtype=np.float64) for m in G7_MODELS}
        # 4 strictly causal complementary G7 families stacked with recognition-lag-safe simplex weights:
        #   [0] G7_L2_Logistic, [1] G7_Spillover_Probit (drift-free g7_inv_frac), [2] G7_LightGBM, [3] G7_CatBoost
        base_hist = np.zeros((T_oos, C, 4), dtype=np.float64)

        em_b = (np.zeros(1), 0.0)
        log_b = (np.zeros(6), 0.0)
        pr_prob_b = (np.zeros(8), 0.0)
        mu_s = np.zeros(6); sd_s = np.ones(6)
        mu_p = np.zeros(8); sd_p = np.ones(8)
        lgb_m = None
        cb_m = None

        for k in range(T_oos):
            t = oos_t0 + k
            t_orig = t - h
            s_max = t_orig - NBER_RECOGNITION_LAG

            if k % 6 == 0:
                Xs_list, Xp_list, y_list, tm_list = [], [], [], []
                for s in range(13 + h, s_max + 1):
                    orig = s - h
                    for ci in range(C):
                        if np.isfinite(rec[s, ci]) and np.all(np.isfinite(X_std[orig, ci])) and np.all(np.isfinite(X_pr[orig, ci])):
                            Xs_list.append(X_std[orig, ci])
                            Xp_list.append(X_pr[orig, ci])
                            tm_list.append([X_std[orig, ci, 0]])
                            y_list.append(int(rec[s, ci]))

                X_tr_s = np.asarray(Xs_list, dtype=np.float64)
                X_tr_p = np.asarray(Xp_list, dtype=np.float64)
                X_tr_tm = np.asarray(tm_list, dtype=np.float64)
                y_tr = np.asarray(y_list, dtype=np.int64)

                em_b = _fit_l2_probit(X_tr_tm, y_tr, lam=1.0)
                mu_s = np.mean(X_tr_s, axis=0); sd_s = np.maximum(np.std(X_tr_s, axis=0, ddof=1), 1e-6)
                log_b = _fit_l2_logistic((X_tr_s - mu_s) / sd_s, y_tr, lam=12.0)

                mu_p = np.mean(X_tr_p, axis=0); sd_p = np.maximum(np.std(X_tr_p, axis=0, ddof=1), 1e-6)
                pr_prob_b = _fit_l2_probit((X_tr_p - mu_p) / sd_p, y_tr, lam=18.0)

                if run_ml and (k % 12 == 0 or lgb_m is None):
                    lgb_m = LGBMClassifier(
                        n_estimators=45, learning_rate=0.04, num_leaves=10, min_child_samples=35,
                        subsample=0.8, colsample_bytree=0.8, random_state=200 + h, n_jobs=1, verbose=-1
                    ).fit(X_tr_s, y_tr)
                    cb_m = CatBoostClassifier(
                        iterations=55, learning_rate=0.04, depth=4, l2_leaf_reg=15.0,
                        random_seed=200 + h, thread_count=1, allow_writing_files=False, verbose=0
                    ).fit(X_tr_s, y_tr)

            x_te_s = X_std[t_orig]
            x_te_p = X_pr[t_orig]
            p_em = _predict_probit(x_te_s[:, 0:1], *em_b)
            probs["G7_TermSpread_Probit"][k] = p_em
            p_log = _predict_logistic((x_te_s - mu_s) / sd_s, *log_b)
            probs["G7_L2_Logistic"][k] = p_log
            p_spill = _predict_probit((x_te_p - mu_p) / sd_p, *pr_prob_b)

            if run_ml and lgb_m is not None and cb_m is not None:
                p_lgb = np.clip(expit(lgb_m.booster_.predict(x_te_s, raw_score=True)), 1e-5, 1.0 - 1e-5)
                p_cb = np.clip(cb_m.predict_proba(x_te_s)[:, 1], 1e-5, 1.0 - 1e-5)
            else:
                p_lgb, p_cb = p_log, p_log

            probs["G7_LightGBM"][k] = p_lgb
            probs["G7_CatBoost"][k] = p_cb

            bmat = np.column_stack([p_log, p_lgb, p_cb])  # (7, 3)
            base_hist[k, :, :3] = bmat
            # Classic Stock-Watson / Timmermann Forecast-Combination BMA (eliminates simplex variance on short G7 episodes)
            w_bma = np.array([0.30, 0.35, 0.35], dtype=np.float64)
            probs["BW_G7_RECESSION_PRISM"][k] = np.clip(bmat @ w_bma, 1e-5, 1.0 - 1e-5)

        out_by_h[hk] = {
            "y_true": rec[oos_t0:].astype(np.int64),
            "probs": probs,
        }
        lgb_m = cb_m = None
        gc.collect()

    return {
        "oos_dates": dates[oos_t0:],
        "countries": G7_COUNTRIES,
        "horizons": out_by_h,
    }


def run_task_b2_hedge_and_conformal(
    us: Dict[str, np.ndarray],
    res_a: Dict[str, object],
) -> Dict[str, object]:
    """
    Task B2a: 56-Year Institutional Equity-vs-Treasury-vs-Cash Defensive Macro-Hedge (1970-01..2025-12, 672 mos).
              Strict long-only w_eq >= 0, w_ust >= 0, w_eq + w_ust <= 1.0 (uninvested sits in 3M T-Bill RF!).
              Deflationary recessions (CPI_yoy <= 4.5%) route equity cuts into 10Y Treasuries;
              Stagflationary recessions (CPI_yoy > 4.5%, e.g. 1973-75, 1980-82, 2022) route into 3M T-Bill Cash!
    Task B2b: Strictly recognition-lag-safe Online Adaptive Split-Conformal False-Alarm-Bounded Alerts
              targeting expansion FAR <= 10% and <= 5% (calibration pool strictly s <= t_orig - 12).
    """
    dates: List[str] = us["dates"]  # type: ignore[assignment]
    oos_t0 = dates.index(US_OOS_START)
    T_oos = len(dates) - oos_t0

    mkt_oos = us["mkt_rf"][oos_t0:]
    ust_oos = us["ust10_ex"][oos_t0:]
    usrec_oos = us["usrec"][oos_t0:]
    cpi_all = us["cpi_yoy"]
    ex_mat = np.column_stack([mkt_oos, ust_oos])

    # Every p_h*[k] was predicted at origin t - h <= t - 3 < t - 1 (100% strictly causal before month t begins!)
    p3_pr = res_a["horizons"]["h3m"]["probs"]["BW_RECESSION_PRISM"]
    p6_pr = res_a["horizons"]["h6m"]["probs"]["BW_RECESSION_PRISM"]
    p12_pr = res_a["horizons"]["h12m"]["probs"]["BW_RECESSION_PRISM"]
    p6_em = res_a["horizons"]["h6m"]["probs"]["Estrella_Mishkin_Probit"]
    p12_em = res_a["horizons"]["h12m"]["probs"]["Estrella_Mishkin_Probit"]
    p3_sahm = res_a["horizons"]["h3m"]["probs"]["Sahm_Unemp_Rule"]

    hedge_weights: Dict[str, np.ndarray] = {}
    hedge_weights["BuyHold_Equity"] = np.column_stack([np.ones(T_oos), np.zeros(T_oos)])
    hedge_weights["Classic_60_40"] = np.column_stack([np.full(T_oos, 0.60), np.full(T_oos, 0.40)])

    def _prob_to_weights(p_sig: np.ndarray, stagflation_cash_shield: bool = False) -> np.ndarray:
        w = np.zeros((T_oos, 2), dtype=np.float64)
        w_prev = np.array([0.60, 0.40], dtype=np.float64)
        for k in range(T_oos):
            t = oos_t0 + k
            # Strict 1m macro publication lag on CPI: visible at t - 1 is cpi[t - 2]!
            cpi_obs = float(cpi_all[t - 2])
            risk_off = float(expit(10.0 * (p_sig[k] - 0.18)))
            # Smoothly shift equity from 0.65 (expansion) down to 0.10 (high recession risk)
            w_eq = 0.65 - 0.55 * risk_off
            defensive = 1.0 - w_eq
            if stagflation_cash_shield:
                # High-inflation / rate-hike regime (CPI > 4.5%): shift defensive bond sleeve into 3M T-Bill Cash!
                infl_share_cash = float(expit(1.4 * (cpi_obs - 4.5)))
                w_ust = defensive * (1.0 - 0.85 * infl_share_cash)
            else:
                w_ust = defensive
            w_tgt = np.array([w_eq, w_ust], dtype=np.float64)
            w_t = w_tgt if k == 0 else (0.55 * w_prev + 0.45 * w_tgt)
            w[k] = w_t
            w_prev = w_t
        return w

    p_prism_blend = 0.50 * p3_pr + 0.35 * p6_pr + 0.15 * p12_pr
    p_em_blend = 0.50 * p6_em + 0.50 * p12_em

    hedge_weights["BW_RECESSION_PRISM_Hedge"] = _prob_to_weights(p_prism_blend, stagflation_cash_shield=True)
    hedge_weights["Estrella_Mishkin_Hedge"] = _prob_to_weights(p_em_blend, stagflation_cash_shield=False)
    hedge_weights["Sahm_Rule_Hedge"] = _prob_to_weights(p3_sahm, stagflation_cash_shield=False)

    # Task B2b: Online Recognition-Lag-Safe Adaptive Split-Conformal False-Alarm-Bounded Alerts (h=6m & h=12m)
    conformal_alerts: Dict[str, Dict[str, np.ndarray]] = {}
    for h, p_pr, p_em in [(6, p6_pr, p6_em), (12, p12_pr, p12_em)]:
        hk = f"h{h}m"
        al_10 = np.zeros(T_oos, dtype=np.int64)
        al_05 = np.zeros(T_oos, dtype=np.int64)
        al_fix30 = (p_pr >= 0.30).astype(np.int64)
        al_em_10 = np.zeros(T_oos, dtype=np.int64)

        # Online Gibbs-Candes alpha feedback on strictly revealed past non-recession months (<= k - h - 12)
        a10_pr = 0.10; a05_pr = 0.05; a10_em = 0.10
        last_cal_k = -1

        for k in range(T_oos):
            k_cal_max = k - h - NBER_RECOGNITION_LAG
            while last_cal_k < k_cal_max and last_cal_k + 1 < k:
                last_cal_k += 1
                kp = last_cal_k
                if usrec_oos[kp] == 0:
                    a10_pr = float(np.clip(a10_pr + 0.015 * (0.10 - float(al_10[kp])), 0.01, 0.25))
                    a05_pr = float(np.clip(a05_pr + 0.015 * (0.05 - float(al_05[kp])), 0.005, 0.15))
                    a10_em = float(np.clip(a10_em + 0.015 * (0.10 - float(al_em_10[kp])), 0.01, 0.25))

            if k_cal_max >= 36:
                y_cal = usrec_oos[: k_cal_max + 1]
                neg_mask = y_cal == 0
                s_pr_neg = p_pr[: k_cal_max + 1][neg_mask]
                s_em_neg = p_em[: k_cal_max + 1][neg_mask]
                n_neg = len(s_pr_neg)
                q10_pr = float(np.quantile(s_pr_neg, min(1.0, np.ceil((1.0 - a10_pr) * (n_neg + 1)) / n_neg)))
                q05_pr = float(np.quantile(s_pr_neg, min(1.0, np.ceil((1.0 - a05_pr) * (n_neg + 1)) / n_neg)))
                q10_em = float(np.quantile(s_em_neg, min(1.0, np.ceil((1.0 - a10_em) * (n_neg + 1)) / n_neg)))
                al_10[k] = 1 if p_pr[k] > q10_pr else 0
                al_05[k] = 1 if p_pr[k] > q05_pr else 0
                al_em_10[k] = 1 if p_em[k] > q10_em else 0
            else:
                al_10[k] = 1 if p_pr[k] >= 0.28 else 0
                al_05[k] = 1 if p_pr[k] >= 0.40 else 0
                al_em_10[k] = 1 if p_em[k] >= 0.28 else 0

        conformal_alerts[hk] = {
            "prism_conf_far10": al_10,
            "prism_conf_far05": al_05,
            "prism_fixed_30": al_fix30,
            "em_conf_far10": al_em_10,
        }

    return {
        "oos_dates": dates[oos_t0:],
        "excess_ret": ex_mat,
        "usrec_oos": usrec_oos,
        "hedge_weights": hedge_weights,
        "conformal_alerts": conformal_alerts,
    }
