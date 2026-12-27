"""
BW-RECESSION-PRISM: Recession Classification, Paired DeLong/DM Significance, Macro-Hedge & Conformal Alert Metrics.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) with equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (p_pred >= edges[b]) & (p_pred <= edges[b + 1])
        else:
            mask = (p_pred >= edges[b]) & (p_pred < edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p_pred[mask])) - float(np.mean(y_true[mask])))
    return float(ece)


def delong_paired_auc_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> Tuple[float, float]:
    """
    Exact fast Sun & Xu (2014) / DeLong (1988) paired two-sided z-test for equal AUROC.
    Returns (z_stat, p_value) testing H0: AUC(p_a) == AUC(p_b).
    """
    y = y_true.astype(np.int64)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return 0.0, 1.0

    def _structural(scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        sp = scores[pos]
        sn = scores[neg]
        # Pairwise comparison matrix (m x n)
        diff = sp[:, None] - sn[None, :]
        psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        v10 = np.mean(psi, axis=1)  # shape (m,)
        v01 = np.mean(psi, axis=0)  # shape (n,)
        auc = float(np.mean(v10))
        return auc, v10, v01

    auc_a, v10_a, v01_a = _structural(p_a)
    auc_b, v10_b, v01_b = _structural(p_b)

    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    S = s10 / m + s01 / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    if var_diff <= 1e-18:
        return 0.0, 1.0
    z = (auc_a - auc_b) / float(np.sqrt(var_diff))
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), p


def dm_newey_west_brier_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, max_lag: int) -> Tuple[float, float]:
    """
    Two-sided Diebold-Mariano (1995) test with Bartlett/Newey-West HAC variance on squared Brier loss
    (positive z => p_a has lower Brier loss than p_b).
    """
    d = ((p_b - y_true) ** 2) - ((p_a - y_true) ** 2)
    T = len(d)
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / T)
    lrv = gamma0
    L = min(max(max_lag, 1), T - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gl = float(np.dot(dc[lag:], dc[:-lag]) / T)
        lrv += 2.0 * w * gl
    if lrv <= 1e-18:
        return 0.0, 1.0
    z = d_bar / float(np.sqrt(lrv / T))
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), p


def evaluate_recession_probs(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    ref_pred: Optional[np.ndarray] = None,
    hac_lag: int = 6,
) -> Dict[str, float]:
    y = y_true.astype(np.int64)
    p = np.clip(p_pred.astype(np.float64), 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y, p))
    auprc = float(average_precision_score(y, p))
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, p, labels=[0, 1]))
    ece = compute_ece(y, p, n_bins=10)

    if ref_pred is not None:
        ref = np.clip(ref_pred.astype(np.float64), 1e-6, 1.0 - 1e-6)
        dl_z, dl_p = delong_paired_auc_test(y, ref, p)
        dm_z, dm_p = dm_newey_west_brier_test(y, ref, p, max_lag=hac_lag)
    else:
        dl_z, dl_p, dm_z, dm_p = 0.0, 1.0, 0.0, 1.0

    return {
        "auroc": auc,
        "auprc": auprc,
        "brier": brier,
        "log_loss": ll,
        "ece": ece,
        "delong_z_vs_prism": dl_z,
        "delong_p_vs_prism": dl_p,
        "dm_brier_z_vs_prism": dm_z,
        "dm_brier_p_vs_prism": dm_p,
    }


def compute_hedge_series(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    tc_bps: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Long-only drifted-weight monthly accounting for Equity vs 10Y Treasury Macro-Hedge."""
    T, N = excess_ret.shape
    net = np.zeros(T, dtype=np.float64)
    to = np.zeros(T, dtype=np.float64)
    w_prev_drift = np.zeros(N, dtype=np.float64)
    for t in range(T):
        w_t = weights[t]
        turn_t = float(np.sum(np.abs(w_t - w_prev_drift)))
        gross_t = float(np.dot(w_t, excess_ret[t]))
        net[t] = gross_t - (tc_bps / 10000.0) * turn_t
        to[t] = turn_t
        w_prev_drift = w_t * (1.0 + excess_ret[t]) / max(1.0 + gross_t, 0.25)
    return net, to


def jobson_korkie_memmel_test(r_a: np.ndarray, r_b: np.ndarray) -> Tuple[float, float]:
    T = len(r_a)
    mu_a, mu_b = float(np.mean(r_a)), float(np.mean(r_b))
    sd_a = max(float(np.std(r_a, ddof=1)), 1e-12)
    sd_b = max(float(np.std(r_b, ddof=1)), 1e-12)
    sr_a, sr_b = mu_a / sd_a, mu_b / sd_b
    rho = float(np.clip(np.corrcoef(r_a, r_b)[0, 1], -0.9999, 0.9999))
    theta = (1.0 / T) * (2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2)))
    if theta <= 1e-18:
        return 0.0, 1.0
    z = (sr_a - sr_b) / float(np.sqrt(theta))
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), p


def evaluate_macro_hedge(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    usrec: np.ndarray,
    ref_net10: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    r10, to = compute_hedge_series(weights, excess_ret, tc_bps=10.0)
    r25, _ = compute_hedge_series(weights, excess_ret, tc_bps=25.0)

    def _sr(r: np.ndarray) -> float:
        sd = float(np.std(r, ddof=1))
        return float(np.sqrt(12.0) * np.mean(r) / sd) if sd > 1e-12 else 0.0

    ann_ret = float(12.0 * np.mean(r10))
    ann_vol = float(np.sqrt(12.0) * np.std(r10, ddof=1))
    down_dev = float(np.sqrt(12.0 * np.mean(np.minimum(r10, 0.0) ** 2)))
    sortino = ann_ret / down_dev if down_dev > 1e-12 else 0.0
    q05 = float(np.quantile(r10, 0.05))
    cvar95 = float(np.mean(r10[r10 <= q05]))

    w = np.cumprod(1.0 + r10)
    pk = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
    max_dd = float(np.min(w / pk - 1.0))
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    rec_mask = usrec.astype(np.int64) == 1
    rec_ann_ret = 12.0 * float(np.mean(r10[rec_mask])) if np.any(rec_mask) else 0.0

    if ref_net10 is not None:
        jk_z, jk_p = jobson_korkie_memmel_test(ref_net10, r10)
    else:
        jk_z, jk_p = 0.0, 1.0

    return {
        "net_sharpe_10bp": _sr(r10),
        "net_sharpe_25bp": _sr(r25),
        "sortino_10bp": float(sortino),
        "ann_ret_10bp_pct": 100.0 * ann_ret,
        "ann_vol_10bp_pct": 100.0 * ann_vol,
        "max_dd_10bp_pct": 100.0 * max_dd,
        "calmar_10bp": float(calmar),
        "cvar95_monthly_pct": 100.0 * cvar95,
        "recession_ann_ret_pct": 100.0 * rec_ann_ret,
        "final_wealth_10bp": float(w[-1]),
        "ann_turnover_pct": 100.0 * float(12.0 * np.mean(to)),
        "mean_eq_weight": float(np.mean(weights[:, 0])),
        "jk_z_vs_prism": jk_z,
        "jk_p_vs_prism": jk_p,
    }


def evaluate_conformal_alerts(y_true: np.ndarray, alert: np.ndarray) -> Dict[str, float]:
    """Evaluate recession alert recall, expansion False Alarm Rate (FAR), precision, and F1."""
    y = y_true.astype(np.int64)
    a = alert.astype(np.int64)
    tp = int(np.sum((y == 1) & (a == 1)))
    fp = int(np.sum((y == 0) & (a == 1)))
    fn = int(np.sum((y == 1) & (a == 0)))
    tn = int(np.sum((y == 0) & (a == 0)))
    recall = tp / max(tp + fn, 1)
    far = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2.0 * prec * recall / max(prec + recall, 1e-12)
    return {
        "recall_pct": 100.0 * recall,
        "expansion_far_pct": 100.0 * far,
        "precision_pct": 100.0 * prec,
        "f1": float(f1),
        "alert_rate_pct": 100.0 * float(np.mean(a)),
    }
