"""
BW-RECESSION-PRISM: Main 66-Year US NBER & G7 OECD Benchmark Runner & Hostile Corruption Audit.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import json
import pathlib
import time
from typing import Dict, List

import numpy as np

from recession_data import (
    G7_COUNTRIES,
    G7_END,
    G7_OOS_START,
    US_END,
    US_OOS_START,
    US_START,
    load_recession_panels,
)
from recession_metrics import (
    compute_hedge_series,
    evaluate_conformal_alerts,
    evaluate_macro_hedge,
    evaluate_recession_probs,
)
from recession_prism_engine import (
    G7_MODELS,
    NBER_RECOGNITION_LAG,
    US_MODELS,
    run_task_a_us_recession,
    run_task_b1_g7_recession,
    run_task_b2_hedge_and_conformal,
)

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def run_hostile_corruption_audit(
    panels: Dict[str, object],
    base_a: Dict[str, object],
    base_b1: Dict[str, object],
    base_b2: Dict[str, object],
    us_cutoff: str = "2005-01",
    g7_cutoff: str = "2010-01",
) -> Dict[str, object]:
    """
    Corrupt ALL future US + G7 recession targets, rates, equity, macro series >= cutoff
    and verify exact 0.000000e+00 drift on ALL pre-cutoff predictions, hedge weights, and alerts.
    """
    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20261231)

    us_dates: List[str] = corrupted["us"]["dates"]  # type: ignore[index]
    u_idx = us_dates.index(us_cutoff)
    pre_us = base_a["oos_dates"].index(us_cutoff)  # type: ignore[union-attr]

    # Corrupt US recession labels & predictors >= us_cutoff
    corrupted["us"]["usrec"][u_idx:] = rng.integers(0, 2, size=len(us_dates) - u_idx)
    for k in ["gs10", "tb3ms", "fedfunds", "baa", "aaa", "spastt", "unrate", "indpro", "payems", "houst",
              "cpiaucsl", "m2sl", "indpro_yoy", "payems_yoy", "houst_yoy", "cpi_yoy", "m2_yoy", "mkt_rf", "ust10_ex"]:
        corrupted["us"][k][u_idx:] += rng.uniform(5.0, 25.0, size=len(us_dates) - u_idx)

    g7_dates: List[str] = corrupted["g7"]["dates"]  # type: ignore[index]
    g_idx = g7_dates.index(g7_cutoff)
    pre_g7 = base_b1["oos_dates"].index(g7_cutoff)  # type: ignore[union-attr]
    corrupted["g7"]["rec"][g_idx:] = rng.integers(0, 2, size=corrupted["g7"]["rec"][g_idx:].shape).astype(np.float64)
    for k in ["lt", "st", "eq", "ip_yoy", "cpi"]:
        corrupted["g7"][k][g_idx:] += 19.5

    ca = run_task_a_us_recession(corrupted["us"], run_ml=True)  # type: ignore[arg-type]
    cb1 = run_task_b1_g7_recession(corrupted["g7"], run_ml=True)  # type: ignore[arg-type]
    cb2 = run_task_b2_hedge_and_conformal(corrupted["us"], ca)  # type: ignore[arg-type]

    max_a = 0.0
    for hk in ["h3m", "h6m", "h12m"]:
        for m in US_MODELS:
            d = float(np.max(np.abs(base_a["horizons"][hk]["probs"][m][:pre_us] - ca["horizons"][hk]["probs"][m][:pre_us])))
            max_a = max(max_a, d)

    max_b1 = 0.0
    for hk in ["h6m", "h12m"]:
        for m in G7_MODELS:
            d = float(np.max(np.abs(base_b1["horizons"][hk]["probs"][m][:pre_g7] - cb1["horizons"][hk]["probs"][m][:pre_g7])))
            max_b1 = max(max_b1, d)

    max_b2 = 0.0
    for m in base_b2["hedge_weights"]:
        d = float(np.max(np.abs(base_b2["hedge_weights"][m][:pre_us] - cb2["hedge_weights"][m][:pre_us])))
        max_b2 = max(max_b2, d)
    for hk in ["h6m", "h12m"]:
        for ak in base_b2["conformal_alerts"][hk]:
            d = float(np.max(np.abs(base_b2["conformal_alerts"][hk][ak][:pre_us] - cb2["conformal_alerts"][hk][ak][:pre_us])))
            max_b2 = max(max_b2, d)

    tot = max(max_a, max_b1, max_b2)
    return {
        "us_cutoff": us_cutoff,
        "g7_cutoff": g7_cutoff,
        "n_pre_us": pre_us,
        "n_pre_g7": pre_g7,
        "max_task_a_drift": max_a,
        "max_task_b1_drift": max_b1,
        "max_task_b2_drift": max_b2,
        "max_total_drift": tot,
        "pass": bool(tot == 0.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    panels = load_recession_panels()
    res_a = run_task_a_us_recession(panels["us"], run_ml=True)  # type: ignore[arg-type]
    res_b1 = run_task_b1_g7_recession(panels["g7"], run_ml=True)  # type: ignore[arg-type]
    res_b2 = run_task_b2_hedge_and_conformal(panels["us"], res_a)  # type: ignore[arg-type]

    # Evaluate Task A (US NBER h=3m, 6m, 12m)
    task_a_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for h in [3, 6, 12]:
        hk = f"h{h}m"
        yt = res_a["horizons"][hk]["y_true"]
        ref = res_a["horizons"][hk]["probs"]["BW_RECESSION_PRISM"]
        task_a_res[hk] = {}
        for m in US_MODELS:
            task_a_res[hk][m] = evaluate_recession_probs(
                yt, res_a["horizons"][hk]["probs"][m],
                ref_pred=None if m == "BW_RECESSION_PRISM" else ref,
                hac_lag=h,
            )

    # Evaluate Task B1 (G7 Multi-Country Pooled & Per-Country h=6m, 12m)
    task_b1_pooled: Dict[str, Dict[str, Dict[str, float]]] = {}
    task_b1_per_country: Dict[str, Dict[str, Dict[str, float]]] = {}
    for h in [6, 12]:
        hk = f"h{h}m"
        yt_mat = res_b1["horizons"][hk]["y_true"]  # (360, 7)
        ref_mat = res_b1["horizons"][hk]["probs"]["BW_G7_RECESSION_PRISM"]
        task_b1_pooled[hk] = {}
        for m in G7_MODELS:
            pm = res_b1["horizons"][hk]["probs"][m]
            task_b1_pooled[hk][m] = evaluate_recession_probs(
                yt_mat.ravel(), pm.ravel(),
                ref_pred=None if m == "BW_G7_RECESSION_PRISM" else ref_mat.ravel(),
                hac_lag=h,
            )
        task_b1_per_country[hk] = {}
        for ci, cc in enumerate(G7_COUNTRIES):
            yc = yt_mat[:, ci]
            p_pr = ref_mat[:, ci]
            p_em = res_b1["horizons"][hk]["probs"]["G7_TermSpread_Probit"][:, ci]
            m_pr = evaluate_recession_probs(yc, p_pr, ref_pred=None, hac_lag=h)
            m_em = evaluate_recession_probs(yc, p_em, ref_pred=p_pr, hac_lag=h)
            task_b1_per_country[hk][cc] = {
                "prism_auroc": m_pr["auroc"],
                "prism_brier": m_pr["brier"],
                "em_auroc": m_em["auroc"],
                "em_brier": m_em["brier"],
                "delong_p": m_em["delong_p_vs_prism"],
            }

    # Evaluate Task B2a (Macro-Hedge) & B2b (Conformal Alerts)
    ex_mat = res_b2["excess_ret"]
    usrec_oos = res_b2["usrec_oos"]
    prism_h10, _ = compute_hedge_series(res_b2["hedge_weights"]["BW_RECESSION_PRISM_Hedge"], ex_mat, tc_bps=10.0)
    task_b2_hedge: Dict[str, Dict[str, float]] = {}
    hedge_net10: Dict[str, np.ndarray] = {}
    for m, w in res_b2["hedge_weights"].items():
        r10, _ = compute_hedge_series(w, ex_mat, tc_bps=10.0)
        hedge_net10[m] = r10
        task_b2_hedge[m] = evaluate_macro_hedge(
            w, ex_mat, usrec_oos,
            ref_net10=None if m == "BW_RECESSION_PRISM_Hedge" else prism_h10,
        )

    task_b2_conformal: Dict[str, Dict[str, Dict[str, float]]] = {}
    for hk in ["h6m", "h12m"]:
        task_b2_conformal[hk] = {}
        for ak, al in res_b2["conformal_alerts"][hk].items():
            task_b2_conformal[hk][ak] = evaluate_conformal_alerts(usrec_oos, al)

    audit_2005 = run_hostile_corruption_audit(panels, res_a, res_b1, res_b2, us_cutoff="2005-01", g7_cutoff="2010-01")
    elapsed = time.perf_counter() - t0

    summary = {
        "benchmark_name": "BW-RECESSION-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": len(json.loads((ROOT / "data" / "manifest_sha256.json").read_text(encoding="utf-8"))),
        "nber_recognition_lag_months": NBER_RECOGNITION_LAG,
        "us_sample_window": f"{US_START}..{US_END}",
        "us_oos_window": f"{US_OOS_START}..{US_END}",
        "n_us_oos_months": len(res_a["oos_dates"]),
        "g7_countries": G7_COUNTRIES,
        "g7_oos_window": f"{G7_OOS_START}..{G7_END}",
        "n_g7_oos_country_months": len(res_b1["oos_dates"]) * len(G7_COUNTRIES),
        "task_a_us_recession": task_a_res,
        "task_b1_g7_pooled": task_b1_pooled,
        "task_b1_g7_per_country": task_b1_per_country,
        "task_b2_macro_hedge": task_b2_hedge,
        "task_b2_conformal_alerts": task_b2_conformal,
        "hostile_audit_2005": audit_2005,
        "runtime_sec": round(elapsed, 2),
    }
    (RESULTS_DIR / "bw_recession_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    npz_payload: Dict[str, np.ndarray] = {
        "us_oos_dates": np.array(res_a["oos_dates"]),
        "us_y_true": usrec_oos,
        "g7_oos_dates": np.array(res_b1["oos_dates"]),
        "g7_countries": np.array(G7_COUNTRIES),
        "g7_y_true": res_b1["horizons"]["h6m"]["y_true"],
        "hedge_excess_ret": ex_mat,
    }
    for hk in ["h3m", "h6m", "h12m"]:
        for m in US_MODELS:
            npz_payload[f"us_{hk}_{m}"] = res_a["horizons"][hk]["probs"][m]
    for hk in ["h6m", "h12m"]:
        for m in G7_MODELS:
            npz_payload[f"g7_{hk}_{m}"] = res_b1["horizons"][hk]["probs"][m]
    for m, w in res_b2["hedge_weights"].items():
        npz_payload[f"HW_{m}"] = w
        npz_payload[f"hnet10_{m}"] = hedge_net10[m]
    for hk in ["h6m", "h12m"]:
        for ak, al in res_b2["conformal_alerts"][hk].items():
            npz_payload[f"al_{hk}_{ak}"] = al

    np.savez_compressed(RESULTS_DIR / "recession_oos.npz", **npz_payload)

    print(f"\n[BW-RECESSION-PRISM] Completed in {elapsed:.1f}s")
    print(f"Hostile Audit (US>=2005-01, G7>=2010-01): max_drift={audit_2005['max_total_drift']:.6e} PASS={audit_2005['pass']}\n")
    for hk in ["h3m", "h6m", "h12m"]:
        print(f"=== TASK A ({hk}): 56-Yr US NBER Recession Early Warning (1970-2025, 672 OOS mos, 12m NBER lag) ===")
        print(f"{'Model':25s} | {'AUROC':>6s} | {'AUPRC':>6s} | {'Brier':>7s} | {'LogLos':>7s} | {'ECE':>6s} | {'DeLong p':>8s} | {'DM-Br p':>8s}")
        print("-" * 92)
        for m in sorted(US_MODELS, key=lambda x: task_a_res[hk][x]["auroc"], reverse=True):
            r = task_a_res[hk][m]
            print(f"{m:25s} | {r['auroc']:.4f} | {r['auprc']:.4f} | {r['brier']:.5f} | {r['log_loss']:.5f} | {r['ece']:.4f} | {r['delong_p_vs_prism']:8.4f} | {r['dm_brier_p_vs_prism']:8.4f}")
        print()

    for hk in ["h6m", "h12m"]:
        print(f"=== TASK B1 ({hk}): 30-Yr G7 Pooled OECD Recession Warning (1991-07..2021-06, 2,520 country-mos) ===")
        for m in sorted(G7_MODELS, key=lambda x: task_b1_pooled[hk][x]["auroc"], reverse=True):
            r = task_b1_pooled[hk][m]
            print(f"  {m:23s} | AUROC={r['auroc']:.4f} | AUPRC={r['auprc']:.4f} | Brier={r['brier']:.5f} | LL={r['log_loss']:.5f} | ECE={r['ece']:.4f} | DL_p={r['delong_p_vs_prism']:.4f} | DM_p={r['dm_brier_p_vs_prism']:.4f}")

    print("\n=== TASK B2a: 56-Yr Institutional Equity-vs-Treasury Macro-Hedge (672 OOS mos, 10 & 25 bps TC) ===")
    for m in sorted(task_b2_hedge.keys(), key=lambda x: task_b2_hedge[x]["net_sharpe_10bp"], reverse=True):
        r = task_b2_hedge[m]
        print(f"  {m:25s} | SR10={r['net_sharpe_10bp']:+.3f} | SR25={r['net_sharpe_25bp']:+.3f} | Sort={r['sortino_10bp']:+.2f} | DD={r['max_dd_10bp_pct']:+5.1f}% | Cal={r['calmar_10bp']:.2f} | CVaR5={r['cvar95_monthly_pct']:+5.2f}% | RecRet={r['recession_ann_ret_pct']:+5.1f}% | TO={r['ann_turnover_pct']:4.0f}% | JK_p={r['jk_p_vs_prism']:.4f}")

    print("\n=== TASK B2b: Split-Conformal False-Alarm-Bounded Recession Alerts (US 1970-2025) ===")
    for hk in ["h6m", "h12m"]:
        for ak, r in task_b2_conformal[hk].items():
            print(f"  {hk} {ak:18s} | Recall={r['recall_pct']:5.1f}% | ExpFAR={r['expansion_far_pct']:5.2f}% | Prec={r['precision_pct']:5.1f}% | F1={r['f1']:.3f}")


if __name__ == "__main__":
    main()
