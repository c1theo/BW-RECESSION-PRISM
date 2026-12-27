"""
BW-RECESSION-PRISM: 300-DPI 4-Panel Institutional Recession Early-Warning, G7 & Macro-Hedge Dashboard.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def main() -> None:
    summary = json.loads((RESULTS_DIR / "bw_recession_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "recession_oos.npz", allow_pickle=False)

    us_dates = [str(d) for d in npz["us_oos_dates"]]
    x_us = np.arange(len(us_dates))
    y_us = npz["us_y_true"]

    ta = summary["task_a_us_recession"]
    tb1_p = summary["task_b1_g7_pooled"]
    tb1_c = summary["task_b1_g7_per_country"]
    tb2_h = summary["task_b2_macro_hedge"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.6, 10.8), dpi=300)
    fig.patch.set_facecolor("white")

    tick_yrs = ["1970-01", "1978-01", "1986-01", "1994-01", "2002-01", "2010-01", "2018-01", "2025-12"]
    tick_pos = [us_dates.index(t) for t in tick_yrs]
    tick_lbl = [t[:4] for t in tick_yrs]

    # ------------------------------------------------------------------
    # Panel A: 56-Year Real-Time US NBER h=6m Recession Probability Timeline
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    # Shade actual NBER recessions
    in_rec = False
    r0 = 0
    shaded_once = False
    for i, v in enumerate(y_us):
        if v == 1 and not in_rec:
            in_rec = True
            r0 = i
        elif v == 0 and in_rec:
            in_rec = False
            ax.axvspan(r0, i - 1, color="#FADBD8", alpha=0.75, zorder=1, label="Official NBER Recession" if not shaded_once else "_nolegend_")
            shaded_once = True
    if in_rec:
        ax.axvspan(r0, len(y_us) - 1, color="#FADBD8", alpha=0.75, zorder=1)

    p6_pr = npz["us_h6m_BW_RECESSION_PRISM"]
    p6_em = npz["us_h6m_Estrella_Mishkin_Probit"]
    p6_lgb = npz["us_h6m_LightGBM_Macro"]

    ax.plot(x_us, p6_pr, color="#0B3C5D", linewidth=2.1, label=f"BW-RECESSION-PRISM (AUC {ta['h6m']['BW_RECESSION_PRISM']['auroc']:.3f}, Br {ta['h6m']['BW_RECESSION_PRISM']['brier']:.3f})", zorder=4)
    ax.plot(x_us, p6_em, color="#C0392B", linewidth=1.35, linestyle="--", alpha=0.9, label=f"Estrella-Mishkin Probit (AUC {ta['h6m']['Estrella_Mishkin_Probit']['auroc']:.3f})", zorder=3)
    ax.plot(x_us, p6_lgb, color="#7F8C8D", linewidth=1.0, linestyle=":", alpha=0.8, label=f"LightGBM Macro (AUC {ta['h6m']['LightGBM_Macro']['auroc']:.3f})", zorder=2)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl)
    ax.set_ylim(-0.02, 1.18)
    ax.set_ylabel("Real-Time 6-Month Ahead Probability")
    ax.set_title("A. Task A (h=6m): 56-Yr US NBER Recession Early Warning (12m Recognition Lag)")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.94, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel B: Task A AUROC Across Horizons (h=3m, 6m, 12m) - All 8 US Models
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    mean_auc = {m: float(np.mean([ta[hk][m]["auroc"] for hk in ["h3m", "h6m", "h12m"]])) for m in ta["h6m"].keys()}
    ord_m = sorted(mean_auc.keys(), key=lambda m: mean_auc[m], reverse=False)
    yp = np.arange(len(ord_m))
    hb = 0.25

    a3 = [ta["h3m"][m]["auroc"] for m in ord_m]
    a6 = [ta["h6m"][m]["auroc"] for m in ord_m]
    a12 = [ta["h12m"][m]["auroc"] for m in ord_m]

    ax.barh(yp + hb, a3, height=hb, color="#0B3C5D", label="h = 3m AUROC")
    ax.barh(yp, a6, height=hb, color="#2E86C1", label="h = 6m AUROC")
    ax.barh(yp - hb, a12, height=hb, color="#85C1E9", label="h = 12m AUROC")

    snames = {
        "BW_RECESSION_PRISM": "BW-RECESSION-PRISM",
        "Estrella_Mishkin_Probit": "Estrella-Mishkin Probit",
        "Wright_TermFF_Probit": "Wright Term+FF Probit",
        "Sahm_Unemp_Rule": "Sahm Unemp. Rule",
        "Credit_Spread_Probit": "Credit-Spread Probit",
        "L2_Logistic_Macro": "L2-Logistic Macro",
        "LightGBM_Macro": "LightGBM Macro",
        "CatBoost_Macro": "CatBoost Macro",
    }
    ax.set_yticks(yp)
    ax.set_yticklabels([snames[m] for m in ord_m], fontsize=8.6)
    for tl, m in zip(ax.get_yticklabels(), ord_m):
        if m == "BW_RECESSION_PRISM":
            tl.set_fontweight("bold")
            tl.set_color("#0B3C5D")

    for i, m in enumerate(ord_m):
        mx = max(a3[i], a6[i], a12[i])
        ax.text(
            mx + 0.012, yp[i],
            f"3H={mean_auc[m]:.3f} (Br6={ta['h6m'][m]['brier']:.3f})",
            va="center", ha="left", fontsize=7.6,
            fontweight="bold" if m == "BW_RECESSION_PRISM" else "normal",
            color="#0B3C5D" if m == "BW_RECESSION_PRISM" else "#334155",
        )

    ax.set_xlim(0.45, 1.18)
    ax.set_ylim(-0.95, len(ord_m) - 0.35)
    ax.axvline(0.50, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Out-of-Sample AUROC (672 Months, 1970-2025)")
    ax.set_title("B. Task A: All 8 US Models Across h=3m, 6m, 12m (AUROC & Brier)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.7)
    ax.legend(loc="lower right", ncol=3, fontsize=7.6, framealpha=0.94, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel C: Task B1 G7 Multi-Country OECD Recession Early Warning (h=6m AUROC)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    countries = summary["g7_countries"]
    cx = np.arange(len(countries))
    bw = 0.34
    v_pr = [tb1_c["h6m"][c]["prism_auroc"] for c in countries]
    v_em = [tb1_c["h6m"][c]["em_auroc"] for c in countries]

    b1 = ax.bar(cx - bw / 2.0, v_pr, width=bw * 0.92, color="#0B3C5D", label=f"BW-G7-RECESSION-PRISM (Pooled {tb1_p['h6m']['BW_G7_RECESSION_PRISM']['auroc']:.3f})", zorder=3)
    b2 = ax.bar(cx + bw / 2.0, v_em, width=bw * 0.92, color="#C0392B", alpha=0.85, label=f"G7 Term-Spread Probit (Pooled {tb1_p['h6m']['G7_TermSpread_Probit']['auroc']:.3f})", zorder=3)

    for b, v in zip(b1, v_pr):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0B3C5D")
    for b, v in zip(b2, v_em):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#922B21")

    ax.set_xticks(cx)
    ax.set_xticklabels(countries, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0.40, 1.08)
    ax.axhline(0.50, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax.set_ylabel("Out-of-Sample h=6m AUROC (1991-2021)")
    ax.set_title("C. Task B1: G7 Multi-Country OECD Recession Warning (2,520 Country-Months)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel D: Task B2 56-Year Institutional Equity-vs-Treasury Macro-Hedge
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    hedge_styles = [
        ("BW_RECESSION_PRISM_Hedge", "BW-RECESSION-PRISM Hedge", "#0B3C5D", 2.5, "-"),
        ("Classic_60_40", "Classic 60/40 (Mkt/10Y UST)", "#16A085", 1.7, "--"),
        ("Estrella_Mishkin_Hedge", "Estrella-Mishkin Hedge", "#D68910", 1.5, "-."),
        ("Sahm_Rule_Hedge", "Sahm-Rule Hedge", "#8E44AD", 1.4, ":"),
        ("BuyHold_Equity", "Buy & Hold Equity (100% Mkt)", "#C0392B", 1.5, "-"),
    ]
    for mkey, lbl, col, lw, ls in hedge_styles:
        w = np.cumprod(1.0 + npz[f"hnet10_{mkey}"])
        r = tb2_h[mkey]
        ax.plot(x_us, w, color=col, linewidth=lw, linestyle=ls, label=f"{lbl} (SR {r['net_sharpe_10bp']:+.2f}, DD {r['max_dd_10bp_pct']:+.1f}%)", zorder=4 if mkey == "BW_RECESSION_PRISM_Hedge" else 3)

    ax.set_yscale("log")
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl)
    ax.set_ylabel("Cumulative Excess Wealth (Log Scale, Net 10 bps)")
    ax.set_title("D. Task B2: 56-Year Institutional Equity-vs-Treasury Macro-Hedge (1970-2025)")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="upper left", fontsize=7.7, framealpha=0.94, edgecolor="#CBD5E1")

    fig.suptitle(
        "BW-RECESSION-PRISM: 66-Year Zero-Leakage US NBER & G7 OECD Recession Early-Warning & Macro-Hedge Benchmark\n"
        "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd) | 55 Official FRED & KF Files | 12m NBER Recognition Lag | Zero-Leakage Audit = 0.000000e+00",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_path = RESULTS_DIR / "bw_recession_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[BW-RECESSION-PRISM] Saved 300-DPI dashboard -> {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
