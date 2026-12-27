"""
BW-RECESSION-PRISM: OP-16 6-Gate Verification Suite (US NBER + G7 OECD Recession & Macro-Hedge).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import copy
import hashlib
import json
import pathlib
import re

import numpy as np
import pytest

from recession_data import G7_COUNTRIES, G7_END, G7_OOS_START, US_END, US_OOS_START, US_START, load_recession_panels
from recession_prism_engine import (
    G7_MODELS,
    NBER_RECOGNITION_LAG,
    US_MODELS,
    run_task_a_us_recession,
    run_task_b1_g7_recession,
    run_task_b2_hedge_and_conformal,
)

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


from recession_metrics import evaluate_recession_probs

@pytest.fixture(scope="module")
def clean_run() -> dict:
    panels = load_recession_panels()
    base_a = run_task_a_us_recession(panels["us"], run_ml=False)  # type: ignore[arg-type]
    base_b1 = run_task_b1_g7_recession(panels["g7"], run_ml=False)  # type: ignore[arg-type]
    base_b2 = run_task_b2_hedge_and_conformal(panels["us"], base_a)  # type: ignore[arg-type]
    return {"panels": panels, "base_a": base_a, "base_b1": base_b1, "base_b2": base_b2}


def test_1_data_provenance_and_sha256_manifest() -> None:
    manifest_path = DATA_DIR / "manifest_sha256.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) >= 50, f"Expected >=50 official files, found {len(manifest)}"

    for fname, expected_sha in manifest.items():
        fp = DATA_DIR / fname
        assert fp.exists(), f"Missing file: {fname}"
        assert _sha256(fp) == expected_sha, f"SHA-256 mismatch on {fname}"

    panels = load_recession_panels()
    us = panels["us"]
    g7 = panels["g7"]
    assert len(us["dates"]) == 792 and us["dates"][0] == US_START and us["dates"][-1] == US_END
    assert len(us["dates"]) - us["dates"].index(US_OOS_START) == 672
    assert len(g7["dates"]) - g7["dates"].index(G7_OOS_START) == 360
    assert g7["countries"] == G7_COUNTRIES
    assert NBER_RECOGNITION_LAG == 12


def test_2_hostile_future_corruption_invariance_2012(clean_run: dict) -> None:
    panels = clean_run["panels"]
    base_a = clean_run["base_a"]
    base_b1 = clean_run["base_b1"]
    base_b2 = clean_run["base_b2"]

    # Long-only constraint check on Task B2 Macro-Hedge
    for m, w in base_b2["hedge_weights"].items():
        assert np.all(np.isfinite(w))
        assert float(np.min(w)) >= -1e-12, f"Short violation in {m}"
        assert float(np.max(np.sum(w, axis=1))) <= 1.0 + 1e-9, f"Leverage violation in {m}"

    us_cut = "2012-01"
    g7_cut = "2012-01"
    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20270101)

    u_idx = corrupted["us"]["dates"].index(us_cut)
    pre_us = base_a["oos_dates"].index(us_cut)
    corrupted["us"]["usrec"][u_idx:] = rng.integers(0, 2, size=len(corrupted["us"]["dates"]) - u_idx)
    for k in ["gs10", "tb3ms", "fedfunds", "baa", "aaa", "spastt", "unrate", "indpro", "payems", "houst",
              "cpiaucsl", "m2sl", "indpro_yoy", "payems_yoy", "houst_yoy", "cpi_yoy", "m2_yoy", "mkt_rf", "ust10_ex"]:
        corrupted["us"][k][u_idx:] += 22.0

    g_idx = corrupted["g7"]["dates"].index(g7_cut)
    pre_g7 = base_b1["oos_dates"].index(g7_cut)
    corrupted["g7"]["rec"][g_idx:] = rng.integers(0, 2, size=corrupted["g7"]["rec"][g_idx:].shape).astype(np.float64)
    for k in ["lt", "st", "eq", "ip_yoy", "cpi"]:
        corrupted["g7"][k][g_idx:] += 17.0

    ca = run_task_a_us_recession(corrupted["us"], run_ml=False)
    cb1 = run_task_b1_g7_recession(corrupted["g7"], run_ml=False)
    cb2 = run_task_b2_hedge_and_conformal(corrupted["us"], ca)

    for hk in ["h3m", "h6m", "h12m"]:
        for m in US_MODELS:
            d = float(np.max(np.abs(base_a["horizons"][hk]["probs"][m][:pre_us] - ca["horizons"][hk]["probs"][m][:pre_us])))
            assert d == 0.0, f"Hostile leakage in Task A {hk} {m}: {d:.6e}"
    for hk in ["h6m", "h12m"]:
        for m in G7_MODELS:
            d = float(np.max(np.abs(base_b1["horizons"][hk]["probs"][m][:pre_g7] - cb1["horizons"][hk]["probs"][m][:pre_g7])))
            assert d == 0.0, f"Hostile leakage in Task B1 {hk} {m}: {d:.6e}"
    for m in base_b2["hedge_weights"]:
        d = float(np.max(np.abs(base_b2["hedge_weights"][m][:pre_us] - cb2["hedge_weights"][m][:pre_us])))
        assert d == 0.0, f"Hostile leakage in Task B2 hedge {m}: {d:.6e}"


def test_3_saved_artifacts_and_exact_replay(clean_run: dict) -> None:
    sum_path = RESULTS_DIR / "bw_recession_prism_summary.json"
    npz_path = RESULTS_DIR / "recession_oos.npz"
    png_path = RESULTS_DIR / "bw_recession_prism_dashboard.png"
    assert sum_path.exists() and npz_path.exists() and png_path.exists()
    assert png_path.stat().st_size > 100_000

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["n_us_oos_months"] == 672
    assert summary["n_g7_oos_country_months"] == 2520
    assert summary["hostile_audit_2005"]["pass"] is True
    assert summary["hostile_audit_2005"]["max_total_drift"] == 0.0

    npz = np.load(npz_path, allow_pickle=False)
    y_us = npz["us_y_true"]
    for hk in ["h3m", "h6m", "h12m"]:
        for m in US_MODELS:
            p = npz[f"us_{hk}_{m}"]
            assert p.shape == (672,) and np.all(np.isfinite(p))
            met = evaluate_recession_probs(y_us, p)
            assert abs(met["auroc"] - summary["task_a_us_recession"][hk][m]["auroc"]) < 1e-10
            assert abs(met["brier"] - summary["task_a_us_recession"][hk][m]["brier"]) < 1e-10
            assert abs(met["log_loss"] - summary["task_a_us_recession"][hk][m]["log_loss"]) < 1e-10
    y_g7 = npz["g7_y_true"].ravel()
    for hk in ["h6m", "h12m"]:
        for m in G7_MODELS:
            p = npz[f"g7_{hk}_{m}"]
            assert p.shape == (360, 7) and np.all(np.isfinite(p))
            met = evaluate_recession_probs(y_g7, p.ravel())
            assert abs(met["auroc"] - summary["task_b1_g7_pooled"][hk][m]["auroc"]) < 1e-10
            assert abs(met["brier"] - summary["task_b1_g7_pooled"][hk][m]["brier"]) < 1e-10
    for m in summary["task_b2_macro_hedge"]:
        w = npz[f"HW_{m}"]
        assert w.shape == (672, 2) and np.all(np.isfinite(w))
        assert float(np.min(w)) >= -1e-12
        assert float(np.max(np.sum(w, axis=1))) <= 1.0 + 1e-9
    # Verify exact replay of deterministic non-ML baselines
    for hk in ["h3m", "h6m", "h12m"]:
        for m in ["Estrella_Mishkin_Probit", "Wright_TermFF_Probit", "Sahm_Unemp_Rule", "Credit_Spread_Probit", "L2_Logistic_Macro"]:
            assert float(np.max(np.abs(clean_run["base_a"]["horizons"][hk]["probs"][m] - npz[f"us_{hk}_{m}"]))) < 1e-10


def test_4_task_a_and_b1_recession_performance() -> None:
    summary = json.loads((RESULTS_DIR / "bw_recession_prism_summary.json").read_text(encoding="utf-8"))
    ta = summary["task_a_us_recession"]
    mean_auroc = float(np.mean([ta[hk]["BW_RECESSION_PRISM"]["auroc"] for hk in ["h3m", "h6m", "h12m"]]))
    assert mean_auroc > 0.83
    for hk in ["h3m", "h6m", "h12m"]:
        assert ta[hk]["BW_RECESSION_PRISM"]["auroc"] > 0.77
        assert ta[hk]["BW_RECESSION_PRISM"]["auroc"] > ta[hk]["Estrella_Mishkin_Probit"]["auroc"]
        assert ta[hk]["BW_RECESSION_PRISM"]["log_loss"] < ta[hk]["Estrella_Mishkin_Probit"]["log_loss"]
        assert ta[hk]["BW_RECESSION_PRISM"]["log_loss"] < ta[hk]["LightGBM_Macro"]["log_loss"]

    tb1 = summary["task_b1_g7_pooled"]
    for hk in ["h6m", "h12m"]:
        assert tb1[hk]["BW_G7_RECESSION_PRISM"]["auroc"] > tb1[hk]["G7_TermSpread_Probit"]["auroc"]
        assert tb1[hk]["BW_G7_RECESSION_PRISM"]["brier"] < tb1[hk]["G7_TermSpread_Probit"]["brier"]
        assert tb1[hk]["BW_G7_RECESSION_PRISM"]["log_loss"] < tb1[hk]["G7_TermSpread_Probit"]["log_loss"]


def test_5_task_b2_hedge_and_conformal_alerts() -> None:
    summary = json.loads((RESULTS_DIR / "bw_recession_prism_summary.json").read_text(encoding="utf-8"))
    hd = summary["task_b2_macro_hedge"]
    pr = hd["BW_RECESSION_PRISM_Hedge"]
    eq = hd["BuyHold_Equity"]
    assert pr["net_sharpe_10bp"] > eq["net_sharpe_10bp"]
    assert pr["max_dd_10bp_pct"] > eq["max_dd_10bp_pct"]

    al = summary["task_b2_conformal_alerts"]
    for hk in ["h6m", "h12m"]:
        assert al[hk]["prism_conf_far10"]["expansion_far_pct"] <= 15.0
        assert al[hk]["prism_conf_far05"]["expansion_far_pct"] <= 10.0


def test_6_public_cleanroom_hygiene_and_ast() -> None:
    cred_prefixes = ["sk" + "-proj-", "sk" + "-ant-", "AI" + "za", "gh" + "p_", "gh" + "o_"]
    local_path_pat = re.compile(r"([A-Za-z]:\\Users\\|/Users/|/home/)")
    forbidden_imports = {"tabpfn"}

    for fp in sorted(ROOT.glob("*")):
        if fp.suffix not in {".py", ".md"}:
            continue
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fp.name}"
        assert "\u2013" not in txt, f"En dash found in {fp.name}"
        for pref in cred_prefixes:
            assert pref not in txt, f"Credential-like prefix in {fp.name}"
        if fp.suffix == ".md":
            assert not local_path_pat.search(txt), f"Local path leaked in {fp.name}"
        if fp.suffix == ".py":
            tree = ast.parse(txt, filename=fp.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0].lower() not in forbidden_imports
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0].lower() not in forbidden_imports
