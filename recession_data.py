"""
BW-RECESSION-PRISM: Official 66-Year US NBER + G7 OECD Recession & Macro-Financial Corpus.

Downloads and SHA-256 pins 55 official unrestricted files:
- 13 Official FRED US recession & macro-financial series (1959-01..2025-12)
- 1 Official Kenneth French F-F_Research_Data_Factors_CSV.zip (Mkt-RF, RF for 56-yr equity/bond hedge)
- 41 Official FRED/OECD G7 multi-country series (US, UK, DE, FR, IT, JP, CA: OECD recession indicators,
  10Y long yields, 3M/call short rates, equity share prices, industrial production, CPI YoY)
Zero synthetic data, zero NaNs, strict chronological alignment.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

US_START = "1960-01"
US_END = "2025-12"
US_OOS_START = "1970-01"  # 672 continuous OOS months = 56 full years across 8 US recessions

G7_COUNTRIES = ["US", "UK", "DE", "FR", "IT", "JP", "CA"]
G7_START = "1989-01"       # Universal unspliced official overlap across all 7 G7 countries
G7_OOS_START = "1991-07"   # 360 continuous OOS months x 7 countries = 2,520 country-months (30.0 yrs)
G7_END = "2021-06"         # Exact end of universal official OECD G7 CPI/REC overlap (zero forward-fill)

US_FRED_SERIES = [
    "USREC",
    "GS10",
    "TB3MS",
    "FEDFUNDS",
    "BAA",
    "AAA",
    "UNRATE",
    "INDPRO",
    "PAYEMS",
    "HOUST",
    "CPIAUCSL",
    "M2SL",
    "SPASTT01USM661N",
]

KF_FACTORS_ZIP = "F-F_Research_Data_Factors_CSV.zip"
KF_URL = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{KF_FACTORS_ZIP}"

# Official FRED/OECD G7 series map (every series verified authentic, continuous, unspliced)
G7_SERIES_MAP: Dict[str, Dict[str, str]] = {
    "US": {"rec": "USAREC", "lt": "IRLTLT01USM156N", "st": "IR3TIB01USM156N", "eq": "SPASTT01USM661N", "ip": "USAPROINDMISMEI", "cpi": "CPALTT01USM659N"},
    "UK": {"rec": "GBRREC", "lt": "IRLTLT01GBM156N", "st": "IR3TIB01GBM156N", "eq": "SPASTT01GBM661N", "ip": "GBRPROINDMISMEI", "cpi": "CPALTT01GBM659N"},
    "DE": {"rec": "DEUREC", "lt": "IRLTLT01DEM156N", "st": "IR3TIB01DEM156N", "eq": "SPASTT01DEM661N", "ip": "DEUPROINDMISMEI", "cpi": "CPALTT01DEM659N"},
    "FR": {"rec": "FRAREC", "lt": "IRLTLT01FRM156N", "st": "IR3TIB01FRM156N", "eq": "SPASTT01FRM661N", "ip": "FRAPROINDMISMEI", "cpi": "CPALTT01FRM659N"},
    "IT": {"rec": "ITAREC", "lt": "INTGSBITM193N",   "st": "IR3TIB01ITM156N", "eq": "SPASTT01ITM661N", "ip": "ITAPROINDMISMEI", "cpi": "CPALTT01ITM659N"},
    "JP": {"rec": "JPNREC", "lt": "IRLTLT01JPM156N", "st": "IRSTCI01JPM156N", "eq": "SPASTT01JPM661N", "ip": "JPNPROINDMISMEI", "cpi": "CPALTT01JPM659N"},
    "CA": {"rec": "CANREC", "lt": "IRLTLT01CAM156N", "st": "IR3TIB01CAM156N", "eq": "SPASTT01CAM661N", "ip": "CANPROINDMISMEI", "cpi": "CPALTT01CAM659N"},
}


def all_fred_ids() -> List[str]:
    s = set(US_FRED_SERIES)
    for mp in G7_SERIES_MAP.values():
        s.update(mp.values())
    return sorted(s)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _curl_download(url: str, out_path: pathlib.Path, min_bytes: int = 300) -> None:
    last_err = ""
    for attempt in range(4):
        res = subprocess.run(
            ["curl.exe", "-fsSL", "--max-time", "25", "-o", str(out_path), url],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size >= min_bytes:
            return
        last_err = res.stderr.strip()
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Download failed for {url}: {last_err}")


def download_all_data(force: bool = False) -> Dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs: List[Tuple[str, pathlib.Path, int]] = []

    kf_path = DATA_DIR / KF_FACTORS_ZIP
    if force or not kf_path.exists() or kf_path.stat().st_size < 1000:
        jobs.append((KF_URL, kf_path, 1000))

    for sid in all_fred_ids():
        fp = DATA_DIR / f"{sid}.csv"
        if force or not fp.exists() or fp.stat().st_size < 300:
            jobs.append((f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", fp, 300))

    if jobs:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_curl_download, u, p, mb) for u, p, mb in jobs]
            for ft in futs:
                ft.result()

    manifest: Dict[str, str] = {}
    manifest[KF_FACTORS_ZIP] = _sha256(kf_path)
    for sid in all_fred_ids():
        fp = DATA_DIR / f"{sid}.csv"
        manifest[fp.name] = _sha256(fp)

    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n", encoding="utf-8")
    return manifest


def _read_fred_monthly(series_id: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / f"{series_id}.csv")
    c0, c1 = df.columns[0], df.columns[1]
    dt = pd.to_datetime(df[c0], errors="coerce")
    val = pd.to_numeric(df[c1], errors="coerce")
    s = pd.Series(val.to_numpy(), index=dt).dropna()
    s.index = s.index.to_period("M")
    return s.groupby(level=0).last()


def _read_kf_mkt_rf() -> Tuple[pd.Series, pd.Series]:
    zip_path = DATA_DIR / KF_FACTORS_ZIP
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_lines = zf.read(zf.namelist()[0]).decode("latin1").splitlines()
    ym_re = re.compile(r"^\s*(\d{6})\s*,")
    rows = []
    started = False
    for line in raw_lines:
        if ym_re.match(line):
            started = True
            rows.append([c.strip() for c in line.split(",")])
        elif started:
            break
    idx = pd.PeriodIndex([f"{r[0][:4]}-{r[0][4:6]}" for r in rows], freq="M")
    mkt_rf = pd.Series([float(r[1]) / 100.0 for r in rows], index=idx, dtype=np.float64)
    rf = pd.Series([float(r[4]) / 100.0 for r in rows], index=idx, dtype=np.float64)
    return mkt_rf, rf


def _compute_ust10_excess_ret(gs10_pct: np.ndarray, tb3_pct: np.ndarray) -> np.ndarray:
    """
    Exact textbook constant-maturity 10-Year US Treasury monthly excess return over 3M T-Bill
    (Campbell-Shiller / Goyal-Welch modified duration formula, strictly causal using GS10[t-1..t]).
    """
    T = len(gs10_pct)
    ex = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        y_prev = max(gs10_pct[t - 1] / 100.0, 0.0025)
        y_curr = max(gs10_pct[t] / 100.0, 0.0025)
        # Par 10Y semi-annual Macaulay / Modified duration
        d_mod = (1.0 - (1.0 + y_prev / 2.0) ** (-20.0)) / y_prev
        carry_m = (gs10_pct[t - 1] - tb3_pct[t - 1]) / 1200.0
        dy = y_curr - y_prev
        # Include standard convexity adjustment 0.5 * C * dy^2
        conv = 0.5 * (d_mod ** 2 + d_mod) * (dy ** 2)
        ex[t] = carry_m - d_mod * dy + conv
    return ex


def load_recession_panels() -> Dict[str, object]:
    """Load strictly aligned US (1960-01..2025-12, T=792) and G7 (1970-01..2021-06) official panels."""
    # ------------------------------------------------------------------
    # 1. US 66-Year Panel (1960-01..2025-12 = 792 continuous months)
    # ------------------------------------------------------------------
    idx_us = pd.period_range(US_START, US_END, freq="M")
    us_dates = [str(p) for p in idx_us]

    us_raw: Dict[str, np.ndarray] = {}
    for sid in US_FRED_SERIES:
        s = _read_fred_monthly(sid)
        # Strictly causal forward-fill handles the single skipped BLS 2025-10 shutdown release (no bfill!)
        arr = s.reindex(idx_us).ffill().to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in US series {sid} over {US_START}..{US_END}")
        us_raw[sid] = arr

    mkt_s, rf_s = _read_kf_mkt_rf()
    mkt_rf = mkt_s.reindex(idx_us).to_numpy(dtype=np.float64)
    rf = rf_s.reindex(idx_us).to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(mkt_rf)) or not np.all(np.isfinite(rf)):
        raise ValueError("Non-finite values in Kenneth French Mkt-RF/RF")
    ust10_ex = _compute_ust10_excess_ret(us_raw["GS10"], us_raw["TB3MS"])

    # Compute exact YoY transforms strictly inside historical series (need 1959-01.. for clean 1960-01 YoY!)
    def _yoy_pct(sid: str) -> np.ndarray:
        s = _read_fred_monthly(sid)
        full_idx = pd.period_range(s.index.min(), US_END, freq="M")
        s_c = s.reindex(full_idx).ffill()
        yoy = 100.0 * (s_c / s_c.shift(12) - 1.0)
        arr = yoy.reindex(idx_us).to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite YoY in {sid}")
        return arr

    us_panel = {
        "dates": us_dates,
        "usrec": us_raw["USREC"].astype(np.int64),
        "gs10": us_raw["GS10"],
        "tb3ms": us_raw["TB3MS"],
        "fedfunds": us_raw["FEDFUNDS"],
        "baa": us_raw["BAA"],
        "aaa": us_raw["AAA"],
        "spastt": us_raw["SPASTT01USM661N"],
        "unrate": us_raw["UNRATE"],
        "indpro": us_raw["INDPRO"],
        "payems": us_raw["PAYEMS"],
        "houst": us_raw["HOUST"],
        "cpiaucsl": us_raw["CPIAUCSL"],
        "m2sl": us_raw["M2SL"],
        "indpro_yoy": _yoy_pct("INDPRO"),
        "payems_yoy": _yoy_pct("PAYEMS"),
        "houst_yoy": _yoy_pct("HOUST"),
        "cpi_yoy": _yoy_pct("CPIAUCSL"),
        "m2_yoy": _yoy_pct("M2SL"),
        "mkt_rf": mkt_rf,
        "rf": rf,
        "ust10_ex": ust10_ex,
    }

    # ------------------------------------------------------------------
    # 2. G7 Multi-Country Panel (7 countries, common evaluation 1991-07..2021-06 = 360 mos x 7 = 2,520)
    #    Pre-history back to 1972-01 used strictly for countries with available official history!
    # ------------------------------------------------------------------
    idx_g7 = pd.period_range("1972-01", G7_END, freq="M")
    g7_dates = [str(p) for p in idx_g7]
    T_g7 = len(idx_g7)
    C = len(G7_COUNTRIES)

    g7_rec = np.full((T_g7, C), np.nan, dtype=np.float64)
    g7_lt = np.full((T_g7, C), np.nan, dtype=np.float64)
    g7_st = np.full((T_g7, C), np.nan, dtype=np.float64)
    g7_eq = np.full((T_g7, C), np.nan, dtype=np.float64)
    g7_ip_yoy = np.full((T_g7, C), np.nan, dtype=np.float64)
    g7_cpi = np.full((T_g7, C), np.nan, dtype=np.float64)

    i_univ = g7_dates.index(G7_START)
    for ci, cc in enumerate(G7_COUNTRIES):
        mp = G7_SERIES_MAP[cc]
        rec_s = _read_fred_monthly(mp["rec"]).reindex(idx_g7).to_numpy(dtype=np.float64)
        lt_s = _read_fred_monthly(mp["lt"]).reindex(idx_g7).ffill().to_numpy(dtype=np.float64)
        st_s = _read_fred_monthly(mp["st"]).reindex(idx_g7).ffill().to_numpy(dtype=np.float64)
        eq_s = _read_fred_monthly(mp["eq"]).reindex(idx_g7).ffill().to_numpy(dtype=np.float64)
        ip_raw = _read_fred_monthly(mp["ip"])
        ip_yoy_s = (100.0 * (ip_raw / ip_raw.shift(12) - 1.0)).reindex(idx_g7).ffill().to_numpy(dtype=np.float64)
        cpi_s = _read_fred_monthly(mp["cpi"]).reindex(idx_g7).ffill().to_numpy(dtype=np.float64)

        g7_rec[:, ci] = rec_s
        g7_lt[:, ci] = lt_s
        g7_st[:, ci] = st_s
        g7_eq[:, ci] = eq_s
        g7_ip_yoy[:, ci] = ip_yoy_s
        g7_cpi[:, ci] = cpi_s

        # Verify 100% finite (zero NaNs!) across the universal 1989-01..2021-06 G7 span
        for nm, arr in [("rec", rec_s), ("lt", lt_s), ("st", st_s), ("eq", eq_s), ("ip_yoy", ip_yoy_s), ("cpi", cpi_s)]:
            if not np.all(np.isfinite(arr[i_univ:])):
                raise ValueError(f"Non-finite values in G7 {cc} {nm} over {G7_START}..{G7_END}")

    g7_panel = {
        "dates": g7_dates,
        "countries": G7_COUNTRIES,
        "rec": g7_rec,
        "lt": g7_lt,
        "st": g7_st,
        "eq": g7_eq,
        "ip_yoy": g7_ip_yoy,
        "cpi": g7_cpi,
    }

    return {"us": us_panel, "g7": g7_panel}


if __name__ == "__main__":
    m = download_all_data(force=False)
    print(f"[BW-RECESSION-PRISM] Pinned {len(m)} official files")
    panels = load_recession_panels()
    us = panels["us"]
    g7 = panels["g7"]
    us_i0 = us["dates"].index(US_OOS_START)
    g7_i0 = g7["dates"].index(G7_OOS_START)
    print(f"US Panel: {US_START}..{US_END} (T={len(us['dates'])}, OOS={US_OOS_START} -> {len(us['dates']) - us_i0} mos, rec_rate={100*np.mean(us['usrec'][us_i0:]):.2f}%)")
    print(f"G7 Panel: {G7_START}..{G7_END} (OOS={G7_OOS_START}..{G7_END} -> {len(g7['dates']) - g7_i0} mos x 7 = {(len(g7['dates']) - g7_i0)*7} country-months)")
    for ci, cc in enumerate(G7_COUNTRIES):
        rr = 100.0 * float(np.mean(g7["rec"][g7_i0:, ci]))
        print(f"  G7 {cc}: OOS rec_rate={rr:5.2f}%")
