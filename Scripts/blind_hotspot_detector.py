"""
blind_hotspot_detector.py  —  Blind rogue hotspot detection & localization.

Reads raw iw-scan .log files directly from the Blind Trials folder tree:

    Blind Trials/
    └── 22_02_2026/
        └── Evening/
            └── 2026_02_22_16_54_49_0/
                ├── 1.log … 39.log

Detection is fully blind — no prior SSID blacklist. Based on:
  1. Online MAC-vendor (OUI) lookup  →  mobile-device vendors are flagged.
  2. Locally-administered MAC bit    →  randomized/privacy MACs are flagged.
  3. SSID pattern scoring            →  hotspot patterns boost the score;
                                        known-infrastructure SSIDs lower it.

Localization uses 4 algorithms:  WCL · ExpWCL · LS+Huber · Ensemble

Usage
-----
    python blind_hotspot_detector.py [blind_trials_root]

    blind_trials_root : path to the "Blind Trials" directory.
                        Default: <script parent>/../Blind Trials

    Optional env var  : MAC_LOOKUP_API_KEY
                        macaddress.io key (1 000 req/month free).
                        Without it: macvendors.com (1 000 req/day, no key).

Outputs
-------
    <blind_trials_root>/blind_detection_results.csv
    <blind_trials_root>/blind_detection_scored_aps.csv
"""

import os
import sys
import re
import time
import itertools
import pathlib
import warnings

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ===========================================================================
# Patrol-point coordinates  (1-indexed: N.log → PATROL_POINTS[N-1])
# ===========================================================================
PATROL_POINTS = [
    (-7.926,  0.277), (-5.407,  2.657), (-1.823,  2.002), ( 1.081,  1.520),
    ( 4.649,  0.868), ( 8.418,  0.147), ( 8.182, -1.985), ( 7.494, -5.982),
    ( 5.921, -5.736), ( 4.105, -5.534), ( 3.152, -5.311), ( 0.165, -4.908),
    (-1.971, -4.615), (-4.760, -4.253), (-8.261, -3.331), (10.201, -6.513),
    (12.428, -6.764), (14.821, -6.936), (15.618, -2.905), (15.958, -0.779),
    (16.940,  1.677), (19.027,  0.512), (21.591, -0.002), (23.972, -0.248),
    (26.337, -0.722), (31.145, -1.499), (31.431, -3.348), (32.086, -5.607),
    (31.131, -9.699), (32.461,-11.045), (32.035,-13.151), (26.520,-15.205),
    (22.312,-14.472), (18.229,-13.975), (16.1738,-12.876),(16.427,-11.326),
    (19.273, -7.843), (22.586, -8.329), (25.881, -8.815),
]

# Ground truth for the Evening session (22-Feb-2026)
# Used only for error reporting — not used in detection or localization.
EVENING_GROUND_TRUTH = {
    "Galaxy F62e1f3": (17.37, -11.45),
    "Galaxy_1395":    (-1.03,  -4.03),
}

# ===========================================================================
# Map bounds
# ===========================================================================
MAP_X_MIN, MAP_X_MAX = -10.0,  35.0
MAP_Y_MIN, MAP_Y_MAX = -16.0,   4.0

# ===========================================================================
# Algorithm hyper-parameters
# ===========================================================================
MIN_DETECTIONS = 3
RSSI_RANGE_DB  = 25.0
N_LS_RESTARTS  = 8
CONSENSUS_DIST = 5.0
GUARD_RADIUS   = 12.0

# ===========================================================================
# Rogue-detection keywords
# ===========================================================================
MOBILE_VENDOR_KEYWORDS = [
    "samsung", "apple", "xiaomi", "huawei", "oneplus", "motorola", "oppo",
    "vivo", "realme", "nokia", "sony", "google", "htc", "lg electronics",
    "zte", "lenovo", "honor", "nothing technology", "fairphone", "blackberry",
    "wistron", "pegatron", "quanta",
]

INFRA_VENDOR_KEYWORDS = [
    "cisco", "aruba", "ruckus", "ubiquiti", "netgear", "tp-link", "d-link",
    "juniper", "extreme", "meraki", "hewlett", "zyxel", "mikrotik",
    "ribbon communications", "synergy", "intel", "broadcom",
]

HOTSPOT_SSID_PATTERNS = [
    r"^galaxy", r"^iphone", r"^android[\s_-]*ap",
    r"^pixel[\s_-]", r"^huawei[\s_-]", r"^mi[\s_-]",
    r"^redmi", r"^oneplus", r"^motorola",
    r"^laptop[\s_-]", r"^myhot", r"^phone[\s_-]?hotspot",
]

INFRA_SSID_PATTERNS = [
    r"^bgu", r"^eduroam$", r"^sop$", r"^just4visitors$",
    r"^iotred$", r"^rbbn", r"^ribbon", r"^synergy",
    r"^lnwork", r"^direct-",
]

ROGUE_SCORE_THRESHOLD = 0.5


# ===========================================================================
# Raw log parsing  (same logic as parse_logs.py)
# ===========================================================================
_BSS_HEADER_RE = re.compile(r'^BSS\s+([0-9a-fA-F:]{17})\(', re.MULTILINE)
_SIGNAL_RE     = re.compile(r'\bsignal:\s+([-\d.]+)\s+dBm')
_SSID_RE       = re.compile(r'\bSSID:\s*(.+)')


def _parse_bss_blocks(text: str) -> list[dict]:
    parts = _BSS_HEADER_RE.split(text)
    it    = iter(parts)
    next(it)   # skip pre-BSS preamble
    records = []
    for bssid, block in zip(it, it):
        bssid    = bssid.lower().strip()
        sig_m    = _SIGNAL_RE.search(block)
        ssid_m   = _SSID_RE.search(block)
        if sig_m is None or ssid_m is None:
            continue
        records.append({
            "bssid": bssid,
            "ssid":  ssid_m.group(1).strip(),
            "rssi":  float(sig_m.group(1)),
        })
    return records


def parse_log_file(path: pathlib.Path) -> pd.DataFrame:
    """Parse one .log file; return median RSSI per (bssid, ssid)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return pd.DataFrame()
    records = _parse_bss_blocks(text)
    if not records:
        return pd.DataFrame()
    df  = pd.DataFrame(records)
    agg = df.groupby(["bssid", "ssid"], as_index=False).agg(rssi=("rssi", "median"))
    return agg


def parse_session_dir(session_dir: pathlib.Path,
                      date_str: str, tod: str, session: str) -> pd.DataFrame:
    """
    Parse all N.log files in a session directory.
    Returns a DataFrame with columns matching parsed_rssi.csv.
    """
    rows = []
    for log_file in sorted(session_dir.glob("*.log"),
                            key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
        if not log_file.stem.isdigit():
            continue
        point_num = int(log_file.stem)
        if point_num < 1 or point_num > len(PATROL_POINTS):
            continue
        pt_x, pt_y = PATROL_POINTS[point_num - 1]
        scan_df = parse_log_file(log_file)
        if scan_df.empty:
            continue
        scan_df["date"]         = date_str
        scan_df["time_of_day"]  = tod
        scan_df["session"]      = session
        scan_df["patrol_point"] = point_num
        scan_df["pt_x"]         = pt_x
        scan_df["pt_y"]         = pt_y
        rows.append(scan_df)

    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df[["date", "time_of_day", "session", "patrol_point",
               "pt_x", "pt_y", "ssid", "bssid", "rssi"]]


def find_and_parse(blind_root: pathlib.Path) -> pd.DataFrame:
    """
    Walk blind_root for date/time_of_day/session/N.log structure
    and parse every log file found.
    """
    all_rows = []
    for date_dir in sorted(blind_root.iterdir()):
        if not date_dir.is_dir():
            continue
        for tod_dir in sorted(date_dir.iterdir()):
            if not tod_dir.is_dir():
                continue
            for session_dir in sorted(tod_dir.iterdir()):
                if not session_dir.is_dir():
                    continue
                df = parse_session_dir(
                    session_dir,
                    date_str=date_dir.name,
                    tod=tod_dir.name,
                    session=session_dir.name,
                )
                if not df.empty:
                    all_rows.append(df)
                    print(f"  Parsed {len(df):,} records from "
                          f"{date_dir.name}/{tod_dir.name}/{session_dir.name}/")

    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


# ===========================================================================
# Online MAC-vendor lookup
# ===========================================================================
_VENDOR_CACHE: dict[str, str] = {}


def _oui_key(mac: str) -> str:
    return mac.upper()[:8]


def lookup_vendor(mac: str, api_key: str | None = None,
                  retries: int = 2, delay: float = 1.0) -> str:
    """
    Query OUI database. Priority:
      1. macaddress.io  (if MAC_LOOKUP_API_KEY set)
      2. macvendors.com (no key, 1 000 req/day)
      3. maclookup.app  (fallback)
    Results cached by OUI prefix.
    """
    key = _oui_key(mac)
    if key in _VENDOR_CACHE:
        return _VENDOR_CACHE[key]

    mac_clean = mac.upper()

    if api_key:
        url = (f"https://api.macaddress.io/v1"
               f"?apiKey={api_key}&output=json&search={mac_clean}")
        for _ in range(retries):
            try:
                r = requests.get(url, timeout=8)
                if r.status_code == 200:
                    vendor = (r.json().get("vendorDetails", {})
                                      .get("companyName", "Unknown") or "Unknown")
                    _VENDOR_CACHE[key] = vendor
                    return vendor
            except Exception:
                pass
            time.sleep(delay)

    url = f"https://api.macvendors.com/{mac_clean}"
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=8)
            if r.status_code == 200:
                vendor = r.text.strip() or "Unknown"
                _VENDOR_CACHE[key] = vendor
                return vendor
            if r.status_code == 404:
                break
            if r.status_code == 429:
                time.sleep(delay * (attempt + 2))
                continue
        except Exception:
            pass
        time.sleep(delay)

    url = f"https://api.maclookup.app/v2/macs/{mac_clean}"
    try:
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            vendor = r.json().get("company", "") or "Unknown"
            _VENDOR_CACHE[key] = vendor
            return vendor
    except Exception:
        pass

    _VENDOR_CACHE[key] = "Unknown"
    return "Unknown"


def is_locally_administered(mac: str) -> bool:
    try:
        return bool(int(mac.split(":")[0], 16) & 0x02)
    except Exception:
        return False


# ===========================================================================
# Rogue scoring
# ===========================================================================

def _vendor_score(vendor: str) -> float:
    v = vendor.lower()
    for kw in MOBILE_VENDOR_KEYWORDS:
        if kw in v:
            return 1.0
    for kw in INFRA_VENDOR_KEYWORDS:
        if kw in v:
            return -0.5
    return 0.0


def _ssid_score(ssid: str) -> float:
    s = ssid.lower().strip()
    for pat in HOTSPOT_SSID_PATTERNS:
        if re.search(pat, s):
            return 1.0
    for pat in INFRA_SSID_PATTERNS:
        if re.search(pat, s):
            return -1.0
    return 0.0


def rogue_score(ssid: str, bssid: str, vendor: str) -> tuple[float, list[str]]:
    score, reasons = 0.0, []
    if is_locally_administered(bssid):
        score += 1.5
        reasons.append("locally-administered (randomized) MAC address")
    vs = _vendor_score(vendor)
    score += vs
    if vs > 0:
        reasons.append(f"mobile-device vendor: {vendor}")
    elif vs < 0:
        reasons.append(f"infrastructure vendor: {vendor}")
    ps = _ssid_score(ssid)
    score += ps
    if ps > 0:
        reasons.append(f"hotspot SSID pattern matched: '{ssid}'")
    elif ps < 0:
        reasons.append(f"known infrastructure SSID: '{ssid}'")
    return score, reasons


# ===========================================================================
# Localization algorithms
# ===========================================================================

def apply_rssi_floor(xs, ys, rssis):
    if len(rssis) == 0:
        return xs, ys, rssis
    floor = rssis.max() - RSSI_RANGE_DB
    mask  = rssis >= floor
    if mask.sum() < MIN_DETECTIONS:
        idx  = np.argsort(rssis)[::-1][:MIN_DETECTIONS]
        mask = np.zeros(len(rssis), dtype=bool)
        mask[idx] = True
    return xs[mask], ys[mask], rssis[mask]


def algo_wcl(xs, ys, rssis):
    w = np.power(10.0, rssis / 10.0)
    s = w.sum()
    if s == 0:
        return float(np.mean(xs)), float(np.mean(ys))
    return float(np.dot(w, xs) / s), float(np.dot(w, ys) / s)


def algo_exp_wcl(xs, ys, rssis, beta=0.5):
    w = np.exp(beta * rssis)
    s = w.sum()
    if s == 0:
        return float(np.mean(xs)), float(np.mean(ys))
    return float(np.dot(w, xs) / s), float(np.dot(w, ys) / s)


def _huber_loss(residuals, delta=5.0):
    a = np.abs(residuals)
    return float(np.where(a <= delta, 0.5 * residuals**2,
                          delta * (a - 0.5 * delta)).sum())


def _ls_huber_single(xs, ys, rssis, x0, y0, bounds):
    def objective(params):
        xp, yp, r0, n = params
        d    = np.maximum(np.sqrt((xs - xp)**2 + (ys - yp)**2), 0.1)
        pred = r0 - 10.0 * n * np.log10(d)
        return _huber_loss(pred - rssis)
    try:
        res = minimize(objective, [x0, y0, float(rssis.max()) + 5.0, 2.8],
                       method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 400, "ftol": 1e-9, "gtol": 1e-7})
        return res.x[0], res.x[1], res.fun
    except Exception:
        return x0, y0, np.inf


def algo_ls_huber(xs, ys, rssis, init_xy):
    x0, y0 = init_xy
    tight   = 10.0
    x_lo = max(MAP_X_MIN, x0 - tight);  x_hi = min(MAP_X_MAX, x0 + tight)
    y_lo = max(MAP_Y_MIN, y0 - tight);  y_hi = min(MAP_Y_MAX, y0 + tight)
    bounds = [(x_lo, x_hi), (y_lo, y_hi), (-90.0, -10.0), (1.5, 5.0)]
    rng = np.random.default_rng(42)
    candidates = [(x0, y0)]
    for i in np.argsort(rssis)[::-1][:3]:
        candidates.append((float(np.clip(xs[i], x_lo, x_hi)),
                           float(np.clip(ys[i], y_lo, y_hi))))
    for _ in range(max(0, N_LS_RESTARTS - len(candidates))):
        rx = float(x0 + rng.uniform(-tight * 0.8, tight * 0.8))
        ry = float(y0 + rng.uniform(-tight * 0.8, tight * 0.8))
        candidates.append((float(np.clip(rx, x_lo, x_hi)),
                           float(np.clip(ry, y_lo, y_hi))))
    best_x, best_y, best_loss = x0, y0, np.inf
    for cx, cy in candidates:
        rx, ry, loss = _ls_huber_single(xs, ys, rssis, cx, cy, bounds)
        if loss < best_loss:
            best_loss, best_x, best_y = loss, rx, ry
    if np.sqrt((best_x - x0)**2 + (best_y - y0)**2) > GUARD_RADIUS:
        return x0, y0
    return float(best_x), float(best_y)


def _weiszfeld(points, max_iter=300, tol=1e-7):
    est = points.mean(axis=0).copy()
    for _ in range(max_iter):
        dists = np.linalg.norm(points - est, axis=1)
        mask  = dists > tol
        if not mask.any():
            break
        w       = 1.0 / dists[mask]
        new_est = (w[:, None] * points[mask]).sum(axis=0) / w.sum()
        if np.linalg.norm(new_est - est) < tol:
            est = new_est
            break
        est = new_est
    return est


def algo_ensemble(estimates):
    names = list(estimates.keys())
    pts   = np.array([estimates[n] for n in names])
    best_subset: list = []
    for size in range(len(pts), 1, -1):
        for combo in itertools.combinations(range(len(pts)), size):
            sub   = pts[list(combo)]
            dists = [np.linalg.norm(sub[i] - sub[j])
                     for i, j in itertools.combinations(range(len(sub)), 2)]
            if max(dists) < CONSENSUS_DIST and len(combo) > len(best_subset):
                best_subset = list(combo)
        if best_subset:
            break
    if best_subset:
        c = pts[best_subset].mean(axis=0)
        return float(c[0]), float(c[1])
    return tuple(_weiszfeld(pts).tolist())


def localize(xs, ys, rssis):
    xs_f, ys_f, rs_f = apply_rssi_floor(xs, ys, rssis)
    if len(rs_f) < MIN_DETECTIONS:
        return None
    wcl      = algo_wcl(xs_f, ys_f, rs_f)
    exp_wcl  = algo_exp_wcl(xs_f, ys_f, rs_f)
    ls_huber = algo_ls_huber(xs_f, ys_f, rs_f, init_xy=wcl)
    ens      = algo_ensemble({"WCL": wcl, "ExpWCL": exp_wcl,
                               "LS_Huber": ls_huber})
    return {"WCL": wcl, "ExpWCL": exp_wcl, "LS_Huber": ls_huber,
            "Ensemble": ens}


# ===========================================================================
# Main pipeline
# ===========================================================================
ALGOS = ["WCL", "ExpWCL", "LS_Huber", "Ensemble"]
SEP   = "=" * 72


def run_pipeline(blind_root: pathlib.Path, api_key: str | None = None):

    # ── 1. Parse raw log files ─────────────────────────────────────────────
    print(f"{SEP}")
    print("STEP 1 — Parsing raw .log files")
    print(SEP)
    full_df = find_and_parse(blind_root)

    if full_df.empty:
        print("ERROR: no log files found. Check blind_trials_root path.")
        sys.exit(1)

    print(f"\n  Total records : {len(full_df):,}")
    print(f"  Unique SSIDs  : {full_df['ssid'].nunique()}")
    print(f"  Unique BSSIDs : {full_df['bssid'].nunique()}")
    print(f"  Session       : {full_df['time_of_day'].iloc[0]}  "
          f"({full_df['session'].iloc[0]})")

    # ── 2. AP inventory ────────────────────────────────────────────────────
    ap_info = (
        full_df.groupby(["ssid", "bssid"], observed=True)
        .agg(n_obs=("rssi", "count"), max_rssi=("rssi", "max"))
        .reset_index()
    )

    # ── 3. MAC-vendor lookup ───────────────────────────────────────────────
    print(f"\n{SEP}")
    print("STEP 2 — IDENTIFICATION: Online MAC-Vendor (OUI) Lookup")
    print(SEP)
    print("  Querying online database for each unique BSSID …\n")

    vendors: dict[str, str] = {}
    unique_bssids = ap_info["bssid"].tolist()
    for i, mac in enumerate(unique_bssids, start=1):
        vendor  = lookup_vendor(mac, api_key=api_key)
        vendors[mac] = vendor
        la_flag = "  [LA-MAC]" if is_locally_administered(mac) else ""
        print(f"  [{i:3d}/{len(unique_bssids)}]  {mac}  →  {vendor}{la_flag}")
        time.sleep(0.6)

    ap_info["vendor"]        = ap_info["bssid"].map(vendors)
    ap_info["locally_admin"] = ap_info["bssid"].map(is_locally_administered)

    # ── 4. Rogue scoring ───────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("STEP 3 — BLIND DETECTION: Rogue-Likelihood Scoring")
    print(SEP)
    print(f"  Score threshold : {ROGUE_SCORE_THRESHOLD}  "
          f"(LA-MAC=+1.5 · mobile-vendor=+1.0 · hotspot-SSID=+1.0)\n")

    scored_rows = []
    for _, row in ap_info.iterrows():
        sc, reasons = rogue_score(row["ssid"], row["bssid"], row["vendor"])
        scored_rows.append({
            "ssid":          row["ssid"],
            "bssid":         row["bssid"],
            "vendor":        row["vendor"],
            "locally_admin": row["locally_admin"],
            "n_obs":         row["n_obs"],
            "max_rssi_dbm":  row["max_rssi"],
            "rogue_score":   round(sc, 2),
            "rogue_flagged": sc >= ROGUE_SCORE_THRESHOLD,
            "reasons":       "; ".join(reasons) if reasons else "—",
        })

    scored_df = (pd.DataFrame(scored_rows)
                   .sort_values("rogue_score", ascending=False)
                   .reset_index(drop=True))

    flagged = scored_df[scored_df["rogue_flagged"]]
    clean   = scored_df[~scored_df["rogue_flagged"]]
    print(f"  Flagged as rogue : {len(flagged):3d} AP(s)")
    print(f"  Clean (infra)    : {len(clean):3d} AP(s)\n")

    for _, r in flagged.iterrows():
        print(f"  [ROGUE]  score={r['rogue_score']:+.1f}  "
              f"{r['ssid']:30s}  {r['bssid']}  vendor={r['vendor']}")
        for reason in r["reasons"].split("; "):
            if reason and reason != "—":
                print(f"             → {reason}")

    if flagged.empty:
        print("\n  No rogue APs detected.")
        scored_df.to_csv(blind_root / "blind_detection_scored_aps.csv",
                         index=False)
        return

    # ── 5. Localization ────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("STEP 4 — LOCALIZATION")
    print(SEP)

    rogue_bssids = set(flagged["bssid"])
    rogue_df     = full_df[full_df["bssid"].isin(rogue_bssids)].copy()
    result_rows  = []

    for (ssid, bssid), grp in rogue_df.groupby(
            ["ssid", "bssid"], observed=True):
        xs    = grp["pt_x"].values.astype(float)
        ys    = grp["pt_y"].values.astype(float)
        rssis = grp["rssi"].values.astype(float)
        n_pts = grp["patrol_point"].nunique()
        tod   = grp["time_of_day"].iloc[0]

        if n_pts < MIN_DETECTIONS:
            print(f"\n  SKIP  {ssid}  ({n_pts} pts < {MIN_DETECTIONS})")
            continue

        ests = localize(xs, ys, rssis)
        if ests is None:
            continue

        true_xy = EVENING_GROUND_TRUTH.get(str(ssid))
        row = {
            "ssid":        ssid,
            "bssid":       bssid,
            "time_of_day": tod,
            "n_pts":       n_pts,
            "true_x":      true_xy[0] if true_xy else float("nan"),
            "true_y":      true_xy[1] if true_xy else float("nan"),
        }
        errs = {}
        for algo, (ex, ey) in ests.items():
            err = (float(np.sqrt((ex - true_xy[0])**2 + (ey - true_xy[1])**2))
                   if true_xy else float("nan"))
            row[f"{algo}_x"]   = round(ex, 3)
            row[f"{algo}_y"]   = round(ey, 3)
            row[f"{algo}_err"] = round(err, 3)
            errs[algo] = err
        result_rows.append(row)

        print(f"\n  {ssid}  ({bssid})  pts={n_pts}")
        if true_xy:
            print(f"  True location : ({true_xy[0]:.2f}, {true_xy[1]:.2f})")
        for algo in ALGOS:
            ex, ey = ests[algo]
            err    = errs[algo]
            marker = "  ◄ best" if algo == min(errs, key=lambda a: errs[a]) else ""
            err_s  = f"{err:.3f} m" if not np.isnan(err) else "?"
            print(f"    {algo:10s}  est=({ex:7.3f}, {ey:7.3f})  err={err_s}{marker}")

    # ── 6. Summary ─────────────────────────────────────────────────────────
    if result_rows:
        print(f"\n{SEP}")
        print("SUMMARY")
        print(SEP)
        for row in result_rows:
            errs  = {a: row[f"{a}_err"] for a in ALGOS}
            valid = {a: e for a, e in errs.items() if not np.isnan(e)}
            if valid:
                best_a = min(valid, key=lambda a: valid[a])
                print(f"  {row['ssid']:30s}  best={best_a}  {valid[best_a]:.3f} m")

    # ── 7. Save outputs ────────────────────────────────────────────────────
    if result_rows:
        out = blind_root / "blind_detection_results.csv"
        pd.DataFrame(result_rows).to_csv(out, index=False)
        print(f"\n  Results  → {out}")

    out_scored = blind_root / "blind_detection_scored_aps.csv"
    scored_df.to_csv(out_scored, index=False)
    print(f"  AP scores → {out_scored}")
    print("\nDone.")


# ===========================================================================
# Tee: write to stdout AND a log file simultaneously
# ===========================================================================

class _Tee:
    """Mirror every write() to both stdout and an open file handle."""
    def __init__(self, fh):
        self._fh      = fh
        self._stdout  = sys.stdout

    def write(self, data):
        self._stdout.write(data)
        self._fh.write(data)

    def flush(self):
        self._stdout.flush()
        self._fh.flush()


# ===========================================================================
# Entry point
# ===========================================================================

def main():
    if len(sys.argv) > 1:
        blind_root = pathlib.Path(sys.argv[1])
    else:
        blind_root = (pathlib.Path(__file__).resolve()
                      .parent.parent / "Blind Trials")

    if not blind_root.exists():
        print(f"ERROR: directory not found: {blind_root}")
        sys.exit(1)

    api_key  = os.environ.get("MAC_LOOKUP_API_KEY")
    log_path = blind_root / "blind_detection_log.txt"

    with open(log_path, "w", encoding="utf-8") as log_fh:
        sys.stdout = _Tee(log_fh)          # tee all prints to the log file

        print(SEP)
        print("  Blind Hotspot Detector")
        print(SEP)
        print(f"  Blind Trials root : {blind_root}")
        print(f"  MAC lookup        : "
              f"{'macaddress.io' if api_key else 'macvendors.com (no key)'}")
        print()

        run_pipeline(blind_root, api_key=api_key)

        sys.stdout = sys.stdout._stdout    # restore original stdout

    print(f"\n  Full log saved → {log_path}")


if __name__ == "__main__":
    main()
