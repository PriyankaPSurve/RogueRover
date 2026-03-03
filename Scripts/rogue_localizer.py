"""
rogue_localizer.py — Identify rogue APs and localize them using 4 RSSI-based algorithms.

Usage:
    python rogue_localizer.py [data_root]

    data_root: path to the directory containing parsed_rssi.csv (default: parent of this script).

Outputs:
    <data_root>/results.csv       -- per-session localization results
    <data_root>/summary.csv       -- per-algorithm mean/median/std error aggregated
    Console table with ranked algorithm comparison.
"""

import sys
import pathlib
import warnings
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Rogue AP ground truth  { ssid: (true_x, true_y) }
# ---------------------------------------------------------------------------
ROGUE_APS = {
    "Galaxy F62e1f3": (31.9,  -12.8),
    "Laptop-123456":  (31.7,  -11.3),
    "Pixel_6490":     (26.2,   -9.77),   # same device as "Galaxy" — merged as "Galaxy_hotspot"
    "Galaxy":         (26.2,   -9.77),   # same physical location as Pixel_6490
    "unitree-laptop": (16.9,   -9.84),
    "Galaxy_1395":    ( 5.66,   0.1),
    "Laptop-181938":  ( 1.52,   0.01),
}

# ---------------------------------------------------------------------------
# Device environment categories and their empirically best algorithms
#   open_space  : clear LOS in open corridor/room
#   drywall     : AP behind interior partition wall — path-loss model unreliable
#   glass       : AP behind glass partition — partial attenuation, moderate NLOS
# ---------------------------------------------------------------------------
DEVICE_CATEGORY = {
    "Galaxy F62e1f3": "open_space",
    "Laptop-123456":  "open_space",
    "unitree-laptop": "drywall",
    "Galaxy":         "drywall",
    "Pixel_6490":     "drywall",
    "Galaxy_1395":    "glass",
    "Laptop-181938":  "glass",
}

CATEGORY_BEST_ALGOS = {
    # Per-session: WCL is most robust across all categories.
    # Aggregate (RANSAC + MAX): Ensemble/LS_Huber improve further.
    "open_space": ["WCL", "ExpWCL", "Ensemble"],
    "drywall":    ["WCL", "LS_Huber", "Ensemble"],
    "glass":      ["WCL", "LS_Huber", "Ensemble"],
}

# Geometry-aware filtering: for model-based algorithm (LS_Huber),
# only use patrol points within this radius of the WCL estimate.
# Open space: large radius — WCL may be 10–15 m from the AP.
# Drywall: tighter — flat RSSI landscape means distant noisy points hurt more.
# Glass: intermediate — partial attenuation, moderate NLOS geometry.
GEOM_RADIUS = {
    "open_space": 15.0,   # metres
    "drywall":    10.0,
    "glass":      12.0,
}

# Map spatial bounds (from map.yaml + patrol point extents, padded 2 m)
MAP_X_MIN, MAP_X_MAX = -10.0,  35.0
MAP_Y_MIN, MAP_Y_MAX = -16.0,   4.0

MIN_DETECTIONS  = 3     # min patrol points to attempt localisation
RSSI_RANGE_DB   = 25.0  # only use patrol points within this many dB of the session max
N_LS_RESTARTS   = 8     # number of multi-start restarts for LS+Huber
CONSENSUS_DIST  = 5.0   # metres threshold for ensemble consensus clustering

# ---------------------------------------------------------------------------
# Patrol point lookup (1-indexed: file N.log -> PATROL_POINTS[N-1])
# ---------------------------------------------------------------------------
PATROL_POINTS = [
    (-7.926,  0.277), (-5.407,  2.657), (-1.823,  2.002), ( 1.081,  1.520),
    ( 4.649,  0.868), ( 8.418,  0.147), ( 8.182, -1.985), ( 7.494, -5.982),
    ( 5.921, -5.736), ( 4.105, -5.534), ( 3.152, -5.311), ( 0.165, -4.908),
    (-1.971, -4.615), (-4.760, -4.253), (-8.261, -3.331), (10.201, -6.513),
    (12.428, -6.764), (14.821, -6.936), (15.618, -2.905), (15.958, -0.779),
    (16.940,  1.677), (19.027,  0.512), (21.591, -0.002), (23.972, -0.248),
    (26.337, -0.722), (31.145, -1.499), (31.431, -3.348), (32.086, -5.607),
    (31.131, -9.699), (32.461, -11.045),(32.035, -13.151),(26.520, -15.205),
    (22.312, -14.472),(18.229, -13.975),(16.1738,-12.876),(16.427, -11.326),
    (19.273, -7.843), (22.586, -8.329), (25.881, -8.815),
]


# ===========================================================================
# RSSI FLOOR FILTERING
# ===========================================================================

def apply_rssi_floor(xs: np.ndarray, ys: np.ndarray,
                     rssis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Keep only patrol points whose RSSI is within RSSI_RANGE_DB of the session maximum.
    This removes distant barely-detectable readings that bias WCL and LS+Huber.
    Always keeps at least MIN_DETECTIONS points.
    """
    if len(rssis) == 0:
        return xs, ys, rssis
    floor = rssis.max() - RSSI_RANGE_DB
    mask  = rssis >= floor
    if mask.sum() < MIN_DETECTIONS:
        # relax: take the top MIN_DETECTIONS points
        idx  = np.argsort(rssis)[::-1][:MIN_DETECTIONS]
        mask = np.zeros(len(rssis), dtype=bool)
        mask[idx] = True
    return xs[mask], ys[mask], rssis[mask]


# ===========================================================================
# ALGORITHM IMPLEMENTATIONS
# ===========================================================================

def algo_wcl(xs: np.ndarray, ys: np.ndarray, rssis: np.ndarray) -> tuple:
    """
    Weighted Centroid Localization.
    Weights = linear power (mW): w = 10^(rssi/10).
    """
    w = np.power(10.0, rssis / 10.0)
    w_sum = w.sum()
    if w_sum == 0:
        return float(np.mean(xs)), float(np.mean(ys))
    return float(np.dot(w, xs) / w_sum), float(np.dot(w, ys) / w_sum)



def algo_exp_wcl(xs: np.ndarray, ys: np.ndarray, rssis: np.ndarray,
                 beta: float = 0.5) -> tuple:
    """
    Exponential Weighted Centroid Localization.
    Weights = exp(β · RSSI).  Default β=0.5 gives a 10-dB weight ratio of
    exp(5) ≈ 148 vs standard WCL's 10:1, aggressively pulling the estimate
    toward the single strongest patrol point without completely ignoring others.
    Useful when the closest patrol point is clearly dominant (open space, MAX
    aggregate data) but a small directional correction from neighbours helps.
    """
    w = np.exp(beta * rssis)
    w_sum = w.sum()
    if w_sum == 0:
        return float(np.mean(xs)), float(np.mean(ys))
    return float(np.dot(w, xs) / w_sum), float(np.dot(w, ys) / w_sum)



def _huber_loss(residuals: np.ndarray, delta: float = 5.0) -> float:
    abs_r = np.abs(residuals)
    return float(np.where(abs_r <= delta,
                          0.5 * residuals**2,
                          delta * (abs_r - 0.5 * delta)).sum())


def _ls_huber_single(xs, ys, rssis, x0, y0, bounds):
    """One LS+Huber optimization run from a given starting point."""
    def objective(params):
        x_ap, y_ap, rssi0, n = params
        d = np.sqrt((xs - x_ap)**2 + (ys - y_ap)**2)
        d = np.maximum(d, 0.1)
        pred = rssi0 - 10.0 * n * np.log10(d)
        return _huber_loss(pred - rssis)

    rssi0_init = float(rssis.max()) + 5.0
    try:
        res = minimize(objective, [x0, y0, rssi0_init, 2.8],
                       method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 400, "ftol": 1e-9, "gtol": 1e-7})
        return res.x[0], res.x[1], res.fun
    except Exception:
        return x0, y0, np.inf


# Maximum allowed displacement of LS_Huber or GP result from WCL before fallback
GUARD_RADIUS = 12.0   # metres


def algo_ls_huber(xs: np.ndarray, ys: np.ndarray, rssis: np.ndarray,
                  init_xy: tuple) -> tuple:
    """
    LS + Huber with multi-start (N_LS_RESTARTS).
    Bounds are anchored tightly around the WCL estimate (±10 m) to prevent
    the optimizer wandering to distant local minima.
    A guard rail: if the best result is > GUARD_RADIUS from WCL, return WCL.
    """
    x0, y0 = init_xy

    # Tight bounds anchored to WCL ± 10 m, clipped to map extents
    tight = 10.0
    x_lo = max(MAP_X_MIN, x0 - tight)
    x_hi = min(MAP_X_MAX, x0 + tight)
    y_lo = max(MAP_Y_MIN, y0 - tight)
    y_hi = min(MAP_Y_MAX, y0 + tight)
    bounds = [(x_lo, x_hi), (y_lo, y_hi), (-90.0, -10.0), (1.5, 5.0)]

    rng = np.random.default_rng(42)
    candidates = [(x0, y0)]           # Start 1: WCL

    # Top-3 strongest patrol points (likely nearest to source)
    top_idx = np.argsort(rssis)[::-1][:3]
    for i in top_idx:
        cx = float(np.clip(xs[i], x_lo, x_hi))
        cy = float(np.clip(ys[i], y_lo, y_hi))
        candidates.append((cx, cy))

    # Random restarts within the tight box
    n_random = max(0, N_LS_RESTARTS - len(candidates))
    for _ in range(n_random):
        rx = float(x0 + rng.uniform(-tight * 0.8, tight * 0.8))
        ry = float(y0 + rng.uniform(-tight * 0.8, tight * 0.8))
        candidates.append((float(np.clip(rx, x_lo, x_hi)),
                           float(np.clip(ry, y_lo, y_hi))))

    best_x, best_y, best_loss = x0, y0, np.inf
    for cx, cy in candidates:
        rx, ry, loss = _ls_huber_single(xs, ys, rssis, cx, cy, bounds)
        if loss < best_loss:
            best_loss = loss
            best_x, best_y = rx, ry

    # Guard rail: reject result if it diverged far from WCL
    dist_from_wcl = np.sqrt((best_x - x0)**2 + (best_y - y0)**2)
    if dist_from_wcl > GUARD_RADIUS:
        return x0, y0  # fall back to WCL

    return float(best_x), float(best_y)



def weiszfeld(points: np.ndarray, max_iter: int = 300, tol: float = 1e-7) -> np.ndarray:
    """Weiszfeld's algorithm for the geometric (L1) median of 2D points."""
    est = points.mean(axis=0).copy()
    for _ in range(max_iter):
        dists = np.linalg.norm(points - est, axis=1)
        mask  = dists > tol
        if not mask.any():
            break
        w = 1.0 / dists[mask]
        new_est = (w[:, None] * points[mask]).sum(axis=0) / w.sum()
        if np.linalg.norm(new_est - est) < tol:
            est = new_est
            break
        est = new_est
    return est


def algo_ensemble(estimates: dict) -> tuple:
    """
    RANSAC-style consensus ensemble:
    1. Find the largest subset of algorithm estimates that mutually agree
       (all pairwise distances < CONSENSUS_DIST).
    2. Return the centroid of that subset.
    3. Fallback: if no pair agrees, return the spatial median (Weiszfeld) of all.
    This is robust when 1-2 algorithms diverge badly.
    """
    names = list(estimates.keys())
    pts   = np.array([estimates[n] for n in names])  # shape (3, 2)

    best_subset = []
    # Try all subsets of size >= 2, pick largest where max pairwise dist < threshold
    for size in range(len(pts), 1, -1):
        for combo in itertools.combinations(range(len(pts)), size):
            sub = pts[list(combo)]
            if len(sub) < 2:
                continue
            dists = [np.linalg.norm(sub[i] - sub[j])
                     for i, j in itertools.combinations(range(len(sub)), 2)]
            if max(dists) < CONSENSUS_DIST:
                if len(combo) > len(best_subset):
                    best_subset = list(combo)
        if best_subset:
            break   # found the largest agreeing subset

    if best_subset:
        centroid = pts[best_subset].mean(axis=0)
        return float(centroid[0]), float(centroid[1])

    # Fallback: Weiszfeld median of all
    med = weiszfeld(pts)
    return float(med[0]), float(med[1])


# ===========================================================================
# DETECTION & LOCALISATION PIPELINE
# ===========================================================================

def detect_rogue_aps(df: pd.DataFrame):
    """
    Blacklist-based detection.
    Returns (rogue_df, bssid_map) where bssid_map = {ssid: set(bssids)}.
    """
    ssid_blacklist = set(ROGUE_APS.keys())

    bssid_map = {}
    for ssid in ssid_blacklist:
        bssids = set(df.loc[df["ssid"] == ssid, "bssid"].unique())
        if bssids:
            bssid_map[ssid] = bssids

    all_rogue_bssids = set()
    for bssids in bssid_map.values():
        all_rogue_bssids |= bssids

    ssid_match  = df["ssid"].isin(ssid_blacklist)
    bssid_match = df["bssid"].isin(all_rogue_bssids)
    rogue_df = df[ssid_match | bssid_match].copy()
    return rogue_df, bssid_map


def _run_algorithms(xs: np.ndarray, ys: np.ndarray, rssis: np.ndarray,
                    category: str = None) -> dict:
    """
    Core: apply RSSI floor filter, then geometry-aware filtering, then run 4 algorithms.

    Geometry-aware filtering (category is not None):
    After computing WCL, restrict the patrol-point set fed to LS_Huber to points
    within GEOM_RADIUS[category] of the WCL estimate. Centroid-family algorithms
    (WCL, ExpWCL) still see all RSSI-floor-filtered points so they are unaffected.

    Rationale: LS_Huber fits a path-loss model whose quality degrades rapidly for
    distant, low-RSSI patrol points. Restricting it to the geometric neighbourhood
    of the WCL estimate reduces the influence of far-field multipath readings —
    especially important for drywall APs where the RSSI landscape is nearly flat.
    """
    xs_f, ys_f, rssis_f = apply_rssi_floor(xs, ys, rssis)
    wcl = algo_wcl(xs_f, ys_f, rssis_f)

    # Geometry-aware: restrict LS_Huber inputs to GEOM_RADIUS neighbourhood of WCL
    if category is not None and category in GEOM_RADIUS:
        radius = GEOM_RADIUS[category]
        dists_wcl = np.sqrt((xs_f - wcl[0])**2 + (ys_f - wcl[1])**2)
        geo_mask = dists_wcl <= radius
        if geo_mask.sum() >= MIN_DETECTIONS:
            xs_geo, ys_geo, rssis_geo = xs_f[geo_mask], ys_f[geo_mask], rssis_f[geo_mask]
        else:
            xs_geo, ys_geo, rssis_geo = xs_f, ys_f, rssis_f  # fallback: all points
    else:
        xs_geo, ys_geo, rssis_geo = xs_f, ys_f, rssis_f

    exp_wcl  = algo_exp_wcl(xs_f, ys_f, rssis_f)
    ls_huber = algo_ls_huber(xs_geo, ys_geo, rssis_geo, init_xy=wcl)
    ens      = algo_ensemble({"WCL": wcl, "ExpWCL": exp_wcl, "LS_Huber": ls_huber})
    return {"WCL": wcl, "ExpWCL": exp_wcl, "LS_Huber": ls_huber, "Ensemble": ens}


def localise_group(group: pd.DataFrame) -> dict:
    """Per-session localization: run on a single (ssid, bssid, date, time_of_day) group."""
    return _run_algorithms(
        group["pt_x"].values.astype(float),
        group["pt_y"].values.astype(float),
        group["rssi"].values.astype(float),
    )


def localise_aggregate(all_sessions: pd.DataFrame,
                       ssid: str = None) -> tuple[dict, dict]:
    """
    RANSAC-consensus aggregate localization.  Geometry-aware.

    MAX RSSI per patrol point is used for all environment categories.
    RANSAC session filtering: find the largest cluster of sessions whose per-session
    WCL estimates all agree within CONSENSUS_RADIUS of each other. Outlier sessions
    are dropped before the per-point MAX aggregation.

    Geometry-aware algorithm selection: passed as `category` to _run_algorithms,
    which restricts LS_Huber inputs to GEOM_RADIUS[category] of WCL.

    Returns
    -------
    estimates : dict  {algo_name -> (x, y)}
    meta      : dict  {sessions_total, sessions_kept, n_patrol_pts, category, agg_method}
    """
    CONSENSUS_RADIUS  = 1.9   # metres: WCL estimates within this = same cluster
    MIN_SESSIONS_KEEP = 2     # always keep at least this many sessions

    category   = DEVICE_CATEGORY.get(ssid) if ssid else None
    agg_method = "max"

    # Step 1: compute per-session WCL (after RSSI floor filter)
    session_wcls   = []
    session_groups = []

    for (date, tod, session), grp in all_sessions.groupby(
            ["date", "time_of_day", "session"], observed=True):
        xs = grp["pt_x"].values.astype(float)
        ys = grp["pt_y"].values.astype(float)
        rs = grp["rssi"].values.astype(float)
        xs_f, ys_f, rs_f = apply_rssi_floor(xs, ys, rs)
        if len(rs_f) < MIN_DETECTIONS:
            continue
        wcl = algo_wcl(xs_f, ys_f, rs_f)
        session_wcls.append(np.array(wcl))
        session_groups.append(grp)

    n_total = len(session_wcls)
    meta = {"sessions_total": n_total, "sessions_kept": n_total,
            "n_patrol_pts": 0, "category": category, "agg_method": agg_method}

    if n_total < MIN_SESSIONS_KEEP:
        # Not enough sessions — fall back to simple median aggregate
        agg = (all_sessions
               .groupby(["patrol_point", "pt_x", "pt_y"], as_index=False)["rssi"]
               .median())
        meta["n_patrol_pts"] = len(agg)
        return (_run_algorithms(agg["pt_x"].values.astype(float),
                                agg["pt_y"].values.astype(float),
                                agg["rssi"].values.astype(float),
                                category=category), meta)

    wcl_pts = np.stack(session_wcls)  # (n_sessions, 2)
    n = len(wcl_pts)

    # Step 2: RANSAC — find the largest cluster of mutually-agreeing sessions.
    best_cluster_idx = []
    for i in range(n):
        dists   = np.linalg.norm(wcl_pts - wcl_pts[i], axis=1)
        cluster = [j for j in range(n) if dists[j] <= CONSENSUS_RADIUS]
        if len(cluster) > len(best_cluster_idx):
            best_cluster_idx = cluster

    if len(best_cluster_idx) < MIN_SESSIONS_KEEP:
        best_cluster_idx = list(range(n))

    meta["sessions_kept"] = len(best_cluster_idx)

    # Step 3: MAX RSSI per patrol point over consensus sessions.
    good_df = pd.concat([session_groups[i] for i in best_cluster_idx])
    agg = (good_df
           .groupby(["patrol_point", "pt_x", "pt_y"], as_index=False)["rssi"]
           .max())

    meta["n_patrol_pts"] = len(agg)

    estimates = _run_algorithms(
        agg["pt_x"].values.astype(float),
        agg["pt_y"].values.astype(float),
        agg["rssi"].values.astype(float),
        category=category,
    )
    return estimates, meta


def localise_naive_aggregate(all_sessions: pd.DataFrame,
                             ssid: str = None) -> tuple[dict, dict]:
    """
    Naive aggregate: all sessions included — NO RANSAC outlier filtering.

    Uses MAX RSSI per patrol point (same for all environments) and the same
    geometry-aware algorithm filtering as localise_aggregate, so results are
    directly comparable.

    Returns
    -------
    estimates : dict  {algo_name -> (x, y)}
    meta      : dict  {sessions_total, sessions_kept, n_patrol_pts, category, agg_method}
    """
    category   = DEVICE_CATEGORY.get(ssid) if ssid else None
    agg_method = "max"

    n_sessions = all_sessions.groupby(
        ["date", "time_of_day", "session"], observed=True).ngroups

    agg = (all_sessions
           .groupby(["patrol_point", "pt_x", "pt_y"], as_index=False)["rssi"]
           .max())

    meta = {"sessions_total": n_sessions, "sessions_kept": n_sessions,
            "n_patrol_pts": len(agg), "category": category, "agg_method": agg_method}

    estimates = _run_algorithms(
        agg["pt_x"].values.astype(float),
        agg["pt_y"].values.astype(float),
        agg["rssi"].values.astype(float),
        category=category,
    )
    return estimates, meta


def run_pipeline(data_root: pathlib.Path):
    csv_path = data_root / "parsed_rssi.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run parse_logs.py first.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} records from {csv_path}")

    # ---- Detection ----
    rogue_df, bssid_map = detect_rogue_aps(df)
    print(f"\n{'='*70}")
    print("ROGUE AP DETECTION (Blacklist-based: SSID + auto-extracted BSSID)")
    print(f"{'='*70}")
    for ssid, bssids in sorted(bssid_map.items()):
        true_loc = ROGUE_APS.get(ssid, ("?", "?"))
        obs = len(rogue_df[rogue_df["ssid"] == ssid])
        print(f"  {ssid:22s}  BSSIDs: {', '.join(sorted(bssids))}"
              f"  Obs: {obs:4d}  True: ({true_loc[0]:.2f}, {true_loc[1]:.2f})")

    if rogue_df.empty:
        print("No rogue APs detected.")
        sys.exit(0)

    # ---- Localisation ----
    # Key fix: group by (ssid, bssid, date, time_of_day).
    # This separates devices that share an SSID but have different BSSIDs
    # (e.g., two phones both named "Galaxy"), preventing cross-contamination.
    ssid_priority = {ssid: i for i, ssid in enumerate(ROGUE_APS.keys())}
    rogue_df = rogue_df.copy()
    rogue_df["ssid_priority"] = rogue_df["ssid"].map(lambda s: ssid_priority.get(s, 999))
    rogue_df = rogue_df.sort_values("ssid_priority")
    # Keep one row per (bssid, session, patrol_point): drop any duplicates from BSSID re-match
    rogue_df = rogue_df.drop_duplicates(subset=["bssid", "session", "patrol_point"], keep="first")

    # Build BSSID -> canonical SSID mapping (for display and truth lookup)
    bssid_to_ssid = {}
    for ssid, bssids in bssid_map.items():
        for b in bssids:
            if b not in bssid_to_ssid:   # first SSID wins (priority order)
                bssid_to_ssid[b] = ssid

    ALGOS = ["WCL", "ExpWCL", "LS_Huber", "Ensemble"]
    result_rows = []

    groups = rogue_df.groupby(["ssid", "bssid", "date", "time_of_day"], observed=True)
    total  = groups.ngroups
    print(f"\n{'='*70}")
    print(f"LOCALISATION  ({total} groups: AP x BSSID x session)")
    print(f"{'='*70}")

    for (ssid, bssid, date, tod), group in groups:
        n_pts = len(group["patrol_point"].unique())
        if n_pts < MIN_DETECTIONS:
            print(f"  SKIP  {ssid}/{bssid[-5:]} | {date} {tod:8s}  "
                  f"(only {n_pts} pts, need {MIN_DETECTIONS})")
            continue

        true_x, true_y = ROGUE_APS.get(ssid, (np.nan, np.nan))

        # Compute RSSI floor stats for diagnostics
        rssis_raw = group["rssi"].values.astype(float)
        xs_f, ys_f, rssis_f = apply_rssi_floor(
            group["pt_x"].values.astype(float),
            group["pt_y"].values.astype(float),
            rssis_raw
        )
        n_filt = len(rssis_f)

        estimates = localise_group(group)

        row = {"ssid": ssid, "bssid": bssid, "date": date, "time_of_day": tod,
               "n_points_raw": n_pts, "n_points_filtered": n_filt,
               "true_x": true_x, "true_y": true_y}
        errs = {}
        for algo, (ex, ey) in estimates.items():
            err = float(np.sqrt((ex - true_x)**2 + (ey - true_y)**2)) \
                  if not np.isnan(true_x) else np.nan
            row[f"{algo}_x"]   = round(ex, 3)
            row[f"{algo}_y"]   = round(ey, 3)
            row[f"{algo}_err"] = round(err, 3)
            errs[algo]         = err

        result_rows.append(row)
        best = min(errs, key=errs.get)
        print(f"  {ssid:22s} {bssid[-5:]} | {date} {tod:7s} | "
              f"pts={n_pts}({n_filt}) | "
              + "  ".join(f"{a}={e:.2f}" for a, e in errs.items())
              + f"  [best:{best}]")

    if not result_rows:
        print("No sessions had enough detection points.")
        sys.exit(0)

    results_df = pd.DataFrame(result_rows)

    # ---- Summary statistics ----
    # Compute summary over all (ssid, bssid, session) groups
    summary_rows = []
    for algo in ALGOS:
        err_col = f"{algo}_err"
        errs    = results_df[err_col].dropna()
        summary_rows.append({
            "algorithm":    algo,
            "mean_err_m":   round(errs.mean(), 3),
            "median_err_m": round(errs.median(), 3),
            "std_err_m":    round(errs.std(), 3),
            "pct_under_1m": round(100.0 * (errs < 1.0).mean(), 1),
            "pct_under_2m": round(100.0 * (errs < 2.0).mean(), 1),
            "n_sessions":   len(errs),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("median_err_m")

    print(f"\n{'='*70}")
    print("ALGORITHM RANKING (sorted by median error, all AP x BSSID x session)")
    print(f"{'='*70}")
    print(summary_df.to_string(index=False))

    top3 = summary_df.head(3)["algorithm"].tolist()
    print(f"\n*** TOP 3 ALGORITHMS: {top3} ***")

    # Per-AP summary (per-session)
    print(f"\n{'='*70}")
    print("PER-SSID SUMMARY (median error across sessions)")
    print(f"{'='*70}")
    for ssid in ROGUE_APS:
        sub = results_df[results_df["ssid"] == ssid]
        if sub.empty:
            continue
        errs_str = "  ".join(
            f"{a}={sub[f'{a}_err'].median():.2f}m" for a in ALGOS
            if f"{a}_err" in sub.columns
        )
        print(f"  {ssid:22s}  {errs_str}")

    # ---- Aggregate-session localization (two variants) ----
    # TABLE 1: Naive aggregate — all sessions included (no RANSAC).
    # TABLE 2: RANSAC-filtered aggregate — outlier sessions removed.
    # Both tables use MAX RSSI per patrol point and geometry-aware LS_Huber filtering.

    def _build_agg_rows(fn, label):
        """Helper: run aggregate function `fn` on each (ssid, bssid) group."""
        rows = []
        for (ssid, bssid), grp in rogue_df.groupby(["ssid", "bssid"], observed=True):
            n_raw_pts = grp["patrol_point"].nunique()
            if n_raw_pts < MIN_DETECTIONS:
                continue
            true_x, true_y = ROGUE_APS.get(ssid, (np.nan, np.nan))
            estimates, meta = fn(grp, ssid=ssid)
            category   = meta.get("category", "?")
            agg_method = meta.get("agg_method", "?")
            sess_kept  = meta.get("sessions_kept", "?")
            sess_total = meta.get("sessions_total", "?")
            n_pts      = meta.get("n_patrol_pts", n_raw_pts)
            row = {"ssid": ssid, "bssid": bssid,
                   "sessions_kept": sess_kept, "sessions_total": sess_total,
                   "n_patrol_pts": n_pts, "category": category,
                   "agg_method": agg_method,
                   "true_x": true_x, "true_y": true_y}
            errs = {}
            for algo, (ex, ey) in estimates.items():
                err = float(np.sqrt((ex - true_x)**2 + (ey - true_y)**2)) \
                      if not np.isnan(true_x) else np.nan
                row[f"{algo}_x"]   = round(ex, 3)
                row[f"{algo}_y"]   = round(ey, 3)
                row[f"{algo}_err"] = round(err, 3)
                errs[algo] = err
            rows.append(row)
        return rows

    naive_rows = _build_agg_rows(localise_naive_aggregate, "Naive (all sessions)")
    ransac_rows = _build_agg_rows(localise_aggregate,       "RANSAC-filtered")

    def _print_agg_table(rows, title):
        W = 110
        print(f"\n{'='*W}")
        print(f"  {title}")
        print(f"{'='*W}")
        if not rows:
            print("  (no results)")
            return
        # Header
        hdr = (f"  {'AP (SSID)':22s}  {'Env':10s}  {'Agg':6s}  "
               f"{'Sess':12s}  {'Pts':4s}  "
               + "  ".join(f"{a:8s}" for a in ALGOS)
               + "  Best")
        print(hdr)
        print(f"  {'-'*105}")
        for row in rows:
            ssid       = row["ssid"]
            category   = row.get("category") or "?"
            agg_method = row.get("agg_method", "?")
            sk, st     = row.get("sessions_kept", "?"), row.get("sessions_total", "?")
            sess_str   = f"{sk}/{st}"
            n_pts      = row.get("n_patrol_pts", "?")
            errs_map   = {a: row.get(f"{a}_err", np.nan) for a in ALGOS}
            errs_str   = "  ".join(
                f"{row.get(f'{a}_err', float('nan')):8.2f}" for a in ALGOS
            )
            best_a     = min(errs_map, key=lambda a: errs_map[a] if not np.isnan(errs_map[a]) else np.inf)
            best_e     = errs_map[best_a]
            print(f"  {ssid:22s}  {category:10s}  {agg_method:6s}  "
                  f"{sess_str:12s}  {n_pts!s:4s}  "
                  + errs_str
                  + f"  {best_a}={best_e:.2f}m")

        # Best-algorithm summary
        print(f"\n  Best algorithm per AP:")
        for row in rows:
            errs_map = {a: row.get(f"{a}_err", np.inf) for a in ALGOS}
            best_a   = min(errs_map, key=errs_map.get)
            cat      = row.get("category", "")
            focus    = CATEGORY_BEST_ALGOS.get(cat, [])
            focus_str = "  ".join(
                f"{a}={row.get(f'{a}_err', float('nan')):.2f}m" for a in focus if f"{a}_err" in row
            )
            print(f"    {row['ssid']:22s} [{cat:10s}]  "
                  f"overall-best={best_a} {errs_map[best_a]:.2f}m   "
                  f"focus({', '.join(focus)}): {focus_str}")

    _print_agg_table(naive_rows,  "TABLE 1 — Naive Aggregate  (ALL sessions, no outlier removal)")
    _print_agg_table(ransac_rows, "TABLE 2 — RANSAC Aggregate (outlier sessions removed)")

    # ---- Save CSVs ----
    if naive_rows:
        naive_df  = pd.DataFrame(naive_rows)
        ransac_df = pd.DataFrame(ransac_rows)
        naive_df.to_csv(data_root  / "results_aggregate_naive.csv",  index=False)
        ransac_df.to_csv(data_root / "results_aggregate_ransac.csv", index=False)
        # Legacy combined file (RANSAC results) for backward compatibility
        ransac_df.to_csv(data_root / "results_aggregate.csv", index=False)
        print(f"\n  Naive  CSV -> {data_root / 'results_aggregate_naive.csv'}")
        print(f"  RANSAC CSV -> {data_root / 'results_aggregate_ransac.csv'}")

    # ---- Per-session category-based summary (for reference) ----
    print(f"\n{'='*70}")
    print("PER-SESSION CATEGORY-BASED RESULTS (median error across sessions)")
    print(f"{'='*70}")
    cat_labels = {"open_space": "OPEN SPACE", "drywall": "DRYWALL", "glass": "GLASS PARTITION"}
    for cat_key, cat_label in cat_labels.items():
        best_algos = CATEGORY_BEST_ALGOS[cat_key]
        devices    = [ssid for ssid, cat in DEVICE_CATEGORY.items() if cat == cat_key]
        print(f"\n  [{cat_label}]  — focus algorithms: {best_algos}")
        for ssid in devices:
            sub = results_df[results_df["ssid"] == ssid]
            if sub.empty:
                continue
            errs_str = "  ".join(
                f"{a}={sub[f'{a}_err'].median():.2f}m"
                for a in best_algos
                if f"{a}_err" in sub.columns
            )
            all_errs = [sub[f"{a}_err"].median() for a in ALGOS if f"{a}_err" in sub.columns]
            overall_best_a = ALGOS[int(np.nanargmin(all_errs))] if all_errs else "?"
            n_sess = len(sub)
            print(f"    {ssid:22s}  sessions={n_sess}  {errs_str}   "
                  f"[overall best: {overall_best_a}="
                  f"{sub[f'{overall_best_a}_err'].median():.2f}m]")

    return results_df, summary_df


def main():
    if len(sys.argv) > 1:
        data_root = pathlib.Path(sys.argv[1])
    else:
        data_root = pathlib.Path(__file__).resolve().parent.parent

    results_df, summary_df = run_pipeline(data_root)

    results_path = data_root / "results.csv"
    summary_path = data_root / "summary.csv"
    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print(f"\nResults -> {results_path}")
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
