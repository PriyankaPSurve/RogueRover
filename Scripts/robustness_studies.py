"""
robustness_studies.py — Waypoint downsampling robustness study on the patrol RF data.

Study: Waypoint Downsampling
    Re-run localization using random subsets of the 39 patrol waypoints.
    Subset sizes tested: [15, 20, 25, 28, 30, 32, 35, 39].
    50 random trials per (subset_size, ssid, session) combination.
    Shows whether accuracy degrades significantly when fewer waypoints are used.

    Algorithms tested: WCL and ExpWCL only.  LS_Huber is excluded because its
    scipy.optimize inner loop (8 restarts x 400 iterations) makes it ~100x slower
    per call than the O(n) centroid algorithms, giving infeasible runtime across
    26 000+ trial iterations.  WCL and ExpWCL are the primary centroid algorithms
    reported in the paper and are the correct algorithms to stress-test for
    patrol-density sensitivity.

Outputs (saved to data_root/):
    downsampling_study.csv      -- per-trial results
    downsampling_summary.csv    -- aggregate statistics by n_waypoints & algorithm
    figures/downsampling_study.png

Usage:
    python robustness_studies.py [data_root]

    data_root: path containing parsed_rssi.csv (default: parent of this script).
"""

import sys
import io
import pathlib
import warnings
import numpy as np

# Force UTF-8 stdout so Unicode chars print on Windows without cp1252 errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Locate and import shared constants / functions from rogue_localizer.py
# ---------------------------------------------------------------------------
_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from rogue_localizer import (
    ROGUE_APS,
    DEVICE_CATEGORY,
    MIN_DETECTIONS,
    PATROL_POINTS,
    apply_rssi_floor,
    detect_rogue_aps,
    algo_wcl,
    algo_exp_wcl,
)

ALL_PATROL_INDICES = list(range(1, len(PATROL_POINTS) + 1))  # 1..39
DOWNSAMPLE_ALGOS = ["WCL", "ExpWCL"]   # centroid-only for speed (see docstring)

# Study parameters
DOWNSAMPLE_SIZES = [15, 20, 25, 28, 30, 32, 35, 39]
N_TRIALS         = 50

CATEGORY_COLOURS = {
    "open_space": "#2196F3",
    "drywall":    "#FF9800",
    "glass":      "#4CAF50",
}
ALGO_COLOURS = {
    "WCL":      "#1f77b4",
    "ExpWCL":   "#ff7f0e",
    "LS_Huber": "#2ca02c",
    "Ensemble": "#d62728",
}


# ===========================================================================
# SHARED DATA LOADING
# ===========================================================================

def load_rogue_sessions(csv_path: pathlib.Path):
    """
    Load parsed_rssi.csv, filter to rogue AP SSIDs, and return the DataFrame
    together with the list of (ssid, bssid, date, tod) group keys.
    """
    df = pd.read_csv(csv_path)
    rogue_df, _ = detect_rogue_aps(df)

    # Priority ordering + deduplication (mirrors rogue_localizer.py logic)
    ssid_priority = {ssid: i for i, ssid in enumerate(ROGUE_APS.keys())}
    rogue_df = rogue_df.copy()
    rogue_df["ssid_priority"] = rogue_df["ssid"].map(
        lambda s: ssid_priority.get(s, 999))
    rogue_df = rogue_df.sort_values("ssid_priority")
    rogue_df = rogue_df.drop_duplicates(
        subset=["bssid", "session", "patrol_point"], keep="first")

    return rogue_df


# ===========================================================================
# STUDY 1: WAYPOINT DOWNSAMPLING
# ===========================================================================

def run_downsampling_study(rogue_df: pd.DataFrame):
    """
    For each (N, trial), randomly draw N patrol-point indices from 1..39,
    filter the per-session data to only those points, and re-run localization.

    Returns a DataFrame with one row per (N, trial, ssid, bssid, date, tod).
    """
    print(f"\n{'='*70}")
    print("STUDY 1: WAYPOINT DOWNSAMPLING")
    print(f"  Sizes : {DOWNSAMPLE_SIZES}")
    print(f"  Trials: {N_TRIALS} random draws per size")
    print(f"{'='*70}")

    groups = list(rogue_df.groupby(
        ["ssid", "bssid", "date", "time_of_day"], observed=True))

    rows = []
    total_runs = len(DOWNSAMPLE_SIZES) * N_TRIALS
    run_idx = 0

    for N in DOWNSAMPLE_SIZES:
        for trial in range(N_TRIALS):
            run_idx += 1
            if run_idx % 50 == 1:
                print(f"  [{run_idx:4d}/{total_runs}]  N={N:2d}  trial={trial:2d}")

            seed = trial * 10000 + N
            rng  = np.random.default_rng(seed)
            sampled_pts = set(
                rng.choice(ALL_PATROL_INDICES, size=N, replace=False).tolist()
            )

            for (ssid, bssid, date, tod), grp in groups:
                true_x, true_y = ROGUE_APS.get(ssid, (np.nan, np.nan))
                if np.isnan(true_x):
                    continue

                sub = grp[grp["patrol_point"].isin(sampled_pts)]
                if sub["patrol_point"].nunique() < MIN_DETECTIONS:
                    continue

                xs    = sub["pt_x"].values.astype(float)
                ys    = sub["pt_y"].values.astype(float)
                rssis = sub["rssi"].values.astype(float)

                # Apply RSSI floor filter (same as main pipeline)
                xs_f, ys_f, rssis_f = apply_rssi_floor(xs, ys, rssis)
                if len(rssis_f) < MIN_DETECTIONS:
                    continue

                # Run only O(n) centroid algorithms for feasible runtime
                wcl_est     = algo_wcl(xs_f, ys_f, rssis_f)
                expwcl_est  = algo_exp_wcl(xs_f, ys_f, rssis_f)

                row = {
                    "n_waypoints": N,
                    "trial":       trial,
                    "ssid":        ssid,
                    "bssid":       bssid,
                    "date":        date,
                    "time_of_day": tod,
                    "n_pts_used":  sub["patrol_point"].nunique(),
                    "n_pts_floor": len(rssis_f),
                    "category":    DEVICE_CATEGORY.get(ssid, "unknown"),
                }
                for algo, (ex, ey) in [("WCL", wcl_est), ("ExpWCL", expwcl_est)]:
                    err = float(np.sqrt((ex - true_x)**2 + (ey - true_y)**2))
                    row[f"{algo}_err"] = round(err, 4)
                rows.append(row)

    study_df = pd.DataFrame(rows)
    print(f"\n  Done. {len(study_df):,} result rows.")
    return study_df


def summarise_downsampling(study_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate Study 1 results: median / IQR / pct_under_1m per
    (n_waypoints, algorithm).
    """
    records = []
    for N, grp in study_df.groupby("n_waypoints"):
        for algo in DOWNSAMPLE_ALGOS:
            col  = f"{algo}_err"
            errs = grp[col].dropna()
            if errs.empty:
                continue
            records.append({
                "n_waypoints":  N,
                "algorithm":    algo,
                "n_obs":        len(errs),
                "median_err_m": round(errs.median(), 4),
                "q25_err_m":    round(errs.quantile(0.25), 4),
                "q75_err_m":    round(errs.quantile(0.75), 4),
                "mean_err_m":   round(errs.mean(), 4),
                "std_err_m":    round(errs.std(), 4),
                "pct_under_1m": round(100.0 * (errs < 1.0).mean(), 1),
                "pct_under_2m": round(100.0 * (errs < 2.0).mean(), 1),
            })
    return pd.DataFrame(records)


def plot_downsampling(summary_df: pd.DataFrame,
                      study_df: pd.DataFrame,
                      out_path: pathlib.Path):
    """
    Two-panel figure:
      Left  — overall median error vs N_waypoints, one line per algorithm.
      Right — per-environment-category median error vs N_waypoints,
              using best algorithm per category (WCL as robust default).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    fig.suptitle("Study 1 — Waypoint Downsampling Robustness", fontsize=13, y=1.01)

    # ---- Left panel: per-algorithm ----
    ax = axes[0]
    for algo in DOWNSAMPLE_ALGOS:
        sub = summary_df[summary_df["algorithm"] == algo].sort_values("n_waypoints")
        if sub.empty:
            continue
        x = sub["n_waypoints"].values
        y = sub["median_err_m"].values
        q25 = sub["q25_err_m"].values
        q75 = sub["q75_err_m"].values
        col = ALGO_COLOURS.get(algo, "gray")
        ax.plot(x, y, marker="o", lw=2, color=col, label=algo)
        ax.fill_between(x, q25, q75, alpha=0.12, color=col)

    ax.axvline(39, color="black", lw=1, ls="--", alpha=0.4, label="Full patrol (39)")
    ax.set_xlabel("Waypoints used")
    ax.set_ylabel("Median localisation error (m)")
    ax.set_title("All algorithms — overall")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(mticker.FixedLocator(DOWNSAMPLE_SIZES))
    ax.grid(True, alpha=0.3)

    # ---- Right panel: per environment category (WCL) ----
    ax2 = axes[1]
    # compute per-category median across trials
    for cat, col in CATEGORY_COLOURS.items():
        cat_rows = study_df[study_df["category"] == cat]
        if cat_rows.empty:
            continue
        pts = []
        for N, grp in cat_rows.groupby("n_waypoints"):
            errs = grp["WCL_err"].dropna()
            if not errs.empty:
                pts.append((N, errs.median(), errs.quantile(0.25), errs.quantile(0.75)))
        if not pts:
            continue
        pts = sorted(pts)
        x   = [p[0] for p in pts]
        y   = [p[1] for p in pts]
        q25 = [p[2] for p in pts]
        q75 = [p[3] for p in pts]
        label = cat.replace("_", " ").title()
        ax2.plot(x, y, marker="s", lw=2, color=col, label=label)
        ax2.fill_between(x, q25, q75, alpha=0.12, color=col)

    ax2.axvline(39, color="black", lw=1, ls="--", alpha=0.4, label="Full patrol (39)")
    ax2.set_xlabel("Waypoints used")
    ax2.set_ylabel("Median WCL error (m)")
    ax2.set_title("By environment category (WCL)")
    ax2.legend(fontsize=9)
    ax2.xaxis.set_major_locator(mticker.FixedLocator(DOWNSAMPLE_SIZES))
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ===========================================================================
# CONSOLE REPORTING
# ===========================================================================

def print_downsampling_report(summary_df: pd.DataFrame):
    W = 90
    print(f"\n{'='*W}")
    print("STUDY 1 RESULTS — Waypoint Downsampling (median error across all sessions/trials)")
    print(f"  (WCL and ExpWCL only; LS_Huber excluded — see docstring)")
    print(f"{'='*W}")
    hdr = f"  {'N':>4}  " + "  ".join(f"{a:>20}" for a in DOWNSAMPLE_ALGOS)
    print(hdr)
    print(f"  {'-'*60}")
    for N in DOWNSAMPLE_SIZES:
        row_vals = []
        for algo in DOWNSAMPLE_ALGOS:
            sub = summary_df[
                (summary_df["n_waypoints"] == N) & (summary_df["algorithm"] == algo)
            ]
            if sub.empty:
                row_vals.append("     —     ")
            else:
                med  = sub["median_err_m"].iloc[0]
                q25  = sub["q25_err_m"].iloc[0]
                q75  = sub["q75_err_m"].iloc[0]
                row_vals.append(f"{med:.2f} [{q25:.2f}–{q75:.2f}]")
        marker = "  <- full patrol" if N == 39 else ""
        print(f"  {N:>4}  " + "  ".join(f"{v:>20}" for v in row_vals) + marker)

    # Relative change: N=25 vs N=39 for each algorithm
    print(f"\n  Degradation: median error at N=25 vs N=39 (full patrol)")
    for algo in DOWNSAMPLE_ALGOS:
        base = summary_df[
            (summary_df["n_waypoints"] == 39) & (summary_df["algorithm"] == algo)
        ]["median_err_m"]
        target = summary_df[
            (summary_df["n_waypoints"] == 25) & (summary_df["algorithm"] == algo)
        ]["median_err_m"]
        if base.empty or target.empty:
            continue
        pct = 100.0 * (target.iloc[0] - base.iloc[0]) / base.iloc[0]
        print(f"    {algo:10s}: {base.iloc[0]:.3f}m -> {target.iloc[0]:.3f}m  "
              f"({pct:+.1f}%)")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    if len(sys.argv) > 1:
        data_root = pathlib.Path(sys.argv[1])
    else:
        data_root = pathlib.Path(__file__).resolve().parent.parent

    csv_path = data_root / "parsed_rssi.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run parse_logs.py first.")
        sys.exit(1)

    figures_dir = data_root / "figures"
    figures_dir.mkdir(exist_ok=True)

    print(f"Data root : {data_root}")
    print(f"Loading   : {csv_path}")
    rogue_df = load_rogue_sessions(csv_path)
    n_groups = rogue_df.groupby(
        ["ssid", "bssid", "date", "time_of_day"], observed=True).ngroups
    print(f"Rogue AP session groups: {n_groups}")

    # ------------------------------------------------------------------ #
    # Study 1
    # ------------------------------------------------------------------ #
    ds_study   = run_downsampling_study(rogue_df)
    ds_summary = summarise_downsampling(ds_study)

    ds_study.to_csv(data_root / "downsampling_study.csv",   index=False)
    ds_summary.to_csv(data_root / "downsampling_summary.csv", index=False)
    print(f"\n  downsampling_study.csv   -> {data_root / 'downsampling_study.csv'}")
    print(f"  downsampling_summary.csv -> {data_root / 'downsampling_summary.csv'}")

    print_downsampling_report(ds_summary)
    plot_downsampling(ds_summary, ds_study,
                      figures_dir / "downsampling_study.png")

    print(f"\n{'='*70}")
    print("Study complete.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
