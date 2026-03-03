"""
plot_downsampling_single.py — Regenerate the single-panel downsampling figure
from the already-computed downsampling_summary.csv.

Output: figures/downsampling_study_single.pdf
"""

import sys
import pathlib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

DATA_ROOT = pathlib.Path(__file__).resolve().parent.parent

DOWNSAMPLE_SIZES = [15, 20, 25, 28, 30, 32, 35, 39]

ALGO_COLOURS = {
    "WCL":    "#1f77b4",
    "ExpWCL": "#ff7f0e",
}
ALGO_LABELS = {
    "WCL":    "WCL",
    "ExpWCL": "ExpWCL",
}

summary_df = pd.read_csv(DATA_ROOT / "downsampling_summary.csv")

fig, ax = plt.subplots(figsize=(8, 6))

for algo, col in ALGO_COLOURS.items():
    sub = summary_df[summary_df["algorithm"] == algo].sort_values("n_waypoints")
    if sub.empty:
        continue
    x   = sub["n_waypoints"].values
    y   = sub["median_err_m"].values
    q25 = sub["q25_err_m"].values
    q75 = sub["q75_err_m"].values
    ax.plot(x, y, marker="o", lw=2.5, ms=8, color=col, label=ALGO_LABELS[algo])
    ax.fill_between(x, q25, q75, alpha=0.15, color=col)

ax.axvline(39, color="black", lw=1.5, ls="--", alpha=0.5, label="Full patrol (39 waypoints)")

ax.set_xlabel("Number of waypoints used", fontsize=16)
ax.set_ylabel("Median localisation error (m)", fontsize=16)
ax.set_title("Waypoint Downsampling Robustness", fontsize=18, pad=12)
ax.tick_params(axis="both", labelsize=14)
ax.xaxis.set_major_locator(mticker.FixedLocator(DOWNSAMPLE_SIZES))
ax.legend(fontsize=14, framealpha=0.9)
ax.grid(True, alpha=0.3)

fig.tight_layout()
out = DATA_ROOT / "figures" / "downsampling_study_single.pdf"
fig.savefig(out, bbox_inches="tight")
print(f"Saved: {out}")
