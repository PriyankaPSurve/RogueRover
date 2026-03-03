"""
zone_strip_blind.py  --  Zone-strip figure (enlarged, high-visibility version).

Reads the main experiment results.csv and produces an improved zone-strip plot:
  * All 6 rogue APs in 3 environment zones (Open space | Drywall | Glass)
  * Per-session ExpWCL error dots (jittered) + red median bar
  * Coloured median bars for all 4 algorithms
  * Bigger fonts and larger markers than the original figure

Usage
-----
    python zone_strip_blind.py [data_root]

    data_root : folder containing results.csv  (default: parent of this script)

Output
------
    <data_root>/figures/zone_strip.png   (overwrites existing)
    <data_root>/figures/zone_strip.pdf
"""

import sys
import pathlib
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.family": "sans-serif"})

# ===========================================================================
# AP layout
# ===========================================================================
AP_ORDER = [
    ("Galaxy F62e1f3", "Open space"),
    ("Laptop-123456",  "Open space"),
    ("unitree-laptop", "Drywall"),
    ("Galaxy_hotspot", "Drywall"),
    ("Galaxy_1395",    "Glass"),
    ("Laptop-181938",  "Glass"),
]

ZONE_COLORS = {
    "Open space": "#e8f5e9",
    "Drywall":    "#fff8e1",
    "Glass":      "#ede7f6",
}

# Column x-positions: 1,2 | 4,5 | 7,8  (gap of ~2 between zones)
XPOS        = [1, 2, 4, 5, 7, 8]
ZONE_SPANS  = {"Open space": (0.3, 2.7), "Drywall": (3.3, 5.7), "Glass": (6.3, 8.7)}
ZONE_LBL_X  = {"Open space": 1.5, "Drywall": 4.5, "Glass": 7.5}

DOT_COLOR = "#2c7bb6"
MED_COLOR = "#d7191c"

# SSID aliases present in results.csv
_SSID_MAP = {"Pixel_6490": "Galaxy_hotspot", "Galaxy": "Galaxy_hotspot"}

# ===========================================================================
# Font / marker sizes
# ===========================================================================
FS_TITLE  = 17
FS_AXIS   = 14
FS_TICK   = 12
FS_ZONE   = 13
FS_ANNOT  = 10
FS_LEGEND = 12

DOT_S     = 65      # per-session scatter dot size
MED_LW    = 3.5     # median bar linewidth
Y_CLIP    = 6.0     # clip Y axis; annotate outliers above this


# ===========================================================================
# Main figure function
# ===========================================================================

def make_zone_strip(results_df: pd.DataFrame, out_dir: pathlib.Path):

    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor("white")

    # ── Zone shading ────────────────────────────────────────────────────────
    for zone, (x0, x1) in ZONE_SPANS.items():
        ax.axvspan(x0, x1, color=ZONE_COLORS[zone], zorder=0, alpha=0.95)

    ax.yaxis.grid(True, linestyle=":", linewidth=0.8, alpha=0.5, color="gray", zorder=1)
    ax.set_axisbelow(False)

    # 1 m threshold
    ax.axhline(1.0, color="black", linestyle="--", linewidth=2.0,
               alpha=0.70, zorder=3)
    ax.text(8.80, 1.06, "1 m", fontsize=FS_ANNOT + 1,
            va="bottom", ha="right", color="black", alpha=0.80)

    # ── Per-AP data ──────────────────────────────────────────────────────────
    tick_labels = []

    for idx, (ap, _) in enumerate(AP_ORDER):
        xc = XPOS[idx]
        sub = results_df[results_df["ssid"] == ap]

        # Per-session ExpWCL scatter (jittered)
        exp_errs = np.asarray(sub["ExpWCL_err"].dropna(), dtype=float)
        if len(exp_errs):
            jitter = rng.uniform(-0.22, 0.22, len(exp_errs))
            ax.scatter(xc + jitter, exp_errs,
                       color=DOT_COLOR, s=DOT_S, alpha=0.80, zorder=4,
                       linewidths=0, label="Per-session error" if idx == 0 else "_nolegend_")
            med = float(np.median(exp_errs))
            ax.hlines(med, xc - 0.32, xc + 0.32,
                      colors=MED_COLOR, linewidth=MED_LW, zorder=5,
                      label="Median (ExpWCL)" if idx == 0 else "_nolegend_")

        # Tick label
        n = int(sub["ExpWCL_err"].notna().sum())
        tick_labels.append(f"{ap}\n(n={n} sessions)")

    # ── Clip Y and annotate outliers (staggered to avoid overlap) ────────────
    ax.set_ylim(bottom=-0.20, top=Y_CLIP * 1.15)

    for idx, (ap, _) in enumerate(AP_ORDER):
        xc   = XPOS[idx]
        sub  = results_df[results_df["ssid"] == ap]
        errs = np.asarray(sub["ExpWCL_err"].dropna(), dtype=float)
        outliers = sorted(errs[errs > Y_CLIP], reverse=True)
        n_out = len(outliers)
        # horizontal offsets spread multiple labels so they don't overprint
        x_offsets = np.linspace(-0.18 * (n_out - 1), 0.18 * (n_out - 1), n_out) \
                    if n_out > 1 else [0.0]
        for err, x_off in zip(outliers, x_offsets):
            ax.annotate(
                f"{err:.2f}",
                xy=(xc + x_off, Y_CLIP),
                xytext=(xc + x_off, Y_CLIP * 0.90),
                ha="center", va="top", fontsize=FS_ANNOT,
                color=DOT_COLOR,
                arrowprops=dict(arrowstyle="-|>", color=DOT_COLOR,
                               lw=0.9, mutation_scale=7),
                xycoords="data", textcoords="data",
            )

    # ── Zone labels ──────────────────────────────────────────────────────────
    y_zone = Y_CLIP * 1.10
    for zone, xc in ZONE_LBL_X.items():
        ax.text(xc, y_zone, zone,
                ha="center", va="top",
                fontsize=FS_ZONE, fontweight="bold",
                color="#333333", zorder=8)

    # ── Axes & title ─────────────────────────────────────────────────────────
    ax.set_xticks(XPOS)
    ax.set_xticklabels(tick_labels, fontsize=FS_TICK)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_xlim(0.1, 9.1)

    ax.set_ylabel("Localization error  (m)", fontsize=FS_AXIS, labelpad=10)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_title(
        "Per-Session Localization Error by AP and Environment Zone",
        fontsize=FS_TITLE, fontweight="bold", pad=14)

    # ── Legend ───────────────────────────────────────────────────────────────
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DOT_COLOR,
               markersize=10, alpha=0.80, label="Per-session error (ExpWCL)"),
        Line2D([0], [0], color=MED_COLOR, lw=MED_LW,
               label="Median (ExpWCL)"),
        Line2D([0], [0], color="black", lw=2.0, linestyle="--",
               alpha=0.70, label="1 m threshold"),
    ]
    ax.legend(handles=handles, fontsize=FS_LEGEND,
              loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=3, framealpha=0.95,
              edgecolor="#aaaaaa", borderpad=0.9)

    plt.tight_layout()

    out_png = out_dir / "zone_strip.png"
    out_pdf = out_dir / "zone_strip.pdf"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"  Saved -> {out_png}")
    try:
        plt.savefig(out_pdf, bbox_inches="tight")
        print(f"  Saved -> {out_pdf}")
    except PermissionError:
        print(f"  [WARN] PDF locked (close it in your viewer) -> {out_pdf}")
    plt.close()


# ===========================================================================
# Entry point
# ===========================================================================

def main():
    if len(sys.argv) > 1:
        data_root = pathlib.Path(sys.argv[1])
    else:
        data_root = pathlib.Path(__file__).resolve().parent.parent

    results_path = data_root / "results.csv"
    if not results_path.exists():
        print(f"ERROR: results.csv not found at {results_path}")
        print("       Run rogue_localizer.py first to generate it.")
        sys.exit(1)

    print(f"Loading {results_path} ...")
    results_df = pd.read_csv(results_path)
    results_df["ssid"] = results_df["ssid"].replace(_SSID_MAP)

    ssids_found = results_df["ssid"].unique().tolist()
    print(f"  {len(results_df)} session rows, SSIDs: {ssids_found}")

    out_dir = data_root / "figures"
    out_dir.mkdir(exist_ok=True)

    print("Generating zone_strip ...")
    make_zone_strip(results_df, out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
