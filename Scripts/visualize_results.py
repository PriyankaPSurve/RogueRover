"""
visualize_results.py — Generate static and interactive visualizations of the
rogue AP localization experiment.

Usage:
    python visualize_results.py [data_root]

    data_root: path to the directory containing parsed_rssi.csv, results.csv,
               summary.csv, map.pgm, map.yaml (default: parent of this script).

Outputs (in <data_root>/figures/):
    map_overview.png     — map with patrol points, true & estimated AP locations
    error_comparison.png — grouped bar chart of algorithm errors per AP
    interactive_map.html — interactive Plotly map (toggle layers)
    aggregate_results.png/pdf — RANSAC aggregate localisation map
    blind_trials_map.png/pdf  — 22/02/2026 Evening blind-trial results
    zone_strip.png/pdf        — per-session error by AP and environment zone
"""

import sys
import pathlib
import warnings
import textwrap
import re
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.ticker
from matplotlib.lines import Line2D
from PIL import Image
import plotly.graph_objects as go

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.size": 9, "figure.dpi": 150})

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROGUE_APS = {
    "Galaxy F62e1f3":  (31.9,  -12.8),
    "Laptop-123456":   (31.7,  -11.3),
    "Galaxy_hotspot":  (26.2,   -9.77),
    "unitree-laptop":  (16.9,   -9.84),
    "Galaxy_1395":     ( 5.66,   0.1),
    "Laptop-181938":   ( 1.52,   0.01),
}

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

ALGOS        = ["WCL", "ExpWCL", "LS_Huber", "Ensemble"]
ALGO_DISPLAY = {"WCL": "WCL", "ExpWCL": "ExpWCL",
                "LS_Huber": "Filt. LS+Huber", "Ensemble": "Ensemble"}
ALGO_COLORS  = {"WCL": "#1f77b4", "ExpWCL": "#bcbd22",
                "LS_Huber": "#2ca02c", "Ensemble": "#e377c2"}
ALGO_MARKERS = {"WCL": "^", "ExpWCL": "<", "LS_Huber": "s", "Ensemble": "P"}

MAP_RES      = 0.05          # metres per pixel
MAP_ORIGIN   = (-23.6, -18.3)  # (x, y) of bottom-left pixel in world coords
MAP_H        = 550            # pixels (known from file)
MAP_W        = 1277


def world_to_pixel(x, y):
    """Convert world (metres) to image pixel (col, row)."""
    px = (x - MAP_ORIGIN[0]) / MAP_RES
    py = (MAP_H - 1) - (y - MAP_ORIGIN[1]) / MAP_RES
    return px, py


def pixel_to_world(px, py):
    """Convert image pixel (col, row) to world (metres)."""
    x = px * MAP_RES + MAP_ORIGIN[0]
    y = (MAP_H - 1 - py) * MAP_RES + MAP_ORIGIN[1]
    return x, y


def safe_ssid(ssid: str) -> str:
    """Make SSID safe for use as a filename."""
    return re.sub(r"[^\w\-]", "_", ssid)


def load_map(data_root: pathlib.Path):
    """Load map.pgm as a numpy array."""
    pgm_path = data_root / "map.pgm"
    if not pgm_path.exists():
        # Try searching one level up
        pgm_path = data_root.parent / "map.pgm"
    img = np.array(Image.open(pgm_path).convert("L"))
    return img


# ===========================================================================
# Figure 1 — Static Map Overview
# ===========================================================================

def fig_map_overview(data_root: pathlib.Path, out_dir: pathlib.Path,
                     results_df: pd.DataFrame, map_img: np.ndarray):
    print("  Generating map_overview.png …")
    fig, ax = plt.subplots(figsize=(18, 8))

    # --- Background map ---
    ax.imshow(map_img, cmap="gray", origin="upper",
              extent=[MAP_ORIGIN[0],
                      MAP_ORIGIN[0] + map_img.shape[1] * MAP_RES,
                      MAP_ORIGIN[1],
                      MAP_ORIGIN[1] + map_img.shape[0] * MAP_RES],
              alpha=0.6)

    # --- Patrol points ---
    pt_xs = [p[0] for p in PATROL_POINTS]
    pt_ys = [p[1] for p in PATROL_POINTS]
    ax.scatter(pt_xs, pt_ys, s=25, c="dimgray", zorder=3, label="Patrol points")
    for i, (px, py) in enumerate(PATROL_POINTS, 1):
        ax.annotate(str(i), (px, py), textcoords="offset points",
                    xytext=(3, 3), fontsize=5, color="dimgray")

    # --- True rogue AP locations ---
    for ssid, (tx, ty) in ROGUE_APS.items():
        ax.scatter(tx, ty, s=150, marker="*", c="gold", edgecolors="black",
                   linewidths=0.8, zorder=6)
        ax.annotate(ssid, (tx, ty), textcoords="offset points",
                    xytext=(4, 4), fontsize=6, color="darkgoldenrod",
                    fontweight="bold")

    # --- Per-session estimated locations (per algorithm) ---
    for algo in ALGOS:
        x_col = f"{algo}_x"
        y_col = f"{algo}_y"
        if x_col not in results_df.columns:
            continue
        ax.scatter(results_df[x_col], results_df[y_col],
                   s=30, marker=ALGO_MARKERS[algo],
                   c=ALGO_COLORS[algo], alpha=0.55, zorder=4,
                   label=f"{algo} estimate")

    # --- Legend & scale ---
    true_patch  = Line2D([0], [0], marker="*", color="w", markerfacecolor="gold",
                         markeredgecolor="black", markersize=10, label="True AP location")
    pt_patch    = Line2D([0], [0], marker="o", color="w", markerfacecolor="dimgray",
                         markersize=6, label="Patrol point")
    algo_handles = [Line2D([0], [0], marker=ALGO_MARKERS[a], color="w",
                           markerfacecolor=ALGO_COLORS[a], markersize=8,
                           label=ALGO_DISPLAY.get(a, a))
                    for a in ALGOS]
    ax.legend(handles=[true_patch, pt_patch] + algo_handles,
              loc="upper left", fontsize=7, framealpha=0.8)

    # Scale bar (10 m)
    sx0, sy0 = MAP_ORIGIN[0] + 1.0, MAP_ORIGIN[1] + 1.0
    ax.plot([sx0, sx0 + 10], [sy0, sy0], "k-", lw=2)
    ax.text(sx0 + 5, sy0 + 0.3, "10 m", ha="center", fontsize=7)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Rogue AP Localization — All Algorithms, All Sessions", fontsize=11)
    ax.set_aspect("equal")

    plt.tight_layout()
    out_path = out_dir / "map_overview.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"    -> {out_path}  +  .pdf")


# ===========================================================================
# Figure 2 — Error Comparison Bar Chart
# ===========================================================================

def fig_error_comparison(out_dir: pathlib.Path, agg_df: pd.DataFrame):
    """
    Grouped bar chart of localization error per algorithm per AP,
    using the AGGREGATE (consensus-session) results from results_aggregate.csv.
    Each bar = one algorithm's error on that AP in the pooled aggregate run.
    Error bars show the spread across per-session estimates (±1 std from results.csv)
    are omitted here since aggregate gives a single estimate per AP.
    """
    print("  Generating error_comparison.png …")
    if agg_df.empty:
        print("    No aggregate data — skipping error comparison.")
        return

    # Keep best BSSID row per SSID (lowest best-algo error)
    ssids = [s for s in ROGUE_APS if s in agg_df["ssid"].values]
    if not ssids:
        print("    No matching APs — skipping error comparison.")
        return

    # For each SSID pick the row with the lowest minimum error across algos
    best_rows = {}
    for _, row in agg_df.iterrows():
        ssid = row["ssid"]
        if ssid not in ROGUE_APS:
            continue
        min_err = min((row.get(f"{a}_err", np.nan) for a in ALGOS),
                      default=np.nan, key=lambda v: v if not np.isnan(v) else np.inf)
        if ssid not in best_rows or min_err < best_rows[ssid]["_min"]:
            best_rows[ssid] = dict(row) | {"_min": min_err}

    ssids = [s for s in ROGUE_APS if s in best_rows]
    n_aps = len(ssids)
    x     = np.arange(n_aps)
    width = 0.15

    fig, ax = plt.subplots(figsize=(max(10, n_aps * 1.8), 5))

    for i, algo in enumerate(ALGOS):
        err_col = f"{algo}_err"
        vals = [best_rows[s].get(err_col, np.nan) for s in ssids]
        offset = (i - len(ALGOS) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width,
                      label=ALGO_DISPLAY.get(algo, algo), color=ALGO_COLORS[algo], alpha=0.85,
                      edgecolor="black", linewidth=0.4)
        # Annotate the bar of the best algorithm per AP
        for bar, ssid, val in zip(bars, ssids, vals):
            if np.isnan(val):
                continue
            best_a = min(ALGOS,
                         key=lambda a: best_rows[ssid].get(f"{a}_err", np.inf))
            if algo == best_a:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.04,
                        f"{val:.2f}", ha="center", va="bottom",
                        fontsize=7, fontweight="bold", color="black")

    ax.axhline(1.0, color="red", linestyle="--", lw=1.4, label="1 m target")
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(s, 12) for s in ssids], fontsize=9)
    ax.set_ylabel("Localization Error (m)  —  aggregate / consensus sessions")
    ax.set_title("Algorithm Comparison — Aggregate Error per Rogue AP", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    out_path = out_dir / "error_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"    -> {out_path}  +  .pdf")


# ===========================================================================
# Figure 3 — Interactive Plotly Map
# ===========================================================================

def fig_interactive_map(out_dir: pathlib.Path, results_df: pd.DataFrame,
                        parsed_df: pd.DataFrame, map_img: np.ndarray):
    print("  Generating interactive_map.html …")

    # Convert map to base64 PNG for Plotly background
    import io, base64
    from PIL import Image as PILImage

    buf = io.BytesIO()
    PILImage.fromarray(map_img).save(buf, format="PNG")
    b64_img = base64.b64encode(buf.getvalue()).decode()
    img_src = f"data:image/png;base64,{b64_img}"

    fig = go.Figure()

    # Map extent in world coordinates
    img_x0 = MAP_ORIGIN[0]
    img_x1 = MAP_ORIGIN[0] + map_img.shape[1] * MAP_RES
    img_y0 = MAP_ORIGIN[1]
    img_y1 = MAP_ORIGIN[1] + map_img.shape[0] * MAP_RES

    # --- Patrol points ---
    pt_xs = [p[0] for p in PATROL_POINTS]
    pt_ys = [p[1] for p in PATROL_POINTS]
    pt_labels = [f"Pt {i}" for i in range(1, 41)]
    fig.add_trace(go.Scatter(
        x=pt_xs, y=pt_ys, mode="markers+text",
        marker=dict(symbol="circle", size=7, color="gray", opacity=0.7),
        text=pt_labels, textposition="top right", textfont=dict(size=7),
        name="Patrol Points", legendgroup="patrol",
        hovertemplate="<b>%{text}</b><br>x=%{x:.2f}, y=%{y:.2f}<extra></extra>",
    ))

    # --- True AP locations ---
    true_xs = [v[0] for v in ROGUE_APS.values()]
    true_ys = [v[1] for v in ROGUE_APS.values()]
    true_labels = list(ROGUE_APS.keys())
    fig.add_trace(go.Scatter(
        x=true_xs, y=true_ys, mode="markers+text",
        marker=dict(symbol="star", size=16, color="gold",
                    line=dict(color="black", width=1)),
        text=true_labels, textposition="top right",
        textfont=dict(size=8, color="darkorange"),
        name="True AP Locations",
        hovertemplate="<b>%{text}</b><br>True: (%{x:.2f}, %{y:.2f})<extra></extra>",
    ))

    # --- Per-algorithm estimated locations ---
    marker_symbols = {"WCL": "triangle-up", "ExpWCL": "triangle-left",
                      "LS_Huber": "square", "Ensemble": "cross"}
    for algo in ALGOS:
        x_col = f"{algo}_x"
        y_col = f"{algo}_y"
        e_col = f"{algo}_err"
        if x_col not in results_df.columns:
            continue
        sub = results_df.dropna(subset=[x_col, y_col])
        hover = [
            f"<b>{row['ssid']}</b><br>{row['date']} {row['time_of_day']}<br>"
            f"Est: ({row[x_col]:.2f}, {row[y_col]:.2f})<br>"
            f"Error: {row.get(e_col, '?'):.2f} m"
            for _, row in sub.iterrows()
        ]
        fig.add_trace(go.Scatter(
            x=sub[x_col], y=sub[y_col],
            mode="markers",
            marker=dict(symbol=marker_symbols.get(algo, "circle"),
                        size=10, color=ALGO_COLORS[algo],
                        opacity=0.75,
                        line=dict(color="white", width=0.5)),
            name=f"{ALGO_DISPLAY.get(algo, algo)} estimate",
            hovertext=hover,
            hoverinfo="text",
        ))

    # RSSI signal lines: for each session × AP, draw line from patrol pts to estimate
    for ssid in ROGUE_APS:
        for algo in ALGOS[:1]:   # only WCL lines to avoid clutter
            x_col = f"{algo}_x"
            y_col = f"{algo}_y"
            if x_col not in results_df.columns:
                continue
            sub = results_df[(results_df["ssid"] == ssid)].dropna(subset=[x_col, y_col])
            if sub.empty:
                continue
            # Draw detection scatter for this AP coloured by RSSI
            ap_obs = parsed_df[parsed_df["ssid"] == ssid]
            if not ap_obs.empty:
                fig.add_trace(go.Scatter(
                    x=ap_obs["pt_x"], y=ap_obs["pt_y"],
                    mode="markers",
                    marker=dict(size=6, color=ap_obs["rssi"],
                                colorscale="RdYlGn", cmin=-90, cmax=-40,
                                colorbar=dict(title="RSSI (dBm)", x=1.02),
                                showscale=(ssid == list(ROGUE_APS.keys())[0])),
                    name=f"RSSI obs: {ssid}",
                    legendgroup=f"rssi_{safe_ssid(ssid)}",
                    visible="legendonly",
                    hovertemplate=(
                        f"<b>{ssid}</b><br>"
                        "Pt: (%{x:.2f}, %{y:.2f})<br>"
                        "RSSI: %{marker.color:.1f} dBm<extra></extra>"
                    ),
                ))

    fig.update_layout(
        title=dict(text="Rogue AP Localization — Interactive Map", font=dict(size=14)),
        xaxis=dict(title="X (m)", range=[img_x0, img_x1], showgrid=True,
                   gridcolor="rgba(200,200,200,0.4)"),
        yaxis=dict(title="Y (m)", range=[img_y0, img_y1], showgrid=True,
                   gridcolor="rgba(200,200,200,0.4)", scaleanchor="x", scaleratio=1),
        legend=dict(font=dict(size=9), itemsizing="constant", tracegroupgap=2),
        width=1400, height=700,
        plot_bgcolor="white",
        images=[dict(
            source=img_src,
            xref="x", yref="y",
            x=img_x0, y=img_y1,
            sizex=img_x1 - img_x0,
            sizey=img_y1 - img_y0,
            sizing="stretch",
            opacity=0.5,
            layer="below",
        )],
    )

    out_path = out_dir / "interactive_map.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"    -> {out_path}")



# ===========================================================================
# Figure 5b — Aggregate Results: Map + Error Chart
# ===========================================================================

def fig_aggregate_results(data_root: pathlib.Path, out_dir: pathlib.Path,
                          agg_df: pd.DataFrame, map_img: np.ndarray):
    """
    Two-panel figure showing the AGGREGATE (multi-session consensus) results:
      Left:  Map with true AP locations, aggregate estimates, and error lines.
      Right: Horizontal bar chart of best-algorithm errors per AP.
    """
    if agg_df.empty:
        return
    print("  Generating aggregate_results.png …")

    # For each (ssid, bssid) row keep the one with the smallest best-algo error
    # (handles the "Galaxy" AP that appears twice with different BSSIDs)
    ALGOS_LOCAL = ALGOS

    # Compute best algorithm and its error for each row
    rows_out = []
    for _, row in agg_df.iterrows():
        ssid = row["ssid"]
        if ssid not in ROGUE_APS:
            continue
        errs = {a: row.get(f"{a}_err", np.nan) for a in ALGOS_LOCAL}
        errs = {a: e for a, e in errs.items() if not np.isnan(e)}
        if not errs:
            continue
        best_a = min(errs, key=errs.get)
        rows_out.append({
            "ssid":    ssid,
            "bssid":   row.get("bssid", ""),
            "best_a":  best_a,
            "best_err": errs[best_a],
            "est_x":   row[f"{best_a}_x"],
            "est_y":   row[f"{best_a}_y"],
            "true_x":  ROGUE_APS[ssid][0],
            "true_y":  ROGUE_APS[ssid][1],
            **{a: row.get(f"{a}_err", np.nan) for a in ALGOS_LOCAL},
        })

    if not rows_out:
        return

    # Keep only best-BSSID per SSID (lowest best_err)
    best_rows = {}
    for r in rows_out:
        ssid = r["ssid"]
        if ssid not in best_rows or r["best_err"] < best_rows[ssid]["best_err"]:
            best_rows[ssid] = r
    plot_rows = sorted(best_rows.values(), key=lambda r: r["best_err"])

    # ---- Figure layout ----
    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(20, 8),
        gridspec_kw={"width_ratios": [2.2, 1]}
    )

    # ---- Left panel: map ----
    ax_map.imshow(map_img, cmap="gray", origin="upper",
                  extent=[MAP_ORIGIN[0],
                          MAP_ORIGIN[0] + map_img.shape[1] * MAP_RES,
                          MAP_ORIGIN[1],
                          MAP_ORIGIN[1] + map_img.shape[0] * MAP_RES],
                  alpha=0.55)

    # Patrol points (subtle)
    pt_xs = [p[0] for p in PATROL_POINTS]
    pt_ys = [p[1] for p in PATROL_POINTS]
    ax_map.scatter(pt_xs, pt_ys, s=15, c="dimgray", alpha=0.5, zorder=2)
    for i, (px, py) in enumerate(PATROL_POINTS, 1):
        ax_map.annotate(str(i), (px, py), textcoords="offset points",
                        xytext=(2, 2), fontsize=4, color="dimgray", alpha=0.7)

    colors = plt.cm.tab10(np.linspace(0, 1, len(plot_rows)))
    for color, r in zip(colors, plot_rows):
        tx, ty = r["true_x"], r["true_y"]
        ex, ey = r["est_x"], r["est_y"]

        # True location — gold star
        ax_map.scatter(tx, ty, s=220, marker="*", c="gold",
                       edgecolors="black", linewidths=0.8, zorder=7)

        # Estimate — colored circle
        ax_map.scatter(ex, ey, s=120, marker="o", c=[color],
                       edgecolors="black", linewidths=0.7, zorder=8)

        # Error line from true to estimate
        ax_map.plot([tx, ex], [ty, ey], color=color,
                    lw=1.5, linestyle="--", alpha=0.8, zorder=6)

        # Label near estimate
        ax_map.annotate(
            f"{r['ssid']}\n{r['best_a']}={r['best_err']:.2f}m",
            (ex, ey), textcoords="offset points",
            xytext=(5, 5), fontsize=6, color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc=color, alpha=0.4)
        )

    # Legend
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="gold",
               markeredgecolor="black", markersize=10, label="True AP location"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue",
               markeredgecolor="black", markersize=8, label="Aggregate estimate"),
        Line2D([0], [0], color="gray", lw=1.5, linestyle="--", label="Error line"),
    ]
    ax_map.legend(handles=legend_handles, fontsize=8, loc="upper left", framealpha=0.85)
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.set_title("Aggregate Localization Results — Best Algorithm per AP", fontsize=11)
    ax_map.set_aspect("equal")

    # ---- Right panel: horizontal bar chart ----
    ssid_labels = [r["ssid"] for r in plot_rows]
    best_errs   = [r["best_err"] for r in plot_rows]
    best_algos  = [r["best_a"] for r in plot_rows]
    bar_colors  = [ALGO_COLORS.get(a, "steelblue") for a in best_algos]

    ypos = np.arange(len(plot_rows))
    bars = ax_bar.barh(ypos, best_errs, color=bar_colors, edgecolor="black",
                       linewidth=0.6, height=0.6)

    # Error values as text labels
    for bar, err, algo in zip(bars, best_errs, best_algos):
        ax_bar.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
                    f"{err:.2f} m  [{algo}]",
                    va="center", ha="left", fontsize=8)

    ax_bar.axvline(1.0, color="red", linestyle="--", lw=1.2, label="1 m target")
    ax_bar.set_yticks(ypos)
    ax_bar.set_yticklabels(ssid_labels, fontsize=9)
    ax_bar.set_xlabel("Localization Error (m)")
    ax_bar.set_title("Best-Algorithm Error\n(Aggregate / Consensus Sessions)", fontsize=10)
    ax_bar.set_xlim(left=0)
    ax_bar.legend(fontsize=8)
    ax_bar.invert_yaxis()

    # Legend for algo colors
    algo_patches = [mpatches.Patch(facecolor=ALGO_COLORS[a], label=ALGO_DISPLAY.get(a, a))
                    for a in ALGOS_LOCAL if a in {r["best_a"] for r in plot_rows}]
    ax_bar.legend(handles=algo_patches + [
        Line2D([0], [0], color="red", lw=1.2, linestyle="--", label="1 m target")
    ], fontsize=8, loc="lower right")

    plt.tight_layout()
    out_path = out_dir / "aggregate_results.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"    -> {out_path}  +  .pdf")


# ===========================================================================
# Figure 5 — Summary Table Figure
# ===========================================================================

def fig_summary_table(out_dir: pathlib.Path, summary_df: pd.DataFrame):
    if summary_df.empty:
        return
    print("  Generating summary_table.png …")
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ax.axis("off")

    cols = ["algorithm", "mean_err_m", "median_err_m", "std_err_m", "pct_under_1m", "n_sessions"]
    headers = ["Algorithm", "Mean (m)", "Median (m)", "Std (m)", "% < 1 m", "N sessions"]
    cell_data = []
    for _, row in summary_df.iterrows():
        cell_data.append([
            ALGO_DISPLAY.get(row["algorithm"], row["algorithm"]),
            f"{row['mean_err_m']:.3f}",
            f"{row['median_err_m']:.3f}",
            f"{row['std_err_m']:.3f}",
            f"{row['pct_under_1m']:.1f}%",
            int(row["n_sessions"]),
        ])

    # Highlight best row
    row_colors = [["#d4f5d4" if i == 0 else "white"] * len(headers)
                  for i in range(len(cell_data))]

    tbl = ax.table(cellText=cell_data, colLabels=headers,
                   cellLoc="center", loc="center",
                   cellColours=row_colors)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.6)
    ax.set_title("Algorithm Performance Summary", fontsize=11, pad=10)

    plt.tight_layout()
    out_path = out_dir / "summary_table.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"    -> {out_path}  +  .pdf")


# ===========================================================================
# Figure 6 — Blind trials map: top-3 best predicted positions on floor plan
# ===========================================================================

def fig_blind_trials_map(data_root: pathlib.Path, out_dir: pathlib.Path,
                         agg_df: pd.DataFrame, map_img: np.ndarray):
    """
    Two-panel figure showing the single blind-trial session (22/02/2026 Evening).

    Reads Blind Trials/blind_detection_results.csv — the output of
    blind_hotspot_detector.py — which contains one row per flagged AP for that
    session.  Rows with ground truth (true_x / true_y not NaN) are shown with
    true position stars, estimated-position markers and error lines on the map.
    Rows without ground truth are shown as estimated-only markers (lighter).

    Left panel:  floor-plan map.
    Right panel: grouped bar chart of all 4 algorithm errors for APs that have
                 ground truth.
    """
    bt_dir   = data_root / "Blind Trials"
    csv_path = bt_dir / "blind_detection_results.csv"

    if not csv_path.exists():
        print(f"  blind_detection_results.csv not found at {csv_path} — skipping.")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("  blind_detection_results.csv is empty — skipping.")
        return

    print("  Generating blind_trials_map.png …")

    # Split into rows with and without ground truth
    has_gt = df[df["true_x"].notna() & df["true_y"].notna()].copy()
    no_gt  = df[df["true_x"].isna()  | df["true_y"].isna()].copy()

    # One distinct colour per AP that has ground truth
    GT_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#ff7f00", "#984ea3"]
    gt_ssids  = has_gt["ssid"].tolist()
    ap_color  = {ssid: GT_COLORS[i % len(GT_COLORS)]
                 for i, ssid in enumerate(gt_ssids)}

    # ── Figure layout ──────────────────────────────────────────────────────
    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(22, 9),
        gridspec_kw={"width_ratios": [2.5, 1]}
    )

    # ── Left: map ──────────────────────────────────────────────────────────
    ax_map.imshow(map_img, cmap="gray", origin="upper",
                  extent=[MAP_ORIGIN[0],
                          MAP_ORIGIN[0] + map_img.shape[1] * MAP_RES,
                          MAP_ORIGIN[1],
                          MAP_ORIGIN[1] + map_img.shape[0] * MAP_RES],
                  alpha=0.55)

    # Patrol points (subtle)
    pt_xs = [p[0] for p in PATROL_POINTS]
    pt_ys = [p[1] for p in PATROL_POINTS]
    ax_map.scatter(pt_xs, pt_ys, s=14, c="dimgray", alpha=0.45, zorder=2)

    # APs without ground truth — estimated position only (small, grey)
    for _, row in no_gt.iterrows():
        ex, ey = row["WCL_x"], row["WCL_y"]
        if pd.isna(ex) or pd.isna(ey):
            continue
        ax_map.scatter(ex, ey, s=55, marker="x", c="#999999",
                       linewidths=1.2, zorder=4, alpha=0.70)
        ax_map.annotate(
            textwrap.fill(str(row["ssid"]), 18),
            (ex, ey), textcoords="offset points",
            xytext=(5, 3), fontsize=5.0, color="#666666",
        )

    # APs with ground truth — true star + best-algo estimate + error line
    legend_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="gray",
               markeredgecolor="black", markersize=13, label="True AP position"),
        Line2D([0], [0], color="gray", lw=1.3, linestyle="--",
               label="Error vector (true → est.)"),
        Line2D([0], [0], marker="x", color="#999999", markersize=8,
               lw=0, label="Estimated only (no ground truth)"),
    ]

    for _, row in has_gt.iterrows():
        ssid = row["ssid"]
        c    = ap_color[ssid]
        tx, ty = float(row["true_x"]), float(row["true_y"])

        # Best algorithm for this AP
        algo_errs = {a: row.get(f"{a}_err", np.nan) for a in ALGOS}
        valid     = {a: e for a, e in algo_errs.items() if not np.isnan(e)}
        if not valid:
            continue
        best_a = min(valid, key=valid.get)
        best_e = valid[best_a]
        ex = float(row[f"{best_a}_x"])
        ey = float(row[f"{best_a}_y"])

        ax_map.scatter(tx, ty, s=300, marker="*", c=c,
                       edgecolors="black", linewidths=0.8, zorder=7)
        ax_map.scatter(ex, ey, s=120, marker="o", c=c,
                       edgecolors="black", linewidths=0.7, zorder=8, alpha=0.88)
        ax_map.plot([tx, ex], [ty, ey], color=c,
                    lw=1.4, linestyle="--", alpha=0.75, zorder=6)
        ax_map.annotate(
            f"{ssid}\n{best_a} = {best_e:.2f} m",
            (tx, ty), textcoords="offset points",
            xytext=(6, 4), fontsize=6.0, color="black",
            bbox=dict(boxstyle="round,pad=0.25", fc=c, alpha=0.22,
                      edgecolor=c, linewidth=0.7)
        )
        legend_handles.append(
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=c, markeredgecolor="black",
                   markersize=9, label=textwrap.fill(ssid, 14))
        )

    ax_map.legend(handles=legend_handles, fontsize=7.5, loc="upper left",
                  framealpha=0.88, edgecolor="#cccccc")

    # Scale bar
    sx0, sy0 = MAP_ORIGIN[0] + 1.0, MAP_ORIGIN[1] + 1.0
    ax_map.plot([sx0, sx0 + 10], [sy0, sy0], "k-", lw=2)
    ax_map.text(sx0 + 5, sy0 + 0.35, "10 m", ha="center", fontsize=7)

    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.set_title(
        "Blind Trial Validation — 22/02/2026 Evening  "
        "(best algorithm per AP)",
        fontsize=11)
    ax_map.set_aspect("equal")

    # ── Right: grouped bar chart — all 4 algorithms for APs with ground truth
    if has_gt.empty:
        ax_bar.set_visible(False)
    else:
        n_aps   = len(gt_ssids)
        n_algos = len(ALGOS)
        x       = np.arange(n_aps)
        width   = 0.72 / n_algos

        for ai, algo in enumerate(ALGOS):
            offset = (ai - n_algos / 2 + 0.5) * width
            vals   = []
            for _, row in has_gt.iterrows():
                vals.append(row.get(f"{algo}_err", np.nan))

            bars = ax_bar.bar(x + offset, vals, width,
                              label=ALGO_DISPLAY.get(algo, algo),
                              color=ALGO_COLORS[algo],
                              edgecolor="black", linewidth=0.5, alpha=0.88)
            for bar, val in zip(bars, vals):
                if pd.isna(val):
                    continue
                ax_bar.text(bar.get_x() + bar.get_width() / 2,
                            val + 0.04,
                            f"{val:.2f}",
                            ha="center", va="bottom", fontsize=7, color="black")

        ax_bar.axhline(1.0, color="black", linestyle="--", lw=1.2, alpha=0.7,
                       label="1 m threshold")
        ax_bar.axhline(2.0, color="gray",  linestyle=":",  lw=1.0, alpha=0.6,
                       label="2 m threshold")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(
            [textwrap.fill(s, 12) for s in gt_ssids], fontsize=9)
        ax_bar.set_ylabel("Localization error (m)")
        ax_bar.set_title(
            "Blind Trial — All Algorithms\n(22/02/2026 Evening)", fontsize=10)
        ax_bar.legend(fontsize=8, loc="upper right")
        ax_bar.set_ylim(bottom=0)

    plt.tight_layout()
    out_path = out_dir / "blind_trials_map.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    try:
        plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
        print(f"    -> {out_path}  +  .pdf")
    except PermissionError:
        print(f"    -> {out_path}  (PDF skipped: file locked)")
    plt.close()


# ===========================================================================
# Figure 7 — Zone strip plot (per-session ExpWCL error, grouped by environment)
# ===========================================================================

def fig_zone_strip(out_dir: pathlib.Path, results_df: pd.DataFrame):
    """
    Strip plot: one column per AP, grouped by environment zone (Open | Drywall | Glass).
    Y-axis = ExpWCL per-session error. Red bar = median. Dashed line at 1 m.
    """
    print("  Generating zone_strip.png …")

    # --- AP ordering and zone membership ---
    AP_ORDER = [
        ("Galaxy F62e1f3",  "Open space"),
        ("Laptop-123456",   "Open space"),
        ("unitree-laptop",  "Drywall"),
        ("Galaxy_hotspot",  "Drywall"),
        ("Galaxy_1395",     "Glass"),
        ("Laptop-181938",   "Glass"),
    ]
    ZONE_COLORS = {
        "Open space": "#e8f5e9",   # soft green
        "Drywall":    "#fff8e1",   # soft amber
        "Glass":      "#ede7f6",   # soft lavender
    }
    # Column x-positions: 1,2 | 4,5 | 7,8  (gap of 1.8 between zones)
    XPOS = [1, 2, 4, 5, 7, 8]
    ZONE_SPANS   = {"Open space": (0.4, 2.6), "Drywall": (3.4, 5.6), "Glass": (6.4, 8.6)}
    ZONE_LABEL_X = {"Open space": 1.5, "Drywall": 4.5, "Glass": 7.5}

    DOT_COLOR = "#2c7bb6"
    MED_COLOR = "#d7191c"

    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Background zone shading (lowest zorder)
    for zone, (x0, x1) in ZONE_SPANS.items():
        ax.axvspan(x0, x1, color=ZONE_COLORS[zone], zorder=0)

    # Grid lines (above shading, below data)
    ax.set_axisbelow(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.55, color="gray", zorder=1)

    all_errs = []
    for idx, (ap, _zone) in enumerate(AP_ORDER):
        xpos = XPOS[idx]
        errors = results_df[results_df["ssid"] == ap]["ExpWCL_err"].dropna().values
        if len(errors) == 0:
            continue
        all_errs.extend(errors)
        jitter = rng.uniform(-0.20, 0.20, len(errors))
        ax.scatter(xpos + jitter, errors,
                   color=DOT_COLOR, s=38, alpha=0.82, zorder=4, linewidths=0)
        med = np.median(errors)
        ax.hlines(med, xpos - 0.32, xpos + 0.32,
                  colors=MED_COLOR, linewidth=2.8, zorder=5)

    # 1 m operational threshold
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.3, alpha=0.65, zorder=3)
    ax.text(8.65, 1.04, "1 m", fontsize=8, va="bottom", ha="right",
            color="black", alpha=0.75)

    # Clip Y-axis at 5 m; annotate any clipped dots with their actual value
    Y_CLIP = 5.0
    y_max  = Y_CLIP * 1.06
    ax.set_ylim(bottom=-0.15, top=y_max)

    # Mark clipped outliers with a caret + value at the top of the axis
    for idx, (ap, _zone) in enumerate(AP_ORDER):
        xpos = XPOS[idx]
        errors = results_df[results_df["ssid"] == ap]["ExpWCL_err"].dropna().values
        for err in errors:
            if err > Y_CLIP:
                ax.annotate(
                    f"{err:.2f}",
                    xy=(xpos, Y_CLIP), xytext=(xpos, Y_CLIP * 0.985),
                    ha="center", va="top", fontsize=6.5, color=DOT_COLOR,
                    arrowprops=dict(arrowstyle="-|>", color=DOT_COLOR,
                                   lw=0.8, mutation_scale=6),
                    xycoords="data", textcoords="data",
                )
    for zone, xc in ZONE_LABEL_X.items():
        ax.text(xc, y_max * 0.975, zone,
                ha="center", va="top", fontsize=10, fontweight="bold",
                color="#444444", zorder=6)

    # X-tick labels: AP name + session count
    tick_labels = []
    for ap, _zone in AP_ORDER:
        n = int(results_df[results_df["ssid"] == ap]["ExpWCL_err"].notna().sum())
        tick_labels.append(f"{ap}\n(n={n})")
    ax.set_xticks(XPOS)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_xlim(0.2, 9.0)
    ax.tick_params(axis="x", length=0)   # hide tick marks; labels are enough

    ax.set_ylabel("ExpWCL localization error (m)", fontsize=10)
    ax.set_title("Per-Session ExpWCL Error by AP and Environment Zone", fontsize=11)

    # Legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DOT_COLOR,
               markersize=7, alpha=0.82, label="Single session"),
        Line2D([0], [0], color=MED_COLOR, lw=2.8, label="Median"),
        Line2D([0], [0], color="black", lw=1.3, linestyle="--",
               alpha=0.65, label="1 m threshold"),
    ]
    ax.legend(handles=legend_handles, fontsize=8.5, loc="upper left",
              framealpha=0.88, edgecolor="#cccccc")

    plt.tight_layout()
    out_path = out_dir / "zone_strip.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"    -> {out_path}  +  .pdf")



# ===========================================================================
# Main
# ===========================================================================

def main():
    if len(sys.argv) > 1:
        data_root = pathlib.Path(sys.argv[1])
    else:
        data_root = pathlib.Path(__file__).resolve().parent.parent

    print(f"Data root: {data_root}")

    # Load data
    parsed_path  = data_root / "parsed_rssi.csv"
    results_path = data_root / "results.csv"
    summary_path = data_root / "summary.csv"
    agg_path     = data_root / "results_aggregate.csv"

    if not parsed_path.exists():
        print(f"ERROR: {parsed_path} not found — run parse_logs.py first.")
        sys.exit(1)
    if not results_path.exists():
        print(f"ERROR: {results_path} not found — run rogue_localizer.py first.")
        sys.exit(1)

    parsed_df  = pd.read_csv(parsed_path)
    results_df = pd.read_csv(results_path)
    _ssid_map = {"Pixel_6490": "Galaxy_hotspot", "Galaxy": "Galaxy_hotspot"}
    results_df["ssid"] = results_df["ssid"].replace(_ssid_map)
    parsed_df["ssid"]  = parsed_df["ssid"].replace(_ssid_map)
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    agg_df     = pd.read_csv(agg_path)     if agg_path.exists()     else pd.DataFrame()
    if not agg_df.empty:
        agg_df["ssid"] = agg_df["ssid"].replace(_ssid_map)

    map_img = load_map(data_root)

    # Create output directory
    out_dir = data_root / "figures"
    out_dir.mkdir(exist_ok=True)

    print(f"\nGenerating figures in {out_dir}/ …")
    fig_map_overview(data_root, out_dir, results_df, map_img)
    fig_error_comparison(out_dir, agg_df)
    fig_interactive_map(out_dir, results_df, parsed_df, map_img)
    fig_summary_table(out_dir, summary_df)
    fig_aggregate_results(data_root, out_dir, agg_df, map_img)
    fig_blind_trials_map(data_root, out_dir, agg_df, map_img)
    fig_zone_strip(out_dir, results_df)

    print("\nAll figures saved.")


if __name__ == "__main__":
    main()
