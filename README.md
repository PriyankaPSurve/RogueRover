# RogueRover: Rogue WiFi Access Point Detection & Localization

A research project for autonomously detecting and localizing unauthorized (rogue) WiFi access points using RSSI measurements collected by a Unitree Go2 robot on patrol.

---

## Overview

RogueRover deploys a mobile robot to patrol a venue along 39 fixed waypoints, collecting WiFi scan data (`iw scan`) at each stop. RSSI measurements from multiple patrol sessions are fed into four localization algorithms to estimate the physical position of each rogue access point. A separate **blind detection** mode can identify rogue hotspots with no prior knowledge of SSIDs, using only MAC vendor analysis and SSID heuristics.

**Experiments were conducted:** February 15–22, 2026
**Platform:** Unitree Go2 quadruped robot
**Map resolution:** 0.05 m/pixel (ROS occupancy grid)

---

## Project Structure

```
RogueRover/
├── Scripts/
│   ├── parse_logs.py              # Parse raw iw-scan logs → parsed_rssi.csv
│   ├── rogue_localizer.py         # Main localization: 4 RSSI-based algorithms
│   ├── blind_hotspot_detector.py  # Blind rogue AP detection (no prior SSID list)
│   ├── robustness_studies.py      # Waypoint downsampling robustness analysis
│   ├── visualize_results.py       # Generate all figures (maps, CDFs, tables)
│   ├── zone_strip_blind.py        # Zone-strip plots for blind trial results
│   └── plot_downsampling_single.py
├── 15_02_2026/ … 19_02_2026/      # Raw iw-scan logs per date/time-of-day/session
├── Blind Trials/                  # Blind detection experiment (22 Feb 2026)
├── figures/                       # Output visualizations (PNG, PDF, HTML)
├── map.pgm                        # Occupancy grid map of the venue
├── map.yaml                       # ROS map metadata (resolution, origin)
├── parsed_rssi.csv                # Parsed RSSI measurements (~1.1 MB)
├── results.csv                    # Per-session localization results
├── results_aggregate.csv          # Aggregate statistics
├── summary.csv                    # Algorithm comparison summary
├── device_summary.csv             # Per-device performance summary
├── downsampling_study.csv         # Robustness study data (~2 MB)
└── downsampling_summary.csv       # Downsampling aggregate results
```

---

## Rogue Access Points

Seven rogue APs were placed across three environment types:

| SSID | Environment | True Position (x, y) |
|---|---|---|
| Galaxy F62e1f3 | Open space | (31.9, −12.8) |
| Laptop-123456 | Open space | (31.7, −11.3) |
| Galaxy / Pixel_6490 | Drywall | (26.2, −9.77) |
| unitree-laptop | Drywall | (16.9, −9.84) |
| Galaxy_1395 | Glass | (5.66, 0.1) |
| Laptop-181938 | Glass | (1.52, 0.01) |

---

## Localization Algorithms

Four RSSI-based localization algorithms are implemented in [Scripts/rogue_localizer.py](Scripts/rogue_localizer.py):

| Algorithm | Description |
|---|---|
| **WCL** | Weighted Centroid Localization — RSSI-weighted average of patrol point coordinates |
| **ExpWCL** | Exponential-weighted variant — more aggressively penalizes weak-signal points |
| **LS+Huber** | Least Squares with Huber loss — fits a log-distance path-loss model robustly |
| **Ensemble** | Consensus clustering of the three estimates above |

### Results Summary (62 sessions across 5 dates)

| Algorithm | Mean Error | Median Error | % Under 1 m | % Under 2 m |
|---|---|---|---|---|
| ExpWCL | **2.71 m** | 1.62 m | **32.3%** | 61.3% |
| Ensemble | 2.67 m | 1.77 m | 27.4% | 59.7% |
| WCL | 2.75 m | 1.95 m | 21.0% | 53.2% |
| LS+Huber | 3.99 m | 3.41 m | 19.4% | 33.9% |

WCL is the most robust single algorithm across all environment types. ExpWCL achieves the best overall mean error and the highest rate of sub-1 m detections.

---

## Blind Detection

[Scripts/blind_hotspot_detector.py](Scripts/blind_hotspot_detector.py) performs rogue AP detection **without any prior SSID blacklist**, using three signals:

1. **MAC vendor (OUI) lookup** — mobile-device manufacturers are flagged as suspicious
2. **Locally-administered MAC bit** — randomized/privacy MACs are automatically flagged
3. **SSID pattern scoring** — hotspot-like SSIDs score higher; known infrastructure SSIDs score lower

The blind trial was conducted on February 22, 2026. Results are in [Blind Trials/blind_detection_results.csv](Blind%20Trials/blind_detection_results.csv).

---

## Usage

### 1. Parse raw logs

```bash
python Scripts/parse_logs.py
```
Reads all `*.log` files from the date folders and outputs `parsed_rssi.csv`.

### 2. Run localization

```bash
python Scripts/rogue_localizer.py
```
Outputs `results.csv` and `summary.csv`.

### 3. Run blind detection

```bash
python Scripts/blind_hotspot_detector.py "Blind Trials"
```
Outputs `Blind Trials/blind_detection_results.csv` and `blind_detection_scored_aps.csv`.

### 4. Robustness study (waypoint downsampling)

```bash
python Scripts/robustness_studies.py
```
Outputs `downsampling_study.csv` and `downsampling_summary.csv`.

### 5. Generate all figures

```bash
python Scripts/visualize_results.py
```
Writes PNG, PDF, and interactive HTML figures to the `figures/` directory.

---

## Dependencies

Python 3 with the following packages:

```
numpy
pandas
scipy
matplotlib
plotly
Pillow
requests
```

Install with:
```bash
pip install numpy pandas scipy matplotlib plotly Pillow requests
```

---

## Map

The venue map ([map.pgm](map.pgm)) is a ROS occupancy grid with:
- **Resolution:** 0.05 m/pixel
- **Origin:** (−23.6, −18.3, 0)
- **Format:** Trinary PGM (free / occupied / unknown)

The robot patrol covers an area of approximately 45 m × 20 m.

---

## Data Collection Timeline

| Date | Sessions | Notes |
|---|---|---|
| 15 Feb 2026 | Morning, Noon, Evening | Baseline sessions |
| 16 Feb 2026 | Morning, Noon, Evening | Repeat sessions |
| 17 Feb 2026 | Noon | Single mid-day session |
| 19 Feb 2026 | Morning, Morning2, Noon, Evening | Extended day |
| 22 Feb 2026 | Evening | **Blind trial** — no prior AP knowledge |
