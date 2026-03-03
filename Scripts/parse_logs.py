"""
parse_logs.py — Parse raw iw scan log files from the RogueRover patrol dataset.

Usage:
    python parse_logs.py [data_root]

    data_root: path to the directory containing date folders (default: parent of this script).

Output:
    <data_root>/parsed_rssi.csv
"""

import re
import sys
import pathlib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Patrol point coordinates (1-indexed: file N.log → PATROL_POINTS[N-1])
# Sourced from BFSWifiNavigator.h
# ---------------------------------------------------------------------------
PATROL_POINTS = [
    (-7.926,  0.277),   # 1
    (-5.407,  2.657),   # 2
    (-1.823,  2.002),   # 3
    ( 1.081,  1.520),   # 4
    ( 4.649,  0.868),   # 5
    ( 8.418,  0.147),   # 6
    ( 8.182, -1.985),   # 7
    ( 7.494, -5.982),   # 8
    ( 5.921, -5.736),   # 9
    ( 4.105, -5.534),   # 10
    ( 3.152, -5.311),   # 11
    ( 0.165, -4.908),   # 12
    (-1.971, -4.615),   # 13
    (-4.760, -4.253),   # 14
    (-8.261, -3.331),   # 15
    (10.201, -6.513),   # 16
    (12.428, -6.764),   # 17
    (14.821, -6.936),   # 18
    (15.618, -2.905),   # 19
    (15.958, -0.779),   # 20
    (16.940,  1.677),   # 21
    (19.027,  0.512),   # 22
    (21.591, -0.002),   # 23
    (23.972, -0.248),   # 24
    (26.337, -0.722),   # 25
    (31.145, -1.499),   # 26
    (31.431, -3.348),   # 27
    (32.086, -5.607),   # 28
    (31.131, -9.699),   # 29
    (32.461, -11.045),  # 30
    (32.035, -13.151),  # 31
    (26.520, -15.205),  # 32
    (22.312, -14.472),  # 33
    (18.229, -13.975),  # 34
    (16.1738,-12.876),  # 35
    (16.427, -11.326),  # 36
    (19.273, -7.843),   # 37
    (22.586, -8.329),   # 38
    (25.881, -8.815),   # 39
]

TARGET_DATES = {"15_02_2026", "16_02_2026", "17_02_2026", "19_02_2026"}

# Regex for parsing iw scan output
BSS_HEADER_RE = re.compile(r'^BSS\s+([0-9a-fA-F:]{17})\(', re.MULTILINE)
SIGNAL_RE     = re.compile(r'\bsignal:\s+([-\d.]+)\s+dBm')
SSID_RE       = re.compile(r'\bSSID:\s*(.+)')


def parse_bss_blocks(text: str) -> list[dict]:
    """
    Split a log file into BSS blocks and extract bssid, rssi, ssid per block.
    Returns a list of dicts.
    """
    records = []
    # Split on BSS header lines
    parts = BSS_HEADER_RE.split(text)
    # parts: [pre_text, bssid1, block1, bssid2, block2, ...]
    it = iter(parts)
    next(it)  # skip pre-BSS preamble
    for bssid, block in zip(it, it):
        bssid = bssid.lower().strip()
        signal_m = SIGNAL_RE.search(block)
        ssid_m   = SSID_RE.search(block)
        if signal_m is None or ssid_m is None:
            continue
        rssi = float(signal_m.group(1))
        ssid = ssid_m.group(1).strip()
        records.append({"bssid": bssid, "ssid": ssid, "rssi": rssi})
    return records


def parse_log_file(path: pathlib.Path) -> pd.DataFrame:
    """
    Parse one .log file. A single file may contain multiple scans of the same AP
    (repeated BSS entries). Return one row per BSSID with median RSSI.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return pd.DataFrame()

    records = parse_bss_blocks(text)
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # Aggregate: median RSSI per (bssid, ssid) pair within this file
    agg = (
        df.groupby(["bssid", "ssid"], as_index=False)["rssi"]
        .median()
    )
    return agg


def parse_all(data_root: pathlib.Path) -> pd.DataFrame:
    """
    Walk data_root for the 3 target dates and parse every N.log file.
    """
    all_rows = []

    for date_dir in sorted(data_root.iterdir()):
        if not date_dir.is_dir() or date_dir.name not in TARGET_DATES:
            continue
        date_str = date_dir.name

        # Expect: date_dir / {Morning,Noon,Evening} / <timestamp_dir> / N.log
        for tod_dir in sorted(date_dir.iterdir()):
            if not tod_dir.is_dir():
                continue
            time_of_day = tod_dir.name  # e.g. "Morning", "Noon", "Evening"

            for session_dir in sorted(tod_dir.iterdir()):
                if not session_dir.is_dir():
                    continue
                session = session_dir.name

                for log_file in sorted(session_dir.glob("*.log"),
                                       key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
                    stem = log_file.stem
                    if not stem.isdigit():
                        continue
                    point_num = int(stem)
                    if point_num < 1 or point_num > len(PATROL_POINTS):
                        print(f"  Warning: {log_file} has unexpected point number {point_num}, skipping")
                        continue

                    pt_x, pt_y = PATROL_POINTS[point_num - 1]
                    scan_df = parse_log_file(log_file)
                    if scan_df.empty:
                        continue

                    scan_df["date"]         = date_str
                    scan_df["time_of_day"]  = time_of_day
                    scan_df["session"]      = session
                    scan_df["patrol_point"] = point_num
                    scan_df["pt_x"]         = pt_x
                    scan_df["pt_y"]         = pt_y
                    all_rows.append(scan_df)

    if not all_rows:
        print("No data found! Check that data_root contains the expected date folders.")
        return pd.DataFrame()

    df = pd.concat(all_rows, ignore_index=True)
    df = df[["date", "time_of_day", "session", "patrol_point", "pt_x", "pt_y",
             "ssid", "bssid", "rssi"]]
    return df


def main():
    if len(sys.argv) > 1:
        data_root = pathlib.Path(sys.argv[1])
    else:
        # Default: parent directory of this script
        data_root = pathlib.Path(__file__).resolve().parent.parent

    print(f"Data root: {data_root}")
    if not data_root.exists():
        print(f"ERROR: directory does not exist: {data_root}")
        sys.exit(1)

    print("Parsing log files …")
    df = parse_all(data_root)

    if df.empty:
        print("No records parsed.")
        sys.exit(1)

    out_path = data_root / "parsed_rssi.csv"
    df.to_csv(out_path, index=False)
    print(f"\nDone. {len(df):,} records written to {out_path}")

    # Quick summary
    print(f"\nSummary:")
    print(f"  Dates:        {sorted(df['date'].unique())}")
    print(f"  Sessions:     {df.groupby(['date','time_of_day']).ngroups}")
    print(f"  Patrol pts:   {df['patrol_point'].nunique()} unique")
    print(f"  Unique SSIDs: {df['ssid'].nunique()}")
    print(f"  Unique BSSIDs:{df['bssid'].nunique()}")
    print(f"  RSSI range:   {df['rssi'].min():.1f} to {df['rssi'].max():.1f} dBm")


if __name__ == "__main__":
    main()
