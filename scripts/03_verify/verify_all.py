"""
Verification assertions on all cleaned and merged files.
Run after scripts/01_cleaning/run_all.py and scripts/02_merge/merge_all.py.

Usage: uv run python scripts/03_verify/verify_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from src import paths

PASS = "  ✓"
FAIL = "  ✗"
DATE_MIN = pd.Timestamp("2023-05-14")
DATE_MAX = pd.Timestamp("2023-05-26 23:59:59")

failures = []


def check(condition: bool, message: str):
    if condition:
        print(f"{PASS}  {message}")
    else:
        print(f"{FAIL}  FAIL: {message}")
        failures.append(message)


# ── sessions ──────────────────────────────────────────────────────────────────
print("=" * 60)
print("sessions.parquet")
print("=" * 60)
sessions = pd.read_parquet(paths.CLEAN_SESSIONS)

check(sessions["recid"].nunique() == len(sessions),
      "No duplicate recid values")
check(sessions["session_start"].dropna().between(DATE_MIN, DATE_MAX).all(),
      "All session_start dates within May 14–26 2023")
valid_window = sessions.dropna(subset=["session_start", "session_end"])
check((valid_window["session_start"] < valid_window["session_end"]).all(),
      "session_start < session_end where both non-null")

# ── density_clean ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("density_clean.parquet")
print("=" * 60)
density = pd.read_parquet(paths.CLEAN_DENSITY)

check(density["Done"].dtype == bool,
      "Done column is boolean")
check((density["#_fish_counted"].dropna() >= 0).all(),
      "#_fish_counted has no negative values")
check(density["datetime"].dropna().between(DATE_MIN, DATE_MAX).all(),
      "All datetimes within May 14–26 2023")
tagged = density[density["recid"].notna()]
check(tagged["site"].notna().all(),
      "All recid-tagged rows have a site")

# ── wave_counts_clean ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("wave_counts_clean.parquet")
print("=" * 60)
wave_counts = pd.read_parquet(paths.CLEAN_WAVE_COUNTS)
session_recids = set(sessions["recid"])

check(wave_counts["stimulus_type"].isin({"shot", "visual"}).all(),
      "stimulus_type only contains 'shot' or 'visual'")
check(wave_counts["trial"].isin({1, 2, 3, 4}).all(),
      "trial only contains values 1–4")
check((wave_counts["wave_count"].dropna() >= 0).all(),
      "wave_count has no negative values")
check(wave_counts["recid"].isin(session_recids).all(),
      "All recid values exist in sessions.parquet")

# ── o2_temp_clean ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("o2_temp_clean.parquet")
print("=" * 60)
o2 = pd.read_parquet(paths.CLEAN_O2_TEMP)

check(o2["datetime"].between(DATE_MIN, DATE_MAX).all(),
      "All datetimes within May 14–26 2023")
check((o2["O2_mg_L"].dropna() >= 0).all(),
      "O2_mg_L has no negative values")
check(o2["temp_C"].dropna().between(20, 40).all(),
      "temp_C values within plausible range (20–40°C)")

# ── turbidity_clean ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("turbidity_clean.parquet")
print("=" * 60)
turbidity = pd.read_parquet(paths.CLEAN_TURBIDITY)

check(turbidity["datetime"].between(DATE_MIN, DATE_MAX).all(),
      "All datetimes within May 14–26 2023")
check((turbidity["sample_1"].dropna() >= 0).all(),
      "sample_1 has no negative values")
check((turbidity["sample_2"].dropna() >= 0).all(),
      "sample_2 has no negative values")
check((turbidity["turbidity_NTU"].dropna() >= 0).all(),
      "turbidity_NTU has no negative values")

# ── merged ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("merged file")
print("=" * 60)
merged = pd.read_parquet(paths.MERGED_ALL)

check(len(merged) == len(wave_counts),
      f"Merged row count unchanged ({len(wave_counts)} rows)")
check(merged.duplicated(subset=["recid", "stimulus_type", "trial"]).sum() == 0,
      "No duplicate (recid, stimulus_type, trial) combinations")
check(merged["session_start"].is_monotonic_increasing,
      "Merged table is sorted by session_start")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
if failures:
    print(f"FAILED — {len(failures)} assertion(s) failed:")
    for f in failures:
        print(f"  • {f}")
else:
    print("ALL CHECKS PASSED")
print("=" * 60)
