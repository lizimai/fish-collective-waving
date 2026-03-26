"""
Run all cleaning steps in order.
clean_density must run first — it produces sessions.parquet used by o2_temp and turbidity.

Usage: uv run python scripts/01_cleaning/run_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cleaning import clean_density, clean_wave_counts, clean_o2_temp, clean_turbidity

print("=" * 60)
print("STEP 1 — Density + Sessions")
print("=" * 60)
clean_density()

print("\n" + "=" * 60)
print("STEP 2 — Wave counts")
print("=" * 60)
clean_wave_counts()

print("\n" + "=" * 60)
print("STEP 3 — O2 / Temperature")
print("=" * 60)
clean_o2_temp()

print("\n" + "=" * 60)
print("STEP 4 — Turbidity")
print("=" * 60)
clean_turbidity()

print("\n" + "=" * 60)
print("ALL DONE")
print("=" * 60)
