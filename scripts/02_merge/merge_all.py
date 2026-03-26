"""
Run the full merge → writes wave_counts_density_o2_temp_turbidity_merged.parquet.
Requires all cleaning steps to have been run first (scripts/01_cleaning/run_all.py).

Usage: uv run python scripts/02_merge/merge_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.merge import merge_all

merge_all()
