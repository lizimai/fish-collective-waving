"""
Run wave counts cleaning → writes wave_counts_clean.parquet.
Usage: uv run python scripts/01_cleaning/clean_wave_counts.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cleaning import clean_wave_counts

clean_wave_counts()
