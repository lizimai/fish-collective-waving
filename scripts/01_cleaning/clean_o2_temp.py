"""
Run O2 / temperature cleaning → writes o2_temp_clean.parquet and o2_temp_per_session.parquet.
Usage: uv run python scripts/01_cleaning/clean_o2_temp.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cleaning import clean_o2_temp

clean_o2_temp()
