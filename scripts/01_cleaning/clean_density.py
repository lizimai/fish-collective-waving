"""
Run density cleaning → writes density_clean.parquet and sessions.parquet.
Usage: uv run python scripts/01_cleaning/clean_density.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cleaning import clean_density

clean_density()
