"""
Run turbidity cleaning → writes turbidity_clean.parquet and turbidity_per_session.parquet.
Usage: uv run python scripts/01_cleaning/clean_turbidity.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cleaning import clean_turbidity

clean_turbidity()
