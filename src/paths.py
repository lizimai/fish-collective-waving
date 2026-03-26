from pathlib import Path

# Root of the project (one level up from src/)
ROOT = Path(__file__).resolve().parent.parent

# Raw data — never modify these
RAW = ROOT / "data" / "raw"
RAW_DENSITY = RAW / "Final_Data_density_2023.xlsx"
RAW_WAVE_COUNTS = RAW / "Final_wave_counts_manual_2023.xlsx"
RAW_O2 = RAW / "Final_o2-time-series_2023.csv"
RAW_TURBIDITY = RAW / "Final_turbidity-time-series_2023.xlsx"

# Processed outputs
PROCESSED = ROOT / "data" / "processed"
CLEAN = PROCESSED / "01_cleaning"
MERGED = PROCESSED / "02_merged"

CLEAN_SESSIONS = CLEAN / "sessions.parquet"
CLEAN_DENSITY = CLEAN / "density_clean.parquet"
CLEAN_DENSITY_PER_SESSION = CLEAN / "density_per_session.parquet"
CLEAN_WAVE_COUNTS = CLEAN / "wave_counts_clean.parquet"
CLEAN_O2_TEMP = CLEAN / "o2_temp_clean.parquet"
CLEAN_O2_TEMP_PER_SESSION = CLEAN / "o2_temp_per_session.parquet"
CLEAN_TURBIDITY = CLEAN / "turbidity_clean.parquet"
CLEAN_TURBIDITY_PER_SESSION = CLEAN / "turbidity_per_session.parquet"

MERGED_ALL = MERGED / "wave_counts_density_o2_temp_turbidity_merged.parquet"
