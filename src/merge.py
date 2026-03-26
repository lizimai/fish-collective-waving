"""
Merge all cleaned tables into a single analysis dataset.

Spine: wave_counts_clean.parquet (one row per stimulus trial)
Joins: sessions, density_per_session, o2_temp_per_session, turbidity_per_session

Output: data/processed/02_merged/wave_counts_density_o2_temp_turbidity_merged.parquet
"""

import pandas as pd
from src import paths


def merge_all():
    # ── Load cleaned tables ───────────────────────────────────────────────────
    wave_counts   = pd.read_parquet(paths.CLEAN_WAVE_COUNTS)
    sessions      = pd.read_parquet(paths.CLEAN_SESSIONS)
    density       = pd.read_parquet(paths.CLEAN_DENSITY_PER_SESSION)
    o2_temp       = pd.read_parquet(paths.CLEAN_O2_TEMP_PER_SESSION)
    turbidity     = pd.read_parquet(paths.CLEAN_TURBIDITY_PER_SESSION)

    print(f"Spine (wave counts): {len(wave_counts)} rows")

    # ── Join sessions ─────────────────────────────────────────────────────────
    merged = wave_counts.merge(
        sessions[["recid", "date", "site", "session_start", "session_end", "session_duration_min"]],
        on="recid", how="left"
    )
    _report_coverage(merged, ["date", "site"], "sessions")

    # ── Join density per session ──────────────────────────────────────────────
    merged = merged.merge(density, on="recid", how="left")
    _report_coverage(merged, ["fish_count_mean", "polarization_mean"], "density_per_session")

    # ── Join O2 / temperature per session ─────────────────────────────────────
    merged = merged.merge(o2_temp, on="recid", how="left")
    _report_coverage(merged, ["o2_mean", "temp_mean"], "o2_temp_per_session")

    # ── Join turbidity per session ────────────────────────────────────────────
    merged = merged.merge(turbidity, on="recid", how="left")
    _report_coverage(merged, ["turbidity_mean"], "turbidity_per_session")

    # ── Sort by session_start, then stimulus_type and trial within session ─────
    merged = merged.sort_values(
        ["session_start", "stimulus_type", "trial"], na_position="last"
    ).reset_index(drop=True)

    # ── Save ──────────────────────────────────────────────────────────────────
    paths.MERGED.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(paths.MERGED_ALL, index=False)
    print(f"\nMerged dataset written — {len(merged)} rows × {len(merged.columns)} columns")
    print(f"Output: {paths.MERGED_ALL}")

    return merged


def _report_coverage(df, check_cols, table_name):
    for col in check_cols:
        n_null = df[col].isna().sum()
        pct = n_null / len(df) * 100
        print(f"  [{table_name}] {col}: {len(df) - n_null}/{len(df)} matched ({pct:.0f}% missing)")
