"""
Cleaning functions for fish collective waving data.
Each function reads a raw file, cleans it, and writes parquet output(s).

All outputs share:
  - datetime column in YYYY-MM-DD HH:MM:SS format
  - recid column as join key (normalized lowercase: recid3_DD_SS)
"""

import re
import pandas as pd
import openpyxl

from src import paths

# ── Canonical site name mapping ───────────────────────────────────────────────

SITE_MAP = {
    "cowboyhills": "cowboy_hills",
    "guanotree":   "guano_tree",
    "smallinlet":  "small_inlet",
    "smallbridge": "small_bridge",
    "bigbridge":   "big_bridge",
}


def _normalize_site(raw_name: str) -> str:
    """Lowercase + strip + remove spaces → lookup in SITE_MAP."""
    key = str(raw_name).lower().strip().replace(" ", "")
    return SITE_MAP.get(key, raw_name)


def _extract_recid(json_file_name) -> str | None:
    """
    Extract and normalize recid from a Json_file_name path string.

    Example input (Windows backslash path):
      Data\_frames_1405_cowboyhills\recid3-14-01d_mp4\rectified_auto_resolution\00006010.jpg
      Data\_frames_2605_cowboyhills\recid3-26-07d_calib_mp4\...\00006863.jpg

    Steps:
      1. Split on backslash → find part containing '_mp4'
      2. Strip '_calib_mp4' or '_mp4' suffix
      3. Strip trailing 'd' (marks density recording)
      4. Lowercase
      5. Replace '-' with '_'

    Returns None if value is null or no '_mp4' part found.
    """
    if pd.isna(json_file_name):
        return None
    parts = str(json_file_name).split("\\")
    mp4_parts = [p for p in parts if "_mp4" in p]
    if not mp4_parts:
        return None
    raw = mp4_parts[0]
    raw = re.sub(r"_calib_mp4$", "", raw)
    raw = re.sub(r"_mp4$", "", raw)
    raw = re.sub(r"d$", "", raw)
    return raw.lower().replace("-", "_")


# ── clean_density ─────────────────────────────────────────────────────────────

def clean_density():
    """
    Clean density file → two parquet outputs.

    Output A: data/processed/01_cleaning/density_clean.parquet
      All 274 rows, all original columns kept, with added columns:
        datetime, recid, site

    Output B: data/processed/01_cleaning/sessions.parquet
      One row per recid (only rows with non-null recid).
      Columns: recid, date, site, session_number,
               session_start, session_end, session_duration_min
    """
    # ── Load ─────────────────────────────────────────────────────────────────
    wb = openpyxl.load_workbook(paths.RAW_DENSITY, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=rows[0])

    # ── Step 1: parse datetime ────────────────────────────────────────────────
    # Day comes from openpyxl as a Python date object (or string); Daytime as string "HH:MM:SS"
    def _parse_datetime(day, daytime):
        import datetime as dt
        if pd.isna(day) or daytime is None:
            return pd.NaT
        # Day is 'DD.MM.YY' (May 14) or 'DD.MM.YYYY' (all other dates); Daytime is datetime.time
        raw = str(day).strip()
        date = pd.to_datetime(raw, format="%d.%m.%y", errors="coerce")
        if pd.isna(date):
            date = pd.to_datetime(raw, format="%d.%m.%Y", errors="coerce")
        if pd.isna(date):
            return pd.NaT
        if isinstance(daytime, dt.time):
            return dt.datetime.combine(date.date(), daytime)
        return pd.NaT

    df["datetime"] = [_parse_datetime(d, t) for d, t in zip(df["Day"], df["Daytime"])]

    # ── Step 2: extract recid ─────────────────────────────────────────────────
    df["recid"] = df["Json_file_name"].map(_extract_recid)

    # ── Step 3: standardize site ──────────────────────────────────────────────
    df["site"] = df["Site_name"].map(_normalize_site)

    # ── Step 4a: coerce Done to boolean ──────────────────────────────────────
    df["Done"] = df["Done"].fillna(0).astype(bool)

    # ── Step 4b: coerce formula columns to numeric ────────────────────────────
    formula_cols = ["meanNND_mm", "MeanBL_mm [SL]", "meanNND_inBL"]
    for col in formula_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Step 5: recalculated metric columns ───────────────────────────────────
    # TODO: add NND_mm_calc, BL_mm_calc, NND_inBL_calc once pixel-to-mm
    # conversion factors are confirmed with David.

    # ── Output A: density_clean ───────────────────────────────────────────────
    paths.CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.CLEAN_DENSITY, index=False)
    print(f"density_clean.parquet written — {len(df)} rows × {len(df.columns)} columns")

    # ── Output B: sessions ────────────────────────────────────────────────────
    df_with_recid = df[df["recid"].notna()].copy()

    sessions = (
        df_with_recid.groupby("recid", sort=False)
        .agg(
            date=("datetime", lambda x: x.min().date()),
            site=("site", "first"),
            session_number=("Session_number", "first"),
            session_start=("datetime", "min"),
            session_end=("datetime", "max"),
        )
        .reset_index()
    )
    # ── Temporary fix: use next session's start on the same date as session_end
    # for ALL sessions, for consistency across dates.
    # ⚠️ TEMPORARY — per-frame timestamps exist only for May 14 (other dates repeat
    # the same Daytime across all frames). Applied uniformly until David provides
    # actual session end times. Last session of each day has no next session → NaT.
    sessions = sessions.sort_values(["date", "session_start"]).reset_index(drop=True)
    for idx in sessions.index:
        same_date = sessions["date"] == sessions.loc[idx, "date"]
        later = sessions[same_date & (sessions["session_start"] > sessions.loc[idx, "session_start"])]
        sessions.loc[idx, "session_end"] = later["session_start"].iloc[0] if not later.empty else pd.NaT

    sessions["session_duration_min"] = (
        (sessions["session_end"] - sessions["session_start"])
        .dt.total_seconds()
        / 60
    )

    paths.CLEAN.mkdir(parents=True, exist_ok=True)
    sessions.to_parquet(paths.CLEAN_SESSIONS, index=False)
    print(f"sessions.parquet written — {len(sessions)} sessions")
    print(sessions[["recid", "date", "site", "session_start", "session_end", "session_duration_min"]].to_string())

    # ── Output C: density_per_session ─────────────────────────────────────────
    per_session = (
        df_with_recid.groupby("recid")
        .agg(
            n_frames=("#_fish_counted",          "count"),
            n_frames_done=("Done",               "sum"),
            fish_count_mean=("#_fish_counted",   "mean"),
            fish_count_std=("#_fish_counted",    "std"),
            NND_mm_mean=("meanNND_mm",           "mean"),
            NND_mm_std=("meanNND_mm",            "std"),
            BL_mm_mean=("MeanBL_mm [SL]",        "mean"),
            NND_inBL_mean=("meanNND_inBL",       "mean"),
            neighbors_2BL_mean=("#Neighbors_per_2_BL", "mean"),
            neighbors_4BL_mean=("#Neighbors_per_4_BL", "mean"),
            polarization_mean=("meanPolarization_total", "mean"),
            polarization_std=("meanPolarization_total",  "std"),
        )
        .reset_index()
    )
    per_session.to_parquet(paths.CLEAN_DENSITY_PER_SESSION, index=False)
    print(f"\ndensity_per_session.parquet written — {len(per_session)} sessions")
    print(per_session.to_string())

    return df, sessions, per_session


# ── clean_o2_temp ─────────────────────────────────────────────────────────────

def clean_o2_temp():
    """
    Clean O2 / temperature time series → two parquet outputs.

    Output A: data/processed/01_cleaning/o2_temp_clean.parquet
      All rows: datetime, O2_mg_L, temp_C, recid (NaN if outside all session windows)

    Output B: data/processed/01_cleaning/o2_temp_per_session.parquet
      One row per recid with summary stats for both O2 and temperature.
    """
    # ── Load ─────────────────────────────────────────────────────────────────
    df = pd.read_csv(paths.RAW_O2, encoding="latin-1", sep=";")

    # ── Step 1: parse datetime ────────────────────────────────────────────────
    # 'date' is inconsistent: May 14 has 'DD.MM.YYYY HH:MM', other days 'DD.MM.YYYY'
    # 'daytime' has the time for all rows as 'HH:MM:SS'
    # Solution: strip to date-only from 'date', take time from 'daytime', combine
    date_only = df["date"].str[:10]  # 'DD.MM.YYYY' for all rows
    time_only = df["daytime"].str[:5]  # 'HH:MM' for all rows
    df["datetime"] = pd.to_datetime(
        date_only + " " + time_only, format="%d.%m.%Y %H:%M", errors="coerce"
    )
    df = df.drop(columns=["date", "daytime"])

    # ── Step 2: rename and reorder ────────────────────────────────────────────
    df = df.rename(columns={"O2 [mg/L]": "O2_mg_L", "T [øC]": "temp_C"})
    df = df[["datetime", "O2_mg_L", "temp_C"]]

    # ── Step 3: tag recid via session time window lookup ──────────────────────
    # Requires sessions.parquet — run clean_density() first
    sessions = pd.read_parquet(paths.CLEAN_SESSIONS)
    sessions_with_window = sessions[sessions["session_end"].notna()].copy()

    def _lookup_recid(dt):
        if pd.isna(dt):
            return None
        match = sessions_with_window[
            (sessions_with_window["session_start"] <= dt) &
            (sessions_with_window["session_end"]   >  dt)
        ]
        return match["recid"].iloc[0] if not match.empty else None

    df["recid"] = df["datetime"].map(_lookup_recid)

    # ── Step 4: add site via recid lookup ─────────────────────────────────────
    df = df.merge(sessions[["recid", "site"]], on="recid", how="left")

    # ── Output A: o2_temp_clean ───────────────────────────────────────────────
    paths.CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.CLEAN_O2_TEMP, index=False)
    matched = df["recid"].notna().sum()
    print(f"o2_temp_clean.parquet written — {len(df)} rows, {matched} matched to a session, {len(df)-matched} unmatched")

    # ── Output B: o2_temp_per_session ─────────────────────────────────────────
    per_session = (
        df[df["recid"].notna()]
        .groupby("recid")
        .agg(
            o2_mean=("O2_mg_L",  "mean"),
            o2_min=("O2_mg_L",   "min"),
            o2_max=("O2_mg_L",   "max"),
            o2_std=("O2_mg_L",   "std"),
            temp_mean=("temp_C", "mean"),
            temp_min=("temp_C",  "min"),
            temp_max=("temp_C",  "max"),
            temp_std=("temp_C",  "std"),
            n_o2_readings=("O2_mg_L", "count"),
        )
        .reset_index()
    )
    per_session.to_parquet(paths.CLEAN_O2_TEMP_PER_SESSION, index=False)
    print(f"o2_temp_per_session.parquet written — {len(per_session)} sessions")
    print(per_session.to_string())

    return df, per_session


# ── clean_turbidity ───────────────────────────────────────────────────────────

# Provisional location → canonical site mapping
# ⚠️ 'little_bridge' and 'big_bridge_downstream' unconfirmed — ask David
TURBIDITY_SITE_MAP = {
    "Cowboy Hills":          "cowboy_hills",
    "Guana Tree":            "guano_tree",
    "Small Inlet":           "small_inlet",
    "Big Bridge":            "big_bridge",
    "Little Bridge":         "little_bridge",         # ⚠️ may be small_bridge in density
    "Big Bridge Downstream": "big_bridge_downstream",  # ⚠️ no match in density
}

_TURBIDITY_COMMENT_TRANSLATIONS = {
    "Messung wiederholt":          "measurement repeated",
    "Probe sehr trüb":             "sample very turbid",
    "kein zweites Sample möglich": "no second sample possible",
}


def clean_turbidity():
    """
    Clean turbidity time series → two parquet outputs.

    Output A: data/processed/01_cleaning/turbidity_clean.parquet
      All rows: datetime, location, site, sample_1, sample_2, turbidity_NTU, recid, comments

    Output B: data/processed/01_cleaning/turbidity_per_session.parquet
      One row per recid: turbidity_mean, turbidity_min, turbidity_max, turbidity_std, n_readings
    """
    # ── Load ─────────────────────────────────────────────────────────────────
    wb = openpyxl.load_workbook(paths.RAW_TURBIDITY, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=rows[0])

    # ── Step 1: fix column names ──────────────────────────────────────────────
    df.columns = [str(c).strip() for c in df.columns]
    comments_col = [c for c in df.columns if c.startswith("comments")][0]
    df = df.rename(columns={
        "sample 1": "sample_1",
        "sample 2": "sample_2",
        comments_col: "comments",
    })

    # ── Step 2: parse datetime ────────────────────────────────────────────────
    # 'date' is 'DD.M.YY' string; 'time' is datetime.time object
    import datetime as dt
    def _parse_dt(date_str, time_obj):
        if pd.isna(date_str) or time_obj is None:
            return pd.NaT
        date = pd.to_datetime(str(date_str).strip().replace(" ", ""), format="%d.%m.%y", errors="coerce")
        if pd.isna(date) or not isinstance(time_obj, dt.time):
            return pd.NaT
        return dt.datetime.combine(date.date(), time_obj)

    df["datetime"] = [_parse_dt(d, t) for d, t in zip(df["date"], df["time"])]
    df = df.drop(columns=["date", "time"])

    # ── Step 3: add turbidity_NTU = mean of two technical replicates ──────────
    df["sample_1"] = pd.to_numeric(df["sample_1"], errors="coerce")
    df["sample_2"] = pd.to_numeric(df["sample_2"], errors="coerce")
    df["turbidity_NTU"] = df[["sample_1", "sample_2"]].mean(axis=1, skipna=True)

    # ── Step 4: standardize site ──────────────────────────────────────────────
    df["site"] = df["location"].map(TURBIDITY_SITE_MAP)

    # ── Step 5: translate comments ────────────────────────────────────────────
    df["comments"] = df["comments"].map(
        lambda v: _TURBIDITY_COMMENT_TRANSLATIONS.get(str(v).strip(), v) if pd.notna(v) else v
    )

    # ── Step 6: tag recid via site + time window lookup ───────────────────────
    sessions = pd.read_parquet(paths.CLEAN_SESSIONS)
    sessions_with_window = sessions[sessions["session_end"].notna()].copy()

    def _lookup_recid(dt_val):
        if pd.isna(dt_val):
            return None
        match = sessions_with_window[
            (sessions_with_window["session_start"] <= dt_val) &
            (sessions_with_window["session_end"]   >  dt_val)
        ]
        return match["recid"].iloc[0] if not match.empty else None

    df["recid"] = df["datetime"].map(_lookup_recid)

    # ── Reorder columns (location dropped — recid carries site info) ──────────
    df = df[["datetime", "site", "sample_1", "sample_2", "turbidity_NTU", "recid", "comments"]]

    # ── Output A: turbidity_clean ─────────────────────────────────────────────
    paths.CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.CLEAN_TURBIDITY, index=False)
    matched = df["recid"].notna().sum()
    print(f"turbidity_clean.parquet written — {len(df)} rows, {matched} matched to a session, {len(df)-matched} unmatched")

    # ── Output B: turbidity_per_session ───────────────────────────────────────
    per_session = (
        df[df["recid"].notna()]
        .groupby("recid")
        .agg(
            turbidity_mean=("turbidity_NTU", "mean"),
            turbidity_min=("turbidity_NTU",  "min"),
            turbidity_max=("turbidity_NTU",  "max"),
            turbidity_std=("turbidity_NTU",  "std"),
            n_turbidity_readings=("turbidity_NTU", "count"),
        )
        .reset_index()
    )
    per_session.to_parquet(paths.CLEAN_TURBIDITY_PER_SESSION, index=False)
    print(f"turbidity_per_session.parquet written — {len(per_session)} sessions")
    print(per_session.to_string())

    return df, per_session


# ── clean_wave_counts ─────────────────────────────────────────────────────────

# German comments translated to English
_COMMENT_TRANSLATIONS = {
    "stürzt ab, wenn man draufklickt": "software crashes when clicked",
    "war für fast 4 min. oben":        "was at the surface for almost 4 min",
    "overflight nach 1 min oben":      "overflight after 1 min above",
    "Overflight nach 23 sec":          "overflight after 23 sec",
    "3 min. oben":                     "3 min above",
}


def _normalize_recid_wave(raw) -> str | None:
    """
    Normalize Recording_Session_RecID to lowercase recid3_DD_SS or recid_DD_S.

    Handles:
      'Recid3_14_01'   → 'recid3_14_01'
      'Recid3_ 17_02'  → 'recid3_17_02'  (extra space stripped)
      'Recid_25_1'     → 'recid_25_1'    (no '3' prefix — keep as-is, ask David)
      'recid_25_4'     → 'recid_25_4'    (already lowercase)
    """
    if pd.isna(raw):
        return None
    normalized = str(raw).strip().lower().replace(" ", "").replace("-", "_")
    # strip trailing 'd' only if it follows digits (density suffix)
    normalized = re.sub(r"(\d)d$", r"\1", normalized)
    # fix missing '3' in prefix: 'recid_' → 'recid3_' (data entry error)
    if normalized.startswith("recid_"):
        normalized = "recid3_" + normalized[len("recid_"):]
    # zero-pad single-digit session number: recid3_25_1 → recid3_25_01
    normalized = re.sub(r"_(\d)$", r"_0\1", normalized)
    return normalized


def _parse_stimulus(value: str) -> tuple[str, int]:
    """
    Parse stimulus value into (stimulus_type, trial).

    'Shot 1' → ('shot', 1)
    'shot2'  → ('shot', 2)
    'Vis 1'  → ('visual', 1)
    'vis3'   → ('visual', 3)
    """
    v = str(value).strip().lower().replace(" ", "")
    if v.startswith("shot"):
        stype = "shot"
        trial = int(re.search(r"\d+", v).group())
    elif v.startswith("vis"):
        stype = "visual"
        trial = int(re.search(r"\d+", v).group())
    else:
        raise ValueError(f"Unknown stimulus value: {value!r}")
    return stype, trial


def clean_wave_counts():
    """
    Clean wave counts file → wave_counts_clean.parquet.

    One row per session (wide format).
    Columns: recid, shot_1..shot_4, vis_1..vis_3,
             mean_shot_waves, mean_vis_waves, n_shot_reps, n_vis_reps, comments
    """
    # ── Load ─────────────────────────────────────────────────────────────────
    wb = openpyxl.load_workbook(paths.RAW_WAVE_COUNTS, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=rows[0])

    stim_col = [c for c in df.columns if "stimulus_type" in str(c)][0]
    wave_col = "#_waves_caused_by_stimulus"

    # ── Step 1: normalize recid ───────────────────────────────────────────────
    df["recid"] = df["Recording_Session_RecID"].map(_normalize_recid_wave)

    # ── Step 2: parse stimulus into type + trial (two new columns) ───────────
    parsed = df[stim_col].map(_parse_stimulus)
    df["stimulus_type"] = parsed.map(lambda x: x[0])
    df["trial"]         = parsed.map(lambda x: x[1])

    # ── Step 3: translate comments ────────────────────────────────────────────
    df["comments"] = df["comments"].map(
        lambda v: _COMMENT_TRANSLATIONS.get(str(v).strip(), v) if pd.notna(v) else v
    )

    # ── Step 4: rename, drop originals, reorder ───────────────────────────────
    df = df.rename(columns={wave_col: "wave_count"})
    df = df.drop(columns=["Recording_Session_RecID", stim_col])
    df = df[["recid", "stimulus_type", "trial", "wave_count", "comments"]]
    df["wave_count"] = df["wave_count"].astype("Int64")  # nullable int to preserve NaN

    # ── Save ──────────────────────────────────────────────────────────────────
    paths.CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.CLEAN_WAVE_COUNTS, index=False)
    print(f"wave_counts_clean.parquet written — {len(df)} rows × {len(df.columns)} columns")
    print(df.to_string())

    return df
