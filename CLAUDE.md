# CLAUDE.md — Fish Collective Waving Project

## Project Overview
Research project on collective waving behavior in sulphur mollies (*Poecilia sulphuraria*) in Mexico.
Collaborator: **David Bierbach** (sent raw data from May 2023 field campaign).
Research question: How do internal group factors (size, density, heterogeneity) and environmental conditions (O2, turbidity, temperature) shape phase transitions in collective waving?

## Environment
- Python managed with **uv** (`uv sync` to install)
- Notebooks use **marimo** — always run from project root:
  ```bash
  uv run marimo edit notebooks/01_data_exploration.py
  ```
- `[tool.marimo.runtime] pythonpath = ["src"]` is set in `pyproject.toml` — no `sys.path` hacks needed in notebooks

## Project Layout
```
fish_collective_waving/
├── pyproject.toml          # uv dependencies + marimo config
├── uv.lock                 # pinned environment (commit this)
├── CLAUDE.md               # this file
├── QUESTIONS.md            # running list of questions for David
├── src/
│   ├── paths.py            # all data path constants — update here when new data arrives
│   └── cleaning.py         # per-file cleaning functions (called from notebook)
├── notebooks/
│   └── 01_data_exploration.py   # main marimo notebook
└── data/
    ├── raw/                # NEVER modify — original files from David
    └── processed/
        ├── 01_cleaning/    # cleaned parquet files per dataset
        └── 02_merged/      # session-level merged dataset
```

## Data Files (May 14–26, 2023)
| File | Rows | Content |
|---|---|---|
| `Final_Data_density_2023.xlsx` | 274 | Fish density: NND, body length, fish count, polarization. Only 103/274 frames fully annotated. |
| `Final_wave_counts_manual_2023.xlsx` | 229 | Wave counts per stimulus (3–4 shots + 3 visual) across 38 recording sessions |
| `Final_o2-time-series_2023.csv` | 417 | O2 (mg/L) + temperature (°C) at 5–15 min intervals. Encoding: Latin-1. |
| `Final_turbidity-time-series_2023.xlsx` | 133 | Turbidity (NTU) in technical duplicate pairs at 6 sites |

All paths are defined in `src/paths.py`.

## Key Data Issues (known)
1. Density data: only 37.6% of frames fully annotated (103/274)
2. Density Excel file has 3 formula columns — read with `data_only=True` via openpyxl
3. Site name inconsistencies across files (e.g. `GuanoTree` vs `Guana Tree`, `SmallBridge` vs `Little Bridge`)
4. Wave count RecID uses two formats: `Recid3_DD_SS` (26 sessions) and `Recid_DD_S` (12 sessions) — needs clarification
5. O2 CSV: Latin-1 encoding, temperature column header has special character `ø`
6. Date formats differ across files
7. Turbidity has two technical replicate columns per row — average them

## Output Format
Parquet preferred (preserves dtypes). Fall back to CSV only for sharing with non-Python collaborators.

## Analysis Plan
Phases (implemented in `notebooks/01_data_exploration.py`):
- **A** — Understand each raw file (read-only inspection)
- **B** — Clean each file (functions in `src/cleaning.py`)
- **C** — Verify cleaned files with assertions before merging
- **D** — Merge to session-level dataset (~38 rows)
- **E** — Basic descriptive stats and exploratory correlations

## Questions for David (see QUESTIONS.md)
Compile gaps discovered during cleaning. Bring to next meeting.
