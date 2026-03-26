# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.20.2",
#     "pyzmq>=27.1.0",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Fish Collective Waving — Data Exploration
    """)
    return


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    import sys
    from src import paths
    import openpyxl
    import pandas as pd

    return mo, openpyxl, paths, pd


@app.cell
def _(mo, paths):
    files = {
        "Density": paths.RAW_DENSITY,
        "Wave counts": paths.RAW_WAVE_COUNTS,
        "O2 / Temperature": paths.RAW_O2,
        "Turbidity": paths.RAW_TURBIDITY,
    }

    lines = ["## Raw file check\n", "| File | Filename | Exists | Size |", "|---|---|---|---|"]
    for name, path in files.items():
        exists = path.exists()
        size = f"{path.stat().st_size / 1024:.1f} KB" if exists else "—"
        tick = "✓" if exists else "✗"
        lines.append(f"| {name} | `{path.name}` | {tick} | {size} |")

    mo.md("\n".join(lines))
    return


@app.cell
def _(openpyxl, paths, pd):
    print("\n" + "=" * 60)
    print("DENSITY FILE — RAW INSPECTION")
    print("=" * 60)

    wb = openpyxl.load_workbook(paths.RAW_DENSITY, data_only=True)
    ws = wb.active

    rows = list(ws.iter_rows(values_only=True))
    density_raw = pd.DataFrame(rows[1:], columns=rows[0])

    print(f"\nShape: {density_raw.shape[0]} rows × {density_raw.shape[1]} columns")

    print(f"\n  {'Column':<35} {'dtype':<10} {'nulls':>6} {'% null':>8}")
    print("  " + "-" * 62)
    for col in density_raw.columns:
        dtype = str(density_raw[col].dtype)
        nulls = density_raw[col].isna().sum()
        pct = nulls / len(density_raw) * 100
        print(f"  {str(col):<35} {dtype:<10} {nulls:>6} {pct:>7.1f}%")

    print("\nFirst 3 rows:")
    print(density_raw.head(3).to_string())

    print("\nNumeric columns — basic stats:")
    print(density_raw.describe().to_string())
    return


if __name__ == "__main__":
    app.run()
