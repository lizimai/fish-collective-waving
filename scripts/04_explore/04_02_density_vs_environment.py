"""
3×3 dot plot: fish density metrics (columns) × environmental factors (rows).
Dot colour = wave count. Dot shape = stimulus type (circle=shot, triangle=visual).
Usage: uv run python scripts/04_explore/density_vs_environment.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from src import paths

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)

# ── Axes config ───────────────────────────────────────────────────────────────
density_cols = [
    ("fish_count_mean",  "Fish count (mean)"),
    ("NND_mm_mean",      "NND (mm, mean)"),
    ("polarization_mean","Polarization (mean)"),
]
env_cols = [
    ("o2_mean",        "O2 (mg/L)"),
    ("temp_mean",      "Temperature (°C)"),
    ("turbidity_mean", "Turbidity (NTU)"),
]

markers = {"shot": "o", "visual": "^"}
wave_min = df["wave_count"].dropna().min()
wave_max = df["wave_count"].dropna().max()
norm = mcolors.Normalize(vmin=wave_min, vmax=wave_max)
cmap = plt.cm.YlOrRd

fig, axes = plt.subplots(
    len(env_cols), len(density_cols),
    figsize=(13, 11),
    sharex="col", sharey="row",
)
fig.suptitle(
    "Fish density × environment — coloured by wave count",
    fontsize=13, y=1.01,
)

for row, (env_col, ylabel) in enumerate(env_cols):
    for col, (den_col, xlabel) in enumerate(density_cols):
        ax = axes[row, col]

        for stype, marker in markers.items():
            subset = df[
                (df["stimulus_type"] == stype) &
                df[env_col].notna() &
                df[den_col].notna() &
                df["wave_count"].notna()
            ]
            sc = ax.scatter(
                subset[den_col],
                subset[env_col],
                c=subset["wave_count"],
                cmap=cmap,
                norm=norm,
                marker=marker,
                s=60,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.4,
            )

        ax.spines[["top", "right"]].set_visible(False)

        if row == len(env_cols) - 1:
            ax.set_xlabel(xlabel, fontsize=10)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=10)

# ── Shared colourbar ──────────────────────────────────────────────────────────
cbar_ax = fig.add_axes([1.01, 0.15, 0.02, 0.7])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("Wave count", fontsize=10)

# ── Stimulus type legend ──────────────────────────────────────────────────────
legend_handles = [
    plt.scatter([], [], marker=m, color="grey", s=55, label=s)
    for s, m in markers.items()
]
fig.legend(
    handles=legend_handles,
    title="Stimulus type",
    loc="upper right",
    bbox_to_anchor=(1.14, 1.0),
    frameon=False,
    fontsize=10,
)

plt.tight_layout()
out = paths.ROOT / "figures" / "04_02_density_vs_environment.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
