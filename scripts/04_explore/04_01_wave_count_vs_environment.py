"""
Two plots: wave count vs environmental factors, colour-coded by stimulus type.
  Plot 1 (all_sites): all data pooled, 1 row × 3 env-factor columns.
  Plot 2 (by_site):   one row per site, 3 env-factor columns.
Usage: uv run python scripts/04_explore/04_01_wave_count_vs_environment.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import matplotlib.pyplot as plt
from src import paths

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)

# ── Plot config ───────────────────────────────────────────────────────────────
panels = [
    ("o2_mean",         "O2 (mg/L)"),
    ("temp_mean",       "Temperature (°C)"),
    ("turbidity_mean",  "Turbidity (NTU)"),
]

colors = {"shot": "#E05C2A", "visual": "#2A7FE0"}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
fig.suptitle("Wave count vs environmental factors", fontsize=13, y=1.01)

for ax, (env_col, xlabel) in zip(axes, panels):
    for stype, color in colors.items():
        subset = df[(df["stimulus_type"] == stype) & df[env_col].notna()]
        ax.scatter(
            subset[env_col],
            subset["wave_count"],
            color=color,
            label=stype,
            alpha=0.7,
            edgecolors="white",
            linewidths=0.4,
            s=55,
        )
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(xlabel, fontsize=11, pad=6)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Wave count", fontsize=11)

# Single legend outside the panels
handles = [
    plt.scatter([], [], color=c, label=s, alpha=0.8, s=55)
    for s, c in colors.items()
]
fig.legend(
    handles=handles,
    labels=list(colors.keys()),
    title="Stimulus type",
    loc="upper right",
    bbox_to_anchor=(1.12, 0.95),
    frameon=False,
    fontsize=10,
)

out_dir = paths.ROOT / "figures" / "04_01_wave_count_vs_environment"
out_dir.mkdir(parents=True, exist_ok=True)

plt.tight_layout()
out = out_dir / "all_sites.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ── Plot 2: one row per site ───────────────────────────────────────────────────
all_sites = sorted(df["site"].dropna().unique())
fig2, axes2 = plt.subplots(
    len(all_sites), 3,
    figsize=(13, 3 * len(all_sites)),
    sharex="col", sharey="row",
)
fig2.suptitle("Wave count vs environmental factors — by site", fontsize=13, y=1.01)

for row, site in enumerate(all_sites):
    site_df = df[df["site"] == site]
    for col, (env_col, xlabel) in enumerate(panels):
        ax = axes2[row, col]
        for stype, color in colors.items():
            subset = site_df[(site_df["stimulus_type"] == stype) & site_df[env_col].notna()]
            ax.scatter(
                subset[env_col],
                subset["wave_count"],
                color=color,
                alpha=0.7,
                edgecolors="white",
                linewidths=0.4,
                s=55,
            )
        ax.spines[["top", "right"]].set_visible(False)
        if row == len(all_sites) - 1:
            ax.set_xlabel(xlabel, fontsize=10)
        if col == 0:
            ax.set_ylabel(site.replace("_", " ").title(), fontsize=10)

handles2 = [
    plt.scatter([], [], color=c, label=s, alpha=0.8, s=55)
    for s, c in colors.items()
]
fig2.legend(
    handles=handles2,
    labels=list(colors.keys()),
    title="Stimulus type",
    loc="upper right",
    bbox_to_anchor=(1.12, 1.0),
    frameon=False,
    fontsize=10,
)

plt.tight_layout()
out2 = out_dir / "by_site.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")