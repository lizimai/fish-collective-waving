"""
Four plots: fish density metrics vs environmental factors and vs wave count.
  Plot 1 (by_wave_count):                   density × env, colour = wave count.
  Plot 2 (by_site):                         density × env, colour = site.
  Plot 3 (wave_count_vs_density_all_sites): wave count vs density, colour = stimulus type.
  Plot 4 (wave_count_vs_density_by_site):   same, one row per site.
Usage: uv run python scripts/04_explore/04_02_density_vs_environment.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
from src import paths

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)

out_dir = paths.ROOT / "figures" / "04_02_density_vs_environment"
out_dir.mkdir(parents=True, exist_ok=True)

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

# ── Plot 1: colour = wave count ───────────────────────────────────────────────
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
            ax.scatter(
                subset[den_col], subset[env_col],
                c=subset["wave_count"], cmap=cmap, norm=norm,
                marker=marker, s=60, alpha=0.85,
                edgecolors="white", linewidths=0.4,
            )
        ax.spines[["top", "right"]].set_visible(False)
        if row == len(env_cols) - 1:
            ax.set_xlabel(xlabel, fontsize=10)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=10)

cbar_ax = fig.add_axes([1.01, 0.15, 0.02, 0.7])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("Wave count", fontsize=10)

legend_handles = [
    plt.scatter([], [], marker=m, color="grey", s=55, label=s)
    for s, m in markers.items()
]
fig.legend(handles=legend_handles, title="Stimulus type",
           loc="upper right", bbox_to_anchor=(1.14, 1.0),
           frameon=False, fontsize=10)

plt.tight_layout()
out = out_dir / "by_wave_count.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ── Plot 2: colour = site ─────────────────────────────────────────────────────
site_colors = {
    "cowboy_hills": "#E05C2A",
    "guano_tree":   "#2A7FE0",
    "small_inlet":  "#2AAE5C",
    "small_bridge": "#9B59B6",
    "big_bridge":   "#F0A500",
}

fig2, axes2 = plt.subplots(
    len(env_cols), len(density_cols),
    figsize=(13, 11),
    sharex="col", sharey="row",
)
fig2.suptitle(
    "Fish density × environment — coloured by site",
    fontsize=13, y=1.01,
)

for row, (env_col, ylabel) in enumerate(env_cols):
    for col, (den_col, xlabel) in enumerate(density_cols):
        ax = axes2[row, col]
        for site, color in site_colors.items():
            for stype, marker in markers.items():
                subset = df[
                    (df["site"] == site) &
                    (df["stimulus_type"] == stype) &
                    df[env_col].notna() &
                    df[den_col].notna()
                ]
                ax.scatter(
                    subset[den_col], subset[env_col],
                    color=color, marker=marker,
                    s=60, alpha=0.85,
                    edgecolors="white", linewidths=0.4,
                )
        ax.spines[["top", "right"]].set_visible(False)
        if row == len(env_cols) - 1:
            ax.set_xlabel(xlabel, fontsize=10)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=10)

site_handles = [
    mlines.Line2D([], [], color=c, marker="o", linestyle="None",
                  markersize=7, label=s.replace("_", " ").title())
    for s, c in site_colors.items()
]
stim_handles = [
    mlines.Line2D([], [], color="grey", marker=m, linestyle="None",
                  markersize=7, label=s)
    for s, m in markers.items()
]
fig2.legend(handles=site_handles + stim_handles,
            title="Site / Stimulus type",
            loc="upper right", bbox_to_anchor=(1.18, 1.0),
            frameon=False, fontsize=10)

plt.tight_layout()
out2 = out_dir / "by_site.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")

# ── Plot 3: wave count vs density — all sites pooled ─────────────────────────
stim_colors = {"shot": "#E05C2A", "visual": "#2A7FE0"}

fig3, axes3 = plt.subplots(1, len(density_cols), figsize=(13, 4.5), sharey=True)
fig3.suptitle("Wave count vs fish density — all sites", fontsize=13, y=1.01)

for ax, (den_col, xlabel) in zip(axes3, density_cols):
    for stype, color in stim_colors.items():
        subset = df[(df["stimulus_type"] == stype) & df[den_col].notna() & df["wave_count"].notna()]
        ax.scatter(subset[den_col], subset["wave_count"],
                   color=color, label=stype, alpha=0.7,
                   edgecolors="white", linewidths=0.4, s=55)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

axes3[0].set_ylabel("Wave count", fontsize=10)

stim_handles3 = [
    mlines.Line2D([], [], color=c, marker="o", linestyle="None", markersize=7, label=s)
    for s, c in stim_colors.items()
]
fig3.legend(handles=stim_handles3, title="Stimulus type",
            loc="upper right", bbox_to_anchor=(1.12, 0.95),
            frameon=False, fontsize=10)

plt.tight_layout()
out3 = out_dir / "wave_count_vs_density_all_sites.png"
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out3}")

# ── Plot 4: wave count vs density — one row per site ─────────────────────────
all_sites = sorted(df["site"].dropna().unique())

fig4, axes4 = plt.subplots(
    len(all_sites), len(density_cols),
    figsize=(13, 3 * len(all_sites)),
    sharex="col", sharey="row",
)
fig4.suptitle("Wave count vs fish density — by site", fontsize=13, y=1.01)

for row, site in enumerate(all_sites):
    site_df = df[df["site"] == site]
    for col, (den_col, xlabel) in enumerate(density_cols):
        ax = axes4[row, col]
        for stype, color in stim_colors.items():
            subset = site_df[(site_df["stimulus_type"] == stype) & site_df[den_col].notna() & site_df["wave_count"].notna()]
            ax.scatter(subset[den_col], subset["wave_count"],
                       color=color, alpha=0.7,
                       edgecolors="white", linewidths=0.4, s=55)
        ax.spines[["top", "right"]].set_visible(False)
        if row == len(all_sites) - 1:
            ax.set_xlabel(xlabel, fontsize=10)
        if col == 0:
            ax.set_ylabel(site.replace("_", " ").title(), fontsize=10)

stim_handles4 = [
    mlines.Line2D([], [], color=c, marker="o", linestyle="None", markersize=7, label=s)
    for s, c in stim_colors.items()
]
fig4.legend(handles=stim_handles4, title="Stimulus type",
            loc="upper right", bbox_to_anchor=(1.12, 1.0),
            frameon=False, fontsize=10)

plt.tight_layout()
out4 = out_dir / "wave_count_vs_density_by_site.png"
plt.savefig(out4, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out4}")
