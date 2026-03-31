"""
Summary distribution plots:
  Plot 1 (o2_bins): wave count by O2 bin (low/medium/high), split by stimulus type.
  Plot 2 (stimulus_type): wave count by stimulus type, split by site.
Usage: uv run python scripts/04_explore/04_04_summary_distributions.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
from src import paths

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)

out_dir = paths.ROOT / "figures" / "04_04_summary_distributions"
out_dir.mkdir(parents=True, exist_ok=True)

stim_colors = {"shot": "#E05C2A", "visual": "#2A7FE0"}
site_colors = {
    "cowboy_hills": "#E05C2A",
    "guano_tree":   "#2A7FE0",
    "small_inlet":  "#2AAE5C",
    "small_bridge": "#9B59B6",
    "big_bridge":   "#F0A500",
}

rng = np.random.default_rng(42)

def jitter(n, width=0.08):
    return rng.uniform(-width, width, n)


# ── Plot 1: wave count by O2 bin × stimulus type ──────────────────────────────
bins   = [0, 0.4, 0.7, np.inf]
labels = ["Low\n(<0.4)", "Medium\n(0.4–0.7)", "High\n(>0.7)"]
df["o2_bin"] = pd.cut(df["o2_mean"], bins=bins, labels=labels)

fig, ax = plt.subplots(figsize=(8, 5))
fig.suptitle("Wave count by O2 level and stimulus type", fontsize=13)

bin_positions = np.arange(len(labels))
offsets = {"shot": -0.18, "visual": 0.18}

for stype, color in stim_colors.items():
    for i, label in enumerate(labels):
        sub = df[(df["o2_bin"] == label) & (df["stimulus_type"] == stype) & df["wave_count"].notna()]
        if sub.empty:
            continue
        x_base = bin_positions[i] + offsets[stype]
        vals = sub["wave_count"].values

        # violin
        if len(vals) > 3:
            parts = ax.violinplot(vals, positions=[x_base], widths=0.3,
                                  showmedians=False, showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.35)

        # median line
        ax.hlines(np.median(vals), x_base - 0.12, x_base + 0.12,
                  colors=color, linewidths=2, zorder=3)

        # dots
        ax.scatter(x_base + jitter(len(vals)), vals,
                   color=color, s=30, alpha=0.7,
                   edgecolors="white", linewidths=0.3, zorder=4)

ax.set_xticks(bin_positions)
ax.set_xticklabels(labels, fontsize=10)
ax.set_xlabel("O2 level (mg/L)", fontsize=11)
ax.set_ylabel("Wave count", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)

handles = [mlines.Line2D([], [], color=c, marker="o", linestyle="None",
                         markersize=7, label=s)
           for s, c in stim_colors.items()]
ax.legend(handles=handles, title="Stimulus type", frameon=False, fontsize=10)

plt.tight_layout()
out = out_dir / "o2_bins.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ── Plot 2: wave count by stimulus type × site ────────────────────────────────
all_sites = sorted(df["site"].dropna().unique())
# Flag small_bridge as O2/temp outlier
outlier_site = "small_bridge"

fig2, axes2 = plt.subplots(1, len(all_sites), figsize=(14, 5), sharey=True)
fig2.suptitle("Wave count by stimulus type — per site", fontsize=13, y=1.01)

stim_list = ["shot", "visual"]
x_positions = np.arange(len(stim_list))

for ax, site in zip(axes2, all_sites):
    site_df = df[df["site"] == site]

    for i, stype in enumerate(stim_list):
        color = stim_colors[stype]
        sub = site_df[(site_df["stimulus_type"] == stype) & site_df["wave_count"].notna()]
        if sub.empty:
            continue
        vals = sub["wave_count"].values

        if len(vals) > 3:
            parts = ax.violinplot(vals, positions=[x_positions[i]], widths=0.5,
                                  showmedians=False, showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.35)

        ax.hlines(np.median(vals), x_positions[i] - 0.18, x_positions[i] + 0.18,
                  colors=color, linewidths=2, zorder=3)
        ax.scatter(x_positions[i] + jitter(len(vals)), vals,
                   color=color, s=30, alpha=0.7,
                   edgecolors="white", linewidths=0.3, zorder=4)

    title = site.replace("_", " ").title()
    if site == outlier_site:
        title += "\n⚠ O2/temp outlier"
    ax.set_title(title, fontsize=9)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(stim_list, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

axes2[0].set_ylabel("Wave count", fontsize=11)

plt.tight_layout()
out2 = out_dir / "stimulus_type.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")
