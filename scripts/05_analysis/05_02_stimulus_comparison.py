"""
Compare wave counts between shot and visual stimuli.
  Plot 1 (all_sites): violin + dots, shot vs visual pooled across all sites.
  Plot 2 (by_site):   same, one panel per site.
Mann-Whitney U test with rank-biserial r effect size.
Usage: uv run python scripts/05_analysis/05_02_stimulus_comparison.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy import stats
from src import paths

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)
df = df[df["wave_count"].notna()]

out_dir = paths.ROOT / "figures" / "05_02_stimulus_comparison"
out_dir.mkdir(parents=True, exist_ok=True)

stim_colors = {"shot": "#E05C2A", "visual": "#2A7FE0"}
stim_list   = ["shot", "visual"]
rng = np.random.default_rng(42)

def jitter(n, width=0.08):
    return rng.uniform(-width, width, n)

def mannwhitney_effect(a, b):
    """Mann-Whitney U and rank-biserial r."""
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    r = 1 - (2 * res.statistic) / (n1 * n2)
    return res.statistic, res.pvalue, r

def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

def draw_violin_group(ax, data_dict, x_positions, colors, annotate_y=None):
    """Draw violins + median lines + dots. Returns y positions of medians."""
    medians = {}
    for i, (stype, x) in enumerate(zip(stim_list, x_positions)):
        vals = data_dict.get(stype, np.array([]))
        if len(vals) == 0:
            continue
        color = colors[stype]
        if len(vals) > 3:
            parts = ax.violinplot(vals, positions=[x], widths=0.5,
                                  showmedians=False, showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.35)
        med = np.median(vals)
        ax.hlines(med, x - 0.18, x + 0.18, colors=color, linewidths=2.5, zorder=3)
        ax.scatter(x + jitter(len(vals)), vals,
                   color=color, s=28, alpha=0.65,
                   edgecolors="white", linewidths=0.3, zorder=4)
        medians[stype] = med
    return medians

def annotate_test(ax, x0, x1, y_top, p, r):
    """Draw significance bracket above the two groups."""
    pad = y_top * 0.05
    bar_y = y_top + pad
    ax.plot([x0, x0, x1, x1], [bar_y, bar_y + pad, bar_y + pad, bar_y],
            color="black", linewidth=0.9)
    label = f"{sig_stars(p)}\nr={r:.2f}, p={p:.3f}"
    ax.text((x0 + x1) / 2, bar_y + pad * 1.2, label,
            ha="center", va="bottom", fontsize=8)


# ── Plot 1: all sites pooled ───────────────────────────────────────────────────
shot_vals   = df.loc[df["stimulus_type"] == "shot",   "wave_count"].values
visual_vals = df.loc[df["stimulus_type"] == "visual", "wave_count"].values
U, p, r = mannwhitney_effect(shot_vals, visual_vals)
print(f"All sites — shot (n={len(shot_vals)}) vs visual (n={len(visual_vals)})")
print(f"  Mann-Whitney U={U:.0f}, p={p:.4f}, rank-biserial r={r:.3f} ({sig_stars(p)})\n")

fig, ax = plt.subplots(figsize=(5, 5))
fig.suptitle("Wave count: shot vs visual — all sites", fontsize=12)

medians = draw_violin_group(ax, {"shot": shot_vals, "visual": visual_vals},
                            x_positions=[0, 1], colors=stim_colors)

y_top = max(shot_vals.max(), visual_vals.max())
annotate_test(ax, 0, 1, y_top, p, r)

ax.set_xticks([0, 1])
ax.set_xticklabels(stim_list, fontsize=11)
ax.set_ylabel("Wave count", fontsize=11)
ax.set_xlim(-0.6, 1.6)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
out = out_dir / "all_sites.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ── Plot 2: per site ───────────────────────────────────────────────────────────
all_sites = sorted(df["site"].dropna().unique())
outlier_site = "small_bridge"

fig2, axes2 = plt.subplots(1, len(all_sites), figsize=(14, 5), sharey=True)
fig2.suptitle("Wave count: shot vs visual — per site", fontsize=12, y=1.02)

print("Per-site comparisons:")
for ax, site in zip(axes2, all_sites):
    site_df = df[df["site"] == site]
    s_vals = site_df.loc[site_df["stimulus_type"] == "shot",   "wave_count"].values
    v_vals = site_df.loc[site_df["stimulus_type"] == "visual", "wave_count"].values

    draw_violin_group(ax, {"shot": s_vals, "visual": v_vals},
                      x_positions=[0, 1], colors=stim_colors)

    if len(s_vals) > 0 and len(v_vals) > 0:
        U_s, p_s, r_s = mannwhitney_effect(s_vals, v_vals)
        y_top = max(s_vals.max() if len(s_vals) else 0,
                    v_vals.max() if len(v_vals) else 0)
        annotate_test(ax, 0, 1, y_top, p_s, r_s)
        print(f"  {site:<14} U={U_s:.0f}, p={p_s:.4f}, r={r_s:.3f} ({sig_stars(p_s)})"
              f"  n_shot={len(s_vals)}, n_vis={len(v_vals)}")

    title = site.replace("_", " ").title()
    if site == outlier_site:
        title += "\n⚠ O2/temp outlier"
    ax.set_title(title, fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(stim_list, fontsize=9)
    ax.set_xlim(-0.6, 1.6)
    ax.spines[["top", "right"]].set_visible(False)

axes2[0].set_ylabel("Wave count", fontsize=11)
plt.tight_layout()
out2 = out_dir / "by_site.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out2}")
