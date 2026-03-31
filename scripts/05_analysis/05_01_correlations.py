"""
Spearman correlation matrix between wave count and all continuous predictors.
  Plot 1 (correlation_heatmap): Spearman r with significance stars.
  Plot 2 (pairwise_scatter):    scatter matrix coloured by stimulus type.
Usage: uv run python scripts/05_analysis/05_01_correlations.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from src import paths

# ── Load & prep ───────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)
df["time_of_day"] = df["session_start"].dt.hour + df["session_start"].dt.minute / 60

out_dir = paths.ROOT / "figures" / "05_01_correlations"
out_dir.mkdir(parents=True, exist_ok=True)

predictor_cols = [
    ("wave_count",        "Wave count"),
    ("o2_mean",           "O2 (mg/L)"),
    ("temp_mean",         "Temp (°C)"),
    ("turbidity_mean",    "Turbidity (NTU)"),
    ("fish_count_mean",   "Fish count"),
    ("NND_mm_mean",       "NND (mm)"),
    ("polarization_mean", "Polarization"),
    ("time_of_day",       "Time of day"),
]
col_keys   = [c for c, _ in predictor_cols]
col_labels = [l for _, l in predictor_cols]

sub = df[col_keys].dropna()
n = len(sub)
print(f"Rows used for correlation (complete cases): {n}")

# ── Compute Spearman r and p-value matrix ─────────────────────────────────────
r_mat = np.zeros((len(col_keys), len(col_keys)))
p_mat = np.ones((len(col_keys), len(col_keys)))

for i, ci in enumerate(col_keys):
    for j, cj in enumerate(col_keys):
        if i == j:
            r_mat[i, j] = 1.0
            p_mat[i, j] = 0.0
        else:
            r, p = stats.spearmanr(sub[ci], sub[cj])
            r_mat[i, j] = r
            p_mat[i, j] = p

def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""

# ── Plot 1: heatmap ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))

mask = np.triu(np.ones_like(r_mat, dtype=bool), k=1)  # hide upper triangle
sns.heatmap(
    r_mat,
    mask=mask,
    annot=False,
    cmap="RdBu_r",
    vmin=-1, vmax=1,
    linewidths=0.5,
    ax=ax,
    square=True,
    cbar_kws={"label": "Spearman r", "shrink": 0.8},
)
ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(col_labels, rotation=0, fontsize=9)

# Annotate lower triangle with r value + stars
for i in range(len(col_keys)):
    for j in range(len(col_keys)):
        if i > j:  # lower triangle only
            stars = sig_stars(p_mat[i, j])
            txt = f"{r_mat[i, j]:.2f}{stars}"
            ax.text(j + 0.5, i + 0.5, txt,
                    ha="center", va="center", fontsize=8,
                    color="white" if abs(r_mat[i, j]) > 0.5 else "black")

ax.set_title(f"Spearman correlations (n={n})\n* p<0.05  ** p<0.01  *** p<0.001",
             fontsize=11, pad=10)
plt.tight_layout()
out = out_dir / "correlation_heatmap.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ── Print correlation table with wave_count ───────────────────────────────────
wc_idx = col_keys.index("wave_count")
print("\nCorrelations with wave count:")
print(f"{'Variable':<22} {'r':>6}  {'p':>8}  {'sig'}")
print("-" * 45)
for i, (key, label) in enumerate(predictor_cols):
    if key == "wave_count":
        continue
    r = r_mat[wc_idx, i]
    p = p_mat[wc_idx, i]
    print(f"{label:<22} {r:>6.3f}  {p:>8.4f}  {sig_stars(p)}")

# ── Plot 2: pairwise scatter matrix ───────────────────────────────────────────
plot_cols = [c for c in col_keys if c != "time_of_day"]
plot_labels = [l for c, l in predictor_cols if c != "time_of_day"]

stim_colors = {"shot": "#E05C2A", "visual": "#2A7FE0"}
sub2 = df[plot_cols + ["stimulus_type"]].dropna(subset=plot_cols)

n_vars = len(plot_cols)
fig2, axes2 = plt.subplots(n_vars, n_vars, figsize=(14, 13))
fig2.suptitle("Pairwise scatter matrix — colour = stimulus type", fontsize=12, y=1.01)

for i, (ci, li) in enumerate(zip(plot_cols, plot_labels)):
    for j, (cj, lj) in enumerate(zip(plot_cols, plot_labels)):
        ax = axes2[i, j]
        if i == j:
            # diagonal: histogram per stimulus type
            for stype, color in stim_colors.items():
                vals = sub2.loc[sub2["stimulus_type"] == stype, ci].dropna()
                ax.hist(vals, bins=15, color=color, alpha=0.5, density=True)
        else:
            for stype, color in stim_colors.items():
                pts = sub2[sub2["stimulus_type"] == stype]
                ax.scatter(pts[cj], pts[ci], color=color,
                           s=10, alpha=0.5, edgecolors="none")
        ax.spines[["top", "right"]].set_visible(False)
        if i == n_vars - 1:
            ax.set_xlabel(lj, fontsize=7)
        if j == 0:
            ax.set_ylabel(li, fontsize=7)
        ax.tick_params(labelsize=6)

plt.tight_layout()
out2 = out_dir / "pairwise_scatter.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")
