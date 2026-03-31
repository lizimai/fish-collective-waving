"""
O2 × density interaction in negative binomial GLM.
Tests whether the O2 effect on wave count depends on fish density (NND).
Outputs: model summary + 2D contour plot of predicted wave count (O2 × NND).
Usage: uv run python scripts/05_analysis/05_05_interactions.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from src import paths

# ── Load & prep ───────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)
df["time_of_day"] = df["session_start"].dt.hour + df["session_start"].dt.minute / 60
df["wave_count"]  = df["wave_count"].astype(float)

out_dir = paths.ROOT / "figures" / "05_05_interactions"
out_dir.mkdir(parents=True, exist_ok=True)

# ── Fit base model (from 05_03) and interaction model ────────────────────────
base_formula = ("wave_count ~ o2_mean + temp_mean + turbidity_mean + stimulus_type"
                " + fish_count_mean + NND_mm_mean + polarization_mean + time_of_day")
int_formula  = ("wave_count ~ o2_mean * NND_mm_mean + temp_mean + turbidity_mean"
                " + stimulus_type + fish_count_mean + polarization_mean + time_of_day")

fit_base = smf.negativebinomial(base_formula, data=df).fit(disp=False)
fit_int  = smf.negativebinomial(int_formula,  data=df).fit(disp=False)

print(f"Base model  AIC: {fit_base.aic:.1f}")
print(f"Interaction AIC: {fit_int.aic:.1f}")
print(f"ΔAIC (base − interaction): {fit_base.aic - fit_int.aic:.1f}")
print()

# Print interaction term
int_params = fit_int.params
int_pvals  = fit_int.pvalues
for key in ["o2_mean", "NND_mm_mean", "o2_mean:NND_mm_mean"]:
    irr = np.exp(int_params[key])
    p   = int_pvals[key]
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"{key:<28}  IRR={irr:.3f}  p={p:.4f}  {sig}")

# ── 2D contour: predicted wave count over O2 × NND grid ──────────────────────
# Hold all other predictors at their median (shot stimulus)
sub = df[["o2_mean", "NND_mm_mean", "temp_mean", "turbidity_mean",
          "stimulus_type", "fish_count_mean", "polarization_mean",
          "time_of_day", "wave_count"]].dropna()

medians = sub.median(numeric_only=True)

o2_range  = np.linspace(sub["o2_mean"].quantile(0.05),  sub["o2_mean"].quantile(0.95),  60)
nnd_range = np.linspace(sub["NND_mm_mean"].quantile(0.05), sub["NND_mm_mean"].quantile(0.95), 60)
O2, NND   = np.meshgrid(o2_range, nnd_range)

grid = pd.DataFrame({
    "o2_mean":          O2.ravel(),
    "NND_mm_mean":      NND.ravel(),
    "temp_mean":        medians["temp_mean"],
    "turbidity_mean":   medians["turbidity_mean"],
    "stimulus_type":    "shot",
    "fish_count_mean":  medians["fish_count_mean"],
    "polarization_mean":medians["polarization_mean"],
    "time_of_day":      medians["time_of_day"],
})

pred = fit_int.predict(grid).values.reshape(O2.shape)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("O2 × NND interaction — predicted wave count\n"
             "(other predictors held at median, shot stimulus)", fontsize=11)

# Left: contour plot
ax = axes[0]
cf = ax.contourf(O2, NND, pred, levels=20, cmap="YlOrRd")
ct = ax.contour(O2, NND, pred, levels=10, colors="white", linewidths=0.4, alpha=0.5)
plt.colorbar(cf, ax=ax, label="Predicted wave count")
ax.set_xlabel("O2 (mg/L)", fontsize=10)
ax.set_ylabel("NND (mm)", fontsize=10)
ax.set_title("Predicted wave count surface", fontsize=10)

# Overlay actual data points
ax.scatter(sub["o2_mean"], sub["NND_mm_mean"],
           c=sub["wave_count"], cmap="YlOrRd",
           s=30, edgecolors="black", linewidths=0.4,
           alpha=0.7, zorder=5)

# Right: slices at low / medium / high NND
ax2 = axes[1]
nnd_quantiles = {
    f"Low NND ({sub['NND_mm_mean'].quantile(0.2):.0f} mm)":    sub["NND_mm_mean"].quantile(0.2),
    f"Med NND ({sub['NND_mm_mean'].quantile(0.5):.0f} mm)":    sub["NND_mm_mean"].quantile(0.5),
    f"High NND ({sub['NND_mm_mean'].quantile(0.8):.0f} mm)":   sub["NND_mm_mean"].quantile(0.8),
}
slice_colors = ["#2A7FE0", "#2AAE5C", "#E05C2A"]

for (label, nnd_val), color in zip(nnd_quantiles.items(), slice_colors):
    slice_grid = pd.DataFrame({
        "o2_mean":          o2_range,
        "NND_mm_mean":      nnd_val,
        "temp_mean":        medians["temp_mean"],
        "turbidity_mean":   medians["turbidity_mean"],
        "stimulus_type":    "shot",
        "fish_count_mean":  medians["fish_count_mean"],
        "polarization_mean":medians["polarization_mean"],
        "time_of_day":      medians["time_of_day"],
    })
    slice_pred = fit_int.predict(slice_grid).values
    ax2.plot(o2_range, slice_pred, color=color, linewidth=2, label=label)

ax2.set_xlabel("O2 (mg/L)", fontsize=10)
ax2.set_ylabel("Predicted wave count", fontsize=10)
ax2.set_title("Wave count vs O2 at different NND levels", fontsize=10)
ax2.legend(frameon=False, fontsize=9)
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out = out_dir / "o2_x_density_surface.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")
