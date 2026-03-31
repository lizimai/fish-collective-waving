"""
Linear mixed model: log(wave_count+1) ~ predictors + (1|site).
Accounts for non-independence of trials within sites.
Outputs: model summary to stdout + random effects + fixed effects forest plot.
Usage: uv run python scripts/05_analysis/05_04_mixed_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import statsmodels.formula.api as smf
from src import paths

# ── Load & prep ───────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)
df["time_of_day"] = df["session_start"].dt.hour + df["session_start"].dt.minute / 60
df["wave_count"]  = df["wave_count"].astype(float)
df["log_wave"]    = np.log1p(df["wave_count"])  # log(wave_count + 1)

out_dir = paths.ROOT / "figures" / "05_04_mixed_model"
out_dir.mkdir(parents=True, exist_ok=True)

# ── Fit mixed model ───────────────────────────────────────────────────────────
formula = ("log_wave ~ o2_mean + temp_mean + turbidity_mean + stimulus_type"
           " + fish_count_mean + NND_mm_mean + polarization_mean + time_of_day")

model_cols = ["log_wave", "o2_mean", "temp_mean", "turbidity_mean", "stimulus_type",
              "fish_count_mean", "NND_mm_mean", "polarization_mean", "time_of_day", "site"]
dfit = df[model_cols].dropna().reset_index(drop=True)
print(f"Complete cases for mixed model: {len(dfit)}")

fit = smf.mixedlm(formula, data=dfit, groups=dfit["site"]).fit(reml=False)

print(fit.summary())

# ── Intraclass correlation (site ICC) ─────────────────────────────────────────
var_site    = float(fit.cov_re.iloc[0, 0])
var_resid   = fit.scale
icc         = var_site / (var_site + var_resid)
print(f"\nSite variance (random intercept): {var_site:.4f}")
print(f"Residual variance:                {var_resid:.4f}")
print(f"ICC (site):                       {icc:.3f}  ({icc*100:.1f}% of variance explained by site)")

# ── Random effects (site intercepts) ─────────────────────────────────────────
re = fit.random_effects
site_intercepts = pd.Series({site: vals.iloc[0] for site, vals in re.items()},
                              name="intercept").sort_values()
print(f"\nSite random intercepts (log scale):\n{site_intercepts.to_string()}")

# ── Forest plot: fixed effects ────────────────────────────────────────────────
nice_names = {
    "o2_mean":                 "O2 (mg/L)",
    "temp_mean":               "Temp (°C)",
    "turbidity_mean":          "Turbidity (NTU)",
    "stimulus_type[T.visual]": "Stimulus: visual",
    "fish_count_mean":         "Fish count",
    "NND_mm_mean":             "NND (mm)",
    "polarization_mean":       "Polarization",
    "time_of_day":             "Time of day",
}

params = fit.fe_params.drop("Intercept", errors="ignore")
ci     = fit.conf_int().drop("Intercept", errors="ignore")
pvals  = fit.pvalues.drop("Intercept", errors="ignore")

labels = [nice_names.get(k, k) for k in params.index]
coefs  = params.values
lo     = ci[0].values
hi     = ci[1].values
y      = np.arange(len(labels))
colors = ["#C0392B" if p < 0.05 else "#888888" for p in pvals]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Linear mixed model: log(wave count+1) ~ predictors + (1|site)", fontsize=11)

# Left: fixed effects forest plot
ax = axes[0]
ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
for i, (c, l, h, col) in enumerate(zip(coefs, lo, hi, colors)):
    ax.plot([l, h], [y[i], y[i]], color=col, linewidth=1.5, zorder=2)
    ax.scatter(c, y[i], color=col, s=60, zorder=3,
               edgecolors="white", linewidths=0.4)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("Coefficient (log scale)", fontsize=10)
ax.set_title(f"Fixed effects\nAIC={fit.aic:.1f}, ICC={icc:.2f}", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
sig_h   = mlines.Line2D([], [], color="#C0392B", marker="o", linestyle="-",
                         markersize=6, label="p < 0.05")
insig_h = mlines.Line2D([], [], color="#888888", marker="o", linestyle="-",
                         markersize=6, label="p ≥ 0.05")
ax.legend(handles=[sig_h, insig_h], frameon=False, fontsize=8, loc="lower right")

# Right: random intercepts per site
ax2 = axes[1]
site_colors_map = {
    "cowboy_hills": "#E05C2A",
    "guano_tree":   "#2A7FE0",
    "small_inlet":  "#2AAE5C",
    "small_bridge": "#9B59B6",
    "big_bridge":   "#F0A500",
}
bar_colors = [site_colors_map.get(s, "grey") for s in site_intercepts.index]
ax2.barh(range(len(site_intercepts)), site_intercepts.values,
         color=bar_colors, alpha=0.8, edgecolor="white")
ax2.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
ax2.set_yticks(range(len(site_intercepts)))
ax2.set_yticklabels([s.replace("_", " ").title() for s in site_intercepts.index], fontsize=9)
ax2.set_xlabel("Random intercept (log scale)", fontsize=10)
ax2.set_title(f"Site random intercepts\n(ICC={icc:.2f}, {icc*100:.1f}% variance)", fontsize=10)
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out = out_dir / "mixed_model.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")
