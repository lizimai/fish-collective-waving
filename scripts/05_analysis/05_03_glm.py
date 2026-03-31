"""
Negative binomial GLM: wave count ~ environmental + density + stimulus predictors.
  Model 1 (env):  o2_mean + temp_mean + turbidity_mean + stimulus_type
  Model 2 (full): + fish_count_mean + NND_mm_mean + polarization_mean + time_of_day
Outputs: model summaries to stdout + coefficient forest plots.
Usage: uv run python scripts/05_analysis/05_03_glm.py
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
df["wave_count"]   = df["wave_count"].astype(float)
df["stimulus_type"] = df["stimulus_type"].astype("category")

out_dir = paths.ROOT / "figures" / "05_03_glm"
out_dir.mkdir(parents=True, exist_ok=True)

# ── Model definitions ─────────────────────────────────────────────────────────
formulas = {
    "env":  "wave_count ~ o2_mean + temp_mean + turbidity_mean + stimulus_type",
    "full": ("wave_count ~ o2_mean + temp_mean + turbidity_mean + stimulus_type"
             " + fish_count_mean + NND_mm_mean + polarization_mean + time_of_day"),
}

results = {}
for name, formula in formulas.items():
    fit = smf.negativebinomial(formula, data=df).fit(disp=False)
    results[name] = fit
    print(f"\n{'='*60}")
    print(f"Model: {name.upper()}  (n={int(fit.nobs)}, AIC={fit.aic:.1f})")
    print('='*60)
    summary = pd.DataFrame({
        "IRR":    np.exp(fit.params),
        "CI_low": np.exp(fit.conf_int()[0]),
        "CI_hi":  np.exp(fit.conf_int()[1]),
        "p":      fit.pvalues,
    }).drop(index=["Intercept", "alpha"], errors="ignore")
    summary["sig"] = summary["p"].apply(
        lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    )
    print(summary.to_string(float_format="{:.3f}".format))

# ── Forest plot helper ────────────────────────────────────────────────────────
nice_names = {
    "o2_mean":              "O2 (mg/L)",
    "temp_mean":            "Temp (°C)",
    "turbidity_mean":       "Turbidity (NTU)",
    "stimulus_type[T.visual]": "Stimulus: visual",
    "fish_count_mean":      "Fish count",
    "NND_mm_mean":          "NND (mm)",
    "polarization_mean":    "Polarization",
    "time_of_day":          "Time of day",
}

def forest_plot(ax, fit, title):
    params = fit.params.drop(["Intercept", "alpha"], errors="ignore")
    ci     = fit.conf_int().drop(["Intercept", "alpha"], errors="ignore")
    pvals  = fit.pvalues.drop(["Intercept", "alpha"], errors="ignore")

    labels = [nice_names.get(k, k) for k in params.index]
    irr    = np.exp(params.values)
    lo     = np.exp(ci[0].values)
    hi     = np.exp(ci[1].values)
    y      = np.arange(len(labels))
    colors = ["#C0392B" if p < 0.05 else "#888888" for p in pvals]

    ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    for i, (irr_i, lo_i, hi_i, c) in enumerate(zip(irr, lo, hi, colors)):
        ax.plot([lo_i, hi_i], [y[i], y[i]], color=c, linewidth=1.5, zorder=2)
        ax.scatter(irr_i, y[i], color=c, s=60, zorder=3, edgecolors="white", linewidths=0.4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Incidence Rate Ratio (IRR)", fontsize=10)
    ax.set_title(f"{title}\nAIC={fit.aic:.1f}, n={int(fit.nobs)}", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    sig_handle   = mlines.Line2D([], [], color="#C0392B", marker="o", linestyle="-",
                                  markersize=6, label="p < 0.05")
    insig_handle = mlines.Line2D([], [], color="#888888", marker="o", linestyle="-",
                                  markersize=6, label="p ≥ 0.05")
    ax.legend(handles=[sig_handle, insig_handle], frameon=False, fontsize=8,
              loc="lower right")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Negative binomial GLM — coefficient forest plots", fontsize=12, y=1.01)

forest_plot(axes[0], results["env"],  "Model 1: Environment")
forest_plot(axes[1], results["full"], "Model 2: Full")

plt.tight_layout()
out = out_dir / "forest_plots.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")
