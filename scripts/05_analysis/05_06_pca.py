"""
PCA on continuous predictors (O2, temp, turbidity, NND, fish count, polarization).
  Plot 1 (scree):               variance explained per component.
  Plot 2 (biplot_by_site):      PC1 vs PC2, points = sessions, colour = site.
  Plot 3 (biplot_by_wave_count):same biplot, colour = wave count.
  GLM-PCA: negative binomial GLM using PC scores instead of raw predictors.
Usage: uv run python scripts/05_analysis/05_06_pca.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.colors as mcolors
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from src import paths

# ── Load & prep ───────────────────────────────────────────────────────────────
df = pd.read_parquet(paths.MERGED_ALL)
df["wave_count"] = df["wave_count"].astype(float)

predictor_cols = ["o2_mean", "temp_mean", "turbidity_mean",
                  "fish_count_mean", "NND_mm_mean", "polarization_mean"]
predictor_labels = ["O2", "Temp", "Turbidity", "Fish count", "NND", "Polarization"]

out_dir = paths.ROOT / "figures" / "05_06_pca"
out_dir.mkdir(parents=True, exist_ok=True)

# Drop rows missing any predictor
sub = df[predictor_cols + ["wave_count", "stimulus_type", "site"]].dropna().reset_index(drop=True)
print(f"Rows used for PCA: {len(sub)}")

# ── Fit PCA ───────────────────────────────────────────────────────────────────
X = StandardScaler().fit_transform(sub[predictor_cols])
pca = PCA()
scores = pca.fit_transform(X)
loadings = pca.components_.T  # shape: (n_features, n_components)

var_exp = pca.explained_variance_ratio_
cum_var = np.cumsum(var_exp)
n_components = int(np.searchsorted(cum_var, 0.80)) + 1
print(f"Components to reach 80% variance: {n_components}")
for i, (v, c) in enumerate(zip(var_exp, cum_var)):
    print(f"  PC{i+1}: {v*100:.1f}%  (cumulative {c*100:.1f}%)")

# ── Plot 1: scree plot ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(range(1, len(var_exp) + 1), var_exp * 100, color="#5A5A8A", alpha=0.8)
ax.plot(range(1, len(cum_var) + 1), cum_var * 100, color="#E05C2A",
        marker="o", linewidth=1.5, markersize=5, label="Cumulative")
ax.axhline(80, color="grey", linewidth=0.8, linestyle="--", alpha=0.7)
ax.set_xlabel("Principal component", fontsize=10)
ax.set_ylabel("Variance explained (%)", fontsize=10)
ax.set_title("PCA scree plot", fontsize=11)
ax.legend(frameon=False, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(out_dir / "scree.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out_dir / 'scree.png'}")

# ── Biplot helper ─────────────────────────────────────────────────────────────
def biplot(ax, scores, loadings, color_vals, cmap_or_palette, title,
           colorbar=False, cb_label=""):
    if colorbar:
        norm = mcolors.Normalize(vmin=np.nanmin(color_vals), vmax=np.nanmax(color_vals))
        sc = ax.scatter(scores[:, 0], scores[:, 1],
                        c=color_vals, cmap=cmap_or_palette, norm=norm,
                        s=45, alpha=0.8, edgecolors="white", linewidths=0.3)
        plt.colorbar(sc, ax=ax, label=cb_label, shrink=0.8)
    else:
        for val, x, y in zip(color_vals, scores[:, 0], scores[:, 1]):
            ax.scatter(x, y, color=cmap_or_palette.get(val, "grey"),
                       s=45, alpha=0.8, edgecolors="white", linewidths=0.3)

    # Loading arrows
    scale = 3.5
    for i, (lx, ly) in enumerate(zip(loadings[:, 0], loadings[:, 1])):
        ax.annotate("", xy=(lx * scale, ly * scale), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#333333",
                                    lw=1.2, mutation_scale=10))
        offset_x = lx * scale * 1.15
        offset_y = ly * scale * 1.15
        ax.text(offset_x, offset_y, predictor_labels[i],
                ha="center", va="center", fontsize=8, color="#333333")

    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--", alpha=0.4)
    ax.axvline(0, color="grey", linewidth=0.5, linestyle="--", alpha=0.4)
    ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)", fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

# ── Plot 2: biplot coloured by site ──────────────────────────────────────────
site_colors = {
    "cowboy_hills": "#E05C2A",
    "guano_tree":   "#2A7FE0",
    "small_inlet":  "#2AAE5C",
    "small_bridge": "#9B59B6",
    "big_bridge":   "#F0A500",
}

fig, ax = plt.subplots(figsize=(7, 6))
biplot(ax, scores, loadings, sub["site"].values, site_colors,
       title="PCA biplot — coloured by site")

site_handles = [
    mlines.Line2D([], [], color=c, marker="o", linestyle="None",
                  markersize=7, label=s.replace("_", " ").title())
    for s, c in site_colors.items()
]
ax.legend(handles=site_handles, title="Site", frameon=False, fontsize=8,
          loc="lower right")

plt.tight_layout()
plt.savefig(out_dir / "biplot_by_site.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out_dir / 'biplot_by_site.png'}")

# ── Plot 3: biplot coloured by wave count ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
biplot(ax, scores, loadings, sub["wave_count"].values, "YlOrRd",
       title="PCA biplot — coloured by wave count",
       colorbar=True, cb_label="Wave count")

plt.tight_layout()
plt.savefig(out_dir / "biplot_by_wave_count.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out_dir / 'biplot_by_wave_count.png'}")

# ── GLM on PC scores ──────────────────────────────────────────────────────────
for i in range(n_components):
    sub[f"PC{i+1}"] = scores[:, i]

pc_terms = " + ".join([f"PC{i+1}" for i in range(n_components)])
pc_formula = f"wave_count ~ {pc_terms} + stimulus_type"

fit_pc = smf.negativebinomial(pc_formula, data=sub).fit(disp=False)

print(f"\nGLM-PCA  AIC: {fit_pc.aic:.1f}  (n={int(fit_pc.nobs)})")
print(f"Full GLM AIC: 1421.9  (from 05_03)")
print()

summary_pc = pd.DataFrame({
    "Coef":   fit_pc.params,
    "IRR":    np.exp(fit_pc.params),
    "CI_low": np.exp(fit_pc.conf_int()[0]),
    "CI_hi":  np.exp(fit_pc.conf_int()[1]),
    "p":      fit_pc.pvalues,
}).drop(index=["Intercept", "alpha"], errors="ignore")
summary_pc["sig"] = summary_pc["p"].apply(
    lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
)
print(summary_pc.to_string(float_format="{:.3f}".format))

# Print loadings for interpretation
print("\nPC loadings (contribution of each variable):")
loading_df = pd.DataFrame(loadings[:, :n_components],
                           index=predictor_labels,
                           columns=[f"PC{i+1}" for i in range(n_components)])
print(loading_df.round(3).to_string())
