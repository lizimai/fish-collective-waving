"""
Two sets of figures: all variables vs time of day.
  Per-site figures: 7 panels, wave count colour = stimulus type.
  All-sites figure: 7 panels, colour = site, wave count marker = stimulus type.
Usage: uv run python scripts/04_explore/04_03_variation_over_time_of_day.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from src import paths

# ── Load cleaned data ─────────────────────────────────────────────────────────
sessions  = pd.read_parquet(paths.CLEAN_SESSIONS)
density   = pd.read_parquet(paths.CLEAN_DENSITY)
o2_temp   = pd.read_parquet(paths.CLEAN_O2_TEMP)
turbidity = pd.read_parquet(paths.CLEAN_TURBIDITY)
merged    = pd.read_parquet(paths.MERGED_ALL)

# Time of day helpers
def tod(dt_series):
    return dt_series.dt.hour + dt_series.dt.minute / 60

density["time_of_day"]   = tod(density["datetime"])
o2_temp["time_of_day"]   = tod(o2_temp["datetime"])
turbidity["time_of_day"] = tod(turbidity["datetime"])

wave_data = merged[["recid", "site", "stimulus_type", "wave_count", "session_start"]].copy()
wave_data["time_of_day"] = tod(wave_data["session_start"])

# ── Config ────────────────────────────────────────────────────────────────────
# (ylabel, source_df, y_col, uses_stimulus_colour)
panels = [
    ("Wave count",        wave_data,  "wave_count",           True),
    ("Fish count",        density,    "#_fish_counted",        False),
    ("NND (mm)",          density,    "meanNND_mm",            False),
    ("Polarization",      density,    "meanPolarization_total",False),
    ("O2 (mg/L)",         o2_temp,    "O2_mg_L",              False),
    ("Temperature (°C)",  o2_temp,    "temp_C",               False),
    ("Turbidity (NTU)",   turbidity,  "turbidity_NTU",        False),
]

stim_colors   = {"shot": "#E05C2A", "visual": "#2A7FE0"}
session_color = "#5A5A8A"
tick_hours    = range(8, 19, 2)
all_sites     = sorted(sessions["site"].dropna().unique())

# ── One figure per site ───────────────────────────────────────────────────────
for site in all_sites:
    fig, axes = plt.subplots(7, 1, figsize=(7, 20), sharex=True)
    fig.suptitle(
        f"Variation over time of day — {site.replace('_', ' ').title()}",
        fontsize=13, y=1.01,
    )

    for ax, (ylabel, src, ycol, use_stim) in zip(axes, panels):
        if use_stim:
            sub = src[src["site"] == site]
            if sub.empty:
                ax.text(0.5, 0.5, "No wave count data for this site",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=9, color="grey", style="italic")
            else:
                for stype, color in stim_colors.items():
                    pts = sub[(sub["stimulus_type"] == stype) & sub[ycol].notna()]
                    if not pts.empty:
                        ax.scatter(pts["time_of_day"], pts[ycol],
                                   color=color, s=45, alpha=0.8,
                                   edgecolors="white", linewidths=0.4)
        else:
            sub = src[src["site"] == site] if "site" in src.columns else src
            pts = sub[sub[ycol].notna() & sub["time_of_day"].notna()]
            if not pts.empty:
                ax.scatter(pts["time_of_day"], pts[ycol],
                           color=session_color, s=35, alpha=0.75,
                           edgecolors="white", linewidths=0.3)

        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("Time of day (h)", fontsize=10)
    axes[-1].set_xticks(list(tick_hours))
    axes[-1].set_xticklabels([f"{h:02d}:00" for h in tick_hours], fontsize=9)

    # Legend
    stim_handles = [
        mlines.Line2D([], [], color=c, marker="o", linestyle="None",
                      markersize=7, label=s)
        for s, c in stim_colors.items()
    ]
    stim_handles.append(
        mlines.Line2D([], [], color=session_color, marker="o", linestyle="None",
                      markersize=7, label="other variables")
    )
    fig.legend(handles=stim_handles, title="Data", loc="upper right",
               bbox_to_anchor=(1.18, 1.0), frameon=False, fontsize=9)

    plt.tight_layout()
    out_dir = paths.ROOT / "figures" / "04_03_variation_over_time_of_day"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{site}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")

# ── All sites merged: 7 panels, colour = site ─────────────────────────────────
site_colors = {
    "cowboy_hills": "#E05C2A",
    "guano_tree":   "#2A7FE0",
    "small_inlet":  "#2AAE5C",
    "small_bridge": "#9B59B6",
    "big_bridge":   "#F0A500",
}
stim_markers = {"shot": "o", "visual": "^"}

fig, axes = plt.subplots(7, 1, figsize=(7, 20), sharex=True)
fig.suptitle("Variation over time of day — all sites", fontsize=13, y=1.01)

for ax, (ylabel, src, ycol, use_stim) in zip(axes, panels):
    if use_stim:
        for site, color in site_colors.items():
            sub = src[src["site"] == site]
            for stype, marker in stim_markers.items():
                pts = sub[(sub["stimulus_type"] == stype) & sub[ycol].notna()]
                if not pts.empty:
                    ax.scatter(pts["time_of_day"], pts[ycol],
                               color=color, marker=marker, s=45, alpha=0.8,
                               edgecolors="white", linewidths=0.4)
    else:
        for site, color in site_colors.items():
            sub = src[src["site"] == site] if "site" in src.columns else src
            pts = sub[sub[ycol].notna() & sub["time_of_day"].notna()]
            if not pts.empty:
                ax.scatter(pts["time_of_day"], pts[ycol],
                           color=color, s=35, alpha=0.75,
                           edgecolors="white", linewidths=0.3)

    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

axes[-1].set_xlabel("Time of day (h)", fontsize=10)
axes[-1].set_xticks(list(tick_hours))
axes[-1].set_xticklabels([f"{h:02d}:00" for h in tick_hours], fontsize=9)

# Legend: site colours + stimulus markers
site_handles = [
    mlines.Line2D([], [], color=c, marker="o", linestyle="None",
                  markersize=7, label=s.replace("_", " ").title())
    for s, c in site_colors.items()
]
stim_handles = [
    mlines.Line2D([], [], color="grey", marker=m, linestyle="None",
                  markersize=7, label=f"{s} (wave count)")
    for s, m in stim_markers.items()
]
fig.legend(handles=site_handles + stim_handles, title="Site / Stimulus",
           loc="upper right", bbox_to_anchor=(1.22, 1.0), frameon=False, fontsize=9)

plt.tight_layout()
out = out_dir / "all_sites.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
