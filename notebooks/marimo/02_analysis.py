# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.20.2",
#     "pyzmq>=27.1.0",
# ]
# ///

import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Fish Collective Waving — Statistical Analysis
    **Data:** 229 stimulus trials across 38 sessions at 5 sites (May 2023)
    **Unit of analysis:** one row per stimulus trial (shot or visual)
    """)
    return


@app.cell
def _():
    import marimo as mo
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path("../..").resolve()))

    import numpy as np
    import pandas as pd
    import seaborn as sns
    from scipy import stats
    import statsmodels.formula.api as smf
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from src import paths

    df = pd.read_parquet(paths.MERGED_ALL)
    df["time_of_day"] = df["session_start"].dt.hour + df["session_start"].dt.minute / 60
    df["wave_count"]  = df["wave_count"].astype(float)
    df["log_wave"]    = np.log1p(df["wave_count"])
    return PCA, StandardScaler, df, mo, np, paths, pd, smf, sns, stats


# ── 1. Correlations ────────────────────────────────────────────────────────────
@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Spearman Correlations

    **Logic:** Before any modelling, we ask a simple question: which variables move together
    with wave count? Spearman rank correlation is used (rather than Pearson) because wave count
    is a skewed count variable and the relationships may be non-linear. We test all continuous
    environmental and density predictors, plus time of day.

    We use complete cases only (rows where all variables are non-missing), giving n=184 trials.
    Significance thresholds: * p<0.05, ** p<0.01, *** p<0.001.
    """)
    return


@app.cell
def _(df, mo, stats):
    _cols   = ["wave_count", "o2_mean", "temp_mean", "turbidity_mean",
               "fish_count_mean", "NND_mm_mean", "polarization_mean", "time_of_day"]
    _labels = ["Wave count", "O2", "Temp", "Turbidity",
               "Fish count", "NND", "Polarization", "Time of day"]
    _sub = df[_cols].dropna()
    _wc  = _sub["wave_count"].values

    _rows = []
    for _col, _lbl in zip(_cols[1:], _labels[1:]):
        _r, _p = stats.spearmanr(_wc, _sub[_col].values)
        _sig = "***" if _p < 0.001 else ("**" if _p < 0.01 else ("*" if _p < 0.05 else ""))
        _rows.append({"Variable": _lbl, "Spearman r": round(_r, 3),
                      "p-value": round(_p, 4), "sig": _sig})

    mo.ui.table(_rows, label=f"Correlations with wave count (n={len(_sub)})")
    return


@app.cell
def _(mo, paths):
    mo.hstack([
        mo.image(str(paths.ROOT / "figures/05_01_correlations/correlation_heatmap.png"), width=500),
        mo.image(str(paths.ROOT / "figures/05_01_correlations/pairwise_scatter.png"),    width=500),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Interpretation:** Three variables show significant bivariate correlations with wave count:

    - **Polarization (r=−0.36***):** The strongest predictor. More polarized schools (fish
      swimming in the same direction) produce *fewer* waves. This suggests that a well-organised,
      directionally aligned group is less reactive — or that waving disrupts alignment.
    - **Fish count (r=+0.29***):** Larger groups wave more. This is consistent with a
      cascade/contagion model where more individuals increase the probability of a wave spreading.
    - **Temperature (r=+0.22**):** Warmer water is associated with more waving. Temperature
      may act as a proxy for metabolic rate or time of day (temperature peaks at midday).
    - **Time of day (r=−0.18*):** Waving declines through the day, hinting at a morning peak.
    - **O2, NND, Turbidity:** No significant bivariate relationship with wave count. This is
      surprising for O2 given the exploratory scatter plots — likely because session-level O2
      averages mask within-session variation, and site confounding blurs the signal.
    """)
    return


# ── 2. Stimulus type comparison ────────────────────────────────────────────────
@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Stimulus Type Comparison (shot vs visual)

    **Logic:** Each session included both acoustic (gunshot) and visual stimuli. We want to
    know whether the two stimulus types elicit different numbers of waves. Because wave count
    is non-normally distributed and sample sizes are unequal across sites, we use the
    **Mann-Whitney U test** (non-parametric). Effect size is reported as **rank-biserial r**
    (ranges −1 to +1; r=0.3 is considered medium, r=0.5 large).

    We test both pooled across all sites and separately per site, since the exploratory plots
    suggested site-level differences in stimulus sensitivity.
    """)
    return


@app.cell
def _(df, mo, stats):
    def _mw(a, b):
        res = stats.mannwhitneyu(a, b, alternative="two-sided")
        return res.statistic, res.pvalue, 1 - (2 * res.statistic) / (len(a) * len(b))

    def _stars(p):
        return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))

    _dw    = df[df["wave_count"].notna()]
    _sites = sorted(_dw["site"].dropna().unique())
    _rows  = []

    _s = _dw.loc[_dw["stimulus_type"] == "shot",   "wave_count"].values
    _v = _dw.loc[_dw["stimulus_type"] == "visual", "wave_count"].values
    _U, _p, _r = _mw(_s, _v)
    _rows.append({"Site": "All sites", "n_shot": len(_s), "n_visual": len(_v),
                  "U": int(_U), "p": round(_p, 4), "r": round(_r, 3), "sig": _stars(_p)})

    for _site in _sites:
        _sd = _dw[_dw["site"] == _site]
        _sv = _sd.loc[_sd["stimulus_type"] == "shot",   "wave_count"].values
        _vv = _sd.loc[_sd["stimulus_type"] == "visual", "wave_count"].values
        if len(_sv) > 0 and len(_vv) > 0:
            _U2, _p2, _r2 = _mw(_sv, _vv)
            _rows.append({"Site": _site.replace("_", " ").title(),
                          "n_shot": len(_sv), "n_visual": len(_vv),
                          "U": int(_U2), "p": round(_p2, 4),
                          "r": round(_r2, 3), "sig": _stars(_p2)})

    mo.ui.table(_rows, label="Mann-Whitney U (rank-biserial r = effect size)")
    return


@app.cell
def _(mo, paths):
    mo.hstack([
        mo.image(str(paths.ROOT / "figures/05_02_stimulus_comparison/all_sites.png"), width=300),
        mo.image(str(paths.ROOT / "figures/05_02_stimulus_comparison/by_site.png"),   width=600),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Interpretation:** Pooled across all sites, visual stimuli elicit significantly more
    waves than acoustic (p<0.001, r=0.31 — medium effect). However, this overall pattern
    masks striking site-level differences:

    - **Small Bridge (r=0.71***):** The largest effect by far. Visual stimuli produce
      dramatically more waves than shots here. This site is also an environmental outlier
      (higher O2, cooler water, more spread-out fish), suggesting the population may be
      less stressed and therefore more selectively responsive to stimulus type.
    - **Small Inlet (r=0.39**):** Moderate effect in the same direction.
    - **Cowboy Hills (ns):** No difference between stimulus types. This is the site with
      the lowest O2 and highest wave counts overall — under severe hypoxic stress, fish
      may wave indiscriminately regardless of stimulus type.

    This pattern raises an interesting hypothesis: **stimulus selectivity decreases under
    hypoxic stress** — fish under oxygen stress wave in response to anything, while fish
    in better conditions are more selective.
    """)
    return


# ── 3. Environmental GLM ───────────────────────────────────────────────────────
@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Negative Binomial GLM

    **Logic:** Correlations only capture pairwise relationships. To understand the *independent*
    contribution of each predictor while controlling for the others, we fit a **Generalised
    Linear Model (GLM)**. Wave count is a non-negative integer with high variance (variance >> mean),
    so we use a **Negative Binomial** distribution rather than Poisson (which assumes variance = mean).

    We fit two nested models to test how much density metrics add beyond environment alone:
    - **Model 1 (Env only):** O2, temperature, turbidity, stimulus type
    - **Model 2 (Full):** adds fish count, NND, polarization, time of day

    Coefficients are reported as **Incidence Rate Ratios (IRR = exp(coef))**: IRR=1.5 means
    that predictor is associated with 50% more waves; IRR=0.8 means 20% fewer waves.
    Model fit is compared via AIC (lower = better).
    """)
    return


@app.cell
def _(df, mo, np, smf):
    _nice = {
        "o2_mean": "O2", "temp_mean": "Temp", "turbidity_mean": "Turbidity",
        "stimulus_type[T.visual]": "Stimulus: visual", "fish_count_mean": "Fish count",
        "NND_mm_mean": "NND", "polarization_mean": "Polarization", "time_of_day": "Time of day",
    }
    _formulas = {
        "Env only": ("wave_count ~ o2_mean + temp_mean + turbidity_mean + stimulus_type"),
        "Full":     ("wave_count ~ o2_mean + temp_mean + turbidity_mean + stimulus_type"
                     " + fish_count_mean + NND_mm_mean + polarization_mean + time_of_day"),
    }
    _rows = []
    for _mname, _formula in _formulas.items():
        _fit = smf.negativebinomial(_formula, data=df).fit(disp=False)
        for _k in _fit.params.index:
            if _k in ("Intercept", "alpha"):
                continue
            _irr = np.exp(_fit.params[_k])
            _lo  = np.exp(_fit.conf_int().loc[_k, 0])
            _hi  = np.exp(_fit.conf_int().loc[_k, 1])
            _p   = _fit.pvalues[_k]
            _sig = "***" if _p < 0.001 else ("**" if _p < 0.01 else ("*" if _p < 0.05 else ""))
            _rows.append({"Model": _mname, "Predictor": _nice.get(_k, _k),
                          "IRR": round(_irr, 3), "95% CI": f"[{_lo:.3f}, {_hi:.3f}]",
                          "p": round(_p, 4), "sig": _sig, "AIC": round(_fit.aic, 1)})

    mo.ui.table(_rows, label="GLM coefficients (IRR>1 → more waves, IRR<1 → fewer waves)")
    return


@app.cell
def _(mo, paths):
    mo.image(str(paths.ROOT / "figures/05_03_glm/forest_plots.png"), width=750)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Interpretation:**

    The full model (AIC=1421.9) fits substantially better than the environment-only model
    (AIC=1451.0), confirming that group density metrics carry independent explanatory power.

    Key findings from the full model:
    - **Visual stimulus (IRR=1.41***):** Visual stimuli produce ~41% more waves than acoustic,
      controlling for all other predictors.
    - **Temperature (IRR=1.40***):** Each 1°C increase is associated with ~40% more waves.
      This likely reflects a combination of metabolic effects and the fact that temperature
      co-varies with time of day and site.
    - **Fish count (IRR=1.001***):** Small but highly significant — each additional fish
      slightly increases wave count, consistent with a social contagion mechanism.
    - **Polarization (IRR=0.59**):** A one-unit increase in polarization (scale 0–1) is
      associated with ~41% fewer waves, confirming the bivariate correlation.
    - **Time of day (IRR=0.94**):** Each hour later in the day reduces wave count by ~6%.
    - **O2 (IRR=1.95*, positive):** Counterintuitively, higher O2 is associated with *more*
      waves in this model. This is likely a **site confound** — Small Bridge has both higher
      O2 and more pronounced stimulus-driven waving — rather than a true causal effect.
    - **NND and turbidity:** Non-significant once other predictors are controlled.
    """)
    return


# ── 4. Mixed model ─────────────────────────────────────────────────────────────
@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Linear Mixed Model — site as random intercept

    **Logic:** The GLM treats all 229 trials as independent, but trials from the same site
    share environmental and population characteristics — they are not truly independent.
    A **linear mixed model (LMM)** accounts for this by adding a **random intercept for site**,
    which absorbs the baseline waving level of each site before estimating fixed effects.

    Because a full Negative Binomial GLMM is difficult to fit with only 3 sites contributing
    wave count data (too few groups for a stable random effect), we use a pragmatic approximation:
    model **log(wave_count + 1)** with a Gaussian LMM. This log-transformation stabilises
    variance and makes the Gaussian assumption more plausible.

    The **Intraclass Correlation (ICC)** quantifies what fraction of total variance is
    explained by site membership (0 = site adds nothing; 1 = all variation is between sites).
    """)
    return


@app.cell
def _(df, mo, smf):
    _cols  = ["log_wave", "o2_mean", "temp_mean", "turbidity_mean", "stimulus_type",
              "fish_count_mean", "NND_mm_mean", "polarization_mean", "time_of_day", "site"]
    _dfit  = df[_cols].dropna().reset_index(drop=True)
    _formula = ("log_wave ~ o2_mean + temp_mean + turbidity_mean + stimulus_type"
                " + fish_count_mean + NND_mm_mean + polarization_mean + time_of_day")
    _fit   = smf.mixedlm(_formula, data=_dfit, groups=_dfit["site"]).fit(reml=False)
    _icc   = float(_fit.cov_re.iloc[0, 0]) / (float(_fit.cov_re.iloc[0, 0]) + _fit.scale)
    _nice  = {
        "o2_mean": "O2", "temp_mean": "Temp", "turbidity_mean": "Turbidity",
        "stimulus_type[T.visual]": "Stimulus: visual", "fish_count_mean": "Fish count",
        "NND_mm_mean": "NND", "polarization_mean": "Polarization", "time_of_day": "Time of day",
    }
    _rows = []
    for _k in _fit.fe_params.index:
        if _k == "Intercept":
            continue
        _coef = _fit.fe_params[_k]
        _lo   = _fit.conf_int().loc[_k, 0]
        _hi   = _fit.conf_int().loc[_k, 1]
        _p    = _fit.pvalues[_k]
        _sig  = "***" if _p < 0.001 else ("**" if _p < 0.01 else ("*" if _p < 0.05 else ""))
        _rows.append({"Predictor": _nice.get(_k, _k), "Coef": round(_coef, 3),
                      "95% CI": f"[{_lo:.3f}, {_hi:.3f}]", "p": round(_p, 4), "sig": _sig})

    mo.vstack([
        mo.md(f"**AIC:** {_fit.aic:.1f} | **Site ICC:** {_icc:.3f} "
              f"({_icc*100:.1f}% of variance explained by site)"),
        mo.ui.table(_rows, label="Fixed effects (log scale)"),
    ])
    return


@app.cell
def _(mo, paths):
    mo.image(str(paths.ROOT / "figures/05_04_mixed_model/mixed_model.png"), width=750)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Interpretation:**

    The **site ICC = 0** — the random intercept variance is effectively zero. This means
    that once the fixed predictors (O2, temp, fish count, etc.) are included, site membership
    adds no additional explanatory power. In other words, the differences between sites are
    *already captured* by the measured variables.

    However, this result should be interpreted cautiously: with only **3 sites** contributing
    wave count data (Cowboy Hills, Small Bridge, Small Inlet), the model has too few groups
    to reliably estimate a random effect. The ICC = 0 is as likely to reflect underpowering
    as it is to reflect genuine absence of site effects.

    The **fixed effects are consistent with the GLM**, confirming the robustness of the findings:
    visual stimulus, temperature, fish count, polarization, and time of day all remain
    significant predictors after accounting for site structure.
    """)
    return


# ── 5. Interactions ────────────────────────────────────────────────────────────
@app.cell
def _(mo):
    mo.md(r"""
    ## 5. O2 × Density Interaction

    **Logic:** The exploratory scatter plots (04_02) suggested that waving may peak at
    *intermediate* fish density rather than at the extremes — a "Goldilocks" pattern. This
    could reflect an interaction between hypoxia and crowding: low O2 and intermediate
    density may together produce the strongest wave response.

    To test this formally, we add an **interaction term (O2 × NND)** to the full GLM from
    Section 3. If the interaction is significant, it means the effect of O2 on wave count
    *depends on* how spread out the fish are (NND), and vice versa. We compare models using
    AIC: if the interaction model has lower AIC (ΔAIC > 2), it is preferred.
    """)
    return


@app.cell
def _(df, mo, np, smf):
    _base = smf.negativebinomial(
        "wave_count ~ o2_mean + temp_mean + turbidity_mean + stimulus_type"
        " + fish_count_mean + NND_mm_mean + polarization_mean + time_of_day",
        data=df).fit(disp=False)
    _int  = smf.negativebinomial(
        "wave_count ~ o2_mean * NND_mm_mean + temp_mean + turbidity_mean"
        " + stimulus_type + fish_count_mean + polarization_mean + time_of_day",
        data=df).fit(disp=False)

    _rows = []
    for _key in ["o2_mean", "NND_mm_mean", "o2_mean:NND_mm_mean"]:
        _p   = _int.pvalues[_key]
        _sig = "***" if _p < 0.001 else ("**" if _p < 0.01 else ("*" if _p < 0.05 else "ns"))
        _rows.append({"Term": _key, "IRR": round(np.exp(_int.params[_key]), 3),
                      "p": round(_p, 4), "sig": _sig})

    mo.vstack([
        mo.md(f"**Base AIC:** {_base.aic:.1f} | **Interaction AIC:** {_int.aic:.1f} | "
              f"**ΔAIC:** {_base.aic - _int.aic:.1f} (negative = interaction model worse)"),
        mo.ui.table(_rows, label="Interaction terms"),
    ])
    return


@app.cell
def _(mo, paths):
    mo.image(str(paths.ROOT / "figures/05_05_interactions/o2_x_density_surface.png"), width=750)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Interpretation:**

    The interaction term (O2 × NND) is **non-significant (p=0.55)** and the interaction model
    has a *worse* AIC than the base model (ΔAIC = −1.6). The base model is preferred.

    This means the "Goldilocks density" pattern visible in the scatter plots is **not supported
    statistically** as a genuine interaction between O2 and spacing. The most likely explanation
    is that it was a visual artifact driven by site confounding: Cowboy Hills (the high-waving
    site) happens to have both low O2 and intermediate NND, making it appear as though the
    combination matters when in fact each predictor acts independently.

    The contour plot (right panel) shows the predicted wave count surface under the interaction
    model — the relatively flat gradients confirm that neither variable strongly modulates
    the other's effect once predictors are controlled.
    """)
    return


# ── 6. PCA ─────────────────────────────────────────────────────────────────────
@app.cell
def _(mo):
    mo.md(r"""
    ## 6. PCA of Predictors

    **Logic:** Several predictors are likely correlated with each other — for example, O2 and
    temperature both follow a diurnal cycle, and fish count, NND, and polarization all describe
    aspects of group structure. Highly correlated predictors in a regression cause
    **multicollinearity**, which inflates standard errors and makes coefficients unstable.

    **Principal Component Analysis (PCA)** addresses this by finding orthogonal axes
    (principal components) that capture the main directions of variation in the predictor space.
    We use PCA here for two purposes:
    1. **Visualisation:** to see how sites and wave count events cluster in predictor space.
    2. **Alternative GLM:** replace the 6 correlated raw predictors with uncorrelated PC scores
       and compare model fit (AIC) to the raw-predictor GLM.

    All predictors are z-scored before PCA so that scale differences don't dominate.
    """)
    return


@app.cell
def _(PCA, StandardScaler, df, mo, np, smf):
    _pcols  = ["o2_mean", "temp_mean", "turbidity_mean",
               "fish_count_mean", "NND_mm_mean", "polarization_mean"]
    _plabels = ["O2", "Temp", "Turbidity", "Fish count", "NND", "Polarization"]

    _sub    = df[_pcols + ["wave_count", "stimulus_type"]].dropna().reset_index(drop=True)
    _X      = StandardScaler().fit_transform(_sub[_pcols])
    _pca    = PCA()
    _scores = _pca.fit_transform(_X)
    _vexp   = _pca.explained_variance_ratio_
    _cum    = np.cumsum(_vexp)
    _ncomp  = int(np.searchsorted(_cum, 0.80)) + 1

    _var_rows  = [{"Component": f"PC{i+1}", "Variance (%)": round(v*100, 1),
                   "Cumulative (%)": round(c*100, 1)}
                  for i, (v, c) in enumerate(zip(_vexp, _cum))]
    _load_rows = []
    _load      = _pca.components_.T
    for _i, _lbl in enumerate(_plabels):
        _row = {"Variable": _lbl}
        for _j in range(_ncomp):
            _row[f"PC{_j+1}"] = round(_load[_i, _j], 3)
        _load_rows.append(_row)

    for _i in range(_ncomp):
        _sub[f"PC{_i+1}"] = _scores[:, _i]
    _pc_terms = " + ".join([f"PC{_i+1}" for _i in range(_ncomp)])
    _fit_pca  = smf.negativebinomial(
        f"wave_count ~ {_pc_terms} + stimulus_type", data=_sub).fit(disp=False)

    mo.vstack([
        mo.md(f"**Components for 80% variance:** {_ncomp} | "
              f"**GLM-PCA AIC:** {_fit_pca.aic:.1f} vs **Full GLM AIC:** 1421.9"),
        mo.hstack([
            mo.ui.table(_var_rows,  label="Variance explained"),
            mo.ui.table(_load_rows, label=f"Loadings (PC1–PC{_ncomp})"),
        ]),
    ])
    return


@app.cell
def _(mo, paths):
    mo.hstack([
        mo.image(str(paths.ROOT / "figures/05_06_pca/scree.png"),               width=280),
        mo.image(str(paths.ROOT / "figures/05_06_pca/biplot_by_site.png"),      width=340),
        mo.image(str(paths.ROOT / "figures/05_06_pca/biplot_by_wave_count.png"),width=340),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Interpretation:**

    **Variance structure:** PC1 alone explains 56% of variance — there is strong covariance
    among predictors. Three components are needed to reach 80% (88.7% with PC3).

    **What each component represents (from loadings):**
    - **PC1 (56%):** A "site character" axis. High positive loadings for Temp and NND
      (warm, spread-out fish) vs high negative loadings for O2, Polarization, Fish count
      (hypoxic, crowded, aligned schools). Small Bridge scores high on PC1 (high O2, spread out);
      Cowboy Hills scores low (low O2, crowded).
    - **PC2 (21%):** A "turbidity + fish count" axis, largely independent of O2/temperature.
    - **PC3 (12%):** Contrasts NND against turbidity and fish count.

    **Biplot:** Sites cluster distinctly along PC1 — confirming that the sites occupy
    different ecological niches. High wave-count events (yellow-red in the wave count biplot)
    do not cluster tightly, suggesting no single axis of predictor variation cleanly separates
    high from low waving.

    **GLM-PCA vs full GLM:** The PCA-based GLM (AIC=1448) performs *worse* than the raw
    predictor GLM (AIC=1421.9). PC1 — the dominant axis — is **not a significant predictor**
    of wave count (p=0.56). This confirms that the main direction of variation across sites
    is not what drives waving; instead, specific combinations of predictors (especially
    polarization, fish count, and temperature) matter more than the overall "site type".
    """)
    return


# ── Summary ────────────────────────────────────────────────────────────────────
@app.cell
def _(mo):
    mo.md(r"""
    ## Summary of Findings

    ### Strongest predictors of wave count
    | Predictor | Direction | Evidence |
    |---|---|---|
    | Polarization | ↓ negative | r=−0.36***, GLM p<0.01 — more polarised schools wave less |
    | Fish count | ↑ positive | r=+0.29***, GLM p<0.001 — larger groups wave more |
    | Temperature | ↑ positive | r=+0.22**, GLM p<0.001 — warmer conditions → more waves |
    | Time of day | ↓ negative | r=−0.18*, GLM p<0.01 — waving declines through the day |
    | Stimulus type | visual > shot | MW p<0.001, r=0.31 — visual elicits more waves overall |
    | O2 | unclear | Non-significant in correlations; positive in GLM (site-confounded) |

    ### Site differences
    - **Cowboy Hills:** highest wave counts; no stimulus-type difference (ns) — possibly driven by severe hypoxic stress making fish indiscriminately reactive
    - **Small Bridge:** strongest shot vs visual difference (r=0.71***); environmental outlier (higher O2, cooler, more spread-out fish) — population appears more selectively responsive
    - **Small Inlet:** intermediate stimulus effect (r=0.39**)
    - **Guano Tree / Big Bridge:** no wave count data collected

    ### Model comparison
    | Model | AIC | Key finding |
    |---|---|---|
    | GLM environment-only | 1451.0 | O2, temp, turbidity all significant when density excluded |
    | GLM full | **1421.9** | Best fit; polarization & fish count dominate alongside temp |
    | Mixed model (site random) | — | Site ICC ≈ 0; underpowered with only 3 sites |
    | GLM-PCA (3 components) | 1448.0 | Worse than raw predictors; dominant variance axis not predictive |
    | O2 × NND interaction | 1423.5 | Non-significant; Goldilocks pattern was a visual artifact |

    ### Open questions for David
    - Is O2 measured at a single location? Site-specific O2 data may resolve the confounding and reveal a true negative effect.
    - What makes Small Bridge ecologically distinct (higher O2, cooler, different stimulus sensitivity)?
    - Can per-trial timestamps be obtained to match each stimulus trial to a specific O2 reading?
    """)
    return


if __name__ == "__main__":
    app.run()
