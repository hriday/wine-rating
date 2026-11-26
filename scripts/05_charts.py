"""
Phase 5: deck-ready charts, 16:9 at 1920x1080, from the CSVs in outputs/results/.

Design rules (from the dataviz guidance): each region keeps ONE colour in every chart;
regions are shown as small multiples (one panel each, titled with the region name) rather
than seven colours in one plot; thin marks, light grid, no dual axes; numbers only where
they carry the point. The palette was checked for colour-blind separation.

Run from the project root:   .venv/bin/python scripts/05_charts.py
Needs: 03_build_features.py, 04_models.py, 04b_interpret.py, 04c_predict_recent.py run first.
Outputs: outputs/charts/01_harvest_rain.png ... 07_okanagan.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

R = Path("outputs/results")
OUT = Path("outputs/charts")
OUT.mkdir(parents=True, exist_ok=True)

# --- Style tokens -------------------------------------------------------------------
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
REGION_COLOR = {  # categorical slots 1-7, fixed order, same in every chart
    "bordeaux": "#2a78d6", "burgundy": "#eb6834", "mosel": "#1baf7a", "napa": "#eda100",
    "barossa": "#e87ba4", "douro": "#008300", "okanagan": "#6250d6",
}
MAIN = ["bordeaux", "burgundy", "mosel", "napa", "barossa", "douro"]
BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SOURCE = "Weather: Open-Meteo historical reanalysis. Scores: Wine Spectator vintage charts."

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 16, "axes.titlesize": 20, "axes.labelsize": 17,
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 16,
})


def figure(title, subtitle, nrows=1, ncols=1, **kw):
    """1920x1080 figure with a headline title, a plain-language subtitle and a source line."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(19.2, 10.8), dpi=100, **kw)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.11, hspace=0.45, wspace=0.22)
    fig.text(0.04, 0.94, title, fontsize=34, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.875, subtitle, fontsize=19, color=INK2, va="top")
    fig.text(0.04, 0.025, SOURCE, fontsize=13, color=MUTED)
    return fig, axes


def panel_title(ax, region):
    """Region name as a direct label, so identity never relies on colour alone."""
    ax.set_title(region.capitalize(), loc="left", color=INK, fontsize=20, fontweight="bold", pad=10)


def signed(v, nd=1):
    """+1.7 / −1.0 / 0.0 with a real minus sign (and no '+-0.0')."""
    v = round(v, nd)
    if v == 0:
        return f"{0:.{nd}f}"
    return f"{'+' if v > 0 else '−'}{abs(v):.{nd}f}"




def save(fig, name):
    fig.savefig(OUT / name, dpi=100)
    plt.close(fig)
    print("saved", OUT / name)


feats = pd.read_csv(R / "features_all.csv")
rated = pd.read_csv(R / "modelling_table.csv")

# --- 1. Harvest rain vs score -------------------------------------------------------
lc = pd.read_csv(R / "linear_coefficients.csv")
hr = lc[lc.feature == "harvest_rain"]
n_pen = int(((hr.clear == "yes") & (hr.coef < 0)).sum())
n_ben = int(((hr.clear == "yes") & (hr.coef > 0)).sum())
fig, axes = figure("Rain at harvest costs points",
                   "Each dot is one vintage; six original study regions shown. Across all "
                   f"{len(hr)} critic charts, {n_pen} show a clear harvest-rain penalty "
                   f"and {n_ben if n_ben else 'none'} a benefit.", 2, 3, sharey=True)
for ax, region in zip(axes.flat, MAIN):
    d = rated[rated.region == region]
    c = REGION_COLOR[region]
    ax.scatter(d.harvest_rain, d.score, s=70, color=c, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    slope, icept = np.polyfit(d.harvest_rain, d.score, 1)
    xs = np.linspace(d.harvest_rain.min(), d.harvest_rain.max(), 50)
    ax.plot(xs, icept + slope * xs, color=INK2, linewidth=2, zorder=2)
    panel_title(ax, region)
    ax.set_title(f"{signed(slope * 10)} pts per 10 mm", loc="right", fontsize=17, color=INK, pad=10)
    ax.set_xlabel("Rain in the 2 harvest months (mm)")
for ax in axes[:, 0]:
    ax.set_ylabel("Vintage score")
save(fig, "01_harvest_rain.png")

# --- 2. Growing-season warming --------------------------------------------------------
base = feats[feats.vintage.between(1951, 1980)].groupby("region").season_tavg.mean()
feats["anom"] = feats.season_tavg - feats.region.map(base)
order = list(REGION_COLOR)
# Only the original study regions have weather back to 1951; regions added later start in 1990.
recent = feats[(feats.vintage >= 2016) & feats.region.isin(order)].groupby("region").anom.mean()
# For every region (all 56), compare 2016-25 with the 1991-2020 normal instead.
n91 = feats[feats.vintage.between(1991, 2020)].groupby("region").season_tavg.mean()
r16 = feats[feats.vintage >= 2016].groupby("region").season_tavg.mean()
n_warmer, n_all = int(((r16 - n91) > 0).sum()), int(n91.notna().sum())
warm = recent[recent >= 0.5]
flat = [r.capitalize() for r in recent[recent < 0.5].index]
fig, axes = figure(f"{len(warm)} of {len(recent)} regions' growing seasons are "
                   f"{warm.min():.1f}–{warm.max():.1f} °C warmer"
                   + (f"; {' and '.join(flat)} {'is' if len(flat) == 1 else 'are'} not" if flat else ""),
                   "Growing-season mean temperature vs. each region's 1951–1980 average. "
                   "Thin line: each year. Thick line: 10-year average.\n"
                   f"Across all {n_all} regions in the study, {n_warmer} had warmer 2016–25 "
                   "seasons than their 1991–2020 normal.",
                   2, 4, sharex=True, sharey=True)
fig.subplots_adjust(top=0.78)  # room for the two-line subtitle
for ax, region in zip(axes.flat, order):
    d = feats[feats.region == region].sort_values("vintage")
    c = REGION_COLOR[region]
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.plot(d.vintage, d.anom, color=c, linewidth=1, alpha=0.45)
    ax.plot(d.vintage, d.anom.rolling(10, center=True, min_periods=5).mean(), color=c, linewidth=3)
    ax.text(0.04, 0.88, f"{signed(recent[region])} °C (2016–25)", transform=ax.transAxes,
            fontsize=16, color=INK)
    panel_title(ax, region)
axes.flat[-1].axis("off")
axes.flat[-1].text(0.0, 0.5, "Okanagan has no ratings yet,\nbut its weather is in every\n"
                   "chart and every forecast.", fontsize=17, color=INK2, va="center")
for ax in axes[:, 0]:
    ax.set_ylabel("°C vs. 1951–80")
save(fig, "02_warming.png")

# --- 3. Model comparison --------------------------------------------------------------
m = pd.read_csv(R / "metrics_regression.csv")
rows = [("reg_pooled", "Region mean", "Region average (baseline)"),
        ("reg_pooled", "Linear (3 features)", "Linear formula, 3 features"),
        ("reg_pooled", "Ridge (all features)", "Ridge, all features"),
        ("reg_pooled", "CatBoost (tuned)", "CatBoost (tuned)"),
        ("reg_pooled", "TabPFN", "TabPFN"),
        ("reg_pooled", "TabICL", "TabICL"),
        ("reg_pooled_year", "TabICL", "TabICL + year trend")]
n_charts = rated.region.nunique()
test_from = 2016  # 04_models.py's temporal split: the latest 10 vintages
fig, ax = figure("Weather trims the typical miss a little; no model clearly wins",
                 f"Average miss in score points (lower is better), all {n_charts} critic charts "
                 "pooled. Recent scores bunch together, so misses look smaller there,\n"
                 f"but trained only on vintages before {test_from}, most models scored the "
                 "latest decade too low.")
fig.subplots_adjust(left=0.24)
for i, (exp, model, label) in enumerate(rows):
    sel = m[(m.experiment == exp) & (m.model == model)].set_index("eval").MAE
    y = len(rows) - 1 - i
    ax.plot([sel["lovo"], sel["temporal"]], [y, y], color=GRID, linewidth=6, zorder=1,
            solid_capstyle="round")
    ax.scatter(sel["lovo"], y, s=220, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3,
               label="Hold out one year at a time" if i == 0 else None)
    ax.scatter(sel["temporal"], y, s=220, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3,
               label=f"Predict the latest 10 years ({test_from}–{test_from + 9})" if i == 0 else None)
    if label in ("Region average (baseline)", "TabICL + year trend"):
        if f"{sel['lovo']:.1f}" == f"{sel['temporal']:.1f}":   # dots overlap: one label
            ax.text(sel[["lovo", "temporal"]].mean(), y + 0.28, f"{sel['lovo']:.1f}",
                    ha="center", fontsize=16, color=INK)
        else:
            for v in (sel["lovo"], sel["temporal"]):
                ax.text(v, y + 0.28, f"{v:.1f}", ha="center", fontsize=16, color=INK)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[2] for r in rows][::-1], fontsize=18, color=INK)
ax.set_xlabel("Mean absolute error (score points)")
ax.set_xlim(2.0, 3.6)
ax.grid(axis="y", visible=False)
ax.legend(loc="upper left", fontsize=17)
save(fig, "03_model_comparison.png")

# --- 4. Predicted vs actual with 10-90% band ----------------------------------------
p = pd.read_csv(R / "predictions_reg_pooled.csv")
p = p[(p.model == "TabICL") & p.split.str.startswith("lovo")]
cov = ((p.y >= p.q10) & (p.y <= p.q90)).mean()
fig, axes = figure(f"The 80% band caught {cov:.0%} of real scores, but it is wide",
                   "TabICL, each year predicted without seeing it. Shaded: 10–90% predicted "
                   "range. Line: median prediction. Dots: actual score.", 2, 3, sharey=True)
for ax, region in zip(axes.flat, MAIN):
    d = p[p.region == region].sort_values("vintage")
    c = REGION_COLOR[region]
    ax.fill_between(d.vintage, d.q10, d.q90, color=c, alpha=0.22, linewidth=0)
    ax.plot(d.vintage, d.q50, color=c, linewidth=2)
    ax.scatter(d.vintage, d.y, s=45, color=INK, zorder=3)
    inside = ((d.y >= d.q10) & (d.y <= d.q90)).sum()
    ax.text(0.97, 0.06, f"{inside} of {len(d)} inside", transform=ax.transAxes, ha="right",
            fontsize=16, color=INK)
    panel_title(ax, region)
for ax in axes[:, 0]:
    ax.set_ylabel("Vintage score")
save(fig, "04_predicted_vs_actual.png")

# --- 5. Feature importance -----------------------------------------------------------
pi = pd.read_csv(R / "permutation_importance.csv")
pi = pi[pi.model == "TabPFN"]
cols = ["pooled"] + MAIN
grid = pi.pivot(index="feature", columns="scope", values="importance")[cols]
grid = grid.where(grid >= 0.1, 0)  # below 0.1 points = noise; show as blank
names = {"gdd": "Heat accumulation (GDD)", "season_tavg": "Season temperature",
         "harvest_rain": "Harvest rain", "winter_rain": "Winter rain",
         "flowering_rain": "Flowering rain", "heat_days": "Days over 35 °C",
         "frost_days": "Spring frost days", "diurnal_range": "Day–night swing",
         "winter_min_tmin": "Coldest winter night", "harvest_tmax_max": "Hottest harvest day"}
grid = grid.loc[grid.max(axis=1).sort_values(ascending=False).index]
fig, ax = figure("Warmth and harvest rain matter most, mainly in Bordeaux and Burgundy",
                 "Points of accuracy lost when one feature is scrambled (TabPFN, measured on "
                 "held-out years). Blank = no measurable help.")
fig.subplots_adjust(left=0.22, right=0.95)
cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
vmax = grid.values.max()
ax.imshow(grid.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        v = grid.values[i, j]
        if v >= 0.1:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=17,
                    color="white" if v > vmax * 0.5 else INK)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([f"All {rated.region.nunique()} charts"] + [r.capitalize() for r in MAIN], fontsize=18, color=INK)
ax.xaxis.tick_top()
ax.set_yticks(range(len(grid)))
ax.set_yticklabels([names[f] for f in grid.index], fontsize=18, color=INK)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
save(fig, "05_feature_importance.png")

# --- 6. Forecasts for unrated vintages ------------------------------------------------
fc = pd.read_csv(R / "forecast_recent.csv")
fc = fc[fc.region.isin(MAIN)]  # deck chart: the six original study regions (all 37 are on the site)
fc["order"] = fc.region.map({r: i for i, r in enumerate(MAIN)})
fc = fc.sort_values(["order", "vintage"]).reset_index(drop=True)
recent_avg = rated[rated.vintage >= 2014].groupby("region").score.mean()
fig, ax = figure("Forecasts for vintages not yet scored",
                 "TabICL (weather + region + year trend), trained on all 1,004 rated vintages. "
                 "Line: 10–90% range. Dot: median.")
fig.subplots_adjust(left=0.17, top=0.78)
for i, r in fc.iterrows():
    y = len(fc) - 1 - i
    c = REGION_COLOR[r.region]
    ax.plot([r.q10, r.q90], [y, y], color=c, linewidth=3, solid_capstyle="round", zorder=2)
    ax.scatter(r.q50, y, s=200, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.scatter(recent_avg[r.region], y, marker="|", s=500, color=INK2, linewidth=2, zorder=2,
               label="Region's average score, last 10 rated years" if i == 0 else None)
    if not np.isnan(r.prelim_low):
        ax.plot([r.prelim_low, r.prelim_high], [y - 0.3, y - 0.3], color=INK, linewidth=5,
                solid_capstyle="butt", zorder=2,
                label="Critics' early (barrel-sample) range" if r.region == "napa" else None)
ax.set_yticks(range(len(fc)))
ax.set_yticklabels([f"{r.capitalize()} {v}" for r, v in zip(fc.region, fc.vintage)][::-1],
                   fontsize=18, color=INK)
ax.set_xlabel("Vintage score")
ax.grid(axis="y", visible=False)
fig.legend(loc="upper left", bbox_to_anchor=(0.165, 0.845), fontsize=16, ncol=2)
save(fig, "06_forecasts.png")

# --- 7. Okanagan -------------------------------------------------------------------------
ok = pd.read_csv(R / "forecast_okanagan.csv")
ok = ok[ok.vintage >= 1990]
c = REGION_COLOR["okanagan"]
mt = pd.read_csv(R / "modelling_table.csv")
mt = mt[(mt.in_main_chart == 1) & mt.score.notna()]
n_cold = int((mt.winter_min_tmin <= -22).sum())
typical = mt.groupby("region").score.mean().median()
fig, (ax1, ax2) = figure("Okanagan: recent seasons look good, but the model barely knows freezes",
                         f"Weather-only estimate, learned from {mt.region.nunique()} critic charts "
                         "(no critic scores the Okanagan). "
                         f"Only {n_cold} of their {len(mt):,} vintages had a winter below −22 °C.",
                         2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
fig.subplots_adjust(hspace=0.25)
ax1.axhline(typical, color=MUTED, linewidth=1)
ax1.fill_between(ok.vintage, ok.est_q10, ok.est_q90, color=c, alpha=0.2, linewidth=0)
ax1.plot(ok.vintage, ok.est_q50, color=c, linewidth=2.5, marker="o", markersize=7)
ax1.set_ylabel("Estimated score\n(weather only)")
ax1.text(1990.3, ok.est_q10.min(), f"Grey line: a typical critic-scored region ({typical:.0f})",
         fontsize=15, color=INK2, va="bottom")
bars = ax2.bar(ok.vintage, ok.winter_min_tmin, color=np.where(ok.winter_min_tmin <= -22, INK, GRID),
               width=0.7)
ax2.axhline(-22, color=INK2, linewidth=1.5, linestyle=(0, (4, 3)))
ax2.text(2003, -24.5, "Dashed line ≈ −22 °C: risk of bud and vine damage", fontsize=15,
         color=INK2, va="top")
ax2.set_ylabel("Coldest winter\nnight (°C)")
ax2.set_xlabel("Vintage")
for _, r in ok[ok.winter_min_tmin <= -22].iterrows():
    ax2.text(r.vintage, r.winter_min_tmin - 1.0, signed(r.winter_min_tmin, 0), ha="center",
             va="top", fontsize=14, color=INK)
ax2.set_ylim(ok.winter_min_tmin.min() - 5, 0)
save(fig, "07_okanagan.png")
