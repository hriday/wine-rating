"""
Phase 5b (run before 06_export_site.py): "vintage envelope" charts, borrowed from aviation's takeoff/flight envelopes.

An aircraft envelope shows the safe zone on two axes and where you are inside it. Here:
  x = growing-season average temperature (Jones's "GST": Apr-Oct north, Oct-Apr south)
  y = harvest rain (Aug-Sep north, Feb-Mar south), on a log scale
  shading = how vintages with that weather USUALLY score, relative to their own region
  dots = each year in this region; the latest season is highlighted

Why pool all regions? One region has 20-50 scored years: far too few to draw a 2-D zone.
So we put every chart on a common footing (warmer/cooler than THAT region's normal, wetter/
drier than its usual harvest rain, score above/below its own average), learn one shape from
all 1,004 vintages, and then draw it around each region's own normal.

Smoothing method (Nadaraya-Watson kernel average): the shade at any point is a weighted
average of nearby vintages' scores, with weights falling off like a bell curve with distance.
Where few vintages are nearby the shade fades out: we don't pretend to know.

Score drift: critics score recent years higher, and recent years are warmer. To keep the
shape from just learning "later = better", the pooled year trend is removed from scores first.

Second chart: grape varieties' ripening bands (Jones 2006, approximate) against recent
Okanagan seasons, i.e. "which grapes does this season suit?".

Run from the project root:  .venv/bin/python scripts/05b_envelope.py
Needs: data/raw/weather_*.csv, outputs/results/modelling_table.csv and features_all.csv
Outputs: outputs/charts/08_envelope.png, 09_variety_fit.png,
         outputs/results/envelope_check.json, envelope_gst.csv
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

RAW, R, OUT = Path("data/raw"), Path("outputs/results"), Path("outputs/charts")
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
CRITICAL = "#c62828"           # status colour: reserved for the freeze warning
FREEZE_C = -22.0               # winter low that damages buds on most vinifera
H_T, H_R = 0.6, 0.6            # kernel widths: 0.6 C, and 0.6 doublings of harvest rain
MIN_WEIGHT = 6.0               # below this many "effective" nearby vintages, fade out
EDGE = -0.15                   # envelope edge: below this, vintages usually score under average

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 16, "axes.titlesize": 22, "axes.labelsize": 17,
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
# Diverging: orange = usually below the region's average, grey = average, blue = above.
DIVERGE = LinearSegmentedColormap.from_list("env", ["#c4531f", "#eeb08f", "#ecebe7", "#9ec5f4", "#256abf"])

# Grape ripening bands, growing-season average temperature (C). After Jones (2006),
# "Climate and terroir: impacts of climate variability and change on wine"; approximate.
VARIETIES = [
    ("Riesling", 13.0, 17.0), ("Pinot Gris", 13.0, 15.3), ("Gewürztraminer", 13.0, 15.8),
    ("Pinot Noir", 14.0, 16.0), ("Chardonnay", 14.0, 17.2), ("Sauvignon Blanc", 14.8, 17.6),
    ("Cabernet Franc", 15.5, 17.6), ("Merlot", 15.2, 18.8), ("Malbec", 15.8, 18.4),
    ("Syrah", 16.0, 19.5), ("Cabernet Sauvignon", 16.5, 19.6), ("Grenache", 17.0, 20.5),
    ("Zinfandel", 17.0, 20.8),
]


# --- 1. Jones growing-season temperature per region and vintage --------------------------
def gst_table():
    hemi = pd.read_csv("config/regions.csv").set_index("region").hemisphere
    rows = []
    for f in sorted(RAW.glob("weather_*.csv")):
        w = pd.read_csv(f, parse_dates=["date"])
        r = w.region.iloc[0]
        w["tavg"] = (w.tmax + w.tmin) / 2
        m, y = w.date.dt.month, w.date.dt.year
        if hemi[r] == "N":
            w = w.assign(vintage=y)[m.between(4, 10)]
        else:  # Oct (Y-1) .. Apr (Y) belongs to vintage Y
            w = w.assign(vintage=np.where(m >= 10, y + 1, y))[(m >= 10) | (m <= 4)]
        g = w.groupby("vintage").agg(gst=("tavg", "mean"), days=("tavg", "size"))
        g = g[g.days >= 205]  # complete seasons only (Apr-Oct = 214 days, Oct-Apr = 212/213)
        rows.append(g.gst.round(2).reset_index().assign(region=r))
    return pd.concat(rows, ignore_index=True)


gst = gst_table()
gst.to_csv(R / "envelope_gst.csv", index=False)
feat = pd.read_csv(R / "features_all.csv").merge(gst, on=["region", "vintage"])

# Each region's "normal" (1991-2020 where possible) gives the common footing.
norm = (feat[feat.vintage.between(1991, 2020)].groupby("region")
        .agg(t0=("gst", "mean"), r0=("harvest_rain", "median")))
feat = feat.join(norm, on="region")
feat["dT"] = feat.gst - feat.t0                                     # C warmer than normal
feat["dR"] = np.log2((feat.harvest_rain + 5) / (feat.r0 + 5))       # doublings vs usual rain

# --- 2. Scores on a common footing: drift removed, then "SDs above this region's average" --
rated = feat[(feat.in_main_chart == 1)].merge(
    pd.read_csv(R / "modelling_table.csv")[["region", "vintage", "score"]], on=["region", "vintage"])
rated = rated[rated.score.notna()].copy()
regs = sorted(rated.region.unique())
X = np.column_stack([(rated.region == r).astype(float) for r in regs] + [rated.vintage - 2000])
coef = np.linalg.lstsq(X, rated.score.to_numpy(float), rcond=None)[0]
rated["resid"] = rated.score - X @ coef
rated["z"] = rated.resid / rated.groupby("region").resid.transform("std")
print(f"{len(rated)} rated vintages; critics' drift removed: {coef[-1]:+.3f} points per year")


def surface(pts, dT, dR):
    """Kernel-weighted average of z at each (dT, dR); also returns the total weight."""
    wt = np.exp(-0.5 * (((dT[..., None] - pts.dT.to_numpy()) / H_T) ** 2
                        + ((dR[..., None] - pts.dR.to_numpy()) / H_R) ** 2))
    tot = wt.sum(-1)
    return (wt * pts.z.to_numpy()).sum(-1) / np.maximum(tot, 1e-9), tot


# --- 3. Honest check: does the shape predict a region it never saw? -----------------------
pred = np.empty(len(rated))
for r in regs:
    held = (rated.region == r).to_numpy()
    pred[held], _ = surface(rated[~held], rated.dT[held].to_numpy(), rated.dR[held].to_numpy())
rated["pred"] = pred
by = rated.groupby("region").apply(lambda g: g.z.corr(g.pred))
check = {"vintages": int(len(rated)), "charts": len(regs),
         "corr_pooled_held_out": round(float(rated.z.corr(rated.pred)), 2),
         "median_corr_within_chart": round(float(by.median()), 2),
         "charts_positive": int((by > 0).sum()), "edge": EDGE}
# The test that matters for an envelope: inside vs outside, scored on charts never seen.
inside = rated.pred >= EDGE
check["n_inside"], check["n_outside"] = int(inside.sum()), int((~inside).sum())
check["above_avg_inside"] = round(float((rated.z[inside] > 0).mean()), 2)
check["above_avg_outside"] = round(float((rated.z[~inside] > 0).mean()), 2)
check["mean_score_gap_points"] = round(float(rated.resid[inside].mean() - rated.resid[~inside].mean()), 1)
(R / "envelope_check.json").write_text(json.dumps(check, indent=1))
print("held-out check:", check)

# --- 4. Chart 08: the envelope for Bordeaux and the Okanagan ------------------------------
gT = np.linspace(-2.6, 3.0, 141)
gR = np.linspace(-3.5, 1.6, 141)
TT, RR = np.meshgrid(gT, gR)
Z, W = surface(rated, TT, RR)
alpha = np.clip(W / MIN_WEIGHT, 0, 1) ** 1.5          # fade where data is thin

LABELS = {"bordeaux": [1982, 1990, 2000, 2005, 2009, 2010, 2013, 2016, 1992, 2018, 2020, 2022],
          "okanagan": [1997, 2002, 2012, 2019, 2020, 2021, 2022, 2023, 2024, 2025]}
TITLES = {"bordeaux": "Bordeaux Left Bank", "okanagan": "Okanagan Valley"}

fig, axes = plt.subplots(1, 2, figsize=(19.2, 10.8), dpi=100)
fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.17, wspace=0.16)
fig.text(0.04, 0.95, "The vintage envelope: it marks where years go wrong", fontsize=34,
         fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.885, "Shading: how vintages with that weather usually score against their own "
         "region's average, learned from 1,004 rated vintages in 37 charts.\nDots: every year in "
         "this region. Faded areas: too few vintages to say.", fontsize=18, color=INK2, va="top")

norm_c = TwoSlopeNorm(vmin=-0.9, vcenter=0, vmax=0.45)
for ax, r in zip(axes, ["bordeaux", "okanagan"]):
    n0 = norm.loc[r]
    xs = n0.t0 + gT
    ys = (n0.r0 + 5) * 2 ** gR - 5
    rgba = DIVERGE(norm_c(Z))
    rgba[..., 3] = alpha
    ax.imshow(rgba, origin="lower", aspect="auto", interpolation="bilinear",
              extent=[xs[0], xs[-1], 0, 1], transform=ax.get_xaxis_transform())
    # imshow can't follow a log y-axis, so draw on a 0-1 band and map rain ticks onto it.
    ylo, yhi = gR[0], gR[-1]
    to_band = lambda mm: (np.log2((np.asarray(mm) + 5) / (n0.r0 + 5)) - ylo) / (yhi - ylo)
    cs = ax.contour(TT + n0.t0, (RR - ylo) / (yhi - ylo), np.where(alpha > 0.6, Z, np.nan),
                    levels=[EDGE], colors=[INK], linewidths=[2.2],
                    linestyles=["-"], transform=ax.transData)
    ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(0, 1)
    ticks = [t for t in [5, 10, 20, 50, 100, 200, 400] if 0.02 < to_band(t) < 0.98]
    ax.set_yticks(to_band(ticks)); ax.set_yticklabels([f"{t}" for t in ticks])
    ax.set_xlabel("Growing-season average temperature (°C)")
    if r == "bordeaux":
        ax.set_ylabel("Harvest rain (mm, log scale)")
    ax.set_title(TITLES[r], loc="left", color=INK, fontweight="bold", pad=12)
    ax.grid(False)

    d = feat[feat.region == r]
    latest = int(d.vintage.max())
    yb = to_band(d.harvest_rain)
    ax.scatter(d.gst, yb, s=46, facecolor=SURFACE, edgecolor=INK2, linewidth=1.3, zorder=3)
    frz = d.winter_min_tmin <= FREEZE_C
    if frz.any():
        ax.scatter(d.gst[frz], yb[frz], s=190, facecolor="none", edgecolor=CRITICAL,
                   linewidth=2.2, zorder=4)
    for _, row in d[d.vintage.isin(LABELS[r])].iterrows():
        ax.annotate(str(int(row.vintage)), (row.gst, to_band(row.harvest_rain)),
                    xytext=(7, 5), textcoords="offset points", fontsize=14, color=INK2, zorder=5)
    lt = d[d.vintage == latest].iloc[0]
    ax.scatter([lt.gst], [to_band(lt.harvest_rain)], s=260, color=INK, edgecolor=SURFACE,
               linewidth=2.5, zorder=6)
    hottest_rated = rated[rated.region == r].gst.max() if r in regs else np.inf
    note = "\nhotter than any\nrated year" if lt.gst > hottest_rated else ""
    ax.annotate(f"{latest}{note}", (lt.gst, to_band(lt.harvest_rain)), xytext=(-14, -22),
                ha="right" if note else "left",
                textcoords="offset points", fontsize=18, fontweight="bold", color=INK, zorder=6)
    ax.axvline(n0.t0, color=MUTED, lw=1, ls=":", zorder=2)
    ax.text(n0.t0, 0.985, " 1991–2020 normal", transform=ax.get_xaxis_transform(),
            fontsize=13, color=MUTED, va="top")

# Legend row: explains the lines and marks in words, never colour alone.
from matplotlib.lines import Line2D  # noqa: E402
handles = [
    Line2D([], [], color=INK, lw=2.2, label="Envelope edge: outside, years usually disappoint"),
    Line2D([], [], marker="o", ls="", ms=14, color=INK, mec=SURFACE, label="Latest season"),
    Line2D([], [], marker="o", ls="", ms=13, mfc="none", mec=CRITICAL, mew=2.2,
           label=f"Winter freeze below {FREEZE_C:.0f} °C (not in the shading)"),
]
fig.legend(handles=handles, loc="lower left", ncol=3, bbox_to_anchor=(0.04, 0.055), fontsize=15)
fig.text(0.04, 0.02, "Weather: Open-Meteo historical reanalysis. Scores: Wine Spectator vintage "
         f"charts. Tested on charts it never saw: above their region's average "
         f"{check['above_avg_inside']:.0%} of the time inside the envelope, {check['above_avg_outside']:.0%} outside.",
         fontsize=13, color=MUTED)
fig.savefig(OUT / "08_envelope.png")
plt.close(fig)

# --- 5. Chart 09: which grapes suit each recent Okanagan season ---------------------------
ok = feat[feat.region == "okanagan"].set_index("vintage")
recent = list(range(2019, int(ok.index.max()) + 1))
latest = recent[-1]
vs = sorted(VARIETIES, key=lambda v: (v[1] + v[2]) / 2)
fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
fig.subplots_adjust(left=0.17, right=0.97, top=0.79, bottom=0.12)
fig.text(0.04, 0.95, f"Okanagan {latest} suited Cabernet and Syrah, and ran hot for Pinot Noir",
         fontsize=34, fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.885, "Bars: the growing-season temperature each grape ripens best in. Black line: "
         "the latest Okanagan season; dark band: the 2019-25 seasons.\nGridded weather: it "
         "may run warmer than many vineyard sites, so treat the bands as a guide.", fontsize=18, color=INK2, va="top")
for i, (name, lo, hi) in enumerate(vs):
    ax.barh(i, hi - lo, left=lo, height=0.56, color="#cde2fb", edgecolor="#6da7ec", lw=1.2)
    ax.text(lo - 0.08, i, name, ha="right", va="center", fontsize=16, color=INK)
ax.axvspan(ok.loc[1991:2020].gst.min(), ok.loc[1991:2020].gst.max(), color=GRID, alpha=0.6, zorder=0)
ax.text(ok.loc[1991:2020].gst.min() + 0.05, len(vs) - 0.35, "Okanagan range, 1991–2020",
        fontsize=13, color=INK2)
lo_r, hi_r = ok.loc[recent[:-1], "gst"].min(), ok.loc[recent[:-1], "gst"].max()
ax.axvspan(lo_r, hi_r, color=MUTED, alpha=0.22, zorder=0)
ax.text((lo_r + hi_r) / 2, -0.9, f"{recent[0]}–{recent[-2]}", ha="center", fontsize=14, color=INK2)
t_last = ok.loc[latest, "gst"]
ax.axvline(t_last, color=INK, lw=2.6, zorder=3)
ax.text(t_last + 0.06, -1.45, f"{latest}: {t_last:.1f} °C", fontsize=16, fontweight="bold", color=INK)
ax.set_ylim(-1.9, len(vs) - 0.1)
ax.set_yticks([])
ax.set_xlim(12.5, 21.5)
ax.set_xlabel("Growing-season average temperature, Apr–Oct (°C)")
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=GRID)
fig.text(0.04, 0.025, "Ripening bands after Jones (2006), approximate. Weather: Open-Meteo "
         "historical reanalysis.", fontsize=13, color=MUTED)
fig.savefig(OUT / "09_variety_fit.png")
plt.close(fig)

# Ranking printed for the site / findings: how centred is the latest season in each band?
t = ok.loc[latest, "gst"]
fit = sorted(((abs(t - (lo + hi) / 2) / ((hi - lo) / 2), n) for n, lo, hi in VARIETIES))
print(f"\nOkanagan {latest} GST {t:.1f} C. Fit by variety (0 = band centre, >1 = outside):")
for s, n in fit:
    print(f"  {n:20s} {s:4.2f}{'  outside' if s > 1 else ''}")
print("\nOkanagan recent GST:", ok.loc[recent, "gst"].round(1).to_dict())
print("Wrote outputs/charts/08_envelope.png, 09_variety_fit.png")

# --- 6. Export for the website (06_export_site.py folds this into site/data.json) ---------
# A coarser grid keeps data.json small; the site draws it as tinted cells.
sT = np.round(np.linspace(-2.6, 3.0, 29), 2)
sR = np.round(np.linspace(-3.5, 1.6, 25), 2)
sZ, sW = surface(rated, *np.meshgrid(sT, sR))
pt_z, pt_w = surface(rated, feat.dT.to_numpy(), feat.dR.to_numpy())
feat["env_z"], feat["env_w"] = np.round(pt_z, 2), np.round(pt_w, 1)
site = {
    "edge": EDGE, "min_weight": MIN_WEIGHT, "check": check,
    "dT": sT.tolist(), "dR": sR.tolist(),            # grid axes (C vs normal; doublings of rain)
    "z": np.round(sZ, 2).tolist(), "w": np.round(sW, 1).tolist(),   # z[row=dR][col=dT]
    "normals": {r: {"t0": round(float(n.t0), 2), "r0": round(float(n.r0), 1)} for r, n in norm.iterrows()},
    # Hottest/coolest season among RATED vintages, per region and overall: beyond these the
    # envelope has never been tested.
    "rated_gst": {r: [round(float(g.gst.min()), 2), round(float(g.gst.max()), 2)] for r, g in rated.groupby("region")},
    "points": {r: g[["vintage", "gst", "env_z", "env_w"]].round(2).values.tolist()
               for r, g in feat[feat.vintage >= 1980].groupby("region")},
    "varieties": [{"name": n, "lo": lo, "hi": hi} for n, lo, hi in VARIETIES],
}
(R / "envelope_site.json").write_text(json.dumps(site, separators=(",", ":")))
print(f"Wrote outputs/results/envelope_site.json ({(R / 'envelope_site.json').stat().st_size / 1024:.0f} KB)")
