r"""Single-fold annex figure: F1 canopy height model + the five predicted attributes.

Layout is 2 rows x 3 columns:
    CHM   V     BA
    QMD   Hd    GSVI

The CHM panel is the model INPUT, cropped to exactly the extent of the
prediction maps so all six panels are spatially aligned. No prediction
intervals are drawn.

Reads the propagation raster written by msmap_propagate_folds.py. Defaults to
the conifer run, since F1's plot is a conifer stand - the run under
...\PROPAGATION (forest type D) is the unverified default and should not be used.

Run:
    & "C:\Users\lramirez-parra\.conda\envs\fm2\python.exe" msmap_f1_figure.py
    & ... msmap_f1_figure.py --prop "E:\...\PROPAGATION"      # to use another run
"""

import os, re, json, glob, argparse
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable

FOLDS   = r"E:\TIMESERIES\TIFFS\MS MAP\4 TILES\FOLDS"
PROP_C  = r"E:\TIMESERIES\TIFFS\MS MAP\4 TILES\PROPAGATION\_sensC"

TARGETS = ["v_wac", "ba_wac", "qmd_wac", "H0_wac", "pv_wac"]
LABEL = {"v_wac": "V", "ba_wac": "BA", "qmd_wac": "QMD",
         "H0_wac": "Hd", "pv_wac": "GSVI"}
UNIT = {"v_wac": "m$^3$ ha$^{-1}$", "ba_wac": "m$^2$ ha$^{-1}$",
        "qmd_wac": "m", "H0_wac": "m", "pv_wac": "m$^3$ ha$^{-1}$ yr$^{-1}$"}
FTYPE_LONG = {"D": "broadleaf", "C": "conifer", "M": "mixed"}

CMAP = "viridis"
INK = "#1a1a1a"
MUTED = "#6b6b6b"
MAX_DISPLAY_PX = 1000      # CHM is decimated to about this, for file size


def scale_bar(ax, extent, length_m=200):
    left, right, bottom, top = extent
    x0 = left + 0.06 * (right - left)
    y0 = bottom + 0.07 * (top - bottom)
    h = 0.018 * (top - bottom)
    ax.add_patch(Rectangle((x0, y0), length_m, h, facecolor="white",
                           edgecolor=INK, lw=0.6, zorder=5))
    ax.add_patch(Rectangle((x0 + length_m / 2, y0), length_m / 2, h,
                           facecolor=INK, edgecolor=INK, lw=0.6, zorder=6))
    ax.text(x0 + length_m / 2, y0 + h * 1.8, f"{length_m} m", ha="center",
            va="bottom", fontsize=7, color=INK, zorder=7)


def north_arrow(ax, extent):
    left, right, bottom, top = extent
    x = right - 0.08 * (right - left)
    y0, y1 = top - 0.21 * (top - bottom), top - 0.08 * (top - bottom)
    ax.annotate("", xy=(x, y1), xytext=(x, y0), zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    ax.text(x, y1, "N", ha="center", va="bottom", fontsize=7.5,
            color=INK, zorder=7)


def panel(fig, ax, data, extent, title, cmap=CMAP, pct=(2, 98)):
    v = data[np.isfinite(data)]
    vmin, vmax = np.percentile(v, pct[0]), np.percentile(v, pct[1])
    im = ax.imshow(data, extent=extent, origin="upper", cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(MUTED); sp.set_linewidth(0.6)
    ax.set_title(title, fontsize=10, color=INK, pad=6)
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4.5%", pad=0.08)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7.5, colors=INK, length=2, width=0.6)
    cb.outline.set_linewidth(0.6); cb.outline.set_edgecolor(MUTED)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="F1")
    ap.add_argument("--prop", default=PROP_C)
    ap.add_argument("--ftype", default=None,
                    help="forest type letter for the caption; default: from meta json")
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tifs = sorted(glob.glob(os.path.join(a.prop, f"msmap_{a.fold}_*_10m.tif")))
    if not tifs:
        raise SystemExit(f"no msmap_{a.fold}_*_10m.tif in {a.prop}")
    tif = tifs[0]
    npp = re.match(rf"msmap_{a.fold}_(.+)_10m\.tif$", os.path.basename(tif)).group(1)
    meta_p = os.path.join(a.prop, f"msmap_{a.fold}_{npp}_meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    ft = a.ftype or meta.get("ftype", "?")
    print(f"{a.fold} / {npp}")
    print(f"  raster     : {tif}")
    print(f"  forest type: {ft} ({FTYPE_LONG.get(ft, ft)})  [run used {meta.get('ftype','?')}]")
    if a.ftype and meta.get("ftype") and a.ftype != meta.get("ftype"):
        print("  *** WARNING: caption forest type differs from the one the model ran with ***")

    # ---- prediction maps + their exact extent -------------------------------
    with rasterio.open(tif) as s:
        names = list(s.descriptions)
        pred = {t: s.read(names.index(t) + 1).astype("float64") for t in TARGETS}
        b = s.bounds
    extent = (b.left, b.right, b.bottom, b.top)
    print(f"  extent     : {b.left:.0f}..{b.right:.0f} E, {b.bottom:.0f}..{b.top:.0f} N")

    # ---- CHM, cropped to that extent and decimated for display --------------
    chm_path = os.path.join(FOLDS, a.fold, "CHM", npp + ".tif")
    if not os.path.exists(chm_path):
        raise SystemExit(f"CHM not found: {chm_path}")
    with rasterio.open(chm_path) as s:
        win = from_bounds(b.left, b.bottom, b.right, b.top, s.transform)
        fullh, fullw = int(round(win.height)), int(round(win.width))
        dec = max(1, int(np.ceil(max(fullh, fullw) / MAX_DISPLAY_PX)))
        chm = s.read(1, window=win,
                     out_shape=(1, fullh // dec, fullw // dec),
                     resampling=Resampling.average).astype("float64")
        nd = s.nodata
    if nd is not None and np.isfinite(nd):
        chm[chm == nd] = np.nan
    print(f"  CHM crop   : {fullw}x{fullh} px decimated by {dec} -> {chm.shape[1]}x{chm.shape[0]}")

    # ---- figure --------------------------------------------------------------
    fig = plt.figure(figsize=(12.4, 8.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.13, hspace=0.16,
                           left=0.035, right=0.975, top=0.885, bottom=0.045)

    ax = fig.add_subplot(gs[0, 0])
    panel(fig, ax, chm, extent, "Canopy height model (m)")
    scale_bar(ax, extent)
    north_arrow(ax, extent)

    order = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for (r, c), t in zip(order, TARGETS):
        ax = fig.add_subplot(gs[r, c])
        panel(fig, ax, pred[t], extent, f"{LABEL[t]}  ({UNIT[t]})")

    alt = meta.get("altitude", "?")
    src = meta.get("altitude_source", "")
    fig.suptitle(f"MS-FEED propagation over a 1 km patch — plot {npp}",
                 fontsize=12.5, color=INK, y=0.972)
    fig.text(0.5, 0.932,
             f"{FTYPE_LONG.get(ft, ft)} stand · altitude class {alt}"
             + (f" ({src})" if src else "")
             + f" · predictions on a {meta.get('out_res', 10):.0f} m grid",
             ha="center", fontsize=9.5, color=MUTED)

    out = a.out or os.path.join(a.prop, f"annex_{a.fold}_{npp}_chm_and_predictions")
    fig.savefig(out + ".png", dpi=a.dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out + ".pdf", bbox_inches="tight", facecolor="white")
    print(f"\nwrote {out}.png")
    print(f"wrote {out}.pdf")

    print("\nPanel ranges (2nd-98th percentile, as plotted):")
    v = chm[np.isfinite(chm)]
    print(f"  {'CHM':6s} {np.percentile(v,2):8.2f} .. {np.percentile(v,98):8.2f}")
    for t in TARGETS:
        v = pred[t][np.isfinite(pred[t])]
        print(f"  {LABEL[t]:6s} {np.percentile(v,2):8.2f} .. {np.percentile(v,98):8.2f}")


if __name__ == "__main__":
    main()
