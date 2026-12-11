r"""Annex figure: MS-FEED propagation over three 1 km fold patches.

Builds a 3 x 5 grid - folds (F1, F2, F3) x attributes (V, BA, QMD, Hd, GSVI) -
from the GeoTIFFs written by msmap_propagate_folds.py.

Design decisions, so they can be defended in the caption:
  * One perceptually uniform sequential ramp (viridis) for every panel. All five
    quantities encode magnitude, so they take the same kind of scale; viridis is
    monotone in lightness, so the figure survives greyscale printing.
  * Colour limits are SHARED DOWN EACH COLUMN (2nd-98th percentile pooled over
    the three folds), so the rows are directly comparable. They are NOT shared
    across columns - the five attributes have different units.
  * Axes carry no tick labels: these are 850 x 850 m extracts, and coordinates
    would only add clutter. A scale bar carries the geometry instead.

Also prints a verification of the conformalised 90% intervals on the full
3,922-plot test set, straight from cqr_intervals_test.csv.

Run:
    & "C:\Users\lramirez-parra\.conda\envs\fm2\python.exe" msmap_annex_figure.py
"""

import os, re, json, glob, argparse
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Rectangle

ARCHIVE = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\REVISION ROUND\EXPLOR_ARCHIVE\cti99"
CQR     = os.path.join(ARCHIVE, "BASELINE_V2_QUANTILE", "results", "fold_full",
                       "cqr_intervals_test.csv")
NFI_CANDIDATES = [
    r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\NFI Data\xy_nfistats_24.csv",
    r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\NFI DATA\xy_nfistats_24.csv",
]
PROP   = r"E:\TIMESERIES\TIFFS\MS MAP\4 TILES\PROPAGATION"
OUTPNG = os.path.join(PROP, "annex_msmap_propagation.png")
OUTPDF = os.path.join(PROP, "annex_msmap_propagation.pdf")

TARGETS = ["v_wac", "ba_wac", "qmd_wac", "H0_wac", "pv_wac"]
LABEL = {"v_wac": "V", "ba_wac": "BA", "qmd_wac": "QMD",
         "H0_wac": "Hd", "pv_wac": "GSVI"}
UNIT = {"v_wac": "m$^3$ ha$^{-1}$", "ba_wac": "m$^2$ ha$^{-1}$",
        "qmd_wac": "m", "H0_wac": "m", "pv_wac": "m$^3$ ha$^{-1}$ yr$^{-1}$"}
FTYPE_LONG = {"D": "broadleaf", "C": "conifer", "M": "mixed"}

CMAP = "viridis"
INK = "#1a1a1a"          # text ink; never a colour from the ramp
MUTED = "#6b6b6b"


# ---------------------------------------------------------------- inputs
def find_patches(prop_dir, folds):
    out = []
    for fold in folds:
        tifs = sorted(glob.glob(os.path.join(prop_dir, f"msmap_{fold}_*_10m.tif")))
        if not tifs:
            print(f"  {fold}: no propagation tif found, skipped")
            continue
        tif = tifs[0]
        m = re.match(rf"msmap_{fold}_(.+)_10m\.tif$", os.path.basename(tif))
        npp = m.group(1) if m else "?"
        meta_p = os.path.join(prop_dir, f"msmap_{fold}_{npp}_meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        out.append(dict(fold=fold, npp=npp, tif=tif, meta=meta))
    return out


def read_stack(tif):
    with rasterio.open(tif) as s:
        names = list(s.descriptions)
        arr = {}
        for t in TARGETS:
            arr[t] = s.read(names.index(t) + 1).astype("float64")
        b = s.bounds
    return arr, (b.left, b.right, b.bottom, b.top)


def load_cqr():
    """Conformalised intervals per plot + full-test-set summary."""
    if not os.path.exists(CQR):
        return None, None
    import pandas as pd
    df = pd.read_csv(CQR)
    df["npp"] = df["npp"].astype(str).str.strip()
    summary = {}
    for t in TARGETS:
        o, lo, hi = df[f"{t}_obs"].values, df[f"{t}_lo"].values, df[f"{t}_hi"].values
        k = np.isfinite(o) & np.isfinite(lo) & np.isfinite(hi)
        summary[t] = dict(cov=float(((o[k] >= lo[k]) & (o[k] <= hi[k])).mean() * 100),
                          width=float((hi[k] - lo[k]).mean()),
                          halfwidth=float(((hi[k] - lo[k]) / 2).mean()),
                          n=int(k.sum()))
    return df, summary


def load_xy():
    for p in NFI_CANDIDATES:
        if os.path.exists(p):
            import pandas as pd
            df = pd.read_csv(p, low_memory=False)
            df["npp"] = df["npp"].astype(str).str.strip()
            cols = [c for c in ("npp", "xl93", "yl93") if c in df.columns]
            if len(cols) == 3:
                return df[cols]
    return None


def value_at(arr, extent, x, y):
    left, right, bottom, top = extent
    h, w = arr.shape
    j = int((x - left) / (right - left) * w)
    i = int((top - y) / (top - bottom) * h)
    if 0 <= i < h and 0 <= j < w and np.isfinite(arr[i, j]):
        return float(arr[i, j])
    return None


# ---------------------------------------------------------------- scale bar
def scale_bar(ax, extent, length_m=200):
    left, right, bottom, top = extent
    span = right - left
    x0 = left + 0.06 * span
    y0 = bottom + 0.07 * (top - bottom)
    h = 0.016 * (top - bottom)
    ax.add_patch(Rectangle((x0, y0), length_m, h, facecolor="white",
                           edgecolor=INK, lw=0.6, zorder=5))
    ax.add_patch(Rectangle((x0 + length_m / 2, y0), length_m / 2, h,
                           facecolor=INK, edgecolor=INK, lw=0.6, zorder=6))
    ax.text(x0 + length_m / 2, y0 + h * 1.9, f"{length_m} m", ha="center",
            va="bottom", fontsize=6.5, color=INK, zorder=7,
            path_effects=None)


def north_arrow(ax, extent):
    left, right, bottom, top = extent
    x = right - 0.08 * (right - left)
    y0 = top - 0.20 * (top - bottom)
    y1 = top - 0.07 * (top - bottom)
    ax.annotate("", xy=(x, y1), xytext=(x, y0), zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    ax.text(x, y1, "N", ha="center", va="bottom", fontsize=7,
            color=INK, zorder=7)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["F1", "F2", "F3"])
    ap.add_argument("--prop", default=PROP)
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()

    patches = find_patches(a.prop, a.folds)
    if not patches:
        raise SystemExit("no propagation rasters found - run msmap_propagate_folds.py first")

    cqr, summary = load_cqr()
    xy = load_xy()

    if summary:
        print("\nConformalised 90% intervals, full test set (from cqr_intervals_test.csv)")
        print(f"  {'target':9s} {'n':>6s} {'coverage %':>11s} {'mean width':>12s}")
        for t in TARGETS:
            s = summary[t]
            print(f"  {LABEL[t]:9s} {s['n']:6d} {s['cov']:11.1f} {s['width']:12.2f}")

    # load rasters
    for p in patches:
        p["arr"], p["extent"] = read_stack(p["tif"])

    # shared colour limits down each column
    lims = {}
    for t in TARGETS:
        pool = np.concatenate([p["arr"][t][np.isfinite(p["arr"][t])].ravel()
                               for p in patches])
        lims[t] = (float(np.percentile(pool, 2)), float(np.percentile(pool, 98)))

    nr, nc = len(patches), len(TARGETS)
    fig = plt.figure(figsize=(2.35 * nc + 1.5, 2.35 * nr + 1.15))
    gs = gridspec.GridSpec(nr + 1, nc, figure=fig,
                           height_ratios=[1] * nr + [0.075],
                           wspace=0.06, hspace=0.06,
                           left=0.075, right=0.985, top=0.925, bottom=0.075)

    for r, p in enumerate(patches):
        for c, t in enumerate(TARGETS):
            ax = fig.add_subplot(gs[r, c])
            vmin, vmax = lims[t]
            im = ax.imshow(p["arr"][t], extent=p["extent"], origin="upper",
                           cmap=CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(MUTED); sp.set_linewidth(0.6)

            if r == 0:
                ax.set_title(f"{LABEL[t]}  ({UNIT[t]})", fontsize=9,
                             color=INK, pad=6)
            if c == 0:
                meta = p["meta"]
                alt = meta.get("altitude", "?")
                ft = meta.get("ftype", "?")
                sub = f"{alt} · {FTYPE_LONG.get(ft, ft)}"
                ax.set_ylabel(f"{p['fold']}\n{p['npp']}\n{sub}",
                              fontsize=7.5, color=INK, labelpad=6)
                scale_bar(ax, p["extent"])
                if r == 0:
                    north_arrow(ax, p["extent"])

            # plot-centre value with its conformalised interval
            left, right, bottom, top = p["extent"]
            x, y = (left + right) / 2, (bottom + top) / 2
            if xy is not None:
                hit = xy[xy["npp"] == p["npp"]]
                if len(hit):
                    x, y = float(hit.iloc[0]["xl93"]), float(hit.iloc[0]["yl93"])
            v = value_at(p["arr"][t], p["extent"], x, y)
            if v is not None:
                txt = f"{v:.1f}" if t != "qmd_wac" else f"{v:.2f}"
                hw = None
                if cqr is not None:
                    row = cqr[cqr["npp"] == p["npp"]]
                    if len(row):
                        hw = (float(row.iloc[0][f"{t}_hi"])
                              - float(row.iloc[0][f"{t}_lo"])) / 2
                if hw is None and summary:
                    hw = summary[t]["halfwidth"]
                if hw is not None:
                    txt += f" ± {hw:.1f}" if t != "qmd_wac" else f" ± {hw:.2f}"
                ax.text(0.5, 0.965, txt, transform=ax.transAxes, ha="center",
                        va="top", fontsize=7, color=INK, zorder=8,
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                  edgecolor=MUTED, linewidth=0.5, alpha=0.9))

            if r == nr - 1:
                cax = fig.add_subplot(gs[nr, c])
                cb = fig.colorbar(im, cax=cax, orientation="horizontal")
                cb.ax.tick_params(labelsize=7, colors=INK, length=2, width=0.6)
                cb.outline.set_linewidth(0.6)
                cb.outline.set_edgecolor(MUTED)

    fig.savefig(OUTPNG, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPDF, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUTPNG}")
    print(f"wrote {OUTPDF}")

    # the caption needs these
    print("\nFor the caption:")
    for p in patches:
        m = p["meta"]
        print(f"  {p['fold']}: plot {p['npp']}, {m.get('n_rows')}x{m.get('n_cols')} "
              f"cells @ {m.get('out_res')} m, altitude {m.get('altitude')} "
              f"({m.get('altitude_source')}), Ftype {m.get('ftype')} "
              f"({m.get('ftype_source')})")


if __name__ == "__main__":
    main()
