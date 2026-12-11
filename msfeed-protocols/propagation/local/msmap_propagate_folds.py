"""MS_MAP (chm_s2) sliding-window propagation over the F1/F2/F3 1 km patches.

Faithful port of msmap_predict_sw.py to Windows + per-fold patches.

Why sliding window and not the fully-convolutional form: the encoder uses
GroupNorm, whose statistics span H and W, so a whole-tile forward pass does
NOT reproduce the trained model.  Each output cell therefore gets its own
500x500 CHM window and 16x16 S2 window, exactly as in training.

The model definition is copied verbatim from ablation_v2.py rather than
imported, because ablation_v2 pulls in geopandas at import time.

Output, per fold:
    <OUTDIR>\msmap_<fold>_<npp>_10m.tif   6 bands:
        1..5  v_wac ba_wac qmd_wac H0_wac pv_wac
        6     valid_fraction
    <OUTDIR>\msmap_<fold>_<npp>_meta.json

Run:
    & "C:\\Users\\lramirez-parra\\.conda\\envs\\fm2\\python.exe" msmap_propagate_folds.py
    & ... msmap_propagate_folds.py --folds F1            # one fold
    & ... msmap_propagate_folds.py --batch 8             # if VRAM is tight
"""

import os, sys, json, time, pickle, argparse
import numpy as np
import torch
import torch.nn as nn
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin

# --------------------------------------------------------------- paths
ARCHIVE = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\REVISION ROUND\EXPLOR_ARCHIVE\cti99"
RUN     = os.path.join(ARCHIVE, "MS_MAP", "results", "chm_s2")   # best.pth + scalers.pkl
CALVAL  = os.path.join(ARCHIVE, "BASELINE_V2_QUANTILE", "data_used", "calval_used.csv")
FOLDS   = r"E:\TIMESERIES\TIFFS\MS MAP\4 TILES\FOLDS"
OUTDIR  = r"E:\TIMESERIES\TIFFS\MS MAP\4 TILES\PROPAGATION"

# --------------------------------------------------------------- constants
# All of these are from ablation_v2.py / msmap_train.py. Do not change.
TARGETS   = ['v_wac', 'ba_wac', 'qmd_wac', 'H0_wac', 'pv_wac']
CHM_MAX   = 50.0
SEN_MAX   = 10000.0
WIN       = 500        # CHM px  = 100 m @ 0.2 m
SWIN      = 16         # S2  px  = 160 m @ 10 m
SEN_BANDS = 12         # training S2 had 12 bands: B02..B12 + SNOW + CLOUD
OUT_RES   = 10.0
DROPOUT   = 0.1
GN_GROUPS = 8
FTYPE     = ['D', 'C', 'M']
ALTI      = ['Faible', 'Moyen', 'Elev']        # index only; strings never compared
CAP       = {'v_wac': 1300, 'ba_wac': 120, 'qmd_wac': 1.1, 'H0_wac': 50, 'pv_wac': 45}
MIN_VALID = 0.995

# Forest type per fold. Filled from calval_used.csv when the plot is there;
# otherwise set it here by hand - there is no way to derive it from a raster.
FTYPE_OVERRIDE = {'F1': 'C', 'F2': None, 'F3': None}


# --------------------------------------------------------------- model
# Verbatim from ablation_v2.py.
def GN(c):
    return nn.GroupNorm(GN_GROUPS, c)


class Block(nn.Module):
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(ic, oc, 3, stride, 1, bias=False); self.n1 = GN(oc)
        self.r = nn.ReLU(inplace=True)
        self.c2 = nn.Conv2d(oc, oc, 3, 1, 1, bias=False); self.n2 = GN(oc)
        self.ds = None
        if stride != 1 or ic != oc:
            self.ds = nn.Sequential(nn.Conv2d(ic, oc, 1, stride, bias=False), GN(oc))

    def forward(self, x):
        idn = x
        o = self.r(self.n1(self.c1(x)))
        o = self.n2(self.c2(o))
        if self.ds is not None:
            idn = self.ds(x)
        return self.r(o + idn)


def stream(ic):
    return nn.Sequential(
        nn.Conv2d(ic, 64, 7, 2, 3, bias=False), GN(64), nn.ReLU(inplace=True),
        nn.MaxPool2d(3, 2, 1),
        Block(64, 64), Block(64, 64),
        Block(64, 128, 2), Block(128, 128),
        Block(128, 256, 2), Block(256, 256),
        Block(256, 512, 2), Block(512, 512),
        nn.AdaptiveAvgPool2d(1), nn.Flatten())


def sen_stream():
    return nn.Sequential(
        nn.Conv2d(12, 32, 3, 1, 1, bias=False), GN(32), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, 3, 1, 1, bias=False), GN(64), nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(64, 128, 3, 1, 1, bias=False), GN(128), nn.ReLU(inplace=True),
        Block(128, 128),
        nn.Conv2d(128, 256, 3, 1, 1, bias=False), GN(256), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1), nn.Flatten())


class ModelCHMS2(nn.Module):
    """ablation_v2.Model with cfg = chm_s2: chm + sen + aux, fusion in 896."""
    def __init__(self, nt=5, na=12):
        super().__init__()
        self.chm = stream(1)
        self.sen = sen_stream()
        self.aux = nn.Sequential(
            nn.Linear(na, 64), nn.LayerNorm(64), nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT), nn.Linear(64, 128), nn.ReLU(inplace=True))
        fin = 512 + 256 + 128
        self.fus = nn.Sequential(
            nn.Linear(fin, 1024), nn.LayerNorm(1024), nn.ReLU(inplace=True), nn.Dropout(DROPOUT),
            nn.Linear(1024, 512), nn.LayerNorm(512), nn.ReLU(inplace=True), nn.Dropout(DROPOUT),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(inplace=True),
            nn.Linear(256, nt))

    def forward(self, chm, sen, aux):
        return self.fus(torch.cat([self.chm(chm), self.sen(sen), self.aux(aux)], 1))


# --------------------------------------------------------------- aux stats
def chm_stats_window(w):
    """EXACTLY ablation_v2.chm_stats on one normalised 500x500 window.

    Note the 6th feature (tree density) is identically zero in training:
    cf > 2. is applied to an array already divided by 50, so it never fires.
    """
    vp = w[w > 0]
    if vp.size == 0:
        return (0., 0., 0., 0., 0., 0.)
    return (float(vp.mean()), float(vp.std()), float(vp.max()),
            float(np.percentile(vp, 90)), float(np.percentile(vp, 50)), 0.)


# --------------------------------------------------------------- lookup
def lookup_plot(npp):
    """Ftype / Altitude for a plot from calval_used.csv, if it is in there."""
    if not os.path.exists(CALVAL):
        return None, None
    try:
        import pandas as pd
        df = pd.read_csv(CALVAL)
        df['npp'] = df['npp'].astype(str).str.strip()
        hit = df[df['npp'] == str(npp).strip()]
        if len(hit):
            return str(hit.iloc[0]['Ftype']), str(hit.iloc[0]['Altitude'])
    except Exception as e:
        print(f"    calval lookup failed: {type(e).__name__}: {e}")
    return None, None


def altitude_index_from_mnt(fold_dir):
    """build_test_factors: <=200 Faible, <=500 Moyen, else Eleve. From mean MNT."""
    mdir = os.path.join(fold_dir, "MNT")
    if not os.path.isdir(mdir):
        return None, None
    tifs = [os.path.join(mdir, f) for f in sorted(os.listdir(mdir))
            if f.lower().endswith(".tif")]
    if not tifs:
        return None, None
    with rasterio.open(tifs[0]) as s:
        a = s.read(1).astype("float64")
        nd = s.nodata
    m = np.isfinite(a) & (a > -100)
    if nd is not None:
        m &= a != nd
    if not m.any():
        return None, None
    mean_dtm = float(a[m].mean())
    idx = 0 if mean_dtm <= 200 else (1 if mean_dtm <= 500 else 2)
    return idx, mean_dtm


# --------------------------------------------------------------- one fold
def run_fold(fold, model, tsc, asc, dev, batch, snowcloud, outdir):
    fdir = os.path.join(FOLDS, fold)
    chm_dir, s2_dir = os.path.join(fdir, "CHM"), os.path.join(fdir, "S2")
    chms = [f for f in sorted(os.listdir(chm_dir)) if f.lower().endswith(".tif")]
    if not chms:
        print(f"  {fold}: no CHM tif, skipped")
        return None
    results = []
    for chm_name in chms:
        npp = os.path.splitext(chm_name)[0]
        s2_path = os.path.join(s2_dir, npp + ".tif")
        if not os.path.exists(s2_path):
            print(f"  {fold}/{npp}: no matching S2 tif, skipped")
            continue
        print(f"\n--- {fold} / {npp} ---", flush=True)
        t0 = time.time()

        chm_src = rasterio.open(os.path.join(chm_dir, chm_name))
        s2_src = rasterio.open(s2_path)
        assert chm_src.crs == s2_src.crs, (chm_src.crs, s2_src.crs)
        cl, ct, cres = chm_src.bounds.left, chm_src.bounds.top, chm_src.res[0]
        sl, st_, sres = s2_src.bounds.left, s2_src.bounds.top, s2_src.res[0]
        H, W = chm_src.height, chm_src.width
        sh, sw = s2_src.height, s2_src.width
        nb = s2_src.count
        print(f"  CHM {W}x{H} @{cres} m | S2 {sw}x{sh} @{sres} m, {nb} bands")
        step = int(round(OUT_RES / cres))
        assert abs(step * cres - OUT_RES) < 1e-9, "10 m is not a whole CHM pixel count"

        # ---- output grid: S2 pixel centres with a full CHM and S2 window ----
        def oc(j):   return int(round((sl + sres/2 + sres*j - cl) / cres)) - WIN//2
        def orow(i): return int(round((ct - (st_ - sres/2 - sres*i)) / cres)) - WIN//2
        cols = [j for j in range(8, sw-7) if 0 <= oc(j) and oc(j)+WIN <= W]
        rows = [i for i in range(8, sh-7) if 0 <= orow(i) and orow(i)+WIN <= H]
        if not cols or not rows:
            print("  no valid output cells; patch too small"); continue
        n_rows, n_cols = len(rows), len(cols)
        r0, c0 = orow(rows[0]), oc(cols[0])
        out_x = np.array([sl + sres/2 + sres*j for j in cols])
        out_y = np.array([st_ - sres/2 - sres*i for i in rows])
        print(f"  output grid {n_rows} x {n_cols} @ {OUT_RES} m "
              f"({out_x[0]:.0f}..{out_x[-1]:.0f} E, {out_y[-1]:.0f}..{out_y[0]:.0f} N)")

        # ---- forest type / altitude -----------------------------------------
        ft_s, al_s = lookup_plot(npp)
        ai, mean_dtm = altitude_index_from_mnt(fdir)
        if al_s is not None:
            al_idx = {'Faible': 0, 'Moyen': 1}.get(al_s, 2)
            src_al = f"calval ({al_s})"
        elif ai is not None:
            al_idx, src_al = ai, f"MNT mean {mean_dtm:.0f} m"
        else:
            al_idx, src_al = 0, "DEFAULT Faible - UNVERIFIED"
        ft_over = FTYPE_OVERRIDE.get(fold)
        if ft_over:
            ft_idx, src_ft = FTYPE.index(ft_over), f"override ({ft_over})"
        elif ft_s in FTYPE:
            ft_idx, src_ft = FTYPE.index(ft_s), f"calval ({ft_s})"
        else:
            ft_idx, src_ft = 0, "DEFAULT D - UNVERIFIED, set FTYPE_OVERRIDE"
        print(f"  Ftype    : {FTYPE[ft_idx]:6s}  <- {src_ft}")
        print(f"  Altitude : {ALTI[al_idx]:6s}  <- {src_al}")

        # ---- sliding window --------------------------------------------------
        pred = np.full((len(TARGETS), n_rows, n_cols), np.nan, "float32")
        valid = np.zeros((n_rows, n_cols), "float32")
        strip_w = (n_cols - 1) * step + WIN
        done = 0
        for i in range(n_rows):
            raw = chm_src.read(1, window=Window(c0, r0 + i*step, strip_w, WIN)).astype("float32")
            fin = np.isfinite(raw)
            if chm_src.nodata is not None and np.isfinite(chm_src.nodata):
                fin &= raw != chm_src.nodata
            cs = np.clip(np.nan_to_num(raw, nan=0., posinf=0., neginf=0.), 0, CHM_MAX) / CHM_MAX

            sraw = s2_src.read(window=Window(0, rows[i]-8, sw, SWIN)).astype("float32")
            ss = np.clip(np.nan_to_num(sraw, nan=0., posinf=0., neginf=0.), 0, SEN_MAX) / SEN_MAX

            # per-cell aux + validity
            A = np.zeros((n_cols, 12), "float32")
            for k in range(n_cols):
                w = cs[:, k*step: k*step + WIN]
                valid[i, k] = fin[:, k*step: k*step + WIN].mean()
                A[k, :6] = chm_stats_window(w)
            A[:, 6 + ft_idx] = 1.0
            A[:, 9 + al_idx] = 1.0
            A = asc.transform(A).astype("float32")

            jj = np.where(valid[i] >= MIN_VALID)[0]
            for b0 in range(0, jj.size, batch):
                blk = jj[b0:b0+batch]
                C = np.stack([cs[:, j*step: j*step + WIN] for j in blk])[:, None]
                S = np.zeros((blk.size, SEN_BANDS, SWIN, SWIN), "float32")
                S[:, :nb] = np.stack([ss[:, :, cols[j]-8: cols[j]-8 + SWIN] for j in blk])
                if nb < SEN_BANDS:
                    S[:, nb:] = snowcloud
                X = A[blk]
                with torch.no_grad():
                    p = model(torch.from_numpy(C).to(dev),
                              torch.from_numpy(S).to(dev),
                              torch.from_numpy(X).to(dev)).cpu().numpy()
                for k, j in enumerate(blk):
                    pred[:, i, j] = p[k]
                done += blk.size
            if (i+1) % 5 == 0 or i == n_rows-1:
                el = time.time() - t0
                print(f"    row {i+1}/{n_rows}  cells {done}  {el:.0f}s "
                      f"(eta {el/(i+1)*(n_rows-i-1):.0f}s)", flush=True)

        for q, t in enumerate(TARGETS):
            s = tsc[t]
            pred[q] = np.clip(pred[q] * s.scale_[0] + s.mean_[0], 0, CAP[t])
        pred[:, valid < MIN_VALID] = np.nan

        # ---- write ----------------------------------------------------------
        os.makedirs(outdir, exist_ok=True)
        tr = from_origin(out_x[0]-OUT_RES/2, out_y[0]+OUT_RES/2, OUT_RES, OUT_RES)
        dst = os.path.join(outdir, f"msmap_{fold}_{npp}_10m.tif")
        prof = dict(driver="GTiff", height=n_rows, width=n_cols, count=6,
                    dtype="float32", crs=chm_src.crs, transform=tr, nodata=np.nan,
                    compress="deflate", tiled=True)
        with rasterio.open(dst, "w", **prof) as d:
            for q, t in enumerate(TARGETS):
                d.write(pred[q], q+1); d.set_band_description(q+1, t)
            d.write(valid, 6); d.set_band_description(6, "valid_fraction")
        chm_src.close(); s2_src.close()
        print(f"  wrote {dst}")
        for q, t in enumerate(TARGETS):
            v = pred[q][np.isfinite(pred[q])]
            if v.size:
                print(f"    {t:8s} n={v.size:6d} min {v.min():8.2f} mean {v.mean():8.2f} "
                      f"max {v.max():8.2f} sd {v.std():7.2f}")

        meta = dict(fold=fold, npp=npp, mode="sliding_window",
                    ftype=FTYPE[ft_idx], ftype_source=src_ft,
                    altitude=ALTI[al_idx], altitude_source=src_al,
                    s2_bands_in_file=int(nb), s2_bands_expected=SEN_BANDS,
                    snowcloud_fill=float(snowcloud),
                    n_rows=n_rows, n_cols=n_cols, cells=int(done),
                    out_res=OUT_RES,
                    bounds=[float(out_x[0]), float(out_y[-1]),
                            float(out_x[-1]), float(out_y[0])],
                    seconds=round(time.time()-t0, 1))
        with open(os.path.join(outdir, f"msmap_{fold}_{npp}_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        results.append(meta)
    return results


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["F1", "F2", "F3"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--snowcloud", type=float, default=0.0,
                    help="value for the 2 missing S2 channels AFTER /10000 "
                         "(0.0 = clear; try 0.05 to test sensitivity)")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}")

    sc = pickle.load(open(os.path.join(RUN, "scalers.pkl"), "rb"))
    tsc, asc = sc["tsc"], sc["asc"]
    assert len(asc.mean_) == 12, f"aux scaler has {len(asc.mean_)} features, expected 12"
    print("scalers loaded; target means:",
          {t: round(float(tsc[t].mean_[0]), 3) for t in TARGETS})

    model = ModelCHMS2(len(TARGETS), 12)
    sd = torch.load(os.path.join(RUN, "best.pth"), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f"MISSING weights: {missing[:10]}"
    assert not unexpected, f"UNEXPECTED weights: {unexpected[:10]}"
    model = model.to(dev).eval()
    print(f"model loaded, {sum(p.numel() for p in model.parameters()):,} params, "
          "0 missing / 0 unexpected")

    if a.snowcloud != 0.0:
        print(f"*** S2 channels 11-12 filled with {a.snowcloud} (sensitivity run) ***")

    allmeta = []
    for fold in a.folds:
        r = run_fold(fold, model, tsc, asc, dev, a.batch, a.snowcloud, a.outdir)
        if r:
            allmeta += r
    with open(os.path.join(a.outdir, "propagation_summary.json"), "w") as f:
        json.dump(allmeta, f, indent=2)
    print(f"\nDONE. {len(allmeta)} patch(es) -> {a.outdir}")


if __name__ == "__main__":
    main()
