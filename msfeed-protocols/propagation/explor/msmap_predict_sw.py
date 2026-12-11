# msmap_predict_sw.py - sliding-window dense prediction (GroupNorm-safe).
#
# The encoder uses GroupNorm, whose statistics span H and W, so its output
# depends on the INPUT SIZE. A mosaic-wide forward pass therefore does not
# reproduce the trained model (measured drift: 0.00 -> 5.81 as padding grows).
# The only faithful dense inference is to feed each output cell its own
# 500x500 CHM window and 16x16 S2 window, exactly as in training.
#
# Cost: one forward per cell. Strips are read once per output row, so disk
# I/O is ~n_rows reads rather than n_rows*n_cols.

import os, sys, pickle, json, time
import numpy as np, torch, rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin

MAP = '/projects/oga96/cti99/MS_MAP'
sys.path.insert(0, f'{MAP}/src')
from msmap_model import load_ablation_module
from msmap_fcn2 import build_chm_s2, CFG_CHM_S2
import msmap_predict as MP          # reuse the validated window_stats

CHM_TIF = f'{MAP}/mosaic/CHM_mosaic.tif'
S2_TIF  = f'{MAP}/mosaic/S2_12band.tif'
RUN     = f'{MAP}/results/chm_s2'
OUTDIR  = f'{MAP}/results/maps'
TAG     = 'tile4_june_sw'

OUT_RES, WIN, SWIN = 10.0, 500, 16
MIN_VALID = 0.995
BATCH = 48
SUB_Q = 5
FTYPE_FIXED, ALTI_FIXED = None, None
CAP = {'v_wac': 1300, 'ba_wac': 120, 'qmd_wac': 1.1, 'H0_wac': 50, 'pv_wac': 45}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()

    ab2 = load_ablation_module(); ab2.CFG = CFG_CHM_S2
    T = ab2.TARGETS
    sc = pickle.load(open(f'{RUN}/scalers.pkl', 'rb'))
    tsc, asc = sc['tsc'], sc['asc']
    base = build_chm_s2(ab2)
    base.load_state_dict(torch.load(f'{RUN}/best.pth', map_location='cpu'), strict=True)
    base = base.to(dev).eval()
    print("  patch model ready", flush=True)

    chm_src = rasterio.open(CHM_TIF)
    s2_src = rasterio.open(S2_TIF)
    cl, ct, cres = chm_src.bounds.left, chm_src.bounds.top, chm_src.res[0]
    sl, st_, sres = s2_src.bounds.left, s2_src.bounds.top, s2_src.res[0]
    H, W = chm_src.height, chm_src.width
    sh, sw = s2_src.height, s2_src.width
    step = int(round(OUT_RES / cres))

    def oc(j): return int(round((sl + sres/2 + sres*j - cl) / cres)) - WIN//2
    def orow(i): return int(round((ct - (st_ - sres/2 - sres*i)) / cres)) - WIN//2
    cols = [j for j in range(8, sw-7) if 0 <= oc(j) and oc(j)+WIN <= W]
    rows = [i for i in range(8, sh-7) if 0 <= orow(i) and orow(i)+WIN <= H]
    n_rows, n_cols = len(rows), len(cols)
    r0, c0 = orow(rows[0]), oc(cols[0])
    out_x = np.array([sl + sres/2 + sres*j for j in cols])
    out_y = np.array([st_ - sres/2 - sres*i for i in rows])
    print(f"  grid {n_rows} x {n_cols} @ {OUT_RES} m  r0={r0} c0={c0}", flush=True)

    # ---- auxiliary (already validated against chm_stats) ----------------
    print("  auxiliary statistics...", flush=True)
    ST = MP.window_stats(chm_src, r0, c0, n_rows, n_cols, step, WIN, SUB_Q)

    ft, al = FTYPE_FIXED, ALTI_FIXED
    if ft is None or al is None:
        import pandas as pd
        nfi = pd.read_csv(ab2.NFI, low_memory=False)
        nfi['npp'] = nfi['npp'].astype(str).str.strip()
        s = nfi[(nfi['xl93'].between(out_x[0], out_x[-1])) &
                (nfi['yl93'].between(out_y[-1], out_y[0]))][['npp']]
        s = s.merge(ab2.build_test_factors(), on='npp', how='left').dropna()
        if len(s):
            ft = ft or s['Ftype'].mode().iloc[0]
            al = al or s['Altitude'].mode().iloc[0]
            print(f"    from {len(s)} NFI plots: Ftype={ft} Altitude={al}")
        else:
            ft, al = ft or ab2.FTYPE[0], al or ab2.ALTI[0]
    A12 = np.zeros((12, n_rows, n_cols), 'float32')
    for k, nm in enumerate(('mean', 'std', 'max', 'p90', 'p50')):
        A12[k] = ST[nm]
    for k, lv in enumerate(ab2.FTYPE):
        A12[6+k] = 1.0 if lv == ft else 0.0
    for k, lv in enumerate(ab2.ALTI):
        A12[9+k] = 1.0 if lv == al else 0.0
    AUX = asc.transform(A12.reshape(12, -1).T).T.reshape(12, n_rows, n_cols)
    AUX = AUX.astype('float32')

    valid = ST['valid'] >= MIN_VALID
    print(f"  valid cells: {int(valid.sum())} / {valid.size} "
          f"({100*valid.mean():.1f}%)", flush=True)

    # ---- sliding window -------------------------------------------------
    pred = np.full((len(T), n_rows, n_cols), np.nan, 'float32')
    strip_w = (n_cols - 1) * step + WIN
    done = 0
    for i in range(n_rows):
        jj = np.where(valid[i])[0]
        if jj.size == 0:
            continue
        cs = chm_src.read(1, window=Window(c0, r0 + i*step, strip_w, WIN)).astype('float32')
        cs = np.clip(np.nan_to_num(cs, nan=0., posinf=0., neginf=0.), 0, 50.)/50.
        ss = s2_src.read(window=Window(0, rows[i]-8, sw, SWIN)).astype('float32')
        ss = np.clip(np.nan_to_num(ss, nan=0., posinf=0., neginf=0.), 0, 10000.)/10000.
        for b0 in range(0, jj.size, BATCH):
            blk = jj[b0:b0+BATCH]
            C = np.stack([cs[:, j*step: j*step + WIN] for j in blk])[:, None]
            S = np.stack([ss[:, :, cols[j]-8: cols[j]-8 + SWIN] for j in blk])
            X = np.stack([AUX[:, i, j] for j in blk])
            with torch.no_grad():
                p = base(torch.from_numpy(C).to(dev), None, None, None,
                         torch.from_numpy(S).to(dev),
                         torch.from_numpy(X).to(dev)).cpu().numpy()
            for k, j in enumerate(blk):
                pred[:, i, j] = p[k]
            done += blk.size
        if (i+1) % 10 == 0 or i == n_rows-1:
            el = time.time()-t0
            print(f"    row {i+1}/{n_rows}  cells {done}  {el:.0f}s "
                  f"(eta {el/(i+1)*(n_rows-i-1):.0f}s)", flush=True)

    for q, t in enumerate(T):
        s = tsc[t]
        pred[q] = np.clip(pred[q] * s.scale_[0] + s.mean_[0], 0, CAP[t])
    pred[:, ~valid] = np.nan

    tr = from_origin(out_x[0]-OUT_RES/2, out_y[0]+OUT_RES/2, OUT_RES, OUT_RES)
    dst = f'{OUTDIR}/msmap_{TAG}_10m.tif'
    prof = dict(driver='GTiff', height=n_rows, width=n_cols, count=6,
                dtype='float32', crs=chm_src.crs, transform=tr, nodata=np.nan,
                compress='deflate', tiled=True)
    with rasterio.open(dst, 'w', **prof) as d:
        for q, t in enumerate(T):
            d.write(pred[q], q+1); d.set_band_description(q+1, t)
        d.write(ST['valid'].astype('float32'), 6)
        d.set_band_description(6, 'valid_fraction')
    chm_src.close(); s2_src.close()
    print("\n  wrote", dst, flush=True)
    for q, t in enumerate(T):
        v = pred[q][np.isfinite(pred[q])]
        print(f"    {t:8s} n={v.size:7d} min {v.min():8.2f} mean {v.mean():8.2f} "
              f"max {v.max():8.2f} sd {v.std():7.2f}")
    json.dump(dict(tag=TAG, mode='sliding_window', ftype=ft, alti=al,
                   n_rows=n_rows, n_cols=n_cols, cells=int(done),
                   seconds=round(time.time()-t0, 1)),
              open(f'{OUTDIR}/msmap_{TAG}_meta.json', 'w'), indent=2)
    print(f"  DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
