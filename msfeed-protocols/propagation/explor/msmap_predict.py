# msmap_predict.py - dense prediction over a CHM + Sentinel-2 mosaic.
#
# Output: 10 m grid, 5 bands (v_wac, ba_wac, qmd_wac, H0_wac, pv_wac) + valid frac.
# Each cell is the model's plot-level prediction for a plot centred there,
# reading a 100 m CHM window and a 160 m Sentinel window.
#
# Geometry
#   CHM  backbone stride 32 @0.2 m -> feature cell / 6.4 m ; pool 16 -> 102.4 m
#   S2   backbone stride  2 @ 10 m -> feature cell /  20 m ; pool  8 -> 160 m
#   both embeddings are resampled (bilinear, georeferenced) onto the 10 m grid
#   aux  12-d vector computed EXACTLY at each output cell (500 px window)

import os, sys, math, pickle, json, time
import numpy as np, torch, torch.nn.functional as F
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin

MAP = '/projects/oga96/cti99/MS_MAP'
sys.path.insert(0, f'{MAP}/src')
from msmap_model import load_ablation_module
from msmap_fcn2 import (build_chm_s2, MSMapFCN2, CFG_CHM_S2,
                        CHM_POOL, SEN_POOL)

CHM_TIF = f'{MAP}/mosaic/CHM_mosaic.tif'
S2_TIF  = f'{MAP}/mosaic/S2_12band.tif'
RUN     = f'{MAP}/results/chm_s2'
OUTDIR  = f'{MAP}/results/maps'
TAG     = 'tile4_june'

OUT_RES   = 10.0     # m, output grid
WIN_CHM   = 500      # px, training patch
TILE      = 2048     # CHM core tile, multiple of 32
HALO      = 512      # px discarded each side, multiple of 32
SUB_Q     = 5        # subsample factor for p50/p90 (500/5 = 100 per side)
MIN_VALID = 0.995    # min finite fraction of a CHM window
ROW_CHUNK = 24       # output rows per memory chunk
FTYPE_FIXED = None   # 'D'|'C'|'M'   None -> infer from NFI plots inside
ALTI_FIXED  = None   # 'Faible'|'Moyen'|'Elevé'  None -> infer
CAP = {'v_wac': 1300, 'ba_wac': 120, 'qmd_wac': 1.1, 'H0_wac': 50, 'pv_wac': 45}


# ---------------------------------------------------------------- features
def chm_features(bb, path, dev):
    with rasterio.open(path) as s:
        H, W = s.height, s.width
        Hf, Wf = math.ceil(H / 32), math.ceil(W / 32)
        feat = torch.zeros(512, Hf, Wf, dtype=torch.float32)
        for r0 in range(0, H, TILE):
            for c0 in range(0, W, TILE):
                rs, cs = max(0, r0 - HALO), max(0, c0 - HALO)
                re, ce = min(H, r0 + TILE + HALO), min(W, c0 + TILE + HALO)
                a = s.read(1, window=Window(cs, rs, ce - cs, re - rs)).astype('float32')
                a = np.nan_to_num(a, nan=0., posinf=0., neginf=0.)
                a = np.clip(a, 0, 50.0) / 50.0
                x = torch.from_numpy(a)[None, None].to(dev)
                with torch.no_grad():
                    f = bb(x)[0].float().cpu()
                g0r, g0c = rs // 32, cs // 32
                kr0, kc0 = (r0 // 32) - g0r, (c0 // 32) - g0c
                nr = min(math.ceil(min(H, r0 + TILE) / 32) - r0 // 32,
                         f.shape[1] - kr0)
                nc = min(math.ceil(min(W, c0 + TILE) / 32) - c0 // 32,
                         f.shape[2] - kc0)
                feat[:, r0 // 32: r0 // 32 + nr, c0 // 32: c0 // 32 + nc] = \
                    f[:, kr0:kr0 + nr, kc0:kc0 + nc]
            print(f"    CHM rows {min(H, r0+TILE)}/{H}", flush=True)
    return feat, Hf, Wf


def s2_features(bb, path, dev):
    with rasterio.open(path) as s:
        a = s.read().astype('float32')
        prof = dict(left=s.bounds.left, top=s.bounds.top, res=s.res[0],
                    h=s.height, w=s.width)
    a = np.nan_to_num(a, nan=0., posinf=0., neginf=0.)
    a = np.clip(a, 0, 10000.0) / 10000.0
    x = torch.from_numpy(a)[None].to(dev)
    with torch.no_grad():
        f = bb(x)[0].float().cpu()
    return f, prof


# ------------------------------------------------------- auxiliary vector
def window_stats(src, r0, c0, n_rows, n_cols, step, win, sub):
    """Exact chm_stats over regular windows: origins r0+i*step, c0+j*step.
    Returns mean,std,max,p90,p50 (normalised units) and the finite fraction."""
    out = {k: np.zeros((n_rows, n_cols), 'float32')
           for k in ('mean', 'std', 'max', 'p90', 'p50', 'valid')}
    for i0 in range(0, n_rows, ROW_CHUNK):
        i1 = min(n_rows, i0 + ROW_CHUNK)
        rs = r0 + i0 * step
        re = r0 + (i1 - 1) * step + win
        slab = src.read(1, window=Window(c0, rs, (n_cols - 1) * step + win, re - rs))
        fin = np.isfinite(slab)
        a = np.nan_to_num(slab, nan=0., posinf=0., neginf=0.).astype('float32')
        a = np.clip(a, 0, 50.0) / 50.0
        t = torch.from_numpy(a)
        pos = torch.from_numpy((fin & (a > 0)).astype('float32'))
        finf = torch.from_numpy(fin.astype('float32'))

        def ii(z):
            return F.pad(z.to(torch.float64), (1, 0, 1, 0)).cumsum(-1).cumsum(-2)

        rr = torch.arange(i1 - i0) * step
        cc = torch.arange(n_cols) * step

        def wsum(I):
            return (I[rr + win][:, cc + win] - I[rr][:, cc + win]
                    - I[rr + win][:, cc] + I[rr][:, cc])

        n = wsum(ii(pos)); sm = wsum(ii(t * pos)); q = wsum(ii(t * t * pos))
        nf = wsum(ii(finf))
        ok = n > 0
        mean = torch.where(ok, sm / n.clamp(min=1), torch.zeros_like(sm))
        var = torch.where(ok, q / n.clamp(min=1) - mean * mean, torch.zeros_like(sm))
        out['mean'][i0:i1] = mean.float().numpy()
        out['std'][i0:i1] = var.clamp(min=0).sqrt().float().numpy()
        out['valid'][i0:i1] = (nf / (win * win)).float().numpy()

        # max: separable, strided
        m1 = F.max_pool2d(t[None, None], (1, win), stride=(1, step))
        m2 = F.max_pool2d(m1, (win, 1), stride=(step, 1))[0, 0]
        out['max'][i0:i1] = m2[:i1 - i0, :n_cols].numpy()

        # percentiles on a sub-decimated copy
        ws = win // sub; st = step // sub
        ts = t[::sub, ::sub].contiguous()
        for k in range(i1 - i0):
            blk = ts[k * st: k * st + ws]
            if blk.shape[0] < ws:
                blk = F.pad(blk, (0, 0, 0, ws - blk.shape[0]))
            uf = blk.unfold(1, ws, st).permute(1, 0, 2)[:n_cols].reshape(n_cols, -1)
            cnt = (uf > 0).sum(1)
            srt, _ = torch.where(uf > 0, uf, torch.inf).sort(1)
            for nm, qv in (('p90', 0.90), ('p50', 0.50)):
                p = (cnt.to(torch.float64) - 1).clamp(min=0) * qv
                lo, hi = p.floor().long().clamp(min=0), p.ceil().long().clamp(min=0)
                fr = (p - lo.to(torch.float64)).float()
                v = srt.gather(1, lo[:, None]).squeeze(1) + fr * (
                    srt.gather(1, hi[:, None]).squeeze(1)
                    - srt.gather(1, lo[:, None]).squeeze(1))
                out[nm][i0 + k] = torch.where(cnt > 0, v,
                                              torch.zeros_like(v)).numpy()
        print(f"    aux rows {i1}/{n_rows}", flush=True)
    return out


# ------------------------------------------------------------------- main
def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()

    ab2 = load_ablation_module(); ab2.CFG = CFG_CHM_S2
    TARGETS = ab2.TARGETS
    sc = pickle.load(open(f'{RUN}/scalers.pkl', 'rb'))
    tsc, asc = sc['tsc'], sc['asc']

    base = build_chm_s2(ab2)
    base.load_state_dict(torch.load(f'{RUN}/best.pth', map_location='cpu'), strict=True)
    base = base.to(dev).eval()
    fcn = MSMapFCN2(base, chm_stride=1, sen_stride=1).to(dev).eval()
    print(f"  model ready | fusion in {fcn.fin}", flush=True)

    chm_src = rasterio.open(CHM_TIF)
    with rasterio.open(S2_TIF) as s:
        assert s.crs == chm_src.crs, (s.crs, chm_src.crs)
    cl, ct, cres = chm_src.bounds.left, chm_src.bounds.top, chm_src.res[0]
    H, W = chm_src.height, chm_src.width

    # ---- output grid: S2 pixel centres inside the valid region ----------
    with rasterio.open(S2_TIF) as s:
        sl, st_, sres = s.bounds.left, s.bounds.top, s.res[0]
        sh, sw = s.height, s.width
    step_px = int(round(OUT_RES / cres))                 # 50 CHM px per 10 m
    assert abs(step_px * cres - OUT_RES) < 1e-9, "10 m is not a whole CHM pixel count"

    def jrange(n_s2, origin_world, chm_origin):
        js = []
        for j in range(n_s2):
            cpx = int(round((origin_world + sres / 2 + sres * j - chm_origin) / cres))
            o = cpx - WIN_CHM // 2
            js.append((j, o))
        return js

    colj = [(j, o) for j, o in jrange(sw, sl, cl) if 0 <= o and o + WIN_CHM <= W]
    rowi = [(i, o) for i, o in
            [(i, int(round((ct - (st_ - sres / 2 - sres * i)) / cres)) - WIN_CHM // 2)
             for i in range(sh)] if 0 <= o and o + WIN_CHM <= H]
    # keep only Sentinel positions that also have a full 16 px window
    colj = [(j, o) for j, o in colj if 8 <= j <= sw - 8]
    rowi = [(i, o) for i, o in rowi if 8 <= i <= sh - 8]
    assert colj and rowi, "no valid output cells - mosaic too small"

    c0, r0 = colj[0][1], rowi[0][1]
    n_cols, n_rows = len(colj), len(rowi)
    assert all(o == c0 + k * step_px for k, (_, o) in enumerate(colj))
    assert all(o == r0 + k * step_px for k, (_, o) in enumerate(rowi))
    out_x = np.array([sl + sres / 2 + sres * j for j, _ in colj])
    out_y = np.array([st_ - sres / 2 - sres * i for i, _ in rowi])
    print(f"  output grid {n_rows} x {n_cols} @ {OUT_RES} m "
          f"({out_x[0]:.0f}..{out_x[-1]:.0f}, {out_y[-1]:.0f}..{out_y[0]:.0f})",
          flush=True)

    # ---- embeddings -----------------------------------------------------
    print("  CHM backbone...", flush=True)
    feat, Hf, Wf = chm_features(fcn.chm_bb, CHM_TIF, dev)
    pc = F.avg_pool2d(feat[None], CHM_POOL, stride=1)[0]
    del feat
    cx0 = cl + (CHM_POOL * 32 / 2) * cres          # 51.2 m
    cy0 = ct - (CHM_POOL * 32 / 2) * cres
    cstep = 32 * cres                               # 6.4 m
    print(f"    CHM pooled {tuple(pc.shape)} @ {cstep} m", flush=True)

    print("  S2 backbone...", flush=True)
    fs, sprof = s2_features(fcn.sen_bb, S2_TIF, dev)
    ps = F.avg_pool2d(fs[None], SEN_POOL, stride=1)[0]
    del fs
    sx0 = sl + (SEN_POOL * 2 / 2) * sres            # 80 m
    sy0 = st_ - (SEN_POOL * 2 / 2) * sres
    sstep = 2 * sres                                # 20 m
    print(f"    S2 pooled  {tuple(ps.shape)} @ {sstep} m", flush=True)

    ox = torch.as_tensor(out_x, dtype=torch.float32)
    oy = torch.as_tensor(out_y, dtype=torch.float32)
    PC = MSMapFCN2.resample_to(pc[None].to(dev), cx0, cy0, cstep, ox.to(dev), oy.to(dev))
    PS = MSMapFCN2.resample_to(ps[None].to(dev), sx0, sy0, sstep, ox.to(dev), oy.to(dev))
    print(f"    resampled -> {tuple(PC.shape[-2:])}", flush=True)

    # ---- auxiliary ------------------------------------------------------
    print("  auxiliary statistics...", flush=True)
    st = window_stats(chm_src, r0, c0, n_rows, n_cols, step_px, WIN_CHM, SUB_Q)

    # forest type / altitude: fixed, inferred from plots inside if not given
    ft, al = FTYPE_FIXED, ALTI_FIXED
    if ft is None or al is None:
        import pandas as pd
        nfi = pd.read_csv(ab2.NFI, low_memory=False)
        nfi['npp'] = nfi['npp'].astype(str).str.strip()
        sel = nfi[(nfi['xl93'].between(out_x[0], out_x[-1])) &
                  (nfi['yl93'].between(out_y[-1], out_y[0]))]
        fac = ab2.build_test_factors()
        sel = sel[['npp', 'xl93', 'yl93']].merge(fac, on='npp', how='left').dropna()
        if len(sel):
            ft = ft or sel['Ftype'].mode().iloc[0]
            al = al or sel['Altitude'].mode().iloc[0]
            print(f"    inferred from {len(sel)} NFI plots: Ftype={ft} Altitude={al}")
        else:
            ft, al = ft or ab2.FTYPE[0], al or ab2.ALTI[0]
            print(f"    no plots inside; defaulting Ftype={ft} Altitude={al}")

    A = np.zeros((12, n_rows, n_cols), 'float32')
    for k, nm in enumerate(('mean', 'std', 'max', 'p90', 'p50')):
        A[k] = st[nm]
    A[5] = 0.0                                   # tree density: 0 in training
    for k, lv in enumerate(ab2.FTYPE):
        A[6 + k] = 1.0 if lv == ft else 0.0
    for k, lv in enumerate(ab2.ALTI):
        A[9 + k] = 1.0 if lv == al else 0.0
    flat = asc.transform(A.reshape(12, -1).T).T.astype('float32')
    AUX = torch.from_numpy(flat.reshape(1, 12, n_rows, n_cols)).to(dev)

    # ---- fuse -----------------------------------------------------------
    with torch.no_grad():
        PA = fcn.embed_aux(aux_map=AUX)
        pred = fcn.fuse(PC, PS, PA)[0].cpu().numpy()     # (5, n_rows, n_cols)
    for i, t in enumerate(TARGETS):
        s = tsc[t]
        pred[i] = np.clip(pred[i] * s.scale_[0] + s.mean_[0], 0, CAP[t])
    bad = st['valid'] < MIN_VALID
    pred[:, bad] = np.nan
    print(f"  masked {100*bad.mean():.1f}% of cells (incomplete CHM window)",
          flush=True)

    # ---- write ----------------------------------------------------------
    tr = from_origin(out_x[0] - OUT_RES / 2, out_y[0] + OUT_RES / 2, OUT_RES, OUT_RES)
    dst = f'{OUTDIR}/msmap_{TAG}_10m.tif'
    prof = dict(driver='GTiff', height=n_rows, width=n_cols, count=6,
                dtype='float32', crs=chm_src.crs, transform=tr, nodata=np.nan,
                compress='deflate', tiled=True)
    with rasterio.open(dst, 'w', **prof) as d:
        for i, t in enumerate(TARGETS):
            d.write(pred[i].astype('float32'), i + 1)
            d.set_band_description(i + 1, t)
        d.write(st['valid'].astype('float32'), 6)
        d.set_band_description(6, 'valid_fraction')
    chm_src.close()
    print("  wrote", dst, flush=True)

    for i, t in enumerate(TARGETS):
        v = pred[i][np.isfinite(pred[i])]
        print(f"    {t:8s} n={v.size:7d} min {v.min():8.2f} mean {v.mean():8.2f} "
              f"max {v.max():8.2f} sd {v.std():7.2f}")
    json.dump(dict(tag=TAG, ftype=ft, alti=al, n_rows=n_rows, n_cols=n_cols,
                   out_res=OUT_RES, bounds=[float(out_x[0]), float(out_y[-1]),
                                            float(out_x[-1]), float(out_y[0])],
                   masked_pct=float(100 * bad.mean()),
                   seconds=round(time.time() - t0, 1)),
              open(f'{OUTDIR}/msmap_{TAG}_meta.json', 'w'), indent=2)
    print(f"  DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
