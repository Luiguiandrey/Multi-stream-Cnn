"""
Prithvi-EO-2.0 frozen probe  (Windows / local GPU)

Prithvi is a masked-autoencoder ViT on HLS imagery at 30 m - the closest
architectural comparison to SatMAE in the benchmark. Six bands:
Blue, Green, Red, NIR-narrow, SWIR-1, SWIR-2, which we have as
B02, B03, B04, B8A, B11, B12.

Normalisation constants come from terratorch's own source
(models/backbones/prithvi_vit.py), not from a README.

Run:
  & "C:\\Users\\lramirez-parra\\.conda\\envs\\fm2\\python.exe" prithvi_experiment.py
"""

import os, sys, time, traceback
import numpy as np
import pandas as pd

PATCHES = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\RS PATCHES"
NFI     = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\NFI Data\xy_nfistats_24.csv"
ARCH    = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\REVISION ROUND\EXPLOR_ARCHIVE\cti99"
SPLITS  = os.path.join(ARCH, "BASELINE_V2", "data_used")
CANON   = os.path.join(ARCH, "BASELINE_V2", "results", "fold_full", "predictions_test.csv")
OUT     = os.path.join(ARCH, "MS_MAP", "fm_embed")
os.environ.setdefault("HF_HOME", os.path.join(ARCH, "hf_cache"))

import rasterio, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from terratorch.registry import BACKBONE_REGISTRY
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

MODEL   = "terratorch_prithvi_eo_v2_300"
TARGETS = ['v_wac', 'ba_wac', 'qmd_wac', 'H0_wac', 'pv_wac']
LABEL   = {'v_wac':'V','ba_wac':'BA','qmd_wac':'QMD','H0_wac':'Hd','pv_wac':'GSVI'}
ALPHAS  = [1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5]

# Prithvi EO v2, six HLS bands in this order
P_MEAN = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], np.float32)
P_STD  = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], np.float32)
# our tif bands (1-based): 1=B02 2=B03 3=B04 4=B05 5=B06 6=B07 7=B08 8=B8A 9=B11 10=B12
#            blue green red nir-narrow swir1 swir2
OUR_BANDS = [1, 2, 3, 8, 9, 10]

def log(*a): print(*a, flush=True)

# ------------------------------------------------------------------ index
def read_split(name, label):
    p = os.path.join(SPLITS, name)
    with open(p, "rb") as f:
        if b"XSym" in f.read(16):
            sys.exit(f"{p} is a symlink stub, not a CSV.")
    d = pd.read_csv(p)
    if "npp" not in d.columns:
        sys.exit(f"{p}: no 'npp' column, found {list(d.columns)[:8]}")
    d = d[["npp"]].copy(); d["split"] = label
    return d

def build_index():
    meta = pd.concat([read_split("calval_used.csv", "calval"),
                      read_split("test_used.csv", "test")], ignore_index=True)
    meta["npp"] = meta.npp.astype(str)
    s2 = os.path.join(PATCHES, "S2")
    meta["ok"] = [os.path.exists(os.path.join(s2, f"{n}.tif")) for n in meta.npp]
    log(f"plots: {len(meta)} | with S2 tif: {int(meta.ok.sum())}")
    if not meta.ok.any():
        sys.exit(f"no tifs under {s2}")
    return meta[meta.ok].reset_index(drop=True)

# ------------------------------------------------------------------ input
class DS(Dataset):
    def __init__(s, npps, size): s.n, s.sz = list(npps), size
    def __len__(s): return len(s.n)
    def __getitem__(s, i):
        with rasterio.open(os.path.join(PATCHES, "S2", f"{s.n[i]}.tif")) as f:
            a = f.read(OUR_BANDS).astype(np.float32)
        a = np.nan_to_num(a, nan=0.0)
        t = F.interpolate(torch.from_numpy(a)[None], size=(s.sz, s.sz),
                          mode="bilinear", align_corners=False)[0]
        return (t - torch.from_numpy(P_MEAN.reshape(-1,1,1))) / torch.from_numpy(P_STD.reshape(-1,1,1))

# ------------------------------------------------------------------ model
def tokens_of(o):
    """whatever forward returns -> (B, N, D) of the last layer"""
    if torch.is_tensor(o):
        return o
    if isinstance(o, (list, tuple)):
        return tokens_of(o[-1])
    if isinstance(o, dict):
        return tokens_of(list(o.values())[-1])
    raise TypeError(type(o))

def probe():
    """find an input shape and size the model accepts"""
    log(f"\n--- probing {MODEL} ---")
    try:
        m = BACKBONE_REGISTRY.build(MODEL, pretrained=True).eval()
    except Exception as e:
        log(f"  build failed: {type(e).__name__}: {str(e)[:200]}")
        return None, None
    log(f"  built OK, {sum(p.numel() for p in m.parameters())/1e6:.0f}M params")
    for sz in (224, 96):
        for shape, desc in (((2, 6, sz, sz), "B,C,H,W"),
                            ((2, 6, 1, sz, sz), "B,C,T,H,W")):
            try:
                with torch.no_grad():
                    t = tokens_of(m(torch.zeros(*shape)))
                log(f"  {desc:9s} @{sz:3d} -> {tuple(t.shape)}")
                del m
                return sz, (len(shape) == 5)
            except Exception as e:
                log(f"  {desc:9s} @{sz:3d} -> {type(e).__name__}: {str(e)[:90]}")
    del m
    return None, None

@torch.no_grad()
def extract(meta, size, temporal, bs=16):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = BACKBONE_REGISTRY.build(MODEL, pretrained=True).to(dev).eval()
    dl = DataLoader(DS(meta.npp, size), batch_size=bs, shuffle=False, num_workers=0)
    out, t0 = [], time.time()
    for bi, x in enumerate(dl):
        x = x.to(dev)
        if temporal:
            x = x.unsqueeze(2)                   # B,C,1,H,W
        out.append(tokens_of(model(x)).mean(1).float().cpu().numpy())
        if bi % 100 == 0:
            log(f"    {min((bi+1)*bs, len(meta)):6d}/{len(meta)}  {(time.time()-t0)/60:.1f} min")
    X = np.concatenate(out).astype(np.float32)
    del model
    if dev == "cuda": torch.cuda.empty_cache()
    log(f"    {X.shape}  non-finite rows {int((~np.isfinite(X)).any(1).sum())}"
        f"  [{(time.time()-t0)/60:.1f} min]")
    return X

# ------------------------------------------------------------------ head
def probe_head(X, df, tr, te):
    Xs = StandardScaler().fit(X[tr]).transform(X).astype(np.float32)
    rows = []
    for t in TARGETS:
        y = df[t].values.astype(float)
        ok = ~np.isnan(y) & ~df.dep.isna().values
        a_tr, a_te = tr & ok, te & ok
        best = (None, -9e9)
        for a in ALPHAS:
            s = [r2_score(y[a_tr][ib],
                          Ridge(alpha=a).fit(Xs[a_tr][ia], y[a_tr][ia]).predict(Xs[a_tr][ib]))
                 for ia, ib in GroupKFold(n_splits=5).split(Xs[a_tr], y[a_tr],
                                                            groups=df.dep.values[a_tr])]
            if np.mean(s) > best[1]: best = (a, float(np.mean(s)))
        p = Ridge(alpha=best[0]).fit(Xs[a_tr], y[a_tr]).predict(Xs[a_te])
        e = p - y[a_te]; mu = float(np.mean(y[a_te]))
        rows.append(dict(target=LABEL[t], alpha=best[0], cv_r2=round(best[1],4),
                         test_r2=round(r2_score(y[a_te], p),4),
                         rmse=round(float(np.sqrt(np.mean(e**2))),3),
                         rmse_pct=round(100*float(np.sqrt(np.mean(e**2)))/mu,2),
                         bias=round(float(np.mean(e)),3),
                         bias_pct=round(100*float(np.mean(e))/mu,2),
                         n=int(a_te.sum())))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    log(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    meta = build_index()

    size, temporal = probe()
    if size is None:
        sys.exit("could not find an input shape Prithvi accepts - see the probe output above")
    log(f"\nusing size={size}, temporal_dim={temporal}")

    path = os.path.join(OUT, f"prithvi_v2_300_s2_{size}.npz")
    if os.path.exists(path):
        log(f"already extracted, loading {path}")
        X = np.load(path, allow_pickle=True)["X"]
    else:
        log("\nextracting")
        X = extract(meta, size, temporal)
        np.savez(path, X=X, npp=np.array(meta.npp.tolist()),
                 split=np.array(meta.split.tolist()))
        log(f"saved {path}")

    TEST = pd.read_csv(CANON).npp.astype(str).tolist()
    nfi = pd.read_csv(NFI, low_memory=False).drop_duplicates("npp", keep="first")
    nfi["npp"] = nfi.npp.astype(str)
    df = meta.merge(nfi[["npp","dep"] + TARGETS], on="npp", how="left")

    fin = np.isfinite(X).all(1)
    tr = (df.split == "calval").values & fin
    te = df.npp.isin(TEST).values & fin
    assert not (tr & te).any(), "LEAK"
    log(f"\ncalval {tr.sum()} | canonical test {te.sum()} of {len(TEST)} | dropped {int((~fin).sum())}")

    res = probe_head(X, df, tr, te)
    log("\n" + "="*78)
    log(f"PRITHVI-EO-2.0 300M, frozen probe, Sentinel-2 six bands @{size}px")
    log("="*78)
    log(res.to_string(index=False))
    log(f"\nmean test R2: {res.test_r2.mean():.4f}")
    res.to_csv(os.path.join(OUT, "prithvi_v2_300_metrics.csv"), index=False)

    log("\nfor context, same protocol and plots:")
    log("  MS-FEED (CNN)          0.5453")
    log("  ResNet-50              0.5006")
    log("  DRF                    0.4720")
    log("  TerraMind cat(s2,dsm,chm) 0.4467")
    log("  SatMAE++ aerial+S2     0.2942")
    log("  TerraMind S2 only      0.2473")
    log(f"  Prithvi  S2 only       {res.test_r2.mean():.4f}   <- this run")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
