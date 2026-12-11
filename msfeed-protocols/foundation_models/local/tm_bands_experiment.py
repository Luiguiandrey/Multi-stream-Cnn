"""
TerraMind S2L2A band-handling experiment  (Windows / local GPU)

Answers Antoine's question: our tifs have 10 of the 12 bands TerraMind expects
(no B01, no B09). Three ways to deal with that, same encoder, same head:

  A  manual_zero      build the 12-channel tensor, leave the two missing slots
                      at the pretraining mean (= 0 after standardising)
  B  bands_arg        pass terratorch's own `bands=` argument and feed 10 channels
  C  wavelength_copy  fill the missing slots with the nearest band by wavelength
                      (B02 -> B01 slot, B8A -> B09 slot), Antoine's suggestion

Writes one .npz per variant, then fits ridge heads and prints the comparison
on the canonical 3,922-plot test set.

Run:
  & "C:\\Users\\lramirez-parra\\.conda\\envs\\fm2\\python.exe" tm_bands_experiment.py
"""

import os, sys, time, traceback
import numpy as np
import pandas as pd

# ----------------------------------------------------------------- paths
PATCHES = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\RS PATCHES"
NFI     = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\NFI Data\xy_nfistats_24.csv"
ARCH    = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\REVISION ROUND\EXPLOR_ARCHIVE\cti99"
SPLITS  = os.path.join(ARCH, "BASELINE_V2", "data_used")   # MS_MAP/splits were symlinks
CANON   = os.path.join(ARCH, "BASELINE_V2", "results", "fold_full", "predictions_test.csv")
OUT     = os.path.join(ARCH, "MS_MAP", "fm_embed")

# keep the HuggingFace cache beside the archive so it is reused, not re-downloaded
os.environ.setdefault("HF_HOME", os.path.join(ARCH, "hf_cache"))

import rasterio, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from terratorch.registry import BACKBONE_REGISTRY
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

SZ = 96
TARGETS = ['v_wac', 'ba_wac', 'qmd_wac', 'H0_wac', 'pv_wac']
LABEL   = {'v_wac':'V', 'ba_wac':'BA', 'qmd_wac':'QMD', 'H0_wac':'Hd', 'pv_wac':'GSVI'}
ALPHAS  = [1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5]

# TerraMind S2L2A published statistics, 12 slots:
#   0 B01  1 B02  2 B03  3 B04  4 B05  5 B06  6 B07  7 B08  8 B8A  9 B09  10 B11  11 B12
S2M = np.array([1390.458, 1503.317, 1718.197, 1853.910, 2199.100, 2779.975,
                2987.011, 3083.234, 3132.220, 3162.988, 2424.884, 1857.648], np.float32)
S2S = np.array([2106.761, 2141.107, 2038.973, 2134.138, 2085.321, 1889.926,
                1820.257, 1871.918, 1753.829, 1797.379, 1434.261, 1334.311], np.float32)

# our tif bands 1..10 are B02 B03 B04 B05 B06 B07 B08 B8A B11 B12
OURS    = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]   # which slot each of our bands fills
MISSING = [0, 9]                             # B01, B09
NEAREST = {0: 0, 9: 7}                       # slot 0 <- our B02 (idx 0); slot 9 <- our B8A (idx 7)

def log(*a):
    print(*a, flush=True)

# ----------------------------------------------------------------- plot index
def read_split(name, label):
    p = os.path.join(SPLITS, name)
    with open(p, "rb") as f:
        head = f.read(16)
    if b"XSym" in head or b"!<symlink>" in head:
        sys.exit(f"{p} is a symlink stub, not a CSV - point SPLITS at the real files.")
    d = pd.read_csv(p)
    if "npp" not in d.columns:
        sys.exit(f"{p} has no 'npp' column; found {list(d.columns)[:8]}")
    d = d[["npp"]].copy()
    d["split"] = label
    return d

def build_index():
    cv = read_split("calval_used.csv", "calval")
    te = read_split("test_used.csv", "test")
    meta = pd.concat([cv, te], ignore_index=True)
    meta["npp"] = meta.npp.astype(str)
    s2dir = os.path.join(PATCHES, "S2")
    meta["ok"] = [os.path.exists(os.path.join(s2dir, f"{n}.tif")) for n in meta.npp]
    log(f"plots in splits: {len(meta)} | with an S2 tif: {int(meta.ok.sum())} | missing: {int((~meta.ok).sum())}")
    if meta.ok.sum() == 0:
        sys.exit(f"No tifs found under {s2dir} - check the PATCHES path.")
    return meta[meta.ok].reset_index(drop=True)

# ----------------------------------------------------------------- inputs
def read_s2(npp):
    """our 10 spectral bands, raw DN, (10, H, W)"""
    with rasterio.open(os.path.join(PATCHES, "S2", f"{npp}.tif")) as s:
        return s.read(list(range(1, 11))).astype(np.float32)

def resize(a, sz=SZ):
    return F.interpolate(torch.from_numpy(a)[None], size=(sz, sz),
                         mode="bilinear", align_corners=False)[0]

def make_input(npp, variant):
    a = np.nan_to_num(read_s2(npp), nan=0.0)

    if variant == "bands_arg":
        # 10 channels, standardised with each band's own statistics
        t = resize(a)
        m = torch.from_numpy(S2M[OURS].reshape(-1, 1, 1))
        s = torch.from_numpy(S2S[OURS].reshape(-1, 1, 1))
        return (t - m) / s

    full = np.zeros((12, a.shape[1], a.shape[2]), np.float32)
    for j, slot in enumerate(OURS):
        full[slot] = a[j]

    if variant == "wavelength_copy":
        # put the nearest neighbour's reflectance into the empty slot, then
        # standardise with that slot's own statistics
        for slot, src in NEAREST.items():
            full[slot] = a[src]

    t = resize(full)
    t = (t - torch.from_numpy(S2M.reshape(-1, 1, 1))) / torch.from_numpy(S2S.reshape(-1, 1, 1))

    if variant == "manual_zero":
        for slot in MISSING:
            t[slot] = 0.0                      # exactly the pretraining mean
    return t

class DS(Dataset):
    def __init__(s, npps, variant): s.n, s.v = list(npps), variant
    def __len__(s): return len(s.n)
    def __getitem__(s, i): return make_input(s.n[i], s.v)

# ----------------------------------------------------------------- model
def build(bands=None):
    kw = dict(pretrained=True, modalities=["S2L2A"], merge_method="mean")
    if bands is not None:
        kw["bands"] = bands
    return BACKBONE_REGISTRY.build("terramind_v1_base", **kw)

def discover_bands_arg():
    """Find the form terratorch's `bands=` accepts. Returns the value, or None."""
    log("\n--- probing what `bands=` accepts ---")
    NAMES = ["BLUE","GREEN","RED","RED_EDGE_1","RED_EDGE_2","RED_EDGE_3",
             "NIR_BROAD","NIR_NARROW","SWIR_1","SWIR_2"]
    CODES = ["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12"]
    # the error 'list object has no attribute items' says bands= is keyed by modality
    candidates = [
        ("dict names",   {"S2L2A": NAMES}),
        ("dict B-codes", {"S2L2A": CODES}),
        ("dict indices", {"S2L2A": OURS}),
        ("band names",   NAMES),
        ("B-codes",      CODES),
        ("slot indices", OURS),
    ]
    for name, val in candidates:
        try:
            m = build(bands=val).eval()
            with torch.no_grad():
                o = m({"S2L2A": torch.zeros(2, 10, SZ, SZ)})
            shp = tuple(o[-1].shape) if isinstance(o, (list, tuple)) else tuple(o.shape)
            log(f"  {name:14s} OK  -> {shp}")
            del m
            return val
        except Exception as e:
            log(f"  {name:14s} {type(e).__name__}: {str(e)[:110]}")
    log("  none accepted - skipping variant B")
    return None

# ----------------------------------------------------------------- extraction
@torch.no_grad()
def extract(meta, variant, bands=None, bs=32):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(bands=bands).to(dev).eval()
    dl = DataLoader(DS(meta.npp, variant), batch_size=bs, shuffle=False, num_workers=0)
    feats, t0 = [], time.time()
    for bi, x in enumerate(dl):
        o = model({"S2L2A": x.to(dev)})
        tok = o[-1] if isinstance(o, (list, tuple)) else o
        feats.append(tok.mean(1).float().cpu().numpy())
        if bi % 100 == 0:
            log(f"    {min((bi+1)*bs, len(meta)):6d}/{len(meta)}  {(time.time()-t0)/60:.1f} min")
    X = np.concatenate(feats).astype(np.float32)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    log(f"    {variant}: {X.shape}  non-finite rows {int((~np.isfinite(X)).any(1).sum())}"
        f"  [{(time.time()-t0)/60:.1f} min]")
    return X

# ----------------------------------------------------------------- head
def probe(X, df, test_mask, train_mask):
    sc = StandardScaler().fit(X[train_mask])
    Xs = sc.transform(X).astype(np.float32)
    rows = []
    for t in TARGETS:
        y = df[t].values.astype(float)
        ok = ~np.isnan(y) & ~df.dep.isna().values
        tr, te = train_mask & ok, test_mask & ok
        best = (None, -9e9)
        for a in ALPHAS:
            sc_ = [r2_score(y[tr][ib],
                            Ridge(alpha=a).fit(Xs[tr][ia], y[tr][ia]).predict(Xs[tr][ib]))
                   for ia, ib in GroupKFold(n_splits=5).split(Xs[tr], y[tr],
                                                              groups=df.dep.values[tr])]
            if np.mean(sc_) > best[1]:
                best = (a, float(np.mean(sc_)))
        p = Ridge(alpha=best[0]).fit(Xs[tr], y[tr]).predict(Xs[te])
        rows.append(dict(target=LABEL[t], alpha=best[0], cv_r2=round(best[1], 4),
                         test_r2=round(r2_score(y[te], p), 4),
                         bias=round(float(np.mean(p - y[te])), 3), n=int(te.sum())))
    return pd.DataFrame(rows)

# ----------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    log(f"device: {'cuda - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    log(f"HF_HOME: {os.environ['HF_HOME']}")

    meta = build_index()
    bands_val = discover_bands_arg()

    variants = [("manual_zero", None), ("wavelength_copy", None)]
    if bands_val is not None:
        variants.insert(1, ("bands_arg", bands_val))

    emb = {}
    for v, b in variants:
        path = os.path.join(OUT, f"terramind_s2_{v}.npz")
        if os.path.exists(path):
            log(f"\n[{v}] already extracted, loading")
            emb[v] = np.load(path, allow_pickle=True)["X"]
            continue
        log(f"\n[{v}] extracting")
        X = extract(meta, v, bands=b)
        np.savez(path, X=X,
                 npp=np.array(meta.npp.tolist()),
                 split=np.array(meta.split.tolist()))
        log(f"    saved {path}")
        emb[v] = X

    # ---- heads on the canonical test set ----
    TEST = pd.read_csv(CANON).npp.astype(str).tolist()
    nfi = pd.read_csv(NFI, low_memory=False).drop_duplicates("npp", keep="first")
    nfi["npp"] = nfi.npp.astype(str)
    df = meta.merge(nfi[["npp", "dep"] + TARGETS], on="npp", how="left")

    fin = np.ones(len(df), bool)
    for X in emb.values():
        fin &= np.isfinite(X).all(1)
    train_mask = (df.split == "calval").values & fin
    test_mask  = df.npp.isin(TEST).values & fin
    assert not (train_mask & test_mask).any(), "LEAK: a test plot is in calval"
    log(f"\ncalval {train_mask.sum()} | canonical test present {test_mask.sum()} of {len(TEST)}"
        f" | dropped non-finite {int((~fin).sum())}")

    res = {}
    for v in emb:
        log(f"\n[{v}] fitting heads")
        r = probe(emb[v], df, test_mask, train_mask)
        log(r.to_string(index=False))
        r.to_csv(os.path.join(OUT, f"bands_{v}.csv"), index=False)
        res[v] = r

    log("\n" + "=" * 72)
    log("S2L2A BAND HANDLING - test R2 (canonical plots)")
    log("=" * 72)
    piv = pd.DataFrame({v: r.set_index("target").test_r2 for v, r in res.items()})
    piv.loc["MEAN"] = piv.mean()
    log(piv.to_string())
    piv.to_csv(os.path.join(OUT, "bands_comparison.csv"))
    log("\nwrote bands_comparison.csv")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
