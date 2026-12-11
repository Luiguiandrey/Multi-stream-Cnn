"""
Complete benchmark table - every model, one protocol, one set of plots.

Trained models (CNN, ResNet-50, ablations) are recomputed from their own
per-plot prediction CSVs. Foundation models are frozen-encoder ridge probes
over the saved embeddings. DRF comes from the published numbers, since there
is no per-plot prediction file for it.

Everything is scored on the canonical test partition from
BASELINE_V2/results/fold_full/predictions_test.csv, and every probe head is
fitted on the calibration partition alone with department-blocked fold
selection.

Whatever embedding files are present get used; missing ones are skipped and
reported. Run it again after adding a model and the table grows.

  & "C:\\Users\\lramirez-parra\\.conda\\envs\\fm2\\python.exe" full_table.py
"""

import os, sys, glob, traceback
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

ARCH   = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\REVISION ROUND\EXPLOR_ARCHIVE\cti99"
NFI    = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\NFI Data\xy_nfistats_24.csv"
SPLITS = os.path.join(ARCH, "BASELINE_V2", "data_used")
CANON  = os.path.join(ARCH, "BASELINE_V2", "results", "fold_full", "predictions_test.csv")
EMB    = os.path.join(ARCH, "MS_MAP", "fm_embed")

TARGETS = ['v_wac', 'ba_wac', 'qmd_wac', 'H0_wac', 'pv_wac']
LABEL   = {'v_wac':'V','ba_wac':'BA','qmd_wac':'QMD','H0_wac':'Hd','pv_wac':'GSVI'}
ORDER   = ['V','BA','QMD','Hd','GSVI']
ALPHAS  = [1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5]

# published, no per-plot file available
DRF = {'V':(0.59,103.70,46.20,73.14,32.59,-4.33,-1.93),
       'BA':(0.39,11.15,42.75,8.48,32.52,0.45,1.71),
       'QMD':(0.34,0.09,35.80,0.06,25.91,0.01,2.37),
       'Hd':(0.70,3.58,17.34,2.58,12.52,-0.65,-3.16),
       'GSVI':(0.34,3.54,60.88,2.54,43.73,0.16,2.81)}

def log(*a): print(*a, flush=True)

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    e = p - y; mu = float(np.mean(y))
    rmse = float(np.sqrt(np.mean(e**2))); mae = float(np.mean(np.abs(e))); b = float(np.mean(e))
    return dict(R2=r2_score(y, p), RMSE=rmse, RMSE_pct=100*rmse/mu,
                MAE=mae, MAE_pct=100*mae/mu, BIAS=b, BIAS_pct=100*b/mu)

# ------------------------------------------------------------------ index
def read_split(name, label):
    p = os.path.join(SPLITS, name)
    with open(p, "rb") as f:
        if b"XSym" in f.read(16):
            sys.exit(f"{p} is a symlink stub, not a CSV.")
    d = pd.read_csv(p)[["npp"]].copy()
    d["npp"] = d.npp.astype(str); d["split"] = label
    return d

meta = pd.concat([read_split("calval_used.csv","calval"),
                  read_split("test_used.csv","test")], ignore_index=True)
TEST = pd.read_csv(CANON).npp.astype(str).tolist()
nfi  = pd.read_csv(NFI, low_memory=False).drop_duplicates("npp", keep="first")
nfi["npp"] = nfi.npp.astype(str)
df = meta.merge(nfi[["npp","dep"]+TARGETS], on="npp", how="left")
log(f"plot index: {len(df)} | canonical test ids: {len(TEST)}")

# ------------------------------------------------------------------ embeddings
def load_emb(fname):
    p = os.path.join(EMB, fname)
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    s = pd.Series(range(len(d["npp"])), index=pd.Index(d["npp"].astype(str)))
    pos = s.reindex(df.npp).values           # align to our index order
    if np.isnan(pos).any():
        log(f"  {fname}: {int(np.isnan(pos).sum())} plots absent, filled non-finite")
    X = np.full((len(df), d["X"].shape[1]), np.nan, np.float32)
    ok = ~np.isnan(pos)
    X[ok] = d["X"][pos[ok].astype(int)]
    return X

log("\nembedding files found:")
for f in sorted(os.path.basename(x) for x in glob.glob(os.path.join(EMB, "*.npz"))):
    log("  " + f)

E = {k: load_emb(v) for k, v in {
    "satmae_rgb":   "satmae_rgb.npz",
    "satmae_s2":    "satmae_s2.npz",
    "tm_s2":        "terramind_s2.npz",
    "tm_dtm":       "terramind_dtm.npz",
    "tm_dsm":       "terramind_dsm.npz",
    "tm_chm":       "terramind_chm.npz",
    "tm_s2dsm":     "terramind_s2_dsm.npz",
    "tm_s2_zero":   "terramind_s2_manual_zero.npz",
    "tm_s2_wl":     "terramind_s2_wavelength_copy.npz",
    "tm_s2_bands":  "terramind_s2_bands_arg.npz",
}.items()}
for p in glob.glob(os.path.join(EMB, "prithvi_v2_300_s2_*.npz")):
    E["prithvi"] = load_emb(os.path.basename(p))

have = lambda *k: all(E.get(x) is not None for x in k)

SETS = {}
if have("satmae_rgb","satmae_s2"):
    D = E["satmae_rgb"].shape[1] // 2        # [CLS | mean-pooled]
    SETS["SatMAE"]            = np.hstack([E["satmae_rgb"][:,D:], E["satmae_s2"][:,D:]])
    SETS["SatMAE aerial"]     = E["satmae_rgb"][:,D:]
    SETS["SatMAE S2"]         = E["satmae_s2"][:,D:]
if have("tm_s2","tm_dsm","tm_chm"):
    SETS["TerraMind"]         = np.hstack([E["tm_s2"], E["tm_dsm"], E["tm_chm"]])
if have("tm_s2"):   SETS["TerraMind S2"]   = E["tm_s2"]
if have("tm_dtm"):  SETS["TerraMind DTM"]  = E["tm_dtm"]
if have("tm_dsm"):  SETS["TerraMind DSM"]  = E["tm_dsm"]
if have("tm_chm"):  SETS["TerraMind CHM"]  = E["tm_chm"]
if have("tm_s2dsm"):SETS["TerraMind S2+DSM joint"] = E["tm_s2dsm"]
if have("tm_s2_wl"):SETS["TerraMind S2 wl-copy"]   = E["tm_s2_wl"]
if have("tm_s2_bands"): SETS["TerraMind S2 bands="] = E["tm_s2_bands"]
if have("prithvi"): SETS["Prithvi"]        = E["prithvi"]
if have("prithvi","tm_chm"):
    SETS["Prithvi + TM CHM"] = np.hstack([E["prithvi"], E["tm_chm"]])
if have("satmae_rgb","tm_chm"):
    D = E["satmae_rgb"].shape[1] // 2
    SETS["SatMAE aerial + TM CHM"] = np.hstack([E["satmae_rgb"][:,D:], E["tm_chm"]])

log(f"\nfeature sets to probe: {len(SETS)}")
if not SETS:
    sys.exit("no embeddings found - check the EMB path")

# ------------------------------------------------------------------ probes
rows = []
for name, X in SETS.items():
    fin = np.isfinite(X).all(1)
    tr = (df.split == "calval").values & fin
    te = df.npp.isin(TEST).values & fin
    assert not (tr & te).any(), f"LEAK in {name}"
    Xs = StandardScaler().fit(X[tr]).transform(np.nan_to_num(X)).astype(np.float32)
    for t in TARGETS:
        y = df[t].values.astype(float)
        ok = ~np.isnan(y) & ~df.dep.isna().values
        a, b = tr & ok, te & ok
        best = (None, -9e9)
        for al in ALPHAS:
            s = [r2_score(y[a][ib], Ridge(alpha=al).fit(Xs[a][ia], y[a][ia]).predict(Xs[a][ib]))
                 for ia, ib in GroupKFold(n_splits=5).split(Xs[a], y[a], groups=df.dep.values[a])]
            if np.mean(s) > best[1]: best = (al, float(np.mean(s)))
        p = Ridge(alpha=best[0]).fit(Xs[a], y[a]).predict(Xs[b])
        rows.append(dict(Model=name, Target=LABEL[t], n=int(b.sum()),
                         alpha=best[0], cv_r2=round(best[1],4), **metrics(y[b], p)))
    log(f"  probed {name}  (n={int(te.sum())})")
    del Xs

# ------------------------------------------------------------------ trained models
def from_pred(path, name):
    if not os.path.exists(path):
        log(f"  missing: {name}"); return []
    d = pd.read_csv(path); d["npp"] = d.npp.astype(str)
    d = d[d.npp.isin(TEST)]
    out = []
    for t in TARGETS:
        co, cp = f"{t}_obs", f"{t}_pred"
        if co not in d or cp not in d: continue
        m = d[[co,cp]].dropna()
        out.append(dict(Model=name, Target=LABEL[t], n=len(m), **metrics(m[co], m[cp])))
    log(f"  scored {name}  (n={len(d)})")
    return out

log("\ntrained models:")
rows += from_pred(CANON, "CNN")
rows += from_pred(os.path.join(ARCH,"RESNET50_CONTROL","results","25k_random_scratch",
                               "predictions_test.csv"), "ResNet50")
abl = []
for cfg in ["chm_only","no_ortho","no_s2","no_dtm","no_chmstats","no_aux"]:
    abl += from_pred(os.path.join(ARCH,"BASELINE_V2","ablation","results",cfg,
                                  "predictions_test.csv"), f"abl:{cfg}")
for lab, v in DRF.items():
    rows.append(dict(Model="DRF", Target=lab, n=np.nan, R2=v[0], RMSE=v[1], RMSE_pct=v[2],
                     MAE=v[3], MAE_pct=v[4], BIAS=v[5], BIAS_pct=v[6]))

res = pd.DataFrame(rows + abl)
res.to_csv(os.path.join(EMB, "full_table_long.csv"), index=False)

# ------------------------------------------------------------------ output
MAIN = [m for m in ["CNN","DRF","ResNet50","TerraMind","Prithvi","SatMAE"]
        if m in set(res.Model)]
hdr = "%-6s %-10s %6s %9s %7s %8s %7s %8s %7s" % (
      "Target","Model","R2","RMSE","RMSE%","MAE","MAE%","BIAS","BIAS%")

log("\n" + "="*len(hdr))
log("MAIN TABLE - canonical test partition (n = %d)" % len(TEST))
log("="*len(hdr)); log(hdr); log("-"*len(hdr))
for lab in ORDER:
    for m in MAIN:
        r = res[(res.Target==lab) & (res.Model==m)]
        if not len(r): continue
        r = r.iloc[0]
        log("%-6s %-10s %6.2f %9.2f %7.2f %8.2f %7.2f %8.2f %7.2f" %
            (lab, m, r.R2, r.RMSE, r.RMSE_pct, r.MAE, r.MAE_pct, r.BIAS, r.BIAS_pct))
    log("-"*len(hdr))

log("\nmean R2 across the five targets")
means = (res[res.Target.isin(ORDER)].groupby("Model")
            .filter(lambda g: len(g) == 5)
            .groupby("Model").R2.mean().sort_values(ascending=False))
for k, v in means.items():
    log("   %-26s %.4f" % (k, v))

log("\nper-target R2, every configuration")
piv = res[res.Target.isin(ORDER)].pivot_table(index="Model", columns="Target",
                                              values="R2")[ORDER]
log(piv.round(3).to_string())

if have("tm_dtm","tm_dsm","tm_chm"):
    log("\ndoes the elevation channel carry canopy?  (same encoder, same normalisation)")
    g = lambda m, t: res[(res.Model==m)&(res.Target==t)].R2.iloc[0]
    for t in ORDER:
        log("   %-5s dtm %+.3f -> dsm %+.3f  (delta %+.3f)   chm %+.3f" %
            (t, g("TerraMind DTM",t), g("TerraMind DSM",t),
             g("TerraMind DSM",t)-g("TerraMind DTM",t), g("TerraMind CHM",t)))

piv.round(4).to_csv(os.path.join(EMB, "full_table_r2.csv"))
log(f"\nwrote full_table_long.csv and full_table_r2.csv to\n  {EMB}")

if __name__ == "__main__":
    pass
