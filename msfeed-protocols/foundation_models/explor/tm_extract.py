import os, time
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
os.environ.setdefault("HF_HOME","/projects/oga96/cti99/hf_cache")
from terratorch.registry import BACKBONE_REGISTRY

DATA="/projects/oga96/cti99/data/plots_100m"
MAP ="/projects/oga96/cti99/MS_MAP"
OUT =f"{MAP}/fm_embed"; os.makedirs(OUT,exist_ok=True)
SZ=96

S2M=np.array([1390.458,1503.317,1718.197,1853.910,2199.100,2779.975,
              2987.011,3083.234,3132.220,3162.988,2424.884,1857.648],np.float32).reshape(12,1,1)
S2S=np.array([2106.761,2141.107,2038.973,2134.138,2085.321,1889.926,
              1820.257,1871.918,1753.829,1797.379,1434.261,1334.311],np.float32).reshape(12,1,1)
DEM_M, DEM_S = 670.665, 951.272
OURS=[1,2,3,4,5,6,7,8,10,11]          # our 10 bands -> S2L2A slots (B01,B09 absent)

cv=pd.read_csv(f"{MAP}/splits/calval_used.csv"); cv["split"]="calval"
te=pd.read_csv(f"{MAP}/splits/test_used.csv");   te["split"]="test"
meta=pd.concat([cv,te],ignore_index=True)
keep=[all(os.path.exists(f"{DATA}/{s}/{n}.tif") for s in ("S2","CHM","DTM")) for n in meta.npp]
meta=meta[keep].reset_index(drop=True)
print("plots with all three rasters:", len(meta), flush=True)

# dataset-global CHM statistics from calibration plots only
samp=meta[meta.split=="calval"].npp.sample(400, random_state=0)
m1=[]; m2=[]
for n in samp:
    with rasterio.open(f"{DATA}/CHM/{n}.tif") as f:
        a=np.nan_to_num(f.read(1), nan=0.0)
    m1.append(a.mean()); m2.append((a.astype(np.float64)**2).mean())
CHM_M=float(np.mean(m1)); CHM_S=float(np.sqrt(np.mean(m2)-CHM_M**2))
print("global CHM mean %.3f  std %.3f  (from 400 calval plots)" % (CHM_M,CHM_S), flush=True)

def rs(a,sz):
    return F.interpolate(torch.from_numpy(a)[None], size=(sz,sz),
                         mode="bilinear", align_corners=False)[0]

class DS(Dataset):
    def __init__(s,n): s.n=list(n)
    def __len__(s): return len(s.n)
    def __getitem__(s,i):
        n=s.n[i]
        with rasterio.open(f"{DATA}/S2/{n}.tif") as f:
            a=f.read(list(range(1,11))).astype(np.float32)
        full=np.zeros((12,a.shape[1],a.shape[2]),np.float32)
        for j,slot in enumerate(OURS): full[slot]=a[j]
        s2=(rs(np.nan_to_num(full,nan=0.0),SZ)-torch.from_numpy(S2M))/torch.from_numpy(S2S)
        s2[0]=0.0; s2[9]=0.0                      # absent bands -> pretrained mean
        with rasterio.open(f"{DATA}/CHM/{n}.tif") as f:
            chm=np.nan_to_num(f.read(),nan=0.0).astype(np.float32)
        with rasterio.open(f"{DATA}/DTM/{n}.tif") as f:
            dtm=np.nan_to_num(f.read(),nan=0.0).astype(np.float32)
        return (s2,
                (rs(dtm,SZ)-DEM_M)/DEM_S,
                (rs(dtm+chm,SZ)-DEM_M)/DEM_S,
                (rs(chm,SZ)-CHM_M)/CHM_S)

dev="cuda" if torch.cuda.is_available() else "cpu"
def build(mods):
    return BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=True,
                                   modalities=mods, merge_method="mean").to(dev).eval()
m_s2, m_dem, m_both = build(["S2L2A"]), build(["DEM"]), build(["S2L2A","DEM"])
print("models built", flush=True)

KEYS=["s2","dtm","dsm","chm","s2_dsm"]
acc={k:[] for k in KEYS}
dl=DataLoader(DS(meta.npp), batch_size=32, shuffle=False, num_workers=8, pin_memory=True)
t0=time.time()
with torch.no_grad():
    for bi,(s2,dtm,dsm,chm) in enumerate(dl):
        s2=s2.to(dev,non_blocking=True); dtm=dtm.to(dev,non_blocking=True)
        dsm=dsm.to(dev,non_blocking=True); chm=chm.to(dev,non_blocking=True)
        acc["s2"]    .append(m_s2  ({"S2L2A":s2})           [-1].mean(1).float().cpu().numpy())
        acc["dtm"]   .append(m_dem ({"DEM":dtm})            [-1].mean(1).float().cpu().numpy())
        acc["dsm"]   .append(m_dem ({"DEM":dsm})            [-1].mean(1).float().cpu().numpy())
        acc["chm"]   .append(m_dem ({"DEM":chm})            [-1].mean(1).float().cpu().numpy())
        acc["s2_dsm"].append(m_both({"S2L2A":s2,"DEM":dsm}) [-1].mean(1).float().cpu().numpy())
        if bi % 50 == 0:
            print("  %6d/%d  %.1f min" % ((bi+1)*32, len(meta), (time.time()-t0)/60), flush=True)

npp=np.array(meta.npp.tolist()); spl=np.array(meta.split.tolist())
for k in KEYS:
    X=np.concatenate(acc[k]).astype(np.float32)
    print("%-8s %s  nonfinite rows %d" % (k, X.shape, int((~np.isfinite(X)).all(1).sum())), flush=True)
    np.savez(f"{OUT}/terramind_{k}.npz", X=X, npp=npp, split=spl)
print("done in %.1f min" % ((time.time()-t0)/60))
