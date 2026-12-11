import os, numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
os.environ["HF_HOME"]="/projects/oga96/cti99/hf_cache"
from terratorch.registry import BACKBONE_REGISTRY

DATA="/projects/oga96/cti99/data/plots_100m"
NFI ="/projects/oga96/cti99/data/xy_nfistats_24.csv"
S2M=np.array([1390.458,1503.317,1718.197,1853.910,2199.100,2779.975,
              2987.011,3083.234,3132.220,3162.988,2424.884,1857.648],np.float32)
S2S=np.array([2106.761,2141.107,2038.973,2134.138,2085.321,1889.926,
              1820.257,1871.918,1753.829,1797.379,1434.261,1334.311],np.float32)
DEM_M, DEM_S = 670.665, 951.272
OURS=[1,2,3,4,5,6,7,8,10,11]     # our 10 bands -> TerraMind S2L2A slots

# plots spanning the canopy-height range
nfi=pd.read_csv(NFI, low_memory=False).drop_duplicates("npp")
te=pd.read_csv("/projects/oga96/cti99/MS_MAP/splits/test_used.csv")
d=te.merge(nfi[["npp","H0_wac"]],on="npp").dropna().sort_values("H0_wac")
sel=list(d.npp.head(4))+list(d.npp.tail(4))
print("H0 range of selection: %.1f .. %.1f m" % (d.H0_wac.iloc[0], d.H0_wac.iloc[-1]))

def rd(sub,npp):
    with rasterio.open(f"{DATA}/{sub}/{npp}.tif") as s: return s.read().astype(np.float32)
def rs(a,sz):
    return F.interpolate(torch.from_numpy(a)[None],size=(sz,sz),
                         mode="bilinear",align_corners=False)[0]

SZ=96
def mk_s2(npp):
    a=rd("S2",npp)[:10]
    full=np.zeros((12,a.shape[1],a.shape[2]),np.float32)
    for j,slot in enumerate(OURS): full[slot]=a[j]
    t=rs(full,SZ)
    out=(t-torch.from_numpy(S2M)[:,None,None])/torch.from_numpy(S2S)[:,None,None]
    for slot in [0,9]: out[slot]=0.0          # B01,B09 absent -> pretrained mean
    return out
def mk_dem(npp, what, own):
    chm=rd("CHM",npp); dtm=rd("DTM",npp)
    a={"dtm":dtm,"dsm":dtm+chm,"chm":chm}[what]
    a=np.nan_to_num(a,nan=0.0); t=rs(a,SZ)
    if own: return (t-t.mean())/(t.std()+1e-6)
    return (t-DEM_M)/DEM_S

def embed(model, key, batch):
    x=torch.stack(batch)
    with torch.no_grad(): o=model({key:x})
    return o[-1].mean(1).numpy()          # last layer, mean-pooled tokens

def report(tag, E):
    E=E/np.linalg.norm(E,axis=1,keepdims=True)
    C=E@E.T; iu=np.triu_indices(len(E),1)
    print("  %-28s cos sim  min %.5f  mean %.5f   between-plot std %.5f" %
          (tag, C[iu].min(), C[iu].mean(), E.std(0).mean()))

print("\n--- DEM-only encoder ---")
m=BACKBONE_REGISTRY.build("terramind_v1_base",pretrained=True,
                          modalities=["DEM"],merge_method="mean").eval()
for what in ["dtm","dsm","chm"]:
    for own in [False,True]:
        b=[mk_dem(n,what,own) for n in sel]
        print("  input range %.4f .. %.4f" % (float(min(x.min() for x in b)),
                                              float(max(x.max() for x in b))))
        report(f"{what} ({'our stats' if own else 'TerraMind stats'})", embed(m,"DEM",b))

print("\n--- S2L2A-only encoder (reference: should vary) ---")
m2=BACKBONE_REGISTRY.build("terramind_v1_base",pretrained=True,
                           modalities=["S2L2A"],merge_method="mean").eval()
report("S2L2A", embed(m2,"S2L2A",[mk_s2(n) for n in sel]))
