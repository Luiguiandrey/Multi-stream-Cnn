import os, sys, time
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.append("/projects/oga96/cti99/fm_code/satmae_pp")

KIND = sys.argv[1]                      # "rgb" or "s2"
DATA = "/projects/oga96/cti99/data/plots_100m"
MAP  = "/projects/oga96/cti99/MS_MAP"
CKD  = "/projects/oga96/cti99/fm_ckpt"
OUT  = f"{MAP}/fm_embed"; os.makedirs(OUT, exist_ok=True)
GROUPS = ((0,1,2,6),(3,4,5,7),(8,9))

RGB_MEAN = np.array([0.4182007312774658,0.4214799106121063,0.3991275727748871],np.float32).reshape(3,1,1)
RGB_STD  = np.array([0.28774282336235046,0.27541765570640564,0.2764017581939697],np.float32).reshape(3,1,1)
M13 = np.array([1370.19151926,1184.3824625,1120.77120066,1136.26026392,1263.73947144,
                1645.40315151,1846.87040806,1762.59530783,1972.62420416,582.72633433,
                14.77112979,1732.16362238,1247.91870117],np.float32)
S13 = np.array([633.15169573,650.2842772,712.12507725,965.23119807,948.9819932,
                1108.06650639,1258.36394548,1233.1492281,1364.38688993,472.37967789,
                14.3114637,1310.36996126,1087.6020813],np.float32)
KEEP = [i for i in range(13) if i not in (0,9,10)]
S2_MEAN = M13[KEEP].reshape(10,1,1); S2_STD = S13[KEEP].reshape(10,1,1)

# ---- plot list: identical to Paper 1 splits ----
cv = pd.read_csv(f"{MAP}/splits/calval_used.csv"); cv["split"]="calval"
te = pd.read_csv(f"{MAP}/splits/test_used.csv");   te["split"]="test"
meta = pd.concat([cv,te], ignore_index=True)
sub  = "ORTHO" if KIND=="rgb" else "S2"
meta["ok"] = [os.path.exists(f"{DATA}/{sub}/{n}.tif") for n in meta.npp]
print(f"plots {len(meta)} | with {sub} tif {meta.ok.sum()} | missing {(~meta.ok).sum()}", flush=True)
meta = meta[meta.ok].reset_index(drop=True)

class PlotDS(Dataset):
    def __init__(self, npps): self.npps=list(npps)
    def __len__(self): return len(self.npps)
    def __getitem__(self, i):
        n = self.npps[i]
        if KIND=="rgb":
            with rasterio.open(f"{DATA}/ORTHO/{n}.tif") as s:
                a = s.read([1,2,3]).astype(np.float32)
            a = np.clip(a,0,255)/255.0
            t = F.interpolate(torch.from_numpy(a)[None], size=(224,224),
                              mode="bilinear", align_corners=False, antialias=True)[0]
            t = (t - torch.from_numpy(RGB_MEAN)) / torch.from_numpy(RGB_STD)
        else:
            with rasterio.open(f"{DATA}/S2/{n}.tif") as s:
                a = s.read(list(range(1,11))).astype(np.float32)   # raw DN
            t = F.interpolate(torch.from_numpy(a)[None], size=(96,96),
                              mode="bilinear", align_corners=False)[0]
            t = (t - torch.from_numpy(S2_MEAN)) / torch.from_numpy(S2_STD)
        return t

if KIND=="rgb":
    import models_vit
    model = models_vit.vit_large_patch16(img_size=224, patch_size=16, in_chans=3,
                                         num_classes=1000, global_pool=False)
    ckpt = f"{CKD}/checkpoint_ViT-L_pretrain_fmow_rgb_modelonly.pth"
else:
    import models_vit_group_channels as mvg
    model = mvg.vit_large_patch16(img_size=96, patch_size=8, in_chans=10,
                                  channel_groups=GROUPS, num_classes=1000, global_pool=False)
    ckpt = f"{CKD}/checkpoint_ViT-L_pretrain_fmow_sentinel_modelonly.pth"

sd = torch.load(ckpt, map_location="cpu")["model"]
r  = model.load_state_dict(sd, strict=False)
imp = [k for k in r.missing_keys if not k.startswith(("decoder","mask_token","head."))]
print("important missing:", imp, flush=True)
assert all(k=="channel_cls_embed" for k in imp), f"unexpected missing weights: {imp}"
del sd

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(dev).eval()
store = {}
model.norm.register_forward_hook(lambda m,i,o: store.__setitem__("tok", o.detach()))

dl = DataLoader(PlotDS(meta.npp), batch_size=32, shuffle=False,
                num_workers=8, pin_memory=True)
feats, t0 = [], time.time()
with torch.no_grad():
    for bi, x in enumerate(dl):
        x = x.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(dev=="cuda")):
            model.forward_features(x)
        tok = store["tok"].float()                      # (B, 1+N, D)
        f = torch.cat([tok[:,0], tok[:,1:].mean(1)], 1) # (B, 2D)
        feats.append(f.cpu().numpy())
        if bi % 50 == 0:
            done = (bi+1)*32
            print("  %6d/%d  %.1f min" % (done, len(meta), (time.time()-t0)/60), flush=True)

X = np.concatenate(feats).astype(np.float32)
print("embeddings:", X.shape, "| nan", int(np.isnan(X).sum()), flush=True)
np.savez(f"{OUT}/satmae_{KIND}.npz",
         X=X, npp=meta.npp.values.astype(str), split=meta.split.values.astype(str))
print("saved", f"{OUT}/satmae_{KIND}.npz", "in %.1f min" % ((time.time()-t0)/60))
