import sys, inspect
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
sys.path.append("/projects/oga96/cti99/fm_code/satmae_pp")
import models_vit_group_channels as mvg

DATA="/projects/oga96/cti99/data/plots_100m"
CKD ="/projects/oga96/cti99/fm_ckpt"
GROUPS=((0,1,2,6),(3,4,5,7),(8,9))

print("--- builder source ---")
print(inspect.getsource(mvg.vit_large_patch16))

M13=np.array([1370.19151926,1184.3824625,1120.77120066,1136.26026392,1263.73947144,
              1645.40315151,1846.87040806,1762.59530783,1972.62420416,582.72633433,
              14.77112979,1732.16362238,1247.91870117],np.float32)
S13=np.array([633.15169573,650.2842772,712.12507725,965.23119807,948.9819932,
              1108.06650639,1258.36394548,1233.1492281,1364.38688993,472.37967789,
              14.3114637,1310.36996126,1087.6020813],np.float32)
KEEP=[i for i in range(13) if i not in (0,9,10)]
S2_MEAN=torch.from_numpy(M13[KEEP][:,None,None]); S2_STD=torch.from_numpy(S13[KEEP][:,None,None])

def load_s2(npp,size=96):
    with rasterio.open(f"{DATA}/S2/{npp}.tif") as s:
        a=s.read(list(range(1,11))).astype(np.float32)
    t=torch.from_numpy(a)[None]
    t=F.interpolate(t,size=(size,size),mode="bilinear",align_corners=False)[0]
    return (t-S2_MEAN)/S2_STD

te=pd.read_csv("/projects/oga96/cti99/MS_MAP/splits/test_used.csv")
x=torch.stack([load_s2(n) for n in te.npp.head(4)])
print("input:", tuple(x.shape), "range %.2f .. %.2f" % (x.min(), x.max()))

m=mvg.vit_large_patch16(img_size=96, patch_size=8, in_chans=10,
                        channel_groups=GROUPS, num_classes=1000, global_pool=False)
sd=torch.load(f"{CKD}/checkpoint_ViT-L_pretrain_fmow_sentinel_modelonly.pth",
              map_location="cpu")["model"]
r=m.load_state_dict(sd, strict=False)
imp=[k for k in r.missing_keys if not k.startswith(("decoder","mask_token","head."))]
print("\n[S2] missing total %d | IMPORTANT missing %d" % (len(r.missing_keys), len(imp)))
for k in imp[:20]: print("      MISSING", k)
unx=[k for k in r.unexpected_keys if not k.startswith(("decoder","mask_token","proj_up","up_block"))]
print("      unexpected total %d | unexplained %d" % (len(r.unexpected_keys), len(unx)))
for k in unx[:20]: print("      UNEXPECTED", k)

m.eval()
with torch.no_grad():
    o=m.forward_features(x)
print("\nforward_features ->", tuple(o.shape))
print("feature stats: mean %.4f  std %.4f" % (o.mean(), o.std()))
