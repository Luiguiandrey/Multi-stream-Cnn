import os, sys
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
sys.path.append("/projects/oga96/cti99/fm_code/satmae_pp")

DATA="/projects/oga96/cti99/data/plots_100m"
CKD ="/projects/oga96/cti99/fm_ckpt"
GROUPS=((0,1,2,6),(3,4,5,7),(8,9))

RGB_MEAN=np.array([0.4182007312774658,0.4214799106121063,0.3991275727748871],np.float32)
RGB_STD =np.array([0.28774282336235046,0.27541765570640564,0.2764017581939697],np.float32)
M13=np.array([1370.19151926,1184.3824625,1120.77120066,1136.26026392,1263.73947144,
              1645.40315151,1846.87040806,1762.59530783,1972.62420416,582.72633433,
              14.77112979,1732.16362238,1247.91870117],np.float32)
S13=np.array([633.15169573,650.2842772,712.12507725,965.23119807,948.9819932,
              1108.06650639,1258.36394548,1233.1492281,1364.38688993,472.37967789,
              14.3114637,1310.36996126,1087.6020813],np.float32)
KEEP=[i for i in range(13) if i not in (0,9,10)]
S2_MEAN=torch.from_numpy(M13[KEEP][:,None,None]); S2_STD=torch.from_numpy(S13[KEEP][:,None,None])

def load_rgb(npp,size=224):
    with rasterio.open(f"{DATA}/ORTHO/{npp}.tif") as s:
        a=s.read([1,2,3]).astype(np.float32)
    t=torch.from_numpy(np.clip(a,0,255)/255.0)[None]
    t=F.interpolate(t,size=(size,size),mode="bilinear",align_corners=False,antialias=True)[0]
    return (t-torch.from_numpy(RGB_MEAN)[:,None,None])/torch.from_numpy(RGB_STD)[:,None,None]

def load_s2(npp,size=96):
    with rasterio.open(f"{DATA}/S2/{npp}.tif") as s:
        a=s.read(list(range(1,11))).astype(np.float32)   # raw DN, NOT /10000
    t=torch.from_numpy(a)[None]
    t=F.interpolate(t,size=(size,size),mode="bilinear",align_corners=False)[0]
    return (t-S2_MEAN)/S2_STD

def report(tag,m,res,x):
    imp=[k for k in res.missing_keys if not k.startswith(("decoder","mask_token","head."))]
    print(f"\n[{tag}] missing total {len(res.missing_keys)} | IMPORTANT missing {len(imp)}")
    for k in imp[:15]: print("      MISSING", k)
    unx=[k for k in res.unexpected_keys if not k.startswith(("decoder","mask_token"))]
    print(f"      unexpected total {len(res.unexpected_keys)} | non-decoder {len(unx)}")
    for k in unx[:15]: print("      UNEXPECTED", k)
    m.eval()
    with torch.no_grad():
        o=m.forward_features(x)
    print("      input", tuple(x.shape), "-> forward_features", tuple(o.shape))

te=pd.read_csv("/projects/oga96/cti99/MS_MAP/splits/test_used.csv")
npps=list(te.npp.head(4))

import models_vit, models_vit_group_channels as mvg
print("building RGB ViT-L/16 @224 ...")
m1=models_vit.vit_large_patch16(img_size=224,patch_size=16,in_chans=3,
                                num_classes=1000,global_pool=False)
sd=torch.load(f"{CKD}/checkpoint_ViT-L_pretrain_fmow_rgb_modelonly.pth",map_location="cpu")["model"]
report("RGB",m1,m1.load_state_dict(sd,strict=False),torch.stack([load_rgb(n) for n in npps]))
del m1,sd

print("\nbuilding group-channel ViT-L/8 @96 ...")
m2=mvg.vit_large_patch16(img_size=96,patch_size=8,in_chans=10,
                         channel_groups=GROUPS,channel_embed=256,
                         num_classes=1000,global_pool=False)
sd=torch.load(f"{CKD}/checkpoint_ViT-L_pretrain_fmow_sentinel_modelonly.pth",map_location="cpu")["model"]
report("S2",m2,m2.load_state_dict(sd,strict=False),torch.stack([load_s2(n) for n in npps]))
