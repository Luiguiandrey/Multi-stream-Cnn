import os, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

ROOT="/projects/oga96/cti99"
MAP =f"{ROOT}/MS_MAP"
NFI =f"{ROOT}/data/xy_nfistats_24.csv"
CANON=f"{ROOT}/BASELINE_V2/results/fold_full/predictions_test.csv"
TARGETS=['v_wac','ba_wac','qmd_wac','H0_wac','pv_wac']
LABEL={'v_wac':'V','ba_wac':'BA','qmd_wac':'QMD','H0_wac':'Hd','pv_wac':'GSVI'}
ALPHAS=[1e-1,1,1e1,1e2,1e3,1e4,1e5]
REPORT="rgb+s2_mean"

def metrics(y,p):
    mu=float(np.mean(y)); e=np.asarray(p)-np.asarray(y)
    rmse=float(np.sqrt(np.mean(e**2))); mae=float(np.mean(np.abs(e))); b=float(np.mean(e))
    return dict(R2=r2_score(y,p),RMSE=rmse,RMSE_pct=100*rmse/mu,
                MAE=mae,MAE_pct=100*mae/mu,BIAS=b,BIAS_pct=100*b/mu)

# ---------- canonical test set ----------
can=pd.read_csv(CANON)
TEST=can.npp.astype(str).tolist()
print("canonical test plots:", len(TEST), "| unique:", len(set(TEST)), flush=True)

def from_predfile(path, name, keep):
    if not os.path.exists(path): print("  missing:", path); return []
    d=pd.read_csv(path); d["npp"]=d.npp.astype(str)
    d=d[d.npp.isin(keep)]
    if len(d)==0: print("  no overlap:", path); return []
    out=[]
    for t in TARGETS:
        co,cp=f"{t}_obs",f"{t}_pred"
        if co not in d or cp not in d: continue
        m=d[[co,cp]].dropna()
        out.append(dict(Target=LABEL[t],Model=name,n=len(m),**metrics(m[co].values,m[cp].values)))
    print("  %-22s %d plots" % (name, len(d)), flush=True)
    return out

rows=[]
rows+=from_predfile(CANON,"CNN",TEST)
rows+=from_predfile(f"{ROOT}/RESNET50_CONTROL/results/25k_random_scratch/predictions_test.csv",
                    "ResNet50",TEST)
for cfg in ["chm_only","no_ortho","no_s2","no_chmstats","no_aux","no_dtm"]:
    rows+=from_predfile(f"{ROOT}/BASELINE_V2/ablation/results/{cfg}/predictions_test.csv",
                        f"abl:{cfg}",TEST)

# ---------- SatMAE probe on the same plots ----------
def load(kind):
    d=np.load(f"{MAP}/fm_embed/satmae_{kind}.npz", allow_pickle=True)
    return pd.DataFrame({"npp":d["npp"].astype(str),"split":d["split"].astype(str)}), d["X"]

m_rgb,X_rgb=load("rgb"); m_s2,X_s2=load("s2")
assert (m_rgb.npp.values==m_s2.npp.values).all()
meta=m_rgb; D=X_rgb.shape[1]//2
fin=np.logical_and(np.isfinite(X_rgb).all(1), np.isfinite(X_s2).all(1))
meta=meta[fin].reset_index(drop=True); X_rgb=X_rgb[fin]; X_s2=X_s2[fin]

nfi=pd.read_csv(NFI, low_memory=False).drop_duplicates("npp", keep="first")
df=meta.merge(nfi[["npp","dep"]+TARGETS], on="npp", how="left")

is_test=df.npp.isin(TEST).values
tr=(df.split=="calval").values
print("\nSatMAE: calval %d | canonical test present %d of %d" %
      (tr.sum(), is_test.sum(), len(TEST)), flush=True)
assert not (tr & is_test).any(), "LEAK: a canonical test plot sits in calval"

print("\ncalval vs test target means (bias diagnostic):")
for t in TARGETS:
    print("   %-8s calval %9.3f   test %9.3f" %
          (t, np.nanmean(df[t].values[tr]), np.nanmean(df[t].values[is_test])))

SETS={"s2_mean":X_s2[:,D:], "rgb_mean":X_rgb[:,D:],
      "rgb+s2_mean":np.hstack([X_rgb[:,D:],X_s2[:,D:]]),
      "rgb+s2_cls+mean":np.hstack([X_rgb,X_s2])}

allsat=[]
for name,X in SETS.items():
    sc=StandardScaler().fit(X[tr]); Xs=sc.transform(X).astype(np.float32)
    for t in TARGETS:
        y=df[t].values.astype(float); ok=~np.isnan(y) & ~df.dep.isna().values
        trm=tr&ok; tem=is_test&ok
        gkf=GroupKFold(n_splits=5); best=(None,-9e9)
        for a in ALPHAS:
            s=[r2_score(y[trm][ib], Ridge(alpha=a).fit(Xs[trm][ia],y[trm][ia]).predict(Xs[trm][ib]))
               for ia,ib in gkf.split(Xs[trm],y[trm],groups=df.dep.values[trm])]
            if np.mean(s)>best[1]: best=(a,float(np.mean(s)))
        p=Ridge(alpha=best[0]).fit(Xs[trm],y[trm]).predict(Xs[tem])
        rec=dict(Target=LABEL[t],Model=("SatMAE" if name==REPORT else f"SatMAE:{name}"),
                 n=int(tem.sum()),alpha=best[0],cv_r2=round(best[1],4),**metrics(y[tem],p))
        allsat.append(rec); print("   ", {k:(round(v,4) if isinstance(v,float) else v)
                                         for k,v in rec.items()}, flush=True)
    del Xs,sc
rows+=[r for r in allsat if r["Model"]=="SatMAE"]

DRF={'V':(0.59,103.70,46.20,73.14,32.59,-4.33,-1.93),
     'BA':(0.39,11.15,42.75,8.48,32.52,0.45,1.71),
     'QMD':(0.34,0.09,35.80,0.06,25.91,0.01,2.37),
     'Hd':(0.70,3.58,17.34,2.58,12.52,-0.65,-3.16),
     'GSVI':(0.34,3.54,60.88,2.54,43.73,0.16,2.81)}
for lab,v in DRF.items():
    rows.append(dict(Target=lab,Model="DRF",n=np.nan,R2=v[0],RMSE=v[1],RMSE_pct=v[2],
                     MAE=v[3],MAE_pct=v[4],BIAS=v[5],BIAS_pct=v[6]))

res=pd.DataFrame(rows)
pd.DataFrame(allsat).to_csv(f"{MAP}/fm_embed/final_satmae_all.csv", index=False)
res.to_csv(f"{MAP}/fm_embed/final_table_long.csv", index=False)

ORDER=["CNN","DRF","ResNet50","SatMAE"]
print("\n"+"="*80)
print("MAIN TABLE — canonical test partition (n = %d)" % len(TEST))
print("="*80)
h="%-6s %-10s %6s %8s %7s %8s %7s %8s %7s" % ("Target","Model","R2","RMSE","RMSE%","MAE","MAE%","BIAS","BIAS%")
print(h); print("-"*len(h))
for lab in ['V','BA','QMD','Hd','GSVI']:
    for mdl in ORDER:
        r=res[(res.Target==lab)&(res.Model==mdl)]
        if len(r)==0: continue
        r=r.iloc[0]
        print("%-6s %-10s %6.2f %8.2f %7.2f %8.2f %7.2f %8.2f %7.2f" %
              (lab,mdl,r.R2,r.RMSE,r.RMSE_pct,r.MAE,r.MAE_pct,r.BIAS,r.BIAS_pct))
    print("-"*len(h))

print("\n=== mean R2 across targets ===")
for mdl in sorted(res.Model.unique()):
    s=res[res.Model==mdl]
    if len(s)==5: print("   %-18s %.4f" % (mdl, s.R2.mean()))
print("\n=== ablations on the same plots ===")
ab=res[res.Model.str.startswith("abl:")]
if len(ab): print(ab.pivot(index="Target",columns="Model",values="R2").round(3).to_string())
