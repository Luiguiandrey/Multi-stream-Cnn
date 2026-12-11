import os, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

ROOT="/projects/oga96/cti99"; MAP=f"{ROOT}/MS_MAP"; EMB=f"{MAP}/fm_embed"
NFI=f"{ROOT}/data/xy_nfistats_24.csv"
CANON=f"{ROOT}/BASELINE_V2/results/fold_full/predictions_test.csv"
TARGETS=['v_wac','ba_wac','qmd_wac','H0_wac','pv_wac']
LABEL={'v_wac':'V','ba_wac':'BA','qmd_wac':'QMD','H0_wac':'Hd','pv_wac':'GSVI'}
ALPHAS=[1e-1,1,1e1,1e2,1e3,1e4,1e5]

def metrics(y,p):
    mu=float(np.mean(y)); e=np.asarray(p)-np.asarray(y)
    rmse=float(np.sqrt(np.mean(e**2))); mae=float(np.mean(np.abs(e))); b=float(np.mean(e))
    return dict(R2=r2_score(y,p),RMSE=rmse,RMSE_pct=100*rmse/mu,
                MAE=mae,MAE_pct=100*mae/mu,BIAS=b,BIAS_pct=100*b/mu)

TEST=pd.read_csv(CANON).npp.astype(str).tolist()
print("canonical test plots:", len(TEST), flush=True)

def ld(name):
    d=np.load(f"{EMB}/{name}.npz", allow_pickle=True)
    return pd.Series(d["npp"].astype(str)), d["X"]

npp_ref=None; E={}
for nm in ["satmae_rgb","satmae_s2","terramind_s2","terramind_dtm",
           "terramind_dsm","terramind_chm","terramind_s2_dsm"]:
    n,X=ld(nm)
    if npp_ref is None: npp_ref=n
    else: assert (n.values==npp_ref.values).all(), f"plot order differs in {nm}"
    E[nm]=X
    print("  %-20s %s" % (nm, X.shape))
Ds=E["satmae_rgb"].shape[1]//2                  # SatMAE stores [CLS | mean]

meta=pd.DataFrame({"npp":npp_ref.values})
meta["split"]=np.load(f"{EMB}/satmae_rgb.npz",allow_pickle=True)["split"].astype(str)
nfi=pd.read_csv(NFI, low_memory=False).drop_duplicates("npp", keep="first")
df=meta.merge(nfi[["npp","dep"]+TARGETS], on="npp", how="left")

SETS={
 "SatMAE rgb+s2"      : np.hstack([E["satmae_rgb"][:,Ds:], E["satmae_s2"][:,Ds:]]),
 "TM s2"              : E["terramind_s2"],
 "TM dtm"             : E["terramind_dtm"],
 "TM dsm"             : E["terramind_dsm"],
 "TM chm"             : E["terramind_chm"],
 "TM s2+dsm (joint)"  : E["terramind_s2_dsm"],
 "TM cat(s2,dsm)"     : np.hstack([E["terramind_s2"], E["terramind_dsm"]]),
 "TM cat(dsm,chm)"    : np.hstack([E["terramind_dsm"], E["terramind_chm"]]),
 "TM cat(s2,dsm,chm)" : np.hstack([E["terramind_s2"],E["terramind_dsm"],E["terramind_chm"]]),
}

fin=np.ones(len(df),bool)
for X in SETS.values(): fin &= np.isfinite(X).all(1)
print("dropping non-finite:", int((~fin).sum()), flush=True)

tr=((df.split=="calval").values) & fin
is_te=df.npp.isin(TEST).values & fin
assert not (tr & is_te).any(), "LEAK"
print("calval %d | canonical test present %d of %d" % (tr.sum(), is_te.sum(), len(TEST)), flush=True)

rows=[]
for name,X in SETS.items():
    sc=StandardScaler().fit(X[tr]); Xs=sc.transform(X).astype(np.float32)
    for t in TARGETS:
        y=df[t].values.astype(float); ok=~np.isnan(y) & ~df.dep.isna().values
        trm=tr&ok; tem=is_te&ok
        gkf=GroupKFold(n_splits=5); best=(None,-9e9)
        for a in ALPHAS:
            s=[r2_score(y[trm][ib], Ridge(alpha=a).fit(Xs[trm][ia],y[trm][ia]).predict(Xs[trm][ib]))
               for ia,ib in gkf.split(Xs[trm],y[trm],groups=df.dep.values[trm])]
            if np.mean(s)>best[1]: best=(a,float(np.mean(s)))
        p=Ridge(alpha=best[0]).fit(Xs[trm],y[trm]).predict(Xs[tem])
        rows.append(dict(Model=name,Target=LABEL[t],alpha=best[0],cv_r2=round(best[1],4),
                         n=int(tem.sum()),**metrics(y[tem],p)))
    print("  fitted:", name, flush=True)
    del Xs,sc

fm=pd.DataFrame(rows); fm.to_csv(f"{EMB}/table_v2_fm.csv", index=False)

print("\n"+"="*72); print("FM VARIANTS — mean test R2 (n = %d)" % is_te.sum()); print("="*72)
mr=fm.groupby("Model").R2.mean().sort_values(ascending=False)
for k,v in mr.items(): print("   %-22s %.4f" % (k,v))
print("\nper target:")
print(fm.pivot(index="Target",columns="Model",values="R2").round(3).to_string())

print("\n"+"="*72); print("KEY CONTRAST: does the elevation channel carry canopy?"); print("="*72)
for lab in ['V','BA','QMD','Hd','GSVI']:
    g=lambda m: fm[(fm.Model==m)&(fm.Target==lab)].R2.iloc[0]
    print("   %-5s dtm %.3f -> dsm %.3f  (delta %+.3f)   chm %.3f" %
          (lab, g("TM dtm"), g("TM dsm"), g("TM dsm")-g("TM dtm"), g("TM chm")))

# ---------- main paper table ----------
def from_pred(path,name):
    if not os.path.exists(path): return []
    d=pd.read_csv(path); d["npp"]=d.npp.astype(str); d=d[d.npp.isin(TEST)]
    out=[]
    for t in TARGETS:
        m=d[[f"{t}_obs",f"{t}_pred"]].dropna()
        out.append(dict(Model=name,Target=LABEL[t],n=len(m),
                        **metrics(m[f"{t}_obs"].values,m[f"{t}_pred"].values)))
    return out

main=[]
main+=from_pred(CANON,"CNN")
main+=from_pred(f"{ROOT}/RESNET50_CONTROL/results/25k_random_scratch/predictions_test.csv","ResNet50")
DRF={'V':(0.59,103.70,46.20,73.14,32.59,-4.33,-1.93),'BA':(0.39,11.15,42.75,8.48,32.52,0.45,1.71),
     'QMD':(0.34,0.09,35.80,0.06,25.91,0.01,2.37),'Hd':(0.70,3.58,17.34,2.58,12.52,-0.65,-3.16),
     'GSVI':(0.34,3.54,60.88,2.54,43.73,0.16,2.81)}
for lab,v in DRF.items():
    main.append(dict(Model="DRF",Target=lab,n=np.nan,R2=v[0],RMSE=v[1],RMSE_pct=v[2],
                     MAE=v[3],MAE_pct=v[4],BIAS=v[5],BIAS_pct=v[6]))
BEST_TM=mr[[m for m in mr.index if m.startswith("TM")]].idxmax()
print("\nbest TerraMind config:", BEST_TM)
for r in rows:
    if r["Model"]=="SatMAE rgb+s2": main.append({**r,"Model":"SatMAE"})
    if r["Model"]==BEST_TM:         main.append({**r,"Model":"TerraMind"})
md=pd.DataFrame(main); md.to_csv(f"{EMB}/table_v2_main.csv", index=False)

print("\n"+"="*80); print("MAIN TABLE — n = %d" % len(TEST)); print("="*80)
h="%-6s %-11s %6s %8s %7s %8s %7s %8s %7s"%("Target","Model","R2","RMSE","RMSE%","MAE","MAE%","BIAS","BIAS%")
print(h); print("-"*len(h))
for lab in ['V','BA','QMD','Hd','GSVI']:
    for mdl in ["CNN","DRF","ResNet50","TerraMind","SatMAE"]:
        r=md[(md.Target==lab)&(md.Model==mdl)]
        if len(r)==0: continue
        r=r.iloc[0]
        print("%-6s %-11s %6.2f %8.2f %7.2f %8.2f %7.2f %8.2f %7.2f"%
              (lab,mdl,r.R2,r.RMSE,r.RMSE_pct,r.MAE,r.MAE_pct,r.BIAS,r.BIAS_pct))
    print("-"*len(h))
print("\nmean R2:")
for mdl in ["CNN","DRF","ResNet50","TerraMind","SatMAE"]:
    s=md[md.Model==mdl]
    if len(s)==5: print("   %-11s %.4f" % (mdl, s.R2.mean()))
