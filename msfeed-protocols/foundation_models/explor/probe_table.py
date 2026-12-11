import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

MAP="/projects/oga96/cti99/MS_MAP"
NFI="/projects/oga96/cti99/data/xy_nfistats_24.csv"
TARGETS=['v_wac','ba_wac','qmd_wac','H0_wac','pv_wac']
LABEL={'v_wac':'V','ba_wac':'BA','qmd_wac':'QMD','H0_wac':'Hd','pv_wac':'GSVI'}
ALPHAS=[1e-1,1,1e1,1e2,1e3,1e4,1e5]
REPORT="rgb+s2_mean"          # the SatMAE row that goes in the paper table

# --- published Paper 1 numbers, for a complete table ---
REF={
 ('V','CNN'):   (0.64, 96.95,42.9,67.44,29.8,-2.05,-0.9),
 ('V','DRF'):   (0.59,103.70,46.20,73.14,32.59,-4.33,-1.93),
 ('BA','CNN'):  (0.51, 10.06,38.3, 7.49,28.5, 0.23, 0.9),
 ('BA','DRF'):  (0.39, 11.15,42.75, 8.48,32.52, 0.45, 1.71),
 ('QMD','CNN'): (0.41,  0.08,33.5, 0.06,23.4,-0.00,-0.2),
 ('QMD','DRF'): (0.34,  0.09,35.8, 0.06,25.91, 0.01, 2.37),
 ('Hd','CNN'):  (0.74,  3.29,15.9, 2.38,11.5,-0.33,-1.6),
 ('Hd','DRF'):  (0.70,  3.58,17.34, 2.58,12.52,-0.65,-3.16),
 ('GSVI','CNN'):(0.43,  3.28,56.1, 2.22,37.9,-0.51,-8.8),
 ('GSVI','DRF'):(0.34,  3.54,60.88, 2.54,43.73, 0.16, 2.81),
}

def load(kind):
    d=np.load(f"{MAP}/fm_embed/satmae_{kind}.npz", allow_pickle=True)
    return pd.DataFrame({"npp":d["npp"].astype(str),"split":d["split"].astype(str)}), d["X"]

m_rgb,X_rgb=load("rgb"); m_s2,X_s2=load("s2")
assert (m_rgb.npp.values==m_s2.npp.values).all()
meta=m_rgb; D=X_rgb.shape[1]//2
fin=np.logical_and(np.isfinite(X_rgb).all(1), np.isfinite(X_s2).all(1))
print("dropped non-finite:", int((~fin).sum()))
meta=meta[fin].reset_index(drop=True); X_rgb=X_rgb[fin]; X_s2=X_s2[fin]

nfi=pd.read_csv(NFI, low_memory=False).drop_duplicates("npp", keep="first")
df=meta.merge(nfi[["npp","dep"]+TARGETS], on="npp", how="left")

SETS={"s2_mean":X_s2[:,D:], "rgb_mean":X_rgb[:,D:],
      "rgb+s2_mean":np.hstack([X_rgb[:,D:],X_s2[:,D:]]),
      "rgb+s2_cls+mean":np.hstack([X_rgb,X_s2])}

def metrics(y,p):
    mu=float(np.mean(y)); e=p-y
    rmse=float(np.sqrt(np.mean(e**2))); mae=float(np.mean(np.abs(e))); bias=float(np.mean(e))
    return (r2_score(y,p), rmse, 100*rmse/mu, mae, 100*mae/mu, bias, 100*bias/mu)

tr=(df.split=="calval").values; te=(df.split=="test").values
rows=[]; preds={}
for name,X in SETS.items():
    sc=StandardScaler().fit(X[tr]); Xs=sc.transform(X).astype(np.float32)
    for t in TARGETS:
        y=df[t].values.astype(float); ok=~np.isnan(y) & ~df.dep.isna().values
        trm=tr&ok; tem=te&ok; g=df.dep.values[trm]
        gkf=GroupKFold(n_splits=5); best=(None,-9e9)
        for a in ALPHAS:
            s=[r2_score(y[trm][ib], Ridge(alpha=a).fit(Xs[trm][ia],y[trm][ia]).predict(Xs[trm][ib]))
               for ia,ib in gkf.split(Xs[trm],y[trm],groups=g)]
            if np.mean(s)>best[1]: best=(a,float(np.mean(s)))
        p=Ridge(alpha=best[0]).fit(Xs[trm],y[trm]).predict(Xs[tem])
        M=metrics(y[tem],p)
        rows.append(dict(features=name,target=LABEL[t],alpha=best[0],
            R2=round(M[0],3),RMSE=round(M[1],2),RMSE_pct=round(M[2],2),
            MAE=round(M[3],2),MAE_pct=round(M[4],2),
            BIAS=round(M[5],2),BIAS_pct=round(M[6],2),
            obs_mean=round(float(np.mean(y[tem])),3),n_test=int(tem.sum())))
        if name==REPORT: preds[t]=(df.npp.values[tem], y[tem], p)
        print(rows[-1], flush=True)
    del Xs,sc

res=pd.DataFrame(rows); res.to_csv(f"{MAP}/fm_embed/probe_table_all.csv", index=False)
np.savez(f"{MAP}/fm_embed/probe_predictions.npz",
         **{f"{k}_{s}":v for k,(a,b,c) in preds.items()
            for s,v in [("npp",a),("obs",b),("pred",c)]})

sat={r["target"]:r for r in rows if r["features"]==REPORT}
print("\n" + "="*78)
print("Table — test partition (n = %d)" % rows[0]["n_test"])
print("="*78)
hdr=("%-6s %-8s %6s %8s %7s %8s %7s %8s %7s" %
     ("Target","Model","R2","RMSE","RMSE%","MAE","MAE%","BIAS","BIAS%"))
print(hdr); print("-"*len(hdr))
out=[]
for lab in ['V','BA','QMD','Hd','GSVI']:
    for mdl in ['CNN','DRF']:
        v=REF[(lab,mdl)]
        print("%-6s %-8s %6.2f %8.2f %7.2f %8.2f %7.2f %8.2f %7.2f" % ((lab,mdl)+v))
        out.append(dict(Target=lab,Model=mdl,R2=v[0],RMSE=v[1],RMSE_pct=v[2],
                        MAE=v[3],MAE_pct=v[4],BIAS=v[5],BIAS_pct=v[6]))
    r=sat[lab]
    print("%-6s %-8s %6.2f %8.2f %7.2f %8.2f %7.2f %8.2f %7.2f" %
          (lab,"SatMAE",r["R2"],r["RMSE"],r["RMSE_pct"],r["MAE"],r["MAE_pct"],
           r["BIAS"],r["BIAS_pct"]))
    out.append(dict(Target=lab,Model="SatMAE",R2=r["R2"],RMSE=r["RMSE"],
                    RMSE_pct=r["RMSE_pct"],MAE=r["MAE"],MAE_pct=r["MAE_pct"],
                    BIAS=r["BIAS"],BIAS_pct=r["BIAS_pct"]))
    print("-"*len(hdr))
pd.DataFrame(out).to_csv(f"{MAP}/fm_embed/paper_table.csv", index=False)
print("\nwrote paper_table.csv, probe_table_all.csv, probe_predictions.npz")
