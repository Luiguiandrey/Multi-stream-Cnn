import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error

MAP="/projects/oga96/cti99/MS_MAP"
NFI="/projects/oga96/cti99/data/xy_nfistats_24.csv"
TARGETS=['v_wac','ba_wac','qmd_wac','H0_wac','pv_wac']
ALPHAS=[1e-1,1,1e1,1e2,1e3,1e4,1e5]

def load(kind):
    d=np.load(f"{MAP}/fm_embed/satmae_{kind}.npz", allow_pickle=True)
    return pd.DataFrame({"npp":d["npp"].astype(str),"split":d["split"].astype(str)}), d["X"]

m_rgb,X_rgb = load("rgb")
m_s2 ,X_s2  = load("s2")
assert (m_rgb.npp.values==m_s2.npp.values).all(), "plot order differs between files"
meta=m_rgb
D=X_rgb.shape[1]//2                      # [CLS | mean-pooled]
print("embeddings:",X_rgb.shape,"-> D =",D, flush=True)
fin=np.logical_and(np.isfinite(X_rgb).all(1), np.isfinite(X_s2).all(1))
print("dropping non-finite rows:", int((~fin).sum()), flush=True)
meta=meta[fin].reset_index(drop=True); X_rgb=X_rgb[fin]; X_s2=X_s2[fin]

nfi=pd.read_csv(NFI, low_memory=False)
print("nfi rows %d | unique npp %d" % (len(nfi), nfi.npp.nunique()))
nfi=nfi.drop_duplicates("npp", keep="first")
df=meta.merge(nfi[["npp","dep"]+TARGETS], on="npp", how="left")
print("joined %d | no dep %d" % (len(df), df.dep.isna().sum()))
for t in TARGETS:
    print("   %-8s missing %d" % (t, df[t].isna().sum()))
print("departments:", df.dep.nunique(), flush=True)

SETS={
 "s2_mean"       : X_s2[:,D:],
 "rgb_mean"      : X_rgb[:,D:],
 "rgb+s2_mean"   : np.hstack([X_rgb[:,D:], X_s2[:,D:]]),
 "rgb+s2_cls+mean": np.hstack([X_rgb, X_s2]),
}

tr=(df.split=="calval").values; te=(df.split=="test").values
rows=[]
for name,X in SETS.items():
    sc=StandardScaler().fit(X[tr]); Xs=sc.transform(X).astype(np.float32)
    for t in TARGETS:
        y=df[t].values.astype(float); ok=~np.isnan(y) & ~df.dep.isna().values
        trm=tr&ok; tem=te&ok
        g=df.dep.values[trm]
        gkf=GroupKFold(n_splits=5); best=(None,-9e9)
        for a in ALPHAS:
            s=[r2_score(y[trm][ib], Ridge(alpha=a).fit(Xs[trm][ia],y[trm][ia]).predict(Xs[trm][ib]))
               for ia,ib in gkf.split(Xs[trm],y[trm],groups=g)]
            if np.mean(s)>best[1]: best=(a,float(np.mean(s)))
        a=best[0]
        p=Ridge(alpha=a).fit(Xs[trm],y[trm]).predict(Xs[tem])
        rows.append(dict(features=name,target=t,alpha=a,cv_r2=round(best[1],4),
            test_r2=round(r2_score(y[tem],p),4),
            test_rmse=round(float(np.sqrt(mean_squared_error(y[tem],p))),3),
            n_train=int(trm.sum()),n_test=int(tem.sum())))
        print(rows[-1], flush=True)
    del Xs,sc

res=pd.DataFrame(rows)
res.to_csv(f"{MAP}/fm_embed/probe_metrics.csv", index=False)
print("\n=== test R2 ===")
print(res.pivot(index="target",columns="features",values="test_r2").to_string())
try:
    ref=pd.read_csv(f"{MAP}/ckpt/ablation_summary.csv")
    print("\n=== MS-FEED reference ===")
    print(ref.to_string())
except Exception as e:
    print("\n(no ablation_summary.csv:", e, ")")
