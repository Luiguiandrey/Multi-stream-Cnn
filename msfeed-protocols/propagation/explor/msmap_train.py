# msmap_train.py — MS-FEED restricted to CHM + Sentinel-2 (+ auxiliary MLP).
#
# Architecture is IDENTICAL to ablation_v2.Model with a new config, so the
# checkpoint converts to a dense predictor by the procedure validated in
# msmap_validate.py (max|patch-dense| = 9.5e-07).
#
# fusion input = 512 (CHM) + 256 (S2) + 128 (aux) = 896
#
# Only CHM and S2 rasters are read: ablation_v2.DS substitutes zeros for any
# stream whose CFG flag is 0 WITHOUT touching the file.

import os, sys, json, pickle, re, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

MAP = '/projects/oga96/cti99/MS_MAP'
sys.path.insert(0, f'{MAP}/src')
from msmap_model import load_ablation_module

CONFIG_NAME = 'chm_s2'
CFG = {'chm': 1, 'dtm': 0, 'rgb': 0, 'ir': 0, 'sen': 1, 'aux': 1, 'chmstats': 1}

SEED   = 42
EPOCHS = 80
BATCH  = 32
LR     = 1e-4
WD     = 1e-4
WORKERS = 6
LOSS   = 'huber'        # 'huber' | 'mse'  -- see the printed check below
OUT    = f'{MAP}/results/{CONFIG_NAME}'

np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 74)
    print(f'  MS_MAP training - config {CONFIG_NAME}  |  active: '
          f'{[k for k, v in CFG.items() if v]}')
    print('=' * 74, flush=True)

    ab2 = load_ablation_module()
    ab2.CFG = CFG                       # DS reads this global
    TARGETS = ab2.TARGETS
    NA = (6 if CFG['chmstats'] else 0) + len(ab2.FTYPE) + len(ab2.ALTI)

    # --- what loss did the paper-1 ablation use?  print it, do not guess ----
    src = open(f'{MAP}/src/ablation_v2.py').read()
    hits = [l.strip() for l in src.split('\n')
            if re.search(r'(criterion|loss\s*=|SmoothL1|MSELoss|HuberLoss|'
                         r'smooth_l1|mse_loss|huber)', l)]
    print('  loss-related lines in ablation_v2.py:')
    for h in hits[:12]:
        print('     ', h)
    print(f'  --> this script uses LOSS = {LOSS!r}; change it at the top if '
          f'that does not match.\n', flush=True)

    # ---- data -----------------------------------------------------------
    nfi = pd.read_csv(ab2.NFI, low_memory=False)
    nfi['npp'] = nfi['npp'].astype(str).str.strip()
    tgt = nfi[['npp'] + TARGETS].dropna(subset=TARGETS)

    cv = pd.read_csv(f'{MAP}/splits/calval_used.csv')
    cv['npp'] = cv['npp'].astype(str).str.strip()
    cv = pd.merge(cv[['npp', 'Ftype', 'Altitude']], tgt, on='npp', how='inner')

    te = pd.read_csv(f'{MAP}/splits/test_used.csv')
    te['npp'] = te['npp'].astype(str).str.strip()
    if not {'Ftype', 'Altitude'}.issubset(te.columns):
        te = te.merge(ab2.build_test_factors(), on='npp', how='left')
    te = (te.merge(tgt, on='npp', how='inner')
            .dropna(subset=['Ftype', 'Altitude'])
            .drop_duplicates('npp').reset_index(drop=True))

    cal, val = train_test_split(cv, test_size=0.10, random_state=SEED)
    print(f'  cal={len(cal)}  val={len(val)}  test={len(te)}', flush=True)

    # ---- scalers --------------------------------------------------------
    tsc = {}
    for c in TARGETS:
        s = StandardScaler(); s.fit(cal[c].values.reshape(-1, 1))
        if s.scale_[0] == 0: s.scale_[0] = 1.0
        tsc[c] = s

    print('  fitting aux scaler...', flush=True)
    t0 = time.time(); arows = []
    for _, r in cal.iterrows():
        chm = ab2.load_band(f"{ab2.DATA}/CHM/{r['npp']}.tif",
                            ab2.BAND_MAX['CHM'], ab2.PATCH['CHM'])
        a = (list(ab2.chm_stats(chm)) if CFG['chmstats'] else []) \
            + [1. if r['Ftype'] == k else 0. for k in ab2.FTYPE] \
            + [1. if r['Altitude'] == k else 0. for k in ab2.ALTI]
        arows.append(a)
    asc = StandardScaler(); asc.fit(np.array(arows, dtype=np.float32))
    pickle.dump({'tsc': tsc, 'asc': asc, 'config': CFG, 'targets': TARGETS},
                open(f'{OUT}/scalers.pkl', 'wb'))
    print(f'  aux scaler ready ({time.time()-t0:.0f}s)', flush=True)

    # ---- model ----------------------------------------------------------
    trl = DataLoader(ab2.DS(cal, tsc, asc, 'train'), BATCH, shuffle=True,
                     num_workers=WORKERS, pin_memory=True, drop_last=False)
    vll = DataLoader(ab2.DS(val, tsc, asc, 'val'), BATCH, shuffle=False,
                     num_workers=max(2, WORKERS // 2), pin_memory=True)

    model = ab2.Model(len(TARGETS), NA, cfg=CFG).to(dev)
    fin = [m for m in model.fus.children() if isinstance(m, nn.Linear)][0].in_features
    print(f'  aux dim {NA} | fusion in {fin} | params '
          f'{sum(p.numel() for p in model.parameters()):,}', flush=True)
    assert fin == 896, f'expected 896, got {fin}'

    crit = nn.HuberLoss(reduction='none') if LOSS == 'huber' \
        else nn.MSELoss(reduction='none')
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=20, T_mult=2, eta_min=1e-6)

    best, H = float('inf'), []
    for ep in range(EPOCHS):
        model.train(); tl = n = 0
        for b in trl:
            chm, dtm, ir, rgb, sen, aux, y = [x.to(dev, non_blocking=True) for x in b]
            opt.zero_grad()
            out = model(chm, dtm, ir, rgb, sen, aux)
            m = ~torch.isnan(y)
            loss = crit(out, torch.nan_to_num(y))[m].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item(); n += 1
        model.eval(); vl = vn = 0
        with torch.no_grad():
            for b in vll:
                chm, dtm, ir, rgb, sen, aux, y = [x.to(dev, non_blocking=True) for x in b]
                out = model(chm, dtm, ir, rgb, sen, aux)
                m = ~torch.isnan(y)
                vl += crit(out, torch.nan_to_num(y))[m].mean().item(); vn += 1
        atr, ava = tl / max(n, 1), vl / max(vn, 1)
        H.append({'epoch': ep + 1, 'train': atr, 'val': ava}); sch.step()
        if ava < best:
            best = ava; torch.save(model.state_dict(), f'{OUT}/best.pth')
            tag = ' *'
        else:
            tag = ''
        if (ep + 1) % 5 == 0 or tag:
            print(f'  Ep {ep+1:3d}/{EPOCHS} | train {atr:.5f} | val {ava:.5f}{tag}',
                  flush=True)
    pd.DataFrame(H).to_csv(f'{OUT}/loss_history.csv', index=False)

    # ---- predict --------------------------------------------------------
    model.load_state_dict(torch.load(f'{OUT}/best.pth', map_location=dev))
    model.eval()

    def predict(meta, name):
        dl = DataLoader(ab2.DS(meta, tsc, asc, 'test'), BATCH, shuffle=False,
                        num_workers=max(2, WORKERS // 2))
        P, O = [], []
        with torch.no_grad():
            for b in dl:
                xs = [x.to(dev) for x in b[:6]]
                P.append(model(*xs).cpu().numpy()); O.append(b[6].numpy())
        P, O = np.vstack(P), np.vstack(O)
        out = pd.DataFrame({'npp': meta['npp'].values})
        for i, c in enumerate(TARGETS):
            s = tsc[c]
            out[f'{c}_obs'] = O[:, i] * s.scale_[0] + s.mean_[0]
            out[f'{c}_pred'] = P[:, i] * s.scale_[0] + s.mean_[0]
        out.to_csv(f'{OUT}/predictions_{name}.csv', index=False)
        return out

    ref = pd.read_csv(f'{MAP}/ckpt/ablation_summary.csv')
    ref = ref.pivot(index='target', columns='config', values='R2')
    rows = []
    for meta, name in [(cal, 'cal'), (val, 'val'), (te, 'test')]:
        o = predict(meta, name)
        print(f'\n  {name.upper()}')
        for c in TARGETS:
            obs, prd = o[f'{c}_obs'].values, o[f'{c}_pred'].values
            m = np.isfinite(obs) & np.isfinite(prd)
            r2 = r2_score(obs[m], prd[m])
            rmse = float(np.sqrt(np.mean((prd[m] - obs[m]) ** 2)))
            bias = float(np.mean(prd[m] - obs[m]))
            extra = ''
            if name == 'test' and c in ref.index:
                extra = (f"   [full {ref.loc[c,'full']:.3f} | "
                         f"chm_only {ref.loc[c,'chm_only']:.3f}]")
            print(f'    {c:8s} R2={r2:6.3f}  RMSE={rmse:8.2f} '
                  f'({100*rmse/obs[m].mean():5.1f}%)  Bias={bias:+7.2f}{extra}',
                  flush=True)
            rows.append(dict(split=name, target=c, R2=r2, RMSE=rmse, Bias=bias))
    pd.DataFrame(rows).to_csv(f'{OUT}/metrics.csv', index=False)

    json.dump({'config_name': CONFIG_NAME, 'cfg': CFG, 'aux_dim': NA,
               'fusion_in': fin, 'loss': LOSS, 'epochs': EPOCHS,
               'batch': BATCH, 'lr': LR, 'seed': SEED,
               'n_cal': len(cal), 'n_val': len(val), 'n_test': len(te)},
              open(f'{OUT}/run_config.json', 'w'), indent=2)
    print('\n  DONE ->', OUT, flush=True)


if __name__ == '__main__':
    main()
