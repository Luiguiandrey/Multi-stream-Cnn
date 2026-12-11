"""Reconnaissance for MS_MAP propagation. Reads only; writes nothing.

Prints everything needed to write a correct inference script:
  1. what is inside MS_MAP and BASELINE_V2_QUANTILE
  2. the source of any model-definition .py found there
  3. checkpoint state_dict keys + shapes, and any stored args/config
  4. the raster geometry of the F1/F2/F3 patches
  5. the environment

Run (PowerShell), redirecting to a file because the output is long:

    & <python.exe> "<path>\recon_msmap.py" > recon_out.txt 2>&1

then paste recon_out.txt.
"""

import os
import sys
import glob
import json

ARCHIVE = r"C:\Users\lramirez-parra\Documents\CONDATEST\PAPER 1\REVISION ROUND\EXPLOR_ARCHIVE\cti99"
MSMAP = os.path.join(ARCHIVE, "MS_MAP")
QUANT = os.path.join(ARCHIVE, "BASELINE_V2_QUANTILE")
FOLDS = r"E:\TIMESERIES\TIFFS\MS MAP\4 TILES\FOLDS"

LINE = "=" * 78


def head(t):
    print("\n" + LINE)
    print(t)
    print(LINE)


# ---------------------------------------------------------------- 1. env
head("1. ENVIRONMENT")
print("python     :", sys.version.replace("\n", " "))
print("executable :", sys.executable)
for mod in ("numpy", "torch", "rasterio", "matplotlib", "pandas", "scipy"):
    try:
        m = __import__(mod)
        print(f"{mod:11s}: {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"{mod:11s}: MISSING ({type(e).__name__})")
try:
    import torch
    print("cuda       :", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except Exception:
    pass


# ------------------------------------------------- 2. archive inventory
def inventory(root, label, max_rows=120):
    head(f"2. INVENTORY - {label}")
    print("root:", root)
    if not os.path.isdir(root):
        print("  *** NOT FOUND ***")
        return []
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in
                       (".git", "__pycache__", ".ipynb_checkpoints")]
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = -1
            rows.append((os.path.relpath(p, root), sz))
    rows.sort(key=lambda r: -r[1])
    print(f"  {len(rows)} files total. Largest {min(max_rows, len(rows))}:")
    for rel, sz in rows[:max_rows]:
        print(f"    {sz/1e6:10.2f} MB  {rel}")
    return rows


rows_ms = inventory(MSMAP, "MS_MAP")
rows_q = inventory(QUANT, "BASELINE_V2_QUANTILE")


# ------------------------------------------------- 3. python source
def dump_sources(root, label, max_files=12, max_chars=20000):
    head(f"3. PYTHON SOURCE - {label}")
    pys = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    pys = [p for p in pys if "__pycache__" not in p]
    print(f"  {len(pys)} .py files")
    for p in pys:
        print(f"    {os.path.getsize(p):9d} B  {os.path.relpath(p, root)}")
    for p in pys[:max_files]:
        print("\n" + "-" * 78)
        print("FILE:", os.path.relpath(p, root))
        print("-" * 78)
        try:
            txt = open(p, "r", encoding="utf-8", errors="replace").read()
        except Exception as e:
            print("  unreadable:", e)
            continue
        if len(txt) > max_chars:
            print(txt[:max_chars])
            print(f"\n... [truncated, {len(txt)} chars total] ...")
        else:
            print(txt)


dump_sources(MSMAP, "MS_MAP")
dump_sources(QUANT, "BASELINE_V2_QUANTILE", max_files=6)


# ------------------------------------------------- 4. checkpoints
def dump_ckpt(path, max_keys=200):
    print("\n" + "-" * 78)
    print("CHECKPOINT:", path)
    print(f"  size {os.path.getsize(path)/1e6:.2f} MB")
    try:
        import torch
    except Exception:
        print("  torch missing, cannot open")
        return
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print("  load failed:", type(e).__name__, e)
        return
    if isinstance(obj, dict):
        print("  top-level keys:", list(obj.keys())[:40])
        for k in ("args", "config", "cfg", "hparams", "CFG", "meta",
                  "target_mean", "target_std", "y_mean", "y_std",
                  "norm", "scaler", "targets", "quantiles", "epoch", "fold"):
            if k in obj:
                v = obj[k]
                try:
                    print(f"  {k} = {json.dumps(v, default=str)[:2000]}")
                except Exception:
                    print(f"  {k} = {repr(v)[:2000]}")
        sd = None
        for k in ("state_dict", "model", "model_state_dict", "net"):
            if k in obj and isinstance(obj[k], dict):
                sd = obj[k]
                print(f"  (state_dict taken from '{k}')")
                break
        if sd is None:
            vals = list(obj.values())
            if vals and hasattr(vals[0], "shape"):
                sd = obj
                print("  (top-level dict IS the state_dict)")
    else:
        print("  object type:", type(obj))
        sd = getattr(obj, "state_dict", lambda: None)()
    if sd:
        print(f"  {len(sd)} tensors. First {max_keys}:")
        for i, (k, v) in enumerate(sd.items()):
            if i >= max_keys:
                print("    ...")
                break
            shp = tuple(v.shape) if hasattr(v, "shape") else type(v).__name__
            print(f"    {k:60s} {shp}")


head("4. CHECKPOINTS")
ckpt_ext = (".pt", ".pth", ".ckpt", ".tar", ".bin")
for root, label in ((MSMAP, "MS_MAP"), (QUANT, "QUANTILE")):
    if not os.path.isdir(root):
        continue
    found = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(ckpt_ext):
                found.append(os.path.join(dirpath, fn))
    found.sort(key=lambda p: -os.path.getsize(p))
    print(f"\n### {label}: {len(found)} checkpoint-like files")
    for p in found[:4]:
        dump_ckpt(p)
    for p in found[4:]:
        print(f"  (not opened) {os.path.getsize(p)/1e6:8.2f} MB  {p}")


# ------------------------------------------------- 5. CSV headers
head("5. CSV / NPZ IN ARCHIVE (headers only)")
for root in (MSMAP, QUANT):
    if not os.path.isdir(root):
        continue
    for p in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))[:30]:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                h = f.readline().strip()
                r1 = f.readline().strip()
            n = sum(1 for _ in open(p, "r", encoding="utf-8", errors="replace")) - 1
            print(f"\n  {os.path.relpath(p, ARCHIVE)}  ({n} rows)")
            print(f"    header: {h[:300]}")
            print(f"    row1  : {r1[:300]}")
        except Exception as e:
            print(f"  {p}: {e}")


# ------------------------------------------------- 6. FOLDS rasters
head("6. FOLD PATCHES")
print("root:", FOLDS)
if not os.path.isdir(FOLDS):
    print("  *** NOT FOUND - check the drive letter ***")
else:
    try:
        import rasterio
    except Exception:
        rasterio = None
        print("  rasterio missing: geometry will not be reported")
    for fold in ("F1", "F2", "F3"):
        fdir = os.path.join(FOLDS, fold)
        print(f"\n### {fold}  ({fdir})")
        if not os.path.isdir(fdir):
            print("  missing")
            continue
        print("  subfolders:", [d for d in sorted(os.listdir(fdir))
                                if os.path.isdir(os.path.join(fdir, d))])
        for sub in sorted(os.listdir(fdir)):
            sdir = os.path.join(fdir, sub)
            if not os.path.isdir(sdir):
                continue
            tifs = sorted(glob.glob(os.path.join(sdir, "*.tif")))
            print(f"  {sub}: {len(tifs)} tif")
            if not tifs:
                continue
            print(f"    first 5 names: {[os.path.basename(t) for t in tifs[:5]]}")
            if rasterio is None:
                continue
            with rasterio.open(tifs[0]) as src:
                print(f"    {os.path.basename(tifs[0])}")
                print(f"      size   {src.width} x {src.height}  bands {src.count}")
                print(f"      dtype  {src.dtypes}  nodata {src.nodata}")
                print(f"      crs    {src.crs}")
                print(f"      res    {src.res}")
                print(f"      bounds {src.bounds}")
                print(f"      descr  {src.descriptions}")
                import numpy as np
                a = src.read(1).astype("float64")
                fin = np.isfinite(a)
                if src.nodata is not None:
                    fin &= a != src.nodata
                if fin.any():
                    print(f"      band1  min {a[fin].min():.3f}  max {a[fin].max():.3f} "
                          f"mean {a[fin].mean():.3f}  valid {fin.mean()*100:.1f}%")

        # do the npp sets match between CHM and S2?
        subs = [d for d in sorted(os.listdir(fdir))
                if os.path.isdir(os.path.join(fdir, d))]
        sets = {}
        for sub in subs:
            sets[sub] = {os.path.splitext(os.path.basename(t))[0]
                         for t in glob.glob(os.path.join(fdir, sub, "*.tif"))}
        if len(sets) >= 2:
            keys = list(sets)
            common = set.intersection(*sets.values())
            print(f"  npp ids common to {keys}: {len(common)}")
            for k in keys:
                extra = sets[k] - common
                if extra:
                    print(f"    only in {k} ({len(extra)}): {sorted(extra)[:5]}")

print("\n" + LINE)
print("END")
print(LINE)
