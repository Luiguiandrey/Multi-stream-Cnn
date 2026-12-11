import sys, inspect, pathlib, re
import torch, numpy

SRC = "/projects/oga96/cti99/MS_MAP/src"
sys.path.insert(0, SRC)

def hr(t): print("\n" + "="*72 + "\n" + t + "\n" + "="*72)

hr("0. ENVIRONMENT")
print("python     ", sys.executable)
print("torch      ", torch.__version__, "| cuda", torch.version.cuda,
      "| available", torch.cuda.is_available())
print("numpy      ", numpy.__version__)
try:
    import rasterio; print("rasterio   ", rasterio.__version__, "OK")
except Exception as e:
    print("rasterio    FAIL", type(e).__name__, e)
import terratorch
print("terratorch ", getattr(terratorch, "__version__", "?"))

hr("1. REGISTRY")
from terratorch.registry import BACKBONE_REGISTRY
names = list(BACKBONE_REGISTRY)
print("total entries:", len(names))
for key in ["satmae", "scalemae", "terramind", "prithvi", "dofa", "clay", "ssl4eo"]:
    hits = [n for n in names if key in n.lower()]
    print("\n%s (%d):" % (key, len(hits)))
    for h in hits: print("   ", h)

hr("2. SATMAE BUILD + SHAPE SWEEP")
for name in [n for n in names if "satmae" in n.lower()]:
    try:
        m = BACKBONE_REGISTRY.build(name, pretrained=True).eval()
        print("\n%s: OK  %.1fM  %s" % (
            name, sum(p.numel() for p in m.parameters())/1e6, type(m).__name__))
    except Exception as e:
        print("\n%s: BUILD FAIL %s: %s" % (name, type(e).__name__, str(e)[:200]))
        continue
    for ch in (3, 10, 12, 13):
        for sz in (96, 224):
            try:
                with torch.no_grad():
                    o = m(torch.zeros(1, ch, sz, sz))
                if isinstance(o, (list, tuple)):
                    shp = [tuple(t.shape) for t in o]
                elif isinstance(o, dict):
                    shp = dict((k, tuple(v.shape)) for k, v in o.items())
                else:
                    shp = tuple(o.shape)
                print("    (1,%d,%d,%d) -> %s" % (ch, sz, sz, shp))
            except Exception as e:
                print("    (1,%d,%d,%d) -> %s: %s" % (ch, sz, sz, type(e).__name__, str(e)[:80]))

hr("3. ablation_v2 DATA WIRING")
import ablation_v2 as av
print("file:", av.__file__)
for n in sorted(dir(av)):
    if n.startswith("_"): continue
    v = getattr(av, n)
    if isinstance(v, str) and ("/" in v or "\\" in v):
        print("  PATH  %s = %s" % (n, v))
    elif isinstance(v, (int, float, bool)) and n.isupper():
        print("  CONST %s = %s" % (n, v))

print("\n--- DS.__init__ signature ---");  print(inspect.signature(av.DS.__init__))
print("\n--- DS.__init__ source ---");     print(inspect.getsource(av.DS.__init__))
print("\n--- DS.__getitem__ source ---");  print(inspect.getsource(av.DS.__getitem__))

print("\n--- msmap_train.py wiring (text only) ---")
p = pathlib.Path(SRC, "msmap_train.py")
if p.exists():
    for i, ln in enumerate(p.read_text().splitlines(), 1):
        if re.search(r"\bDS\s*\(|read_csv|\.csv|ROOT|_DIR\b|split|dept", ln):
            print("%4d| %s" % (i, ln.rstrip()))
else:
    print("not found:", p)
