# MS-FEED — propagation and foundation-model benchmarking protocols

Supporting code for the revision of *[paper title]*. Two protocols live here:

1. **Propagation** — turning the plot-level MS-FEED model into wall-to-wall maps of
   the five NFI attributes over arbitrary extents.
2. **Foundation-model benchmarking** — evaluating frozen geospatial foundation
   models (SatMAE++, Prithvi-EO-2.0, TerraMind) on the same plots, under one
   protocol, against the supervised baselines.

Both operate on the same model definition and the same frozen calibration/test
split, so their numbers are directly comparable with the tables in the paper.

---

## ⚠ Before you push anything

**NFI plot coordinates are confidential.** Nothing in this repository may carry
plot identifiers. `assemble_repo.py` refuses to copy any file whose name matches
`predictions_*`, `cqr_intervals*`, `calval_used`, `test_used`, `xy_nfistats`,
`*patch_vs_dense*` or `tableau_final*`, and additionally scans every file for
strings shaped like an NFI plot id (`NN-NN-NNN-N-NNNT`) and blocks those too.
`.gitignore` repeats the same list. If you add a file by hand, check it first.

Only aggregate per-target tables are included under `results/` — R², RMSE, MAE,
bias and interval statistics by attribute and model. No plot rows.

---

## Layout

```
msfeed-protocols/
├── README.md                    this file
├── MANIFEST.csv                 what was collected, from where, and what was blocked
├── .gitignore
├── model/explor/                the shared network definition
│   ├── ablation_v2.py           Model, DS, streams, chm_stats, load_band  ← the core
│   ├── baseline_v2.py           the 6-stream paper model (fixed config)
│   └── baseline_v2_quantile.py  monotone 7-quantile head on the same backbone
├── propagation/
│   ├── explor/                  written on the cluster
│   │   ├── msmap_model.py       fully-convolutional conversion (chm_only)
│   │   ├── msmap_fcn2.py        fully-convolutional conversion (chm + S2)
│   │   ├── msmap_train.py       trains the chm_s2 configuration
│   │   ├── msmap_predict.py     dense prediction via FCN + georeferenced resampling
│   │   └── msmap_predict_sw.py  sliding-window prediction  ← the faithful one
│   └── local/                   written during the revision, runs on a laptop GPU
│       ├── recon_msmap.py       read-only inspection of archive + input rasters
│       ├── msmap_propagate_folds.py   propagation over the 1 km fold patches
│       ├── msmap_annex_figure.py      3 folds × 5 attributes annex figure
│       └── msmap_f1_figure.py         single fold: CHM + 5 attributes
├── foundation_models/
│   ├── explor/
│   │   ├── strip.py             strip optimizer state from SatMAE checkpoints
│   │   ├── verify.py, verify2.py  build, load, assert, one forward pass
│   │   ├── fm_extract.py        SatMAE++ embeddings
│   │   ├── tm_probe.py          TerraMind API discovery
│   │   ├── tm_sens.py           TerraMind DEM-channel sensitivity test
│   │   ├── tm_extract.py        TerraMind embeddings (s2, dtm, dsm, chm, s2_dsm)
│   │   ├── probe_head.py        ridge probes on embeddings
│   │   └── probe_table.py, final_table.py, table_v2.py   benchmark tables
│   └── local/
│       ├── prithvi_experiment.py    Prithvi-EO-2.0 300M probe
│       ├── tm_bands_experiment.py   S2 band-handling variants
│       ├── full_table.py            the complete performance table
│       └── fm_probe_tutorial.ipynb  synthetic, CPU-only walkthrough of the pattern
├── slurm/                       the submission scripts, as run
└── results/                     aggregate tables only
```

External artefacts, deliberately **not** in git:

| Artefact | Size | Where |
|---|---|---|
| `chm_s2/best.pth` | 54 MB | archive, `MS_MAP/results/chm_s2/` |
| `chm_s2/scalers.pkl` | small but pickled | same folder — **required**, see below |
| `ablation_full.pth`, `v2_fold_full.pth` | 194 MB each | `MS_MAP/ckpt/` |
| quantile `best.pth` | 194 MB | `BASELINE_V2_QUANTILE/results/fold_full/` |
| `*.npz` embeddings | 92–239 MB each | `MS_MAP/fm_embed/` |
| SatMAE++ weights | 1.3 GB stripped | re-downloadable, see below |

---

## The model, once

Everything in both protocols is `ablation_v2.Model`. It is a late-fusion
multi-stream network:

| stream | input | geometry | encoder | output |
|---|---|---|---|---|
| `chm` | canopy height | 500 × 500 px @ 0.2 m = 100 m | ResNet-v1, GroupNorm, stride 32 | 512 |
| `dtm` | terrain | 256 × 256 | same | 512 |
| `rgb` | ortho bands 1,2,3 | 256 × 256 | same | 512 |
| `ir` | ortho bands 4,3,2 | 256 × 256 | same | 512 |
| `sen` | Sentinel-2, 12 bands | 16 × 16 px @ 10 m = 160 m | shallow conv, stride 2 | 256 |
| `aux` | 12-vector | — | MLP | 128 |

`CONFIGS` switches streams on and off; the fusion width follows. The ablation
checkpoints are **retrained reduced architectures**, not the full model with
zeroed inputs.

Normalisation is one line per stream — `clip(x, 0, BAND_MAX) / BAND_MAX`, with
`BAND_MAX = {'CHM': 50, 'DTM': 500, 'ORTHO': 255, 'SEN': 10000}`. Targets are
standardised with per-target `StandardScaler`s fitted on the calibration split
and stored in `scalers.pkl`; predictions are back-transformed and then clipped
to `CAP = {v_wac: 1300, ba_wac: 120, qmd_wac: 1.1, H0_wac: 50, pv_wac: 45}`.

The 12-element auxiliary vector is six canopy height statistics (mean, sd, max,
p90, p50, tree density) over the CHM window, then one-hot forest type (D/C/M)
and one-hot altitude class (Faible ≤ 200 m, Moyen ≤ 500 m, Élevé). **The sixth
statistic is identically zero**: `chm_stats` applies `cf > 2.` to an array
already divided by 50, so the condition never fires. It is kept in the vector
because the calibrated scaler and the trained weights expect twelve inputs.

---

## Protocol 1 — propagation

### What a map cell means

Each output cell is the model's own **plot-level prediction for a hypothetical
plot centred on that cell**, reading a 500 × 500 px CHM window and a 16 × 16 px
Sentinel-2 window — exactly the geometry seen in calibration. The grid spacing
(10 m by default) controls sampling density, not spatial detail: neighbouring
cells share most of their input, so the effective resolution is the 100 m
footprint.

### Why sliding window and not the fully-convolutional form

`msmap_fcn2.py` converts the patch model into a dense predictor exactly —
`AvgPool2d(16, stride=s)` over a stride-32 feature map reproduces the global
average pool of the corresponding 500 px window, and the conversion is validated
to `max|patch − dense| = 9.5e-07` **at patch-sized input**.

It does not hold on a whole tile. The encoders use GroupNorm, whose statistics
span H and W, so the encoder output depends on the input size; measured drift
grows from 0.00 to 5.81 as padding grows. `msmap_predict_sw.py` and
`msmap_propagate_folds.py` therefore feed each cell its own window. Cost is one
forward pass per cell — about 50 s for an 85 × 85 map on a laptop RTX 1000 Ada.

Use the FCN form only for whole-tile *embeddings* you intend to resample, and
only if you have re-validated the drift for your tile size.

### Running it

```bash
python propagation/local/recon_msmap.py > recon_out.txt      # inspect first
python propagation/local/msmap_propagate_folds.py --folds F1 F2 F3
python propagation/local/msmap_f1_figure.py                  # or msmap_annex_figure.py
```

Edit the paths at the top of `msmap_propagate_folds.py`: `ARCHIVE` (weights and
scalers), `FOLDS` (input patches), `OUTDIR`. Inputs are `<FOLDS>/<fold>/CHM/<id>.tif`
at 0.2 m and `<FOLDS>/<fold>/S2/<id>.tif` at 10 m, same CRS, same bounds.

Output per patch: a 6-band GeoTIFF — five attributes plus `valid_fraction` —
and a JSON recording every choice made.

### Three things that will bite you

**Forest type.** It is a plot attribute and cannot be derived from imagery. The
script looks it up, and if it cannot, defaults to `D` and prints
`UNVERIFIED`. The one-hot feeds the auxiliary MLP, so a wrong value shifts
every pixel. Set `FTYPE_OVERRIDE` or pass `--ftype`, and check the printed line
before trusting any map.

**Altitude class** is derived from the mean of the MNT raster using the same
thresholds as `build_test_factors`, so it is safe — but it is also held constant
over the patch, as it was in calibration.

**Sentinel-2 band count.** Calibration used 12 bands (`B02 B03 B04 B05 B06 B07
B08 B8A B11 B12 SNOW CLOUD`). Patches cut from a THEIA L3A composite carry only
the first ten. The script appends two channels filled with `--snowcloud`
(default 0.0, i.e. clear after `/10000`). This is an assumption. Re-run with
`--snowcloud 0.05` to bound its effect.

Finally: windows centred within 50 m of the tile edge extend outside the
imagery, so a 1 km patch yields an 850 × 850 m map. Say so in any caption.

---

## Protocol 2 — foundation-model benchmarking

### The pattern

All three foundation models are evaluated by **frozen-encoder linear probing**,
which decouples extraction from head-fitting:

```
index  →  loader  →  model  →  tap  →  writer       (once, GPU, slow)
                                   ↓
                              embeddings.npz
                                   ↓
                          ridge head + metrics      (many times, CPU, fast)
```

`fm_probe_tutorial.ipynb` teaches this on synthetic data with no downloads, no
GPU and no imagery — read it first if you are picking the work up cold.

Embeddings are `(29047, D)` with `npp` and `split` arrays, saved with
`allow_pickle=True`. SatMAE files store `[CLS ‖ mean-pooled]`, so `X[:, 1024:]`
is the mean-pooled half — **use that**; the CLS token adds +0.004 because masked
autoencoding never supervises it.

Heads are ridge regressions with α selected by department-blocked `GroupKFold`,
fitted on the calibration split and evaluated on the canonical 3,922-plot test
partition. `full_table.py` aligns embeddings to the target table **by plot id,
not row order**, and asserts the train and test index sets are disjoint. Keep
both properties in anything you add.

### Model-specific facts worth not re-deriving

**SatMAE++** — two checkpoints: aerial ViT-L/16 at 224 px, 3 channels; Sentinel
group-channel ViT-L/8 at 96 px, 10 channels with
`channel_groups=((0,1,2,6),(3,4,5,7),(8,9))`. Its 10 bands are identical to ours
in the same order. Inputs are fed as **raw DN, not scaled to 0–1**; the
post-normalisation range should be about −1.6 to 2.8. Set `global_pool=False` —
`True` deletes the pretrained `norm` and creates a fresh `fc_norm` — and hook
`model.norm` to reach the token sequence. `channel_cls_embed` is missing from the
checkpoint and that is harmless. Raw checkpoints are 3.95 GB and need
`strip.py` on a large-memory node before anything else.

**TerraMind** — patch 16, accepts 96 px (36 tokens) or 224 px (196 tokens). The
`terramind_v1_base` backbone does **not** normalise internally. Our ten bands
occupy S2L2A slots `[1,2,3,4,5,6,7,8,10,11]`; slots 0 and 9 are set to zero
after normalisation, which equals the pretraining mean. `tm_bands_experiment.py`
confirms terratorch's own `bands=` argument is numerically identical to manual
zero-filling, and that copying the nearest band by wavelength instead changes
almost nothing.

**Prithvi-EO-2.0 300M** — six HLS bands mapping to B02 B03 B04 B8A B11 B12.

### The finding the protocol exists to support

Performance tracks **whether a model can ingest canopy height**, not
architecture or pretraining objective. DTM alone gives R² ≤ 0 on all five
targets; adding canopy to terrain (DSM = DTM + CHM) gains +0.30 on volume and
+0.50 on dominant height. A frozen general encoder on CHM reaches 0.356 against
the task-trained `chm_only` 0.526 — so modality access explains the ranking and
task-specific training still explains a large residual gap.

`tm_sens.py` exists because an earlier prediction was wrong: TerraMind's DEM
channel was expected to be degenerate for canopy, since 0–30 m of canopy is
0.03 standard deviations of a DEM normaliser calibrated on global relief
(mean 670.665, sd 951.272 m). It is not degenerate — between-plot elevation
spans ~116–1750 m, which is the variation the channel actually carries. Run the
sensitivity test before reasoning about dynamic range.

### Running it

```bash
# cluster, once per model
python foundation_models/explor/fm_extract.py      # or tm_extract.py
# anywhere, repeatedly
python foundation_models/local/full_table.py
```

---

## Environment

`fm2`: Python 3.12, torch 2.11 + cu128, numpy 2.5, rasterio 1.5, terratorch,
scikit-learn, matplotlib, pandas. On the cluster it was `fm_probe` = clone of
`geo_stream_py312` + terratorch 1.2.14 (torch 2.6 + cu124).

`scalers.pkl` is a scikit-learn pickle. Loading it under a different sklearn
version raises `InconsistentVersionWarning`; `StandardScaler` only stores
`mean_` and `scale_`, so this is benign — but do check the printed target means
against the paper rather than assuming.

### Traps that cost real time

- **`conda activate` silently fails in SLURM batch scripts.** Call the env python
  by absolute path. In an interactive shell, `source "$(conda info --base)/etc/profile.d/conda.sh"`
  first, and never `module load miniforge3` *after* activating.
- **Compute nodes have no outbound network.** Download weights on the login node,
  then set `HF_HOME` and `HF_HUB_OFFLINE=1`.
- **`proxy.ign.fr` in `~/.condarc`** breaks every install off the institutional
  network. `conda config --remove-key proxy_servers`.
- **numpy 1.x → 2.x ABI breaks conda-compiled packages** (`dtype size changed,
  Expected 96 from C header, got 88`). Build a clean all-pip environment rather
  than patching one package at a time.
- **Cygwin `XSym` symlink stubs survive tar extraction on Windows** and look like
  4-line CSVs. `MS_MAP/splits/*.csv` are stubs; the real files are in
  `BASELINE_V2/data_used/`.
- One plot yields a non-finite Sentinel-2 embedding from a degenerate tif and is
  dropped in the head scripts.

---

## Re-downloadable

- SatMAE++ weights: `mubashir04/checkpoint_ViT-L_pretrain_fmow_rgb` and
  `..._fmow_sentinel` (HuggingFace, Apache-2.0)
- SatMAE++ code: <https://github.com/techmn/satmae_pp>
- TerraMind, Prithvi: `terratorch` `BACKBONE_REGISTRY.build(name, pretrained=True)`
- TerraMind normalisation config: <https://github.com/IBM/terramind>
- MAESTRO: <https://github.com/ignf/maestro>, weights `IGNF/MAESTRO_FLAIR-HUB_base`

## References

SatMAE++ arXiv:2403.05419 · SatMAE arXiv:2207.08051 · TerraMind arXiv:2504.11171 ·
TerraTorch arXiv:2503.20563 · MAESTRO arXiv:2508.10894 (WACV 2026) ·
Ćevid et al. 2022 JMLR 23 · Romano et al. 2019 NeurIPS 32
