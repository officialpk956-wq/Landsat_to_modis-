# Tech Stack — MODIS→Landsat LST Super-Resolution

**Last updated:** 2026-07-05

Everything runs locally on Windows 11, CPU-only (no NVIDIA GPU available).
Python 3.11 interpreter: `C:\Users\BIT\AppData\Local\Programs\Python\Python311\python.exe`
(3.14 also installed but 3.11 preferred — best wheel availability for the
geo/ML stack). A project virtual environment (`.venv/`) will isolate deps.

---

## 1. Core language & environment

| Item | Choice | Why |
|---|---|---|
| Language | Python 3.11 | Whole geo/ML ecosystem; 3.11 has mature wheels for rasterio/torch on Windows |
| Env manager | `venv` + `pip` | Simplest reproducible option; `requirements.txt` pinned after first install |
| OS/Hardware | Windows 11, CPU-only | Constraint — drives all model-size choices |

## 2. Deep learning

| Item | Choice | Why |
|---|---|---|
| Framework | **PyTorch (CPU build)** | Standard for research SR work; SRCNN/UNet/pix2pix reference implementations everywhere; installs cleanly via the `cpu` wheel index |
| Models | SRCNN → small UNet → (stretch) UNet + PatchGAN | Ordered by CPU cost; all single-band in → single-band out |
| Loss functions | L1 (masked) + SSIM term; BCE/hinge for GAN stage only | L1 is robust for regression on physical values; SSIM adds structural fidelity |
| Training utilities | `tqdm` (progress), cosine LR schedule + early stopping (hand-rolled, no heavy framework) | Keep it lightweight — no PyTorch-Lightning; the training loop is simple enough that a framework adds more surface than value here |
| Reproducibility | fixed seeds (`torch`, `numpy`, `random`), config dict saved per run | Needed for LOSO fold comparability |

Install command (CPU wheels):
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

## 3. Geospatial / raster I/O

| Item | Choice | Why |
|---|---|---|
| Primary raster I/O | **rasterio** | Reads/writes GeoTIFF with CRS + transform preserved — required so Phase 6 stitched predictions stay georeferenced; clean nodata handling |
| Fallback I/O | **tifffile** | Already proven to read these files (used in the audit); backup if rasterio wheel install fights on Windows |
| Reprojection | *not needed* | Audit confirmed both sensors already share the identical 30m grid — no pyproj/GDAL-warp step required |
| GDAL CLI | *not required* | rasterio bundles its own GDAL in the wheel; avoid a separate system GDAL install |

## 4. Scientific computing

| Item | Choice | Why |
|---|---|---|
| Arrays | **numpy** | Everything: masking, patchify indexing, stitching accumulation buffers |
| Filters/metrics | **scikit-image** | `structural_similarity` (SSIM metric), `peak_signal_noise_ratio` (PSNR), Sobel gradients for the sharpening check; Gaussian filter for the smoothed-bicubic baseline |
| Classic ML utils | **scikit-learn** | Only lightly: metrics helpers, potential linear-regression bias baseline |
| Interpolation | **scipy** | `ndimage.zoom` / map_coordinates for the bicubic baseline |

## 5. Visualization & reporting

| Item | Choice | Why |
|---|---|---|
| Plots/figures | **matplotlib** | Quicklooks, input/prediction/truth/error-map panels, training curves — all saved as PNG to `outputs/comparisons/` |
| Tables | **pandas** | Audit summary CSV, per-fold metrics CSV, baseline-vs-model comparison table |
| Notebooks | **jupyter** (optional) | `notebooks/` for exploration only; all real logic lives in `src/` scripts so runs are reproducible from the command line |

## 6. Project structure the stack serves

```
Main/
├── .venv/                     # virtual environment (not committed)
├── Data/
│   ├── Landsat/               # 7 target LST GeoTIFFs (30m, sharp)
│   └── MODIS/                 # 7 input LST GeoTIFFs (30m grid, blocky)
├── src/
│   ├── config.py              # paths, patch size, normalization constants, seeds
│   ├── data_audit.py          # Phase 0 — pair verification + stats + quicklooks
│   ├── dataset.py             # Phase 1 — masking, patch index, augmentation, Dataset
│   ├── baselines.py           # Phase 2 — identity / bias / bicubic baselines
│   ├── models/
│   │   ├── srcnn.py
│   │   ├── unet.py
│   │   └── gan.py             # stretch goal
│   ├── train.py               # Phase 3/4 — LOSO training driver
│   ├── evaluate.py            # Phase 5 — metrics + figures
│   └── predict.py             # Phase 6 — full-scene tiled inference + stitching
├── notebooks/                 # scratch exploration
├── outputs/
│   ├── comparisons/           # CSVs, figures, error maps
│   └── models/                # checkpoints per fold (.pt) + run configs
├── README.md                  # project overview (to be rewritten to match framing)
├── PRD.md                     # living approach doc
├── MEMORY.md                  # dated work log
├── TECH_STACK.md              # this file
└── requirements.txt           # pinned after first successful install
```

## 7. Pinned dependency list (target requirements.txt)

```
numpy
scipy
pandas
tifffile
rasterio
scikit-image
scikit-learn
matplotlib
tqdm
torch          # CPU build via --index-url https://download.pytorch.org/whl/cpu
jupyter        # optional, notebooks only
```
(Exact versions pinned with `pip freeze` after the first working install.)

## 8. Explicitly NOT in the stack (and why)

- **PyTorch Lightning / fastai** — training loop is ~100 lines; frameworks
  add dependency weight without payoff at this scale.
- **GDAL standalone / QGIS processing** — no reprojection needed; rasterio
  wheel suffices.
- **timm / transformers (ViT)** — ViT deprioritized (7 scenes, CPU-only);
  would be added only if Phase 3 results justify a ViT experiment.
- **TensorBoard / W&B** — per-run CSV logs + matplotlib curves are enough;
  MEMORY.md is the experiment journal.
- **CUDA / GPU builds** — no GPU on this machine.
