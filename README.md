# MODIS → Landsat LST Super-Resolution (Thermal Sharpening)

A deep learning pipeline that sharpens MODIS Land Surface Temperature (LST) to
Landsat 30 m spatial detail using paired satellite observations. Given a blocky
MODIS LST image (native ~1 km information, already on the Landsat 30 m grid),
the model predicts the corresponding full-resolution Landsat LST image.

---

## Problem

MODIS and Landsat both measure Land Surface Temperature, but at very different
spatial scales — MODIS at ~1 km, Landsat at 30 m. When MODIS data is resampled
onto the Landsat grid the pixels are uniform blocks carrying no fine-grained
spatial information.

This project trains a convolutional neural network to recover that spatial
detail: **input = blocky MODIS LST on the 30 m grid → output = sharp Landsat
LST at 30 m**.

A key challenge is that MODIS and Landsat observe the same surface at **different
times of day**, creating a large scene-dependent temperature offset (~4–15 °C
across our 7 dates). The model must learn this offset as part of the mapping —
it cannot be removed without leaking target information.

---

## Dataset

7 co-located Landsat 8 / MODIS LST pairs over the same geographic area,
spanning 2022–2023.

| Property | Value |
|---|---|
| Pairs | 7 dates: 130222, 141222, 180422, 200522, 070523, 240223, 171223 |
| Scene shapes | 728×1427 px (3 dates) and 716×562 px (4 dates) |
| Pixel size | 30 m (both sensors; MODIS resampled to Landsat grid) |
| Data type | float32, LST in °C |
| MODIS block size | ~31 px (~930 m) — the native 1 km footprint on the 30 m grid |
| MODIS−Landsat offset | +4.76 °C to +14.95 °C per scene (diurnal overpass-time difference) |

---

## Results

All results use **leave-one-scene-out (LOSO) cross-validation** — the only
honest protocol when only 7 scenes are available. Patch-level random splits
would leak because neighboring patches from the same date are highly correlated.

### 7-Fold LOSO Summary (patch-level)

| Model | RMSE °C | Bias °C | SSIM | grad\_corr |
|---|---|---|---|---|
| Identity (MODIS as-is) | 12.39 ± 3.21 | +12.33 | 0.812 | 0.0051 |
| Bias-corrected | 3.08 ± 2.48 | +0.03 | 0.927 | 0.0051 |
| Smoothed bicubic | 12.39 ± 3.21 | +12.33 | 0.814 | 0.0075 |
| SRCNN | 2.04 ± 2.45 | −1.06 | 0.934 | 0.0032 |
| **UNet (best)** | **2.03 ± 2.13** | **−1.00** | **0.918** | **0.0028** |

### Full-Scene LOSO (UNet, stitched predictions)

| Date | RMSE °C | Bias °C | SSIM | grad\_corr |
|---|---|---|---|---|
| 070523 | 2.17 | −0.05 | 0.969 | 0.049 |
| 130222 | 1.21 | −0.13 | 0.956 | 0.006 |
| 141222 | 1.21 | −0.24 | 0.957 | 0.026 |
| 171223 | 1.36 | −0.03 | 0.983 | −0.003 |
| 180422 | 2.41 | −0.44 | 0.909 | 0.032 |
| 200522 | 1.99 | +0.17 | 0.929 | 0.028 |
| 240223 | **6.80** | **−6.26** | 0.934 | 0.035 |
| **Mean** | **2.45** | −0.99 | 0.948 | 0.025 |

The 240223 outlier (RMSE 6.80 °C) is explained by its atypical offset (4.76 °C
vs. 11–15 °C for all other dates) — see Research Findings below.

---

## Architecture

**Final model: Small UNet** (~1.8 M parameters)

```
Input: 1 × 64 × 64 (normalized MODIS LST patch)

Encoder
  Stage 1: DoubleConv(1→32)  → MaxPool   [32 × 32]
  Stage 2: DoubleConv(32→64) → MaxPool   [16 × 16]
  Stage 3: DoubleConv(64→128)→ MaxPool   [ 8 ×  8]
Bottleneck: DoubleConv(128→256)          [ 8 ×  8]

Decoder
  Stage 3: BilinearUp + SkipConcat → DoubleConv(256+128→128)
  Stage 2: BilinearUp + SkipConcat → DoubleConv(128+64→64)
  Stage 1: BilinearUp + SkipConcat → DoubleConv(64+32→32)
Head: Conv(32→1, 1×1)

Output: 1 × 64 × 64 (predicted Landsat LST patch)
```

Bilinear upsampling (not transposed conv) avoids checkerboard artifacts.
Skip connections preserve the pixel-aligned spatial detail needed for
co-registered input/target pairs.

**Loss:** masked L1 + 0.1 × (1 − SSIM), computed only on valid (non-nodata)
pixels. `data_range` fixed globally to 70 °C for comparability across scenes.

**Training:** AdamW (lr 1e-3, weight decay 1e-4), cosine LR decay, early
stopping on val L1 (patience 15), max 200 epochs. CPU-only.

---

## Research Findings

This project is documented as a formal research investigation. Key findings:

| # | Finding | Status |
|---|---|---|
| F1 | MODIS and Landsat files arrive pre-co-registered on the identical 30 m grid — no reprojection phase needed | Confirmed |
| F2 | Large scene-dependent MODIS−Landsat offset exists (4.76–14.95 °C); likely driven by satellite overpass-time differences | Confirmed |
| F3 | ~75% of the raw RMSE gap is a scalar offset: bias-correction alone drops RMSE from 12.4 °C to 3.1 °C | Confirmed |
| F4 | UNet (~1.8 M params) shows no measurable RMSE gain over SRCNN (~57 K params) — data volume, not model capacity, is the bottleneck | Confirmed |
| F5 | Models fail on 240223 (RMSE 6.80 °C) because its offset (4.76 °C) is far outside the training distribution (~11–15 °C) | Confirmed |
| F6 | Both models score *lower* on gradient correlation than naive baselines — L1 loss causes blur, not sharpening | Confirmed |
| F7 | Day-of-year (sin/cos) auxiliary channels caused catastrophic overfitting; 7-fold RMSE doubled (2.03→4.15 °C) | **Refuted** |
| F8 | PatchGAN (adversarial loss) degraded both grad\_corr and RMSE on the dev fold; not viable at ~1,000 patches | **Refuted** |

Full details with Hypothesis / Method / Evidence / Interpretation / Implication
for each finding are in [`FINDINGS.md`](FINDINGS.md).

---

## Repository Structure

```
Data/
  Landsat/              # Landsat_<date>_LST.tif  (7 dates)
  MODIS/                # Modis_<date>_LST.tif    (7 dates)
src/
  config.py             # all constants — T_MIN/T_MAX, patch size, seeds, etc.
  data_io.py            # load_scene(), list_pairs() — single file I/O layer
  data_audit.py         # alignment/mask/offset checks for all 7 pairs
  dataset.py            # patch index, PatchDataset, make_loaders()
  metrics.py            # rmse, mae, bias, psnr, ssim, grad_corr — used everywhere
  baselines.py          # identity, bias_corrected, smoothed_bicubic
  train.py              # train_fold(), train_all_folds() — LOSO training loop
  predict.py            # full-scene inference with Hann-window stitching
  models/
    srcnn.py            # 3-layer CNN baseline (~57 K params)
    unet.py             # small UNet — the final best model (~1.8 M params)
    gan.py              # PatchGAN discriminator (experiment only — gate failed)
outputs/
  comparisons/
    audit_summary.csv
    master_table.csv    # all models × all metrics, 7-fold means
    fullscene_metrics.csv
    patch_check.png
    quicklook_<date>.png
    unet_result_<date>.png
  models/
    unet_fold<date>.pt  # 7 trained checkpoints (LOSO, one per fold)
FINDINGS.md             # scientific record — 8 findings, template-formatted
MEMORY.md               # operational work log — every session dated
PRD.md                  # living approach/plan document
EXECUTION_PLAN.md       # step-by-step operational plan with gates
TECH_STACK.md           # dependencies and "not in stack" decisions
```

---

## Reproducing the Results

### 1. Environment

```bash
# Python 3.11 recommended
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install numpy scipy pandas tifffile matplotlib scikit-image scikit-learn tqdm
pip install rasterio             # optional; tifffile fallback is built in
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Data audit (verify alignment)

```bash
python src/data_audit.py
# outputs/comparisons/audit_summary.csv + quicklook_<date>.png
```

### 3. Baselines

```bash
python src/baselines.py
# outputs/comparisons/baselines_summary.csv
```

### 4. Train UNet (all 7 LOSO folds)

```bash
python -c "from src.train import train_all_folds; train_all_folds('unet')"
# checkpoints: outputs/models/unet_fold<date>.pt
# ~5–6 hours on CPU
```

### 5. Full-scene inference and metrics

```bash
python src/predict.py
# outputs/comparisons/master_table.csv
# outputs/comparisons/fullscene_metrics.csv
# stitched GeoTIFFs + 4-panel figures per fold
```

---

## Key Design Decisions

**No per-scene normalization.** A global fixed range ([−10, 60] °C → [0, 1])
is used. Per-scene normalization would erase the diurnal offset the model
is meant to learn — equivalent to leaking the answer at inference time.

**Validity masking throughout.** Nodata sentinel (−3.4×10³⁸) is converted to
NaN on load. Loss and all metrics are computed only over valid pixels.
Patches with less than 95% valid pixels are discarded at index time.

**Hann-window stitching.** Full-scene prediction tiles 64×64 patches at
stride 32 (50% overlap). A 2-D cosine (Hann) window weights each patch
during accumulation, eliminating visible seams at patch boundaries.

**LOSO cross-validation.** With only 7 scenes, a patch-level random split
would leak: overlapping/neighboring patches from the same date are nearly
identical. Leave-one-scene-out is the only honest evaluation protocol.

---

## Limitations

- **7 scenes only.** A 30× larger model (UNet vs SRCNN) shows no benefit —
  data volume is the bottleneck. Results would likely improve substantially
  with more scene pairs.
- **240223 generalization failure.** This scene's MODIS−Landsat offset (4.76 °C)
  is ~9 °C below every other date in the dataset. No input-side signal
  tested (calendar date, auxiliary channels) could help the model recognize
  or adapt to this out-of-distribution offset.
- **Spatial sharpening not achieved.** The trained UNet reduces RMSE/bias
  substantially vs. baselines, but gradient correlation (the "did it
  actually sharpen?" metric) is slightly *lower* than the naive identity
  baseline — L1 pixel loss drives the model toward smooth predictions.
  Adversarial loss (GAN) was attempted but is not stable at ~1,000
  training patches.
- **CPU only.** All training is CPU-bound; GPU training would enable larger
  models, larger patch batches, and more scene diversity.

---

## Tech Stack

| Package | Purpose |
|---|---|
| PyTorch (CPU build) | model training and inference |
| rasterio / tifffile | GeoTIFF I/O with georeferencing |
| scikit-image | SSIM metric, Sobel gradient |
| scipy | bicubic baseline |
| pandas / matplotlib | results tables and figures |
| numpy | array ops |

See [`TECH_STACK.md`](TECH_STACK.md) for pinned versions and rationale.
