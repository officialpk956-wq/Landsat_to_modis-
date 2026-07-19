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

<<<<<<< HEAD
=======
The project produced **two final models for two different objectives** —
not one single winner:

- **Plain UNet** — best raw full-scene RMSE on the 6 well-behaved dates.
- **Guided UNet** — best spatial-sharpening fidelity (the project's original
  scientific goal), at a moderate, quantified RMSE cost. Recommended when
  genuine 30 m spatial detail matters more than raw pixel accuracy.

>>>>>>> 1f2ff24 (Add project documentation)
### 7-Fold LOSO Summary (patch-level)

| Model | RMSE °C | Bias °C | SSIM | grad\_corr |
|---|---|---|---|---|
| Identity (MODIS as-is) | 12.39 ± 3.21 | +12.33 | 0.812 | 0.0051 |
| Bias-corrected | 3.08 ± 2.48 | +0.03 | 0.927 | 0.0051 |
| Smoothed bicubic | 12.39 ± 3.21 | +12.33 | 0.814 | 0.0075 |
| SRCNN | 2.04 ± 2.45 | −1.06 | 0.934 | 0.0032 |
<<<<<<< HEAD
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
=======
| Plain UNet | 2.03 ± 2.13 | −1.00 | 0.918 | 0.0028 |
| DOY-UNet | 4.15 ± 5.05 | −0.19 | 0.890 | 0.0040 | *(Refuted — F7)* |
| UNet+GAN (dev fold) | — | — | — | −0.0039 | *(Gate failed — F8)* |
| **Guided UNet** | **2.03 ± 2.57** | **−1.12** | **0.943** | **0.361 ± 0.159** |

The guided UNet is the only configuration in the project that clears the
"did it actually sharpen?" criterion by a wide margin — a **~129x**
improvement in gradient correlation over the plain UNet, at parity on RMSE.

### Full-Scene LOSO (Hann-window stitched predictions)

| Date | Plain UNet RMSE | Plain grad\_corr | Guided RMSE | Guided grad\_corr |
|---|---|---|---|---|
| 070523 | 2.17 | 0.049 | 3.06 | 0.175 |
| 130222 | 1.21 | 0.006 | 1.27 | 0.214 |
| 141222 | 1.21 | 0.026 | 1.11 | 0.387 |
| 171223 | 1.36 | −0.003 | 0.94 | 0.334 |
| 180422 | 2.41 | 0.032 | 2.92 | 0.150 |
| 200522 | 1.99 | 0.028 | 2.63 | 0.200 |
| 240223 | **6.80** | 0.035 | **7.74** | 0.286 |
| **Mean** | **2.45** | 0.025 | **2.81** | **0.249** |
| **Mean (excl. 240223)** | **1.73** | 0.023 | **1.99** | **0.243** |

On the 6 well-behaved dates, the guided model costs ~15% more full-scene
RMSE for a ~10.5x gain in spatial-detail correlation — a real trade-off, not
a free win. **240223 is not fixed by the guided approach** (if anything
marginally worse) — this cleanly demonstrates that 240223's failure is a
fundamentally different problem (unpredictable temperature offset) from the
spatial-sharpening problem the guided model was built to solve. See Research
Findings below for the full investigation of both problems.
>>>>>>> 1f2ff24 (Add project documentation)

---

## Architecture

<<<<<<< HEAD
**Final model: Small UNet** (~1.8 M parameters)
=======
### Plain UNet (~1.8 M parameters)
>>>>>>> 1f2ff24 (Add project documentation)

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

<<<<<<< HEAD
=======
### Guided UNet (same architecture, 2-channel input)

Identical architecture, but the input is **2 channels**: the normalized
MODIS patch, plus a **leave-one-out reference channel** — the average
high-pass (detail-only) Landsat texture from the *other* training dates at
the same site, strictly excluding both the current date and the globally
held-out date from every average (verified LOSO-safe by construction).

This works because land-surface structure (fields, roads, water bodies) is
largely stable across the ~1-year span of the dataset — cross-date detail
correlation averages 0.76 at the same site (see F11). The model uses MODIS
for the thermal level and the reference channel for spatial structure,
rather than trying to hallucinate detail from a single blocky image alone.
Same loss as the plain UNet — an added Sobel gradient-matching loss term was
tested and found *counterproductive* (F12); the reference channel alone
drives the improvement.

>>>>>>> 1f2ff24 (Add project documentation)
---

## Research Findings

<<<<<<< HEAD
This project is documented as a formal research investigation. Key findings:
=======
This project is documented as a formal research investigation — 13 findings,
each with Hypothesis / Method / Evidence / Interpretation / Implication /
Status, in [`FINDINGS.md`](FINDINGS.md). Key findings:
>>>>>>> 1f2ff24 (Add project documentation)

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
<<<<<<< HEAD

Full details with Hypothesis / Method / Evidence / Interpretation / Implication
for each finding are in [`FINDINGS.md`](FINDINGS.md).
=======
| F9 | The offset is NOT explained by scene-level temperature (R²≈0.03–0.06); 240223's anomaly survives this control | Confirmed |
| F10 | 240223's offset field is spatially structured/noisy in a way no other date is (~3x higher spatial variance) | Confirmed |
| F11 | Cross-date high-pass spatial detail correlates at 0.76 (mean) at the same site — a huge unused signal | Confirmed |
| F12 | The grad\_corr gain comes from the reference channel itself, not an added gradient-matching loss term | Confirmed |
| F13 | Guided UNet generalizes across all 7 folds (~129x grad\_corr gain); 240223 remains unfixed, cleanly separating the two failure modes | Confirmed |

Full details for every finding are in [`FINDINGS.md`](FINDINGS.md).
>>>>>>> 1f2ff24 (Add project documentation)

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
<<<<<<< HEAD
  predict.py            # full-scene inference with Hann-window stitching
  models/
    srcnn.py            # 3-layer CNN baseline (~57 K params)
    unet.py             # small UNet — the final best model (~1.8 M params)
=======
  predict.py            # full-scene inference with Hann-window stitching (plain UNet)
  phaseA_diagnostics.py # data-only diagnostics: affine offset, spatial structure,
                        # cross-date detail stability, variance undershoot (F9-F11)
  phaseB_guided_unet.py # reference-guided UNet training (2-channel input, F12-F13)
  predict_guided.py     # full-scene inference/stitching for the guided UNet
  models/
    srcnn.py            # 3-layer CNN baseline (~57 K params)
    unet.py             # small UNet — supports 1ch (plain) or 2ch (guided) input
>>>>>>> 1f2ff24 (Add project documentation)
    gan.py              # PatchGAN discriminator (experiment only — gate failed)
outputs/
  comparisons/
    audit_summary.csv
<<<<<<< HEAD
    master_table.csv    # all models × all metrics, 7-fold means
    fullscene_metrics.csv
    patch_check.png
    quicklook_<date>.png
    unet_result_<date>.png
  models/
    unet_fold<date>.pt  # 7 trained checkpoints (LOSO, one per fold)
FINDINGS.md             # scientific record — 8 findings, template-formatted
=======
    master_table.csv          # baselines + SRCNN + plain UNet, 7-fold means
    fullscene_metrics.csv     # plain UNet full-scene stitched metrics
    unet_guided_all_folds_summary.csv  # guided UNet, 7-fold means
    fullscene_metrics_guided.csv       # guided UNet full-scene stitched metrics
    phaseA_offset_affine.csv           # F9: offset vs scene-temperature regression
    phaseA_offset_spatial_structure.csv # F10: within-scene offset structure
    phaseA_crossdate_highpass_corr.csv  # F11: cross-date detail correlation
    phaseA_variance_undershoot.csv      # A4: pred/target variance ratio
    phaseA_summary.png
    patch_check.png
    quicklook_<date>.png
    unet_result_<date>.png
    stitched_<date>.tif/.png            # plain UNet stitched predictions
    stitched_guided_<date>.tif/.png     # guided UNet stitched predictions
  models/
    unet_fold<date>.pt         # 7 plain-UNet checkpoints (LOSO)
    unet_guided_fold<date>.pt  # 7 guided-UNet checkpoints (LOSO)
FINDINGS.md             # scientific record — 13 findings, template-formatted
>>>>>>> 1f2ff24 (Add project documentation)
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

<<<<<<< HEAD
### 5. Full-scene inference and metrics
=======
### 5. Full-scene inference and metrics (plain UNet)
>>>>>>> 1f2ff24 (Add project documentation)

```bash
python src/predict.py
# outputs/comparisons/master_table.csv
# outputs/comparisons/fullscene_metrics.csv
# stitched GeoTIFFs + 4-panel figures per fold
```

<<<<<<< HEAD
=======
### 6. Data diagnostics (Phase A — no training required)

```bash
python -m src.phaseA_diagnostics
# outputs/comparisons/phaseA_*.csv + phaseA_summary.png
```

### 7. Train guided UNet (all 7 LOSO folds)

```bash
python -c "
from src.phaseB_guided_unet import train_guided_fold, DATES
for d in DATES:
    train_guided_fold(d, max_epochs=30, patience=8, grad_weight=0.0, lr=1e-3)
"
# checkpoints: outputs/models/unet_guided_fold<date>.pt
# ~2 hours on CPU
```

### 8. Full-scene inference for the guided UNet

```bash
python -m src.predict_guided
# outputs/comparisons/fullscene_metrics_guided.csv
# stitched GeoTIFFs + 4-panel figures per fold
```

>>>>>>> 1f2ff24 (Add project documentation)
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
<<<<<<< HEAD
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
=======
- **240223 generalization failure — unresolved.** This scene's MODIS−Landsat
  offset (4.76 °C) is ~9 °C below every other date, and is *also* spatially
  structured/noisy in a way no other date is (F10). Three fix attempts —
  calendar date (F7), adversarial loss (F8), and reference-guided input
  (F13) — all fail to improve it; the guided approach in particular proves
  this is mechanistically unrelated to spatial sharpening. The most likely
  remaining explanation (actual overpass-time gap or transient weather that
  specific day) would require external data (acquisition timestamps,
  reanalysis weather) outside this dataset's scope — a genuinely open
  question, not an unexamined one.
- **Spatial sharpening required a second input channel, not a better loss
  function.** The plain UNet's gradient correlation was slightly *lower*
  than the naive identity baseline — proof that pixel loss alone cannot
  synthesize genuine detail from a single blocky image. Adversarial loss
  (GAN) failed outright at this data scale (F8). What worked was giving the
  model a leave-one-out reference image built from *other* training dates
  of the same site (F11-F13) — but this only works because the same
  physical site is imaged repeatedly over time; it would not transfer to a
  single-shot degradation-recovery setting without multiple same-site dates.
- **Guided UNet's grad_corr gain has a real RMSE cost** on the 6 well-behaved
  dates (~15% at full-scene level) — it is a genuine trade-off between
  scalar accuracy and spatial fidelity, not a strict improvement, and which
  model to deploy depends on the downstream use case.
>>>>>>> 1f2ff24 (Add project documentation)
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
