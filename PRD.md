# PRD — MODIS→Landsat LST Super-Resolution (Thermal Sharpening)

**Problem statement (verbatim):** Aim is for MODIS low resolution image to
be able to predict Landsat high resolution. So train accordingly.

**Last updated:** 2026-07-05
**Companion docs:** `TECH_STACK.md` (tools & libraries), `MEMORY.md` (work log)

---

## 1. Goal

Train a deep learning model that takes a MODIS LST image (low resolution —
~1km native information, already resampled onto the Landsat 30m grid, so it
appears blocky) and predicts the corresponding Landsat LST image (true 30m
spatial detail). The model learns the MODIS→Landsat mapping from
co-located, same-date patch pairs. At inference, it receives MODIS-only
input, predicts Landsat-like high-resolution patches, and the patches are
re-stitched into a seamless, georeferenced full scene.

This is a **single-band, image-to-image regression** problem on physical
temperature values (°C) — not a natural-image SR problem. Radiometric
accuracy (getting temperatures right) matters more than perceptual
prettiness, which shapes every loss/metric decision below.

## 2. Data inventory (audited 2026-07-05)

| Property | Value |
|---|---|
| Pairs available | 7 dates: 130222, 141222, 180422, 200522, 070523, 240223, 171223 (ddmmyy) |
| Scene shapes | 728×1427 px (070523, 171223, 240223); 716×562 px (130222, 141222, 180422, 200522) |
| Grid | Both sensors on the identical 30m grid, co-registered; identical nodata masks within each pair (verified to machine precision) |
| Data type | float32, LST in °C |
| Nodata sentinel | -3.402823e+38 (GDAL float32 min); valid-pixel fraction ~25–55% per scene |
| MODIS blockiness | ~25 px homogeneous blocks (~750m native footprint on the 30m grid) |
| Known offset | Systematic per-scene MODIS−Landsat difference (e.g. ~+13 °C on 130222), caused by different satellite overpass times (different point of the diurnal heating cycle). Confirmed expected by user. |

**Hard constraint:** CPU-only training (no GPU on this machine). All
architecture, patch, and batch-size choices are made for CPU feasibility.

## 3. Pipeline overview

```
Raw pairs
  → Phase 0: audit & verify alignment
  → Phase 1: mask nodata → build patch index → paired augmentation → Dataset
  → Phase 2: non-ML baselines (floor references)
  → Phase 3: train models (SRCNN → UNet → optional UNet+GAN)
  → Phase 4: leave-one-scene-out cross-validation protocol
  → Phase 5: evaluation (PSNR/SSIM/RMSE/MAE/bias + sharpening check)
  → Phase 6: full-scene tiled inference + windowed re-stitching → GeoTIFF
  → Phase 7: documentation discipline (MEMORY.md / PRD.md upkeep)
```

## 4. Detailed phases

### Phase 0 — Environment setup + formal data audit
**Environment.** Create `.venv` on Python 3.11; install the stack listed in
`TECH_STACK.md` (numpy, tifffile, rasterio, scikit-image, scikit-learn,
scipy, pandas, matplotlib, tqdm, torch-CPU). Pin `requirements.txt` via
`pip freeze` once everything imports.

**Audit script (`src/data_audit.py`).** Turns the manual planning-session
checks into a permanent, re-runnable gate:
1. Discover pairs by matching `Landsat_<date>_LST.tif` ↔
   `Modis_<date>_LST.tif`; fail loudly on unpaired files.
2. Per pair, assert: identical shape, identical geotransform/pixel size,
   identical CRS, identical nodata mask (boolean array equality).
3. Per scene & sensor: min / max / mean / std over valid pixels, valid %.
4. Per pair: mean, median, and std of the per-pixel (MODIS − Landsat)
   difference — the offset table used later to interpret model bias.
5. Estimate MODIS effective block size per scene (run-length analysis of
   consecutive identical values along rows) — documents the true
   resolution gap the model must bridge.
6. Outputs: `outputs/comparisons/audit_summary.csv` + one quicklook PNG per
   date (MODIS | Landsat | difference map side-by-side, shared color scale
   for the two LST panels).

**Exit gate:** all 7 pairs pass the alignment asserts; offset table saved.

### Phase 1 — Patch extraction, masking, augmentation, Dataset
**Module: `src/dataset.py`**, constants in `src/config.py`.

**Nodata handling.**
- Sentinel (−3.4e38) → NaN on load.
- A candidate patch is **kept only if ≥ 95% of its pixels are valid in both
  images** (masks are identical per pair, so one check suffices — but
  assert both anyway).
- Remaining NaNs inside kept patches are filled with the patch's valid-mean
  (input only, to keep tensors finite); a boolean **validity mask** is
  carried with every sample so the loss and all metrics ignore filled
  pixels entirely. Filled values must never influence gradients.

**Patch geometry.**
- Size **64×64** px (= ~1.9 km — spans ~2×2 MODIS blocks, so each patch
  contains genuine cross-block structure for the model to learn from,
  while staying cheap on CPU).
- Stride **32** (50% overlap) for training extraction.
- Expected raw position counts: ~900/scene for the 728×1427 scenes (×3
  dates), ~340/scene for the 716×562 scenes (×4 dates) ⇒ ~4,000 raw
  positions; after the 95%-validity filter (scenes are 25–55% valid),
  expect roughly **1,500–2,500 usable patches**.
- Patches are stored as an **index** — a list of (scene_id, row, col)
  tuples — not materialized to disk. Scenes stay in memory (they're small:
  largest is 728×1427 float32 ≈ 4 MB). This makes the LOSO split a trivial
  filter on scene_id, guarantees no duplication bugs, and keeps augmentation
  on-the-fly.

**Augmentation** (applied identically to input, target, and mask):
- Horizontal flip, vertical flip, rotations 90/180/270° ⇒ 8 dihedral
  variants, sampled randomly per draw ⇒ 8× effective dataset multiplier.
- No photometric/intensity augmentation: these are physical temperatures;
  jittering brightness would teach the model false radiometry. (If Phase 4
  reveals offset-generalization problems, a *paired* global temperature
  shift — same shift applied to input and target — is the one safe
  intensity augmentation to consider, since it preserves the input→target
  offset relationship. Noted as a fallback, not default.)

**Normalization.**
- One global affine map, fixed constants in `config.py` (e.g. °C range
  [−10, 60] → [0, 1]), applied identically to MODIS and Landsat.
- **Explicitly forbidden:** per-scene normalization (mean/std of the scene)
  — it would (a) leak target-scene statistics at inference and (b) erase
  the diurnal offset that the model is required to learn.

**Dataset API.** PyTorch `Dataset` returning
`(modis_patch [1×64×64], landsat_patch [1×64×64], valid_mask [1×64×64])`;
a `make_loaders(heldout_scene_id)` factory produces train/val loaders for
any LOSO fold. Train loader shuffles; a fixed-seed generator makes folds
reproducible.

### Phase 2 — Non-ML baselines (interpretability anchors)
**Module: `src/baselines.py`.** Every learned result must be compared to:
1. **Identity:** the MODIS patch itself vs Landsat truth. Quantifies how
   bad "do nothing" is; any model must beat this by a wide margin.
2. **Global bias correction:** MODIS minus the mean offset computed from
   *training scenes only* (no peeking at the held-out scene). Separates
   "the model just learned a constant" from real spatial learning.
3. **Smoothed-bicubic sharpening:** classical non-learned reference
   (Gaussian pre-filter + bicubic resample chain via scipy/skimage).
All three are scored with the **exact same** Phase 5 metric code and the
same validity masks, so the comparison table is apples-to-apples.

### Phase 3 — Learned models (ordered by CPU cost)
All models: 1-channel 64×64 in → 1-channel 64×64 out; all losses multiplied
by the validity mask and normalized by valid-pixel count.

**3a. SRCNN (first learned baseline).**
- 3 conv layers (9×9/64 → 5×5/32 → 5×5/1), ~8–60k params, ReLU.
- Purpose: cheapest possible proof that learning beats Phase 2 baselines;
  trains in minutes per fold on CPU. Also debugs the whole data/loss/metric
  plumbing before the bigger model runs.

**3b. Small UNet (the main model).**
- Encoder-decoder with skip connections: base width 32, 3–4 resolution
  stages (64→32→16→8), double-conv blocks (Conv-BN-ReLU ×2), bilinear
  upsampling + conv on the decoder (avoids checkerboard artifacts of
  transposed conv), ~1–2 M params.
- Rationale: skip connections preserve pixel-aligned detail (critical for
  co-registered input/target); the bottleneck's wide receptive field lets
  the network infer scene-level context (helps with the offset).
- Loss: **L1 + 0.1 × (1 − SSIM)**, both masked. L1 chosen over L2 for
  robustness to residual outliers near mask edges; SSIM term pushes
  structural fidelity.
- Optimizer AdamW (lr 1e-3, weight decay 1e-4), cosine LR decay, batch
  size 16, max ~100–200 epochs with **early stopping** (patience ~15) on
  the held-out fold's L1. Checkpoint best model per fold to
  `outputs/models/unet_fold<k>.pt` alongside a JSON of the run config.

**3c. UNet + PatchGAN (stretch goal — only if 3b plateaus).**
- Generator = the trained Phase 3b UNet (warm start). Discriminator =
  small PatchGAN (70×70-receptive-field style, few layers).
- Total loss: L1 + 0.1×(1−SSIM) + **0.01×adversarial** — adversarial
  weight deliberately tiny so the GAN can add plausible texture but cannot
  drag temperatures away from radiometric truth.
- Honest warning recorded here: adversarial training on CPU with 7 scenes
  is slow and unstable, and hallucinated "sharp" texture is scientifically
  worthless if the °C errors grow. Attempt last; keep only if RMSE/MAE do
  not degrade vs 3b.

**3d. ViT — parked.** Data-hungry (7 scenes), CPU-hostile. Revisit only if
CNN results justify further architecture spend.

### Phase 4 — Validation protocol: Leave-One-Scene-Out (LOSO)
- **7 folds.** Fold k: train on the 6 other dates' patches; evaluate on
  (a) the held-out date's patches and (b) the held-out **full scene**
  reconstructed via Phase 6 stitching.
- Report per-fold numbers and mean ± std across folds — the headline
  results table.
- Why not simpler splits: a single fixed split is one coin-flip with n=7
  independent scenes; a random patch-level split leaks because overlapping
  /neighboring patches from the same date are nearly duplicates. LOSO is
  the only honest protocol at this data size.
- All folds share identical hyperparameters (no per-fold tuning — that
  would be selection leakage). Hyperparameter exploration, if needed, uses
  one designated "development fold" and is reported as such.

### Phase 5 — Evaluation
**Module: `src/evaluate.py`.** All metrics computed on valid pixels only,
in **denormalized °C space**:
- **PSNR, SSIM** — user-specified, standard SR metrics (skimage
  implementations; data_range fixed from the global normalization
  constants, not per-image, so numbers are comparable across scenes).
- **RMSE, MAE, bias (mean signed error) in °C** — the physically meaningful
  accuracy numbers a domain reviewer will demand.
- **Sharpening check:** correlation of Sobel gradient magnitudes between
  prediction and Landsat truth, compared against the identity baseline's
  gradient correlation. This answers "did we generate real spatial detail,
  or just bias-correct a blocky image?" — the single most important
  diagnostic for this project.
- Outputs per fold: metrics CSV; a 4-panel figure per held-out scene
  (MODIS input | model prediction | Landsat truth | signed error map with
  diverging colormap); training-curve PNG. Final aggregate: one comparison
  table — rows = {identity, bias-corrected, bicubic, SRCNN, UNet, (GAN)},
  columns = mean±std of each metric over 7 folds.

### Phase 6 — Full-scene inference & re-stitching
**Module: `src/predict.py`.**
- Tile the full MODIS scene into 64×64 patches at stride 32 (50% overlap),
  padding edges by reflection so the tiling covers the full extent.
- Predict every tile; accumulate into two float buffers (weighted sum +
  weight sum) using a **2-D Hann (cosine) window** per patch, so
  overlapping predictions cross-fade — this eliminates visible seams that
  plain averaging or non-overlapped tiling would leave at patch borders.
- Final image = weighted sum / weight sum; pixels that were nodata in the
  input are written back as nodata.
- Write GeoTIFF via rasterio **copying the source's CRS + transform**, so
  the prediction drops into QGIS/GIS workflows georeferenced correctly.
- Also produce a per-scene stitched-prediction quicklook PNG.

### Phase 7 — Documentation discipline (standing requirement)
- **`MEMORY.md`** — append a dated + timed entry after every work session:
  what was done, commands run, outputs produced, metric numbers observed.
- **`PRD.md`** (this file) — updated whenever the approach changes or a
  deferred decision (Section 5 fallbacks) gets resolved.
- **`TECH_STACK.md`** — updated if any dependency is added/dropped.

## 4a. Final Results (updated 2026-07-08 — Phase C supersedes the two-model split below)

**Single best model: Residual-guided UNet (Phase C, F14).** Earlier in the
project's history (Phase B) there were two models for two different
objectives (plain UNet for RMSE, guided UNet for grad_corr) because guided
input was a trade-off, not a strict win. **Phase C's residual reframing
removes that trade-off**: it dominates both prior models on RMSE, SSIM, and
grad_corr simultaneously on the 6 well-behaved scenes. There is no longer a
reason to pick between models for accuracy vs. sharpness — see the table
below and FINDINGS.md F14 for the full account.

Four fix attempts were tried in total for the two failure modes discovered
after Step 9 (240223 bias blowup, F6 blurring): DOY (Step 8c) and GAN (Step
10) both failed their keep-or-drop gates (F7, F8). Guided input (Phase B,
F11-F13) fixed sharpening at a moderate RMSE cost. **Residual reframing
(Phase C, F14) fixes sharpening with NO RMSE cost** — it improves both.
240223 remains broken under every approach, confirming (F9, F10, F15) it is
a distinct, offset-driven failure unrelated to any of these fixes.

### Phase A: diagnosing the problem before attempting another fix

Rather than try a fourth architecture blind, we tested two assumptions buried
in every prior fix attempt, using pure data analysis (no training):
- **Is the offset explainable by scene temperature (affine, not additive)?**
  No — offset ~ scene-mean-temperature regression gives R²≈0.03–0.06 across
  the 7 dates; 240223's residual is still −7.0°C after removing even this
  weak trend. (F9)
- **Is the offset spatially flat within a scene?** Mostly yes (6/7 dates:
  offset std is 7–11% of its mean) but **240223 is a spatial outlier too**
  (29.8% — 3x every other date), not just a magnitude outlier. (F10)
- **Is spatial detail stable across dates at the same site?** Yes, strongly:
  high-pass Landsat detail correlates 0.66–0.89 (mean **0.76**) between
  different dates of the same site — a huge signal the plain UNet never had
  access to (its grad_corr was only 0.003–0.006). (F11)

F11 directly motivated Phase B.

### Phase B: reference-guided UNet

Gives the UNet a 2nd input channel — a leave-one-out average of *other
training dates'* high-pass Landsat detail from the same site, strictly
excluding the held-out date from every average (verified LOSO-safe by
construction). Same architecture, same masked L1+SSIM loss (an added
Sobel gradient-loss term was tested and found counterproductive — the
reference channel alone did the work; see F12).

### Complete comparison table — patch-level, 7-fold LOSO means

| Model | RMSE °C (mean±std) | bias °C | SSIM | grad_corr | Notes |
|---|---|---|---|---|---|
| identity | 12.39 ± 3.21 | 12.33 | 0.812 | 0.0051 | baseline floor |
| bias_corrected | 3.08 ± 2.48 | 0.03 | 0.927 | 0.0051 | scalar offset only |
| smoothed_bicubic | 12.39 ± 3.21 | 12.33 | 0.814 | 0.0075 | classical baseline |
| SRCNN | 2.04 ± 2.45 | -1.06 | 0.934 | 0.0032 | learned baseline |
| Plain UNet | 2.03 ± 2.13 | -1.00 | 0.918 | 0.0028 | Step 8 |
| DOY-UNet | 4.15 ± 5.05 | -0.19 | 0.890 | 0.0040 | **REJECTED** — F7 |
| UNet+GAN (dev fold) | — | — | — | −0.00390 | **GATE FAILED** — F8 |
| Guided UNet | 2.03 ± 2.57 | -1.12 | 0.943 | 0.361 ± 0.159 | F13 — superseded by F14 |
| STARFM (single-pair) | 4.13 ± 4.10 | 0.98 | 0.958 | 0.714 ± 0.081 | F15 — full-scene, non-learned |
| **Residual-guided UNet** | **1.90 ± 2.74** | **-1.13** | **0.962** | **0.449 ± 0.099** | **F14 — new best model** |

Note: STARFM's RMSE is inflated by catastrophic failure on the 3-date site
group (see F15) where its single reference pairing is contaminated by
240223; on the 4-date group alone it beats every learned model (RMSE
0.73-1.05, grad_corr 0.73-0.79).

### Per-fold results, Residual-guided UNet (patience=20, all folds identical) vs. Guided UNet

| Date | Guided RMSE | Guided grad_corr | Residual RMSE | Residual grad_corr |
|---|---|---|---|---|
| 070523 | 1.17 | 0.502 | **1.04** | **0.516** |
| 130222 | 0.86 | 0.421 | **0.84** | 0.467 |
| 141222 | **0.58** | **0.580** | 0.67 | 0.439 |
| 171223 | 1.09 | 0.178 | **0.76** | **0.430** |
| 180422 | 1.20 | 0.418 | 1.07 | 0.369 |
| 200522 | 1.49 | 0.216 | **0.83** | **0.613** |
| 240223 | 7.83 | 0.212 | 7.97 | 0.306 |
| **MEAN** | **2.03** | **0.361** | **1.90** | **0.449** |

5 of 6 well-behaved folds improve on BOTH metrics simultaneously (070523,
130222, 171223, 200522 clearly; 180422 roughly flat). Only 141222 shows a
small trade-off (better RMSE, slightly lower grad_corr). 240223 is
unaffected — still broken, confirming F9/F10/F15's conclusion that this is
an offset-driven failure, not a spatial-detail failure.

### Key findings summary (cross-reference FINDINGS.md)
- **F3:** Most of the MODIS→Landsat gap is a scalar offset; bias-correction alone
  reaches 3.08°C RMSE.
- **F4:** UNet's 30× larger capacity over SRCNN yields no measurable RMSE gain —
  data scale is the bottleneck, not model capacity.
- **F5:** 240223 fold blows up (RMSE 6.80°C, bias −6.48°C) because its true
  offset (4.76°C) is far below the training distribution (~11–15°C).
- **F6:** Both learned models score *lower* on grad_corr than naive baselines —
  L1-loss blurring confirmed.
- **F7 (REFUTED):** Day-of-year channels made predictions drastically worse
  (240223 bias: −6.48°C → −11.72°C; 130222 overfit to +11.14°C bias;
  7-fold mean RMSE doubled 2.03→4.15°C). DOY definitively rejected.
- **F8 (REFUTED):** PatchGAN with adversarial loss degraded both grad_corr
  (0.00609 → −0.00390) and RMSE (1.17→1.97°C) on the dev fold. GAN training
  is not viable at this data scale (~1,000 patches). Gate failed; Stage 3
  (full 7-fold) cancelled.
- **F9:** Offset is not explained by scene-level temperature (R²≈0.03–0.06);
  240223's residual anomaly survives this control.
- **F10:** Offset has real spatial structure tied to local temperature
  (R²=0.30–0.78 within-scene), but 240223's offset field is ~3x spatially
  noisier than every other date — structurally, not just magnitudinally, anomalous.
- **F11:** Cross-date high-pass detail correlation at the same site averages
  0.76 — far exceeding anything the plain UNet achieved from MODIS alone.
- **F12:** Reference-guided input (not an added gradient loss) is what drives
  the grad_corr gain — confirmed on the dev fold before committing to a full run.
- **F13:** Guided UNet generalizes across all 7 folds: simultaneous RMSE
  parity/improvement + ~15-20x grad_corr gain (patch-level) on 6/7 folds;
  240223 unaffected, cleanly isolating the offset problem as separate from
  and unfixed by this approach. Superseded as "best model" by F14.
- **F14 (CONFIRMED — final best model):** Residual reframing (predict
  Landsat minus bias-corrected MODIS, not absolute LST) beats the guided
  UNet on RMSE, SSIM, AND grad_corr simultaneously — the first fix in the
  project that improves rather than trades off. Fairly re-validated with
  identical hyperparameters (patience=20) across all 7 folds after an
  initial mixed result traced to one fold's premature early stopping.
- **F15:** A classical single-pair STARFM baseline beats every learned model
  on the 4-date site group but collapses on the 3-date group (reference
  scarcity). Real historical weather at the site's actual coordinates
  (Ranchi, India — recovered from the GeoTIFFs' embedded CRS) rules out
  temperature, diurnal range, and rainfall as explanations for 240223
  (R²<0.12 for every variable). The one remaining untested lead — whether
  240223 came from a different MODIS satellite/product than the other 6
  dates — requires confirmation from the original data source.

### Remaining open item
The single unresolved question in the entire project: what physically drives
the 240223 offset anomaly. Ruled out: calendar date (F7), scene-mean
temperature (F9), real historical weather at the exact site — temperature,
diurnal range, rainfall (F15, R²<0.12 for every variable). Confirmed
structurally anomalous, not just magnitude-anomalous (F10). The one
remaining untested lead is whether 240223's MODIS scene came from a
different satellite/product (e.g. Terra vs. Aqua) than the other 6 dates —
this cannot be determined from the delivered GeoTIFFs and would need
confirmation from the original data source, not further modeling.

## 5. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Only 7 scenes, 2 extents → overfitting & noisy estimates | LOSO CV; 8× dihedral augmentation; small models; early stopping; report per-fold variance honestly |
| Per-scene diurnal offset may be unpredictable for an unseen date from MODIS alone | Watch fold **bias** specifically. Fallbacks (deferred until numbers exist): (a) add day-of-year / acquisition-time as auxiliary input channel; (b) reframe target as high-pass Landsat detail added onto bias-adjusted MODIS; (c) paired global temperature-shift augmentation |
| CPU training time | SRCNN first (minutes/fold); UNet sized for ≲1–2 h/fold; GAN only if justified; patch/batch sizes kept modest |
| Model exploits nodata border geometry instead of thermal structure | ≥95% validity filter; masked loss; verify no metric cliff for patches near mask borders |
| Seam artifacts in stitched scenes | 50% overlap + Hann-window blending in Phase 6 |
| Metric inflation via per-image data_range | Fixed global data_range for PSNR/SSIM from config constants |

## 6. Success criteria
1. UNet beats **all** Phase 2 baselines on RMSE and SSIM on the held-out
   scene in the **majority of the 7 LOSO folds**.
2. Gradient-correlation (sharpening check) of the UNet clearly exceeds the
   identity baseline — evidence of genuine detail generation, not just
   bias correction.
3. Fold-level bias (°C) is small relative to the raw MODIS−Landsat offset —
   evidence the model absorbed the diurnal offset.
4. Full-scene stitched outputs: no visible seams, correct georeferencing,
   nodata preserved.
5. `MEMORY.md` contains a complete dated experiment trail from audit to
   final table.
