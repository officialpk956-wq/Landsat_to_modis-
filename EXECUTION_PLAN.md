# EXECUTION PLAN — Step-by-Step, MODIS→Landsat LST Super-Resolution

**Last updated:** 2026-07-05
**Companions:** `PRD.md` (approach & rationale), `TECH_STACK.md` (tools), `MEMORY.md` (log)

This is the operational document: the exact sequence of steps, what each
step produces, and the gate that must pass before moving to the next step.
Nothing in a later step starts until the earlier gate is green.

---

## STEP 0 — Environment setup

### 0.1 Create the virtual environment
- From `I:\1 band landsat modis\Main`, create `.venv` using the Python 3.11
  interpreter at `C:\Users\BIT\AppData\Local\Programs\Python\Python311\python.exe`
  (NOT 3.14 — wheel availability).
- Activate and upgrade pip.

### 0.2 Install dependencies (in this order)
1. `numpy scipy pandas tifffile matplotlib scikit-image scikit-learn tqdm`
2. `rasterio` — if the wheel install fails on Windows, do NOT fight it;
   fall back to tifffile for reading and defer GeoTIFF-writing concerns to
   Step 6 (where we can copy georeferencing tags manually with tifffile,
   or revisit rasterio then).
3. `torch` from the CPU wheel index
   (`--index-url https://download.pytorch.org/whl/cpu`).

### 0.3 Verify and freeze
- Run a one-liner importing every package; confirm torch does a small
  matmul and reports `cpu` device.
- `pip freeze > requirements.txt` (overwrites the current unpinned file).

**GATE 0:** every import succeeds; requirements.txt pinned.
**MEMORY.md entry:** package versions installed, any install problems hit.

---

## STEP 1 — Configuration module

### 1.1 `src/config.py` — every constant in one place, nothing hardcoded elsewhere
- Paths: `DATA_DIR`, `LANDSAT_DIR`, `MODIS_DIR`, `OUTPUT_DIR`, `MODELS_DIR`,
  `COMPARISONS_DIR`.
- Data constants: `NODATA_THRESHOLD = -1e30` (anything below → invalid;
  safer than equality-testing the float32 sentinel), expected pixel size
  30 m.
- Scene list: the 7 date codes, each mapped to its expected shape — the
  audit asserts against this so a silently added/changed file can't creep in.
- Normalization: `T_MIN = -10.0`, `T_MAX = 60.0` (°C → [0,1] affine map);
  helper functions `normalize(x)` / `denormalize(x)` defined here so every
  module uses the identical transform. These two constants are the single
  source of truth for PSNR/SSIM data_range too.
- Patch constants: `PATCH = 64`, `STRIDE_TRAIN = 32`, `VALID_FRAC_MIN = 0.95`.
- Training constants: `BATCH = 16`, `LR = 1e-3`, `WEIGHT_DECAY = 1e-4`,
  `MAX_EPOCHS = 200`, `PATIENCE = 15`, `SEED = 42`.
- `set_seed()` helper seeding random/numpy/torch.

**GATE 1:** config imports cleanly; normalize(denormalize(x)) round-trips.

---

## STEP 2 — Data audit (formalizing what we checked by hand)

### 2.1 `src/data_io.py` — the only place that touches files
- `load_scene(sensor, date) -> (array float32, mask bool, meta)`:
  reads the tif, converts sentinel → NaN, returns validity mask and
  whatever georeferencing metadata the reader exposes. Written against a
  thin interface so the tifffile/rasterio choice is swapped in ONE file.
- `list_pairs() -> [date codes]` by intersecting the two folders; raises
  on any unpaired or unexpected file.

### 2.2 `src/data_audit.py` — run once, keep forever
For every pair, in order:
1. **Shape assert:** Landsat.shape == MODIS.shape == expected shape from
   config.
2. **Grid assert:** pixel size 30 m both; same geotransform origin (as far
   as metadata allows).
3. **Mask assert:** `landsat_mask == modis_mask` everywhere (np.array_equal).
   If this EVER fails for a pair we stop and investigate — the whole
   patch-pairing design rests on it.
4. **Stats:** per sensor min/max/mean/std over valid pixels, valid %.
5. **Offset:** mean, median, std of (MODIS − Landsat) on valid pixels.
   Also a 2×2 block-mean map of the offset to see if it's spatially flat
   or structured — this directly informs the Risk-#2 fallback decision
   later.
6. **Blockiness:** median run-length of consecutive equal values along
   rows of MODIS (expect ~25 px); recorded per scene.
7. **Outputs:**
   - `outputs/comparisons/audit_summary.csv` — one row per scene/sensor
     with all stats, plus one row per pair with offset stats.
   - `outputs/comparisons/quicklook_<date>.png` — 3 panels: MODIS,
     Landsat (shared color scale), difference map (diverging scale).

**GATE 2:** all asserts pass on all 7 pairs; CSV + 7 PNGs exist; the CSV
offset numbers roughly match the manual audit (e.g. 130222 ≈ +13 °C).
**MEMORY.md entry:** the full offset table pasted in, any surprises.

---

## STEP 3 — Dataset & patch pipeline

### 3.1 `src/dataset.py` — patch index construction
- `build_index(dates) -> list[(date, row, col)]`:
  for each scene, slide a PATCH×PATCH window at STRIDE_TRAIN; keep the
  position iff valid fraction ≥ VALID_FRAC_MIN. Pure function of the masks
  — deterministic, no randomness.
- Print/persist the per-scene kept-patch counts (goes into MEMORY.md; we
  predicted ~1,500–2,500 total — verify).

### 3.2 Sample construction
- `get_sample(date, row, col, augment: bool)`:
  1. Slice MODIS patch, Landsat patch, mask patch (all 64×64).
  2. Fill NaNs (≤5% of pixels by construction) with the patch valid-mean.
  3. Normalize both with config's global transform.
  4. If augment: draw one of the 8 dihedral transforms, apply identically
     to all three arrays.
  5. Return tensors: input [1,64,64], target [1,64,64], mask [1,64,64].

### 3.3 PyTorch plumbing
- `PatchDataset(dates, augment)` wrapping the index;
  `make_loaders(heldout_date)` returning
  (train_loader over 6 dates w/ augment+shuffle, val_loader over the
  held-out date w/o augment, deterministic order).

### 3.4 Visual verification (mandatory, not optional)
- Small script or notebook: draw 8 random samples, plot input|target|mask
  triplets, save to `outputs/comparisons/patch_check.png`.
- Eyeball checklist: MODIS patch blocky, Landsat patch sharp, SAME
  geographic content in both (alignment survived slicing), masks sensible,
  augmented pairs transformed identically (pick one sample, show all 8
  variants).

**GATE 3:** patch counts in expected range; patch_check.png passes the
eyeball checklist. Misaligned pairs here = stop everything.

---

## STEP 4 — Metrics module (BEFORE any model — baselines and models must share it)

### 4.1 `src/metrics.py`
- All functions take (pred, target, mask) in NORMALIZED space, internally
  denormalize, compute in °C:
  - `rmse`, `mae`, `bias` — masked, straightforward.
  - `psnr` — with data_range = T_MAX − T_MIN from config (fixed globally,
    never per-image).
  - `ssim` — skimage, same fixed data_range; computed on the full patch
    but reported only when mask coverage ≥95% (which our filter
    guarantees).
  - `grad_corr` — Pearson correlation of Sobel gradient magnitudes of
    pred vs target over valid interior pixels. THE sharpening diagnostic.
- One `evaluate_pairs(pred_batch, target_batch, mask_batch) -> dict` used
  identically by baselines, training validation, and final evaluation.

**GATE 4:** unit sanity checks — metrics(target, target) give RMSE 0 /
SSIM 1 / grad_corr 1; metrics on pure noise give appropriately bad values.

---

## STEP 5 — Non-ML baselines

### 5.1 `src/baselines.py`
Three functions, each mapping a MODIS patch → prediction patch:
1. `identity(x)` — returns x.
2. `bias_corrected(x, train_dates)` — x minus the mean offset computed
   ONLY from the training dates of the current fold (function takes the
   fold's training-date list; never sees the held-out date).
3. `smoothed_bicubic(x)` — Gaussian blur (σ ≈ block_size/4) then bicubic
   re-interpolation; the classic non-learned "de-block" reference.

### 5.2 Baseline evaluation run
- For each of the 7 LOSO folds: run all 3 baselines over the held-out
  date's validation patches, score with `evaluate_pairs`, save
  `outputs/comparisons/baselines_fold<k>.csv` and an aggregate
  `baselines_summary.csv` (mean ± std over folds per metric per baseline).

**GATE 5:** summary CSV exists; numbers are sane (identity RMSE should be
big — of order the offset, e.g. ~13 °C-ish for offset-heavy folds;
bias-corrected RMSE much smaller; bicubic ≈ bias-corrected or slightly
better on structure metrics). These numbers are the floor every model must
beat.
**MEMORY.md entry:** the baseline table.

---

## STEP 6 — Training infrastructure (model-agnostic)

### 6.1 `src/train.py` — one training driver reused by every architecture
- `train_fold(model_name, heldout_date)`:
  1. `set_seed`, build loaders.
  2. Instantiate model by name (registry in `src/models/__init__.py`).
  3. Loss = masked L1 + 0.1×(1 − SSIM) (SSIM term via a small
     differentiable implementation; if that's noisy on CPU, start with
     pure masked L1 and add the SSIM term as experiment #2 — decision
     recorded in MEMORY.md either way).
  4. AdamW, cosine schedule, early stopping on val masked-L1 (patience
     from config).
  5. Per epoch: log train loss, val loss, val RMSE/SSIM to a CSV row;
     save best checkpoint `outputs/models/<model>_fold<date>.pt` + JSON
     config snapshot (all hyperparams + git-less content hash of config.py).
- `train_all_folds(model_name)`: loops the 7 folds sequentially, writes
  the per-fold metrics CSV and a final aggregate row.
- Runtime guard: after fold 1, extrapolate total time; if a UNet fold
  exceeds ~2 h on this CPU, shrink (width 32→16 or stages 4→3) BEFORE
  burning 14 h — record the decision.

### 6.2 Training-curve plots
- `outputs/comparisons/curves_<model>_fold<date>.png` from the CSV logs.

**GATE 6:** driver runs end-to-end on a tiny smoke test (1 fold, 2 epochs,
subset of patches) without NaNs/errors before any real run.

---

## STEP 7 — Model 1: SRCNN (plumbing-proof + first learned numbers)

### 7.1 `src/models/srcnn.py`
- Conv(1→64, 9×9, pad 4) → ReLU → Conv(64→32, 5×5, pad 2) → ReLU →
  Conv(32→1, 5×5, pad 2). ~57k params.

### 7.2 Runs
- Smoke test (Gate 6 procedure) → then full `train_all_folds('srcnn')`.
- Expected: minutes per fold. Compare against baselines table.

**GATE 7:** SRCNN beats identity everywhere and beats/matches
bias-corrected on most folds. If SRCNN can't beat bias-corrected at all,
STOP and debug (normalization? masking? offset unlearnable? → this is the
early tripwire for Risk #2) before investing in UNet runs.
**MEMORY.md entry:** SRCNN fold table + verdict.

---

## STEP 8 — Model 2: Small UNet (the main event)

### 8.1 `src/models/unet.py`
- Encoder: 3 stages, widths 32/64/128, each = double-conv(Conv3×3-BN-ReLU
  ×2) then maxpool. Bottleneck double-conv at width 256 (8×8 spatial).
- Decoder: bilinear upsample → concat skip → double-conv, mirroring
  widths. Head: Conv(32→1, 1×1). ~1.9 M params. (If runtime guard trips:
  widths 16/32/64, bottleneck 128, ~500k params.)

### 8.2 Runs, in order
1. Smoke test.
2. ONE development fold (designate 200522 — mid-size scene, mid-range
   offset) to tune only: learning rate (try 1e-3 vs 3e-4) and whether the
   SSIM loss term helps. Max ~4 development runs. Everything else stays
   at config defaults. Log every dev run in MEMORY.md.
3. Freeze hyperparameters → `train_all_folds('unet')` with the frozen
   config, no further tuning.

### 8.3 Analysis (this is where conclusions get made)
- Build the master comparison table: identity / bias-corrected / bicubic /
  SRCNN / UNet × RMSE, MAE, bias, PSNR, SSIM, grad_corr (mean ± std over
  7 folds) → `outputs/comparisons/master_table.csv`.
- Per-fold bias inspection: is |bias| small on every held-out fold, or do
  some dates blow up? This decides Risk-#2:
  - If bias is fine → proceed to Step 9/10.
  - If 1–2 folds blow up → try fallback (a): day-of-year as a second
    input channel (cheap change: input becomes 2×64×64 with a constant
    DOY plane, normalized); re-run all folds; compare.
  - If most folds blow up → fallback (b): retarget the network to predict
    the Landsat high-pass residual on top of train-mean-bias-corrected
    MODIS; re-run. (b) sacrifices offset prediction but rescues detail
    generation — an honest reframing, documented if taken.
- Per-scene 4-panel figures (input | prediction | truth | signed error).

**GATE 8:** UNet beats all baselines and SRCNN on RMSE and SSIM in ≥4 of 7
folds AND grad_corr clearly exceeds identity's. If yes → Step 9. If detail
is there but offset isn't → run the fallback branch first.
**MEMORY.md entry:** master table, fallback decision + evidence.

---

## STEP 9 — Full-scene inference & re-stitching

### 9.1 `src/predict.py`
- `predict_scene(model_ckpt, date)`:
  1. Load full MODIS scene, normalize, reflection-pad to a multiple of
     stride.
  2. Tile 64×64 @ stride 32; batch tiles (e.g. 64/batch) through the model.
  3. Accumulate predictions × 2-D Hann window into a sum buffer, window
     into a weight buffer; final = sum/weight; crop padding.
  4. Denormalize; re-impose nodata where the input was nodata.
  5. Write GeoTIFF preserving CRS/transform (rasterio path) or copy the
     source's GeoTIFF tags (tifffile fallback path);
     plus quicklook PNG: input | stitched prediction | truth | error map.
- Always predict a date with that date's HELD-OUT-fold checkpoint —
  never with a model that trained on it (function asserts this by
  matching checkpoint name to date).

### 9.2 Full-scene metrics
- Score stitched scenes with the same metrics module; append a
  "full-scene" section to the master table (patch metrics and scene
  metrics can differ — seams/edges show up here if anywhere).

**GATE 9:** zero visible seams on quicklooks (flip through all 7); scene
metrics within family of the patch metrics; GeoTIFF opens correctly in a
GIS with right location.

---

## RESULTS CHECKPOINT (2026-07-05) — decisions made, plan updated below

Steps 0-9 completed. Master table: SRCNN RMSE 2.04±2.45°C, UNet RMSE
2.03±2.13°C, both far ahead of baselines (identity 12.39°C,
bias_corrected 3.08°C). Two problems surfaced (full detail + numbers in
PRD.md section 4a):

1. **240223 bias blowup**: full-scene RMSE 6.80°C (bias -6.48°C) vs
   1.2-2.4°C on the other 6 dates, because 240223's true offset (4.76°C)
   is far below the training scenes' typical offset (~11-15°C). This is
   Risk-table row 2. Decision: run **Step 8c** (day-of-year channel).
2. **grad_corr for SRCNN/UNet is LOWER than identity/bicubic baselines**
   (0.0028-0.0032 vs 0.0051-0.0075) — Success Criterion #2 currently
   fails; models are bias-correcting/smoothing, not generating genuine
   spatial detail (classic pure-L1-loss blurring). Decision: promote
   **Step 10** (UNet+GAN) from stretch-goal to the confirmed next step.

Both were pre-planned fallbacks (PRD.md risk table), not surprises.

## FINAL CHECKPOINT (2026-07-05) — Steps 8c and 10 complete; all experiments concluded

**Step 8c verdict: GATE FAILED — DOY definitively rejected (→ F7)**
Adding sin/cos day-of-year channels as a 3-channel input made predictions
drastically worse. 240223 bias went from −6.48°C to −11.72°C (worse, not
better). 130222 catastrophically overfit from −0.06°C bias to +11.14°C.
7-fold mean RMSE doubled: 2.03°C → 4.15°C. Root cause: with only 6
training scenes per fold, the date channels act as a near-unique identifier,
letting the network memorize offsets rather than learn a generalizable rule.
The calendar-adjacency evidence (130222 Feb 13 and 141222 Feb 14 have normal
~13°C offsets while 240223 Feb 24 has 4.76°C) independently confirms the
offset cannot be calendar-driven. DOY-UNet discarded; plain UNet remains best.

**Step 10 verdict: GATE FAILED — GAN not viable at this data scale (→ F8)**
Dev fold (200522) PatchGAN warm-started from plain UNet weights. After 40
epochs: grad_corr inverted from +0.00609 to −0.00390; RMSE worsened from
1.17°C to 1.97°C (+68%); discriminator showed repeated collapse warnings.
Both gates fail (RMSE degraded by far more than 10%; grad_corr went negative).
Root cause: ~1,000 training patches is insufficient for stable adversarial
training — the discriminator trivially overfits to the small variety of real
textures, then overpowers the generator. Stage 3 (full 7-fold) cancelled.
Plain UNet remains the undisputed final best model.

**Final model (at this checkpoint):** Plain UNet from Step 8. Checkpoints in `outputs/models/unet_fold<date>.pt`.

---

## STEP 12 — Phase A: Data diagnostics (no training) — reconsidering the problem before a 4th fix attempt

After Steps 8c and 10 both failed, rather than try a 4th model blind, ran
`src/phaseA_diagnostics.py` — pure data analysis testing two assumptions
silently baked into every prior fix attempt, plus closing the one remaining
open question (variance undershoot):

- **A1 (affine offset test):** regressed per-scene MODIS-Landsat offset
  against scene-mean temperature across all 7 dates. R²≈0.03-0.06 — no
  relationship. 240223's residual after this control: still -7.0°C.
- **A2 (spatial structure of offset):** offset correlates with local Landsat
  temperature within a scene (R²=0.30-0.78, physically sensible), but
  240223's offset field is ~3x spatially noisier (29.8% vs 7-11% std/mean)
  than every other date.
- **A3 (cross-date detail stability):** high-pass Landsat detail correlates
  0.66-0.89 (mean 0.76) between different dates of the SAME site — a huge
  signal the plain UNet never used.
- **A4 (variance undershoot, closes the last open question):** plain UNet's
  pred/target std ratio averages 1.08 (not <1) but ranges 0.65-1.57 per
  date — failure mode is spatial misalignment, not amplitude suppression.

**GATE 12:** all 4 sub-analyses completed; outputs in
`outputs/comparisons/phaseA_*.csv` + `phaseA_summary.png`.
**FINDINGS.md entries:** F9, F10, F11, F12(motivation)/A4.

---

## STEP 13 — Phase B: Reference-guided UNet — new best model for sharpening

Directly motivated by A3/F11: gives the UNet a 2nd input channel — a
leave-one-out average of OTHER training dates' high-pass Landsat detail from
the same site (site groups by scene shape: 3 dates at 728×1427, 4 dates at
716×562), strictly excluding both the current date and the globally held-out
date from every reference average (verified LOSO-safe by construction — no
fold ever sees the held-out scene's true pixels, directly or indirectly).

**Tuning (dev fold 200522):** tested gradient-loss weight λ ∈ {0.05, 0.0}.
λ=0.0 (guided input only, standard L1+SSIM loss, no extra gradient term) won
clearly — matched λ=0.05's grad_corr (0.216 vs 0.233) at far less RMSE cost
(+26% vs +67% vs plain UNet). The gradient-loss term was found
counterproductive; the reference channel alone drives the improvement (F12).

**Full 7-fold LOSO run** (`src/phaseB_guided_unet.py`, λ=0.0, lr=1e-3, SSIM
weight 0.1, max 30 epochs, patience 8), then full-scene stitching
(`src/predict_guided.py`, identical Hann-window procedure to Step 9):

- Patch-level 7-fold mean: RMSE 2.03±2.57°C (plain: 2.03±2.13°C — parity),
  SSIM 0.943 (plain: 0.918), **grad_corr 0.361±0.159** (plain: 0.0028 — ~129x).
- Excluding 240223: guided mean RMSE ≈1.06°C at patch level — simultaneously
  MORE accurate and dramatically sharper than plain UNet on 6/7 folds.
- Full-scene: guided mean RMSE 2.81°C vs plain 2.45°C (+15% cost, driven by
  240223); excluding 240223, guided 1.99°C vs plain 1.73°C (+15%) for a
  ~10.5x grad_corr gain (0.243 vs 0.023) — a real, quantified trade-off.
- **240223: NOT fixed** — guided RMSE 7.83°C (patch) / 7.74°C (full-scene),
  both slightly worse than plain UNet. Confirms the offset failure (F5) is
  mechanistically independent of the sharpening fix, exactly as F9/F10 predicted.

**GATE 13:** guided UNet clears the project's original Success Criterion #2
(grad_corr clearly exceeding identity baseline) for the first time in the
project, on every well-behaved scene, without needing GAN instability (F8)
or catastrophic DOY overfitting (F7). Adopted as the project's final model
FOR THE SHARPENING OBJECTIVE, reported alongside (not replacing) the plain
UNet, which remains marginally better on raw full-scene RMSE.
**FINDINGS.md entry:** F13.
**Checkpoints:** `outputs/models/unet_guided_fold<date>.pt`.
**Outputs:** `outputs/comparisons/unet_guided_all_folds_summary.csv`,
`outputs/comparisons/fullscene_metrics_guided.csv`,
`outputs/comparisons/stitched_guided_<date>.tif/png`.

---

## FINAL STATE (2026-07-07) — project experiments concluded

**Two final models, for two different objectives:**
1. **Plain UNet (Step 8)** — best raw RMSE on the 6 well-behaved dates.
2. **Guided UNet (Step 13)** — best spatial-sharpening fidelity (the
   project's originally stated scientific goal), at a real but quantified
   RMSE cost on those same 6 dates. Recommended when genuine 30m spatial
   detail matters more than raw pixel accuracy.

**One remaining open question (not a deliverable gap — a documented
direction for future work):** what physically drives the 240223 offset
anomaly. Ruled out: calendar date (F7), scene-mean temperature (F9).
Confirmed structurally (not just magnitudinally) anomalous (F10). Answering
this would require external data (actual acquisition timestamps, weather/
reanalysis) outside the current dataset's scope.

**Remaining:** Step 11 (wrap-up) — README already rewritten with correct task
framing and results tables; this final checkpoint is the last MEMORY.md/
PRD.md/EXECUTION_PLAN.md/FINDINGS.md synchronization.

---

## STEP 8c — Day-of-year auxiliary channel (fallback for the 240223 bias blowup)

### 8c.1 Rationale and honest caveat
Per PRD.md Risk-table row 2, fallback (a). **Important caveat to keep in
mind while executing this step:** 130222 (Feb 13) and 141222 (Feb 14) are
calendar-adjacent to 240223 (Feb 24) but have NORMAL ~13°C offsets — so
day-of-year alone may not actually carry the signal that explains why
240223 is anomalous (more likely driver: weather/cloud conditions or the
specific day's actual overpass-time gap, neither recoverable from the
calendar date alone). This step must be run and reported on honestly — if
240223's bias doesn't improve, that is a valid and important finding
(it would mean the offset anomaly is NOT date-predictable, pointing
instead toward fallback (b), high-pass residual reframing, as the next
thing to try), not a reason to fudge the writeup.

### 8c.2 Implementation
- `src/dataset.py`: extend `get_sample` to optionally return a 2-channel
  input: channel 0 = the existing normalized MODIS patch; channel 1 = a
  constant-valued plane holding a cyclic day-of-year encoding. Use
  `sin(2π·doy/365)` for one channel... **actually use TWO extra constant
  channels** (sin and cos of day-of-year) rather than one, since a single
  raw or single-sinusoid DOY value is discontinuous/ambiguous around the
  year boundary and across the two encodings a network can recover the
  true angle unambiguously. So total input becomes 3 channels: MODIS,
  sin(doy), cos(doy).
- `src/models/unet.py`: add a constructor parameter for input channel
  count (default 1, set to 3 for this run) — first layer's Conv2d in
  channels changes accordingly; rest of the architecture unchanged.
- `src/train.py`: add a flag to select 1-channel vs 3-channel input mode
  so both remain runnable/comparable.
- Re-run `train_all_folds("unet")` with the SAME frozen hyperparameters
  as the original Step 8 run (this is a controlled comparison — only the
  input channels change) across all 7 LOSO folds.

### 8c.3 Analysis — this is a comparison, not a replacement
- Build `outputs/comparisons/unet_doy_vs_plain.csv`: per fold, per metric,
  plain-UNet (Step 8) vs DOY-UNet (this step) side by side, with special
  attention to the 240223 row's bias and RMSE.
- Explicit verdict required: did 240223's bias meaningfully shrink (e.g.
  from -6.48°C toward something comparable to the other folds' bias
  range)? Did any other fold get WORSE (the day-of-year channel could
  cause overfitting to date rather than genuine physical signal, given
  only 6 training dates per fold)?
- **GATE 8c:** if 240223 improves without meaningfully degrading the other
  6 folds → adopt DOY-UNet as the new "best UNet" and use it in Step 9
  (re-run stitching) and Step 10. If 240223 does NOT improve → report
  this plainly, keep the plain UNet as current-best, and flag fallback
  (b) (high-pass residual reframing) as the next thing to discuss before
  further model work.
- **MEMORY.md entry:** the comparison table and the explicit verdict.

---

## STEP 10 — UNet + PatchGAN (promoted from stretch goal — targets the grad_corr/sharpening gap)

### 10.1 `src/models/gan.py`
- Generator = the current best UNet (plain, or DOY-UNet if Step 8c
  adopted it) — load its trained weights as the warm start, don't train
  from scratch.
- Discriminator: small PatchGAN — 4 conv layers, base width 32, stride-2
  downsampling, no pooling, ending in a 1-channel real/fake map (patch-level
  discriminator, not a single scalar) — operates on (input, prediction)
  or (input, target) pairs concatenated on the channel dim (pix2pix-style
  conditional discriminator), so it judges "is this a plausible Landsat
  patch GIVEN this MODIS patch," not just "is this a plausible Landsat
  patch in isolation."
- Losses: generator loss = L1 + 0.1×(1−SSIM) + **0.01×adversarial**
  (hinge or vanilla BCE, hinge preferred for stability); discriminator
  loss = standard hinge/BCE on real (target) vs fake (prediction) pairs.
  The 0.01 weight is deliberately small: this project cares about
  radiometric accuracy in °C far more than perceptual realism, so the GAN
  is only allowed to add plausible texture, never to pull predictions
  away from correct temperatures.
- Training loop: alternate generator/discriminator updates each batch (or
  discriminator every step, generator every step — standard pix2pix
  alternation, not the trickier WGAN-GP schedule, to keep this simple on
  CPU); separate optimizers (Adam, lr ~2e-4, betas 0.5/0.999 — standard
  GAN defaults) for G and D.

### 10.2 Staged run (do NOT jump straight to all 7 folds)
1. **Dev fold first** (reuse 200522 for consistency with Step 8a): train
   for a modest number of epochs, watch for the classic GAN failure signs
   (discriminator loss collapsing to ~0, generator loss exploding,
   checkerboard/artifact textures in output patches). Save intermediate
   sample grids every N epochs to visually track whether real detail is
   emerging or just noise/artifacts.
2. Compare the dev fold's RMSE/MAE/bias/SSIM/grad_corr against the plain
   UNet's dev-fold numbers (from Step 8a). **Keep-or-drop rule (hard
   requirement, not a suggestion):** proceed to the full 7-fold run ONLY
   if RMSE and MAE do not meaningfully worsen vs the plain UNet AND
   grad_corr improves. If RMSE/MAE degrade, or grad_corr doesn't budge,
   STOP here, record it as a legitimate negative result in MEMORY.md and
   PRD.md, and do not spend the CPU time on all 7 folds.
3. If the dev fold passes the keep-or-drop rule: run all 7 LOSO folds,
   same masked-loss/early-stopping infrastructure as Step 8, GAN-specific
   losses as above.

### 10.3 Analysis
- Extend `master_table.csv` with a `unet_gan` row.
- Specifically report grad_corr for unet_gan vs plain UNet vs baselines —
  this is the metric this whole step exists to move.
- Re-run Step 9's stitching + full-scene metrics using the GAN generator
  if it was adopted, producing a second set of stitched outputs
  (`stitched_gan_<date>.tif`) alongside the originals so both can be
  compared visually and numerically.

**GATE 10:** either (a) unet_gan clearly improves grad_corr without
degrading RMSE/MAE — adopt it as the final model; or (b) it doesn't clear
the keep-or-drop rule and is documented as a negative result — plain UNet
(or DOY-UNet) remains the final model. Either outcome is an acceptable,
reportable conclusion to this step.
**MEMORY.md entry:** dev-fold verdict, and (if run) full 7-fold table +
final grad_corr comparison.

### 10.4 ViT — remains parked; not attempted this round.

---

## STEP 11 — Wrap-up & reporting
- Rewrite `README.md`: corrected framing, final results table, how to
  reproduce (env → audit → train → predict commands).
- Final MEMORY.md entry: end-to-end summary with all key numbers.
- `outputs/` holds: audit CSV, quicklooks, patch check, baseline CSVs,
  training curves, master table, per-scene figures, 7 stitched GeoTIFFs,
  checkpoints.

---

## Order-of-work summary (dependency chain)

```
0 env → 1 config → 2 audit → 3 dataset(+visual check) → 4 metrics
  → 5 baselines → 6 train-driver(smoke) → 7 SRCNN (tripwire)
  → 8 UNet (dev fold → frozen 7-fold → analysis → fallback branch if needed)
  → 9 stitching + full-scene eval → 10 GAN (optional) → 11 wrap-up
```

Standing rules across ALL steps:
1. Every step ends with a MEMORY.md entry (date, time, what ran, outputs,
   numbers).
2. Any approach change lands in PRD.md; any dependency change in
   TECH_STACK.md.
3. No metric is ever computed two different ways — everything goes through
   `src/metrics.py`.
4. No model ever sees its held-out date, including through tuning,
   normalization statistics, or bias constants.
5. Seeds fixed; every checkpoint saved with its config snapshot.
6. **This is a research project — genuine discoveries get logged in
   `FINDINGS.md`, not just `MEMORY.md`.** A "discovery" is anything that
   confirms or refutes a hypothesis, surprises expectations, or changes
   what we believe about the data/model/approach (e.g.: a metric behaving
   unexpectedly, a model generalizing poorly for an identifiable reason,
   an architecture choice mattering or not mattering). Routine progress
   ("ran the script, it worked, here's the CSV") stays in MEMORY.md only.
   Use FINDINGS.md's template (Hypothesis/Method/Evidence/Interpretation/
   Implication/Status) and never renumber or delete a finding — if a
   later result overturns one, add a new numbered finding and mark the
   old one "Superseded by F<n>".
```
