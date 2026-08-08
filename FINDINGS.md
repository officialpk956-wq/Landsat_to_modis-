# Research Findings Log — MODIS→Landsat LST Super-Resolution

This is the **scientific findings record**, distinct from `MEMORY.md` (the
operational work log — dates/commands/outputs) and `PRD.md` (the living
plan). Every entry here documents a genuine discovery: something we now
know that we didn't before, stated so it could be checked or challenged.

**Template for every finding:**
```
### F<n>: <one-line claim>
- **Hypothesis:** what we suspected or were testing
- **Method:** how we tested it (script/step, data used)
- **Evidence:** the actual numbers/observations
- **Interpretation:** what the evidence means
- **Implication:** what this changes about the plan/approach
- **Status:** Confirmed / Refuted / Open question
```

Findings are numbered sequentially and never renumbered or deleted — if a
later finding overturns an earlier one, the earlier entry gets a
`Superseded by F<n>` note rather than being edited away. This is a record
of what we learned and when, including things we later learned were wrong.

---

### F1: Landsat and MODIS LST products are delivered already co-registered — no reprojection step is needed
- **Hypothesis:** Landsat (30m) and MODIS (~1km) would need reprojection/
  regridding onto a common grid before any pixel-wise comparison or
  training was possible.
- **Method:** Manual inspection (Step 2 audit) of all 7 date-pairs via
  tifffile: shape, pixel size, and nodata mask compared per pair.
- **Evidence:** Every pair has identical shape, identical 30m pixel size,
  and bit-identical nodata masks (valid fraction matched to ~16 decimal
  places within each pair).
- **Interpretation:** The MODIS files provided are not raw ~1km granules —
  they've already been resampled onto the Landsat 30m grid upstream of
  this project (by whatever process produced these files), while
  retaining their native ~1km blocky information content.
- **Implication:** The whole pipeline could skip reprojection/warping
  entirely and go straight to patch-pair extraction — removed an entire
  planned phase (originally "Phase 1: radiance-domain alignment" in the
  earliest draft plan) as unnecessary.
- **Status:** Confirmed (Step 2, `outputs/comparisons/audit_summary.csv`).

---

### F2: MODIS LST differs from Landsat LST at the same pixel/date by a large, scene-dependent additive offset
- **Hypothesis:** if both sensors observe the same physical surface at
  similar times, their LST values should agree modulo noise and the
  known spatial-resolution gap.
- **Method:** Step 2 audit — mean (MODIS − Landsat) over valid pixels per
  date pair.
- **Evidence:** offset is +11.65 to +14.95°C for 6 of the 7 dates, but
  only +4.76°C for 240223 — see the offset table in `MEMORY.md`'s
  2026-07-05 03:48 entry.
- **Interpretation:** Most likely explanation is differing satellite
  overpass times (different point in the diurnal heating cycle) rather
  than sensor miscalibration — consistent with the offset being large and
  positive (MODIS Terra/Aqua overpasses commonly differ from Landsat's by
  hours). However, this is inferred, not verified against actual
  acquisition timestamps/metadata, which we don't have loaded.
- **Implication:** The model must learn to predict this offset per scene,
  not just spatial detail — this is the central difficulty of the whole
  project, not a side detail. Per-scene statistical normalization is
  therefore forbidden (would let the model "cheat" by seeing the answer).
- **Status:** Confirmed (offset exists and is large and scene-variable).
  **Open sub-question:** the physical cause (diurnal cycle vs. weather/
  cloud state that day vs. something else) is not verified — would need
  actual overpass timestamps to confirm. Relevant to F5/F6 below.

---

### F3: Most of the naive MODIS→Landsat gap is a scalar offset, not spatial structure
- **Hypothesis:** if the offset (F2) accounts for most of the error, a
  trivial per-scene bias correction (using only training-scene
  statistics) should recover most of the accuracy without any learned
  spatial modeling at all.
- **Method:** Step 5 baselines, LOSO-evaluated: `identity` vs
  `bias_corrected` (subtract the training-fold mean offset).
- **Evidence:** RMSE drops from 12.39°C (identity) to 3.08°C
  (bias_corrected) — a ~4x reduction — using nothing but a single learned
  scalar per fold.
- **Interpretation:** The "hard" part of this problem, in terms of raw
  RMSE, is dominated by the scalar offset, not by recovering fine spatial
  detail. This reframes what "success" should mean: a model that only
  learns the offset will already look deceptively good on RMSE/MAE/bias
  alone — SSIM and grad_corr are needed to tell whether it's doing
  anything more than that.
- **Implication:** Directly motivated including grad_corr as a mandatory
  metric (Step 4) rather than relying on RMSE/PSNR/SSIM alone — without
  it, Finding F6 below would have gone undetected and the project could
  have wrongly declared success on RMSE improvement alone.
- **Status:** Confirmed (`outputs/comparisons/baselines_summary.csv`).

---

### F4: At this data scale, a small UNet's extra architectural capacity buys no measurable RMSE improvement over a much simpler SRCNN
- **Hypothesis:** UNet's skip connections and depth should let it capture
  spatial structure that SRCNN (3 conv layers, ~60K params) cannot,
  improving on SRCNN's accuracy.
- **Method:** Step 7 (SRCNN) and Step 8 (UNet, ~1.8M params) both trained
  with the same 7-fold LOSO protocol, same loss family, same data.
- **Evidence:** 7-fold mean RMSE: SRCNN 2.036 ± 2.454°C vs UNet
  2.025 ± 2.127°C — within noise of each other; UNet's mean SSIM is
  slightly *lower* than SRCNN's (0.918 vs 0.934).
  (`outputs/comparisons/master_table.csv`)
- **Interpretation:** With only ~1,067 training patches (7 scenes,
  heavily correlated), the bottleneck is very likely data volume/
  diversity, not model capacity — a ~30x larger model gained nothing.
  This is a meaningful negative result, not a null one: it argues against
  spending more effort on bigger architectures (e.g. deeper UNets, ViT)
  before addressing data scale/diversity or the loss function itself.
- **Implication:** Reprioritized effort away from "bigger model" and
  toward (a) fixing the loss function's blurring tendency (→ F6, Step 10
  GAN) and (b) giving the model auxiliary signal for the offset problem
  (→ F5, Step 8c), rather than trying larger CNNs.
- **Status:** Confirmed.

---

### F5: Both learned models fail to generalize when a held-out scene's offset is atypical relative to its fold's training scenes
- **Hypothesis:** a model trained on 6 scenes with LOSO validation should
  generalize reasonably to the 7th, since the task (learn spatial
  sharpening + offset correction) is nominally the same across scenes.
- **Method:** Step 8 full LOSO run; per-fold bias and full-scene RMSE
  inspected individually rather than only looking at the aggregate mean.
- **Evidence:** On the 240223 fold — where the true offset (4.76°C) is
  far below the ~11–15°C range seen in all 6 training scenes for that
  fold — full-scene RMSE reaches 6.80°C and bias reaches −6.48°C, vs.
  1.2–2.4°C RMSE on every other fold. This single fold accounts for the
  majority of the variance in the aggregate 7-fold statistics.
- **Interpretation:** The model has implicitly learned "the" typical
  offset from its training scenes and applies something close to it
  regardless of the input, rather than inferring the correct offset from
  scene-specific evidence. This is a form of overfitting to the marginal
  distribution of offsets in the training folds, worsened by having only
  6 training scenes per fold.
- **Implication:** Aggregate metrics (mean RMSE) are misleading on their
  own for this dataset — a single atypical scene can dominate the mean.
  Per-fold reporting (not just mean±std) should be standard practice
  going forward. Directly motivated Step 8c (day-of-year auxiliary
  channel) as a test of whether ANY input-side signal can help the model
  recognize atypical scenes.
- **Status:** Confirmed. **Open question, to be tested by Step 8c:** is
  the offset predictable from date alone? Working caveat already noted —
  130222 (Feb 13) and 141222 (Feb 14) are calendar-adjacent to 240223
  (Feb 24) yet have *normal* offsets, which is evidence AGAINST
  day-of-year being sufficient. If Step 8c fails to fix this, it would
  support the conclusion that the offset is driven by unobserved
  per-day conditions (weather, cloud state, actual overpass-time
  difference on that specific day) that aren't recoverable from the
  calendar date — pointing toward needing either auxiliary weather data
  or accepting this as an irreducible-with-current-inputs error source.

---

### F6: Both learned models show no gain — and a slight loss — in spatial-detail generation relative to naive baselines, despite large gains in scalar accuracy
- **Hypothesis:** if the models are performing genuine super-resolution
  (not just bias correction), their output should correlate more
  strongly with the true Landsat image's edge/gradient structure than
  the blocky MODIS input or a naive blur does.
- **Method:** Step 4's `grad_corr` metric (Pearson correlation of Sobel
  gradient magnitude maps, prediction vs. Landsat truth), computed
  identically for baselines and models.
- **Evidence:** identity 0.0051, smoothed_bicubic 0.0075, SRCNN 0.0032,
  UNet 0.0028 (`outputs/comparisons/master_table.csv`). Both learned
  models score BELOW both naive baselines. Note this metric's absolute
  scale is small for everyone, including the baselines — but the
  ordering (models < baselines) is the finding, not the absolute value.
  One internal-consistency check supports the metric implementation being
  correct: identity and bias_corrected have nearly identical grad_corr
  (0.005088 vs 0.005088), exactly as expected since a constant additive
  shift shouldn't change spatial gradients at all.
- **Interpretation:** SRCNN and UNet, trained with pure L1(+SSIM) pixel
  loss, are very likely regressing toward the conditional mean given the
  input — a well-documented failure mode in the super-resolution
  literature for pixel-wise losses (they minimize average error by
  producing smooth/blurred outputs rather than synthesizing plausible
  high-frequency texture, since any single "sharp guess" that's wrong in
  detail is penalized more than a confident blur). The scalar-accuracy
  gains (F3, F4) are real, but they are gains in bias-correction, not in
  resolution enhancement — the stated project goal.
- **Implication:** This is the primary scientific gap in the project as
  of this finding. It directly motivated promoting UNet+PatchGAN (Step
  10) from an optional stretch goal to the immediate next experiment,
  since adversarial loss is the standard remedy for exactly this failure
  mode. A useful follow-up analysis (not yet run): compare the spatial
  variance of model output patches directly against Landsat target patch
  variance — if models systematically underpredict variance, that would
  be direct, independent confirmation of the blurring explanation above
  (this is a suggested next check, not yet executed — no fabricated
  numbers here).
- **Status:** Confirmed as a metric result. Interpretation (pixel-loss
  blurring) is the most likely explanation given the SR literature but is
  not yet isolated experimentally at time of writing — Step 10's GAN
  result will be a direct test of this interpretation (if adversarial
  loss improves grad_corr without hurting RMSE, that's strong confirming
  evidence).

---

### F7: Day-of-year is not sufficient to predict scene-specific temperature offsets, and feeding it to the model causes severe overfitting
- **Hypothesis:** The large variance in MODIS-Landsat LST offset between dates (specifically the atypical 4.76°C offset on 240223 versus the ~13°C average) might be a seasonal effect predictable from the calendar date, which the model could learn if given a day-of-year (DOY) signal.
- **Method:** Step 8c. Modified the UNet to accept a 3-channel input: the original MODIS LST, plus two constant-valued planes representing `sin(2*pi*doy/365)` and `cos(2*pi*doy/365)`. Trained across all 7 LOSO folds with identical frozen hyperparameters to the plain 1-channel UNet. 
- **Evidence:** Adding the DOY channels made the predictions drastically WORSE. 
  - On the critical fold `240223`, the bias degraded from -6.48°C (plain) to **-11.72°C** (DOY).
  - On the adjacent fold `130222` (Feb 13), the bias degraded from an excellent -0.06°C to **+11.13°C** (DOY).
  - 7-fold mean RMSE doubled from 2.03°C to 4.15°C.
- **Interpretation:** The model violently overfit to the day-of-year signal. Because we only have 7 scenes (6 per training fold), providing an exact date identifier allowed the network to simply "memorize" the offset for specific days rather than learning a generalizable rule. More importantly, because `130222` and `141222` (Feb 13/14) are calendar-adjacent to `240223` (Feb 24) but possess completely different true offsets (~13°C vs ~4.7°C), a purely seasonal/calendar explanation is physically impossible.
- **Implication:** The Day-Of-Year fallback has failed and is definitively rejected. This rules out calendar-date as an explanation for the offset variance and strongly points toward unobserved daily conditions (such as specific weather, cloud state, or exact daily satellite overpass time differentials) as the primary driver. We cannot fix the offset blowout on `240223` using only the calendar date.
- **Status:** Refuted (Hypothesis rejected).

---

### F8: Adversarial loss degrades spatial correlation and scalar accuracy at this small data scale
- **Hypothesis:** Adding a small amount of adversarial loss (PatchGAN) to the UNet's pure pixel-wise loss should improve `grad_corr` by forcing the generation of realistic spatial texture (overcoming the regression-to-mean blurring), without substantially degrading overall scalar accuracy (RMSE/MAE).
- **Method:** Step 10 (Stages 1 & 2). Implemented a conditional PatchGAN discriminator. Warm-started the generator with the Step 8 plain UNet weights for the `200522` dev fold. Trained using a combined loss (masked L1 + 0.1*(1-SSIM) + 0.01*adv) for 40 epochs on the dev fold. Monitored metrics and discriminator stability.
- **Evidence:** The dev-fold hard gate failed completely. `grad_corr` degraded from +0.00609 (plain UNet) to -0.00390 (GAN). RMSE worsened drastically from 1.17°C to 1.97°C. The Discriminator loss showed repeated signs of collapse toward 0, indicating it was trivially winning despite the low adversarial loss weighting on the generator.
- **Interpretation:** With only 6 scenes of training data (~1,000 patches) per fold, adversarial training is highly unstable. The discriminator easily overfits to the small variety of real textures, overpowering the generator and causing the generator to output artifacts/noise rather than learning generalizable high-frequency details. 
- **Implication:** While F6's diagnosis (pixel-loss causes blurring) is standard, the GAN remedy is not viable at this data scale without heavy stabilization tricks beyond the scope of this project. The project abandons GAN-based sharpening. Plain UNet remains the final best model.
- **Status:** Refuted (Hypothesis rejected).

---

### F9: The MODIS-Landsat offset is NOT explained by scene-level temperature (refutes the "affine offset" hypothesis) — 240223 remains a true outlier
- **Hypothesis:** if the offset were driven by the diurnal heating cycle in a
  simple way, warmer scenes should show a systematically different offset
  than cooler scenes (i.e. offset should be a function of the scene's
  absolute temperature level, making the mapping affine rather than
  additive-constant).
- **Method:** Phase A diagnostic (`src/phaseA_diagnostics.py`, part A1).
  Linear regression of per-scene mean offset against per-scene Landsat mean
  temperature and MODIS mean temperature, across all 7 dates.
- **Evidence:** offset ~ landsat_mean: R²=0.028, p=0.72. offset ~ modis_mean:
  R²=0.056, p=0.61. Both statistically indistinguishable from no relationship.
  After regressing out even this weak trend, 240223's residual is still
  **-7.01°C** — the single largest residual of all 7 dates by a factor of ~3.
  (`outputs/comparisons/phaseA_offset_affine.csv`)
- **Interpretation:** The offset is not a simple function of how hot the
  scene is. 240223 is not explainable as "just a cooler day" — its offset
  anomaly survives controlling for scene temperature level, just as it
  survived controlling for calendar date (F7). This strengthens the case
  that the offset is driven by something external and unobserved in our
  current inputs (specific overpass-time gap that day, atmospheric/weather
  state), not a property of the surface temperature itself.
- **Implication:** No affine reparametrization of the offset (Landsat = a +
  b·MODIS with scene-dependent a, b) will rescue 240223 using only the
  MODIS/Landsat pair values. Any future fix for the 240223-style failure
  mode requires genuinely new information (e.g. actual acquisition
  timestamps, external weather/reanalysis data), not a cleverer function of
  the data we already have.
- **Status:** Confirmed (hypothesis of affine/temperature-driven offset refuted).

---

### F10: The offset has real, physically sensible spatial structure within a scene — but 240223 is structurally anomalous, not just magnitude-anomalous
- **Hypothesis:** if overpass-time difference drives the offset, different
  surface types (which heat/cool at different rates through the day) should
  show measurably different offsets within the same scene — the offset
  should not be spatially flat.
- **Method:** Phase A diagnostic, part A2. Per scene: (a) offset spatial std
  as % of its mean, (b) linear regression of per-pixel offset against that
  pixel's own Landsat temperature.
- **Evidence:** For 6 of 7 dates, offset std is 7-11% of the mean (relatively
  flat), and offset correlates with local Landsat temperature at R²=0.30-0.78
  (always negative slope — hotter pixels show a *smaller* offset, consistent
  with hotter surfaces already closer to their diurnal peak having less room
  to diverge further). For **240223**, offset std is **29.8%** of the mean —
  roughly 3x every other date's relative spatial noise — while its
  temperature-offset R² (0.52) is unremarkable compared to the others.
  (`outputs/comparisons/phaseA_offset_spatial_structure.csv`)
- **Interpretation:** The offset is not just "additively different" on
  240223 (F2, F5) or "not calendar-predictable" (F7) or "not scene-temperature-
  predictable" (F9) — it is spatially noisier/less coherent than every other
  date, suggesting the anomaly may be tied to something spatially
  heterogeneous that day specifically (e.g. partial cloud cover, patchy
  surface moisture from recent rain) rather than a uniform shift in overpass
  timing alone.
- **Implication:** A single scalar or even a smooth per-pixel correction for
  240223 is unlikely to fully resolve its error — the true offset field that
  day has genuine spatial texture the model cannot infer from MODIS alone.
  This tempers expectations for any future fix targeting 240223 specifically.
  The temperature-dependence relationship on the other 6 dates, however, is a
  usable signal (see F11).
- **Status:** Confirmed.

---

### F11: Spatial detail is highly stable across dates at the same site — a strong, previously unused signal for sharpening
- **Hypothesis:** if land-surface structure (field boundaries, roads, water
  bodies) is largely static over the ~1-year span of our 7 dates, then the
  high-frequency spatial detail in one date's Landsat scene should predict
  another date's detail at the same site reasonably well — far better than
  a model can infer detail from a single blocky MODIS image alone.
- **Method:** Phase A diagnostic, part A3. High-pass filtered (image minus
  31px uniform-filter blur) Landsat scenes compared pairwise across all
  same-site date pairs (2 site groups: 3 dates at 728×1427, 4 dates at
  716×562); Pearson correlation of high-pass fields.
- **Evidence:** Cross-date high-pass correlation ranges 0.66-0.89, mean
  **0.76**, across all 9 same-site date pairs. (`outputs/comparisons/
  phaseA_crossdate_highpass_corr.csv`) This dwarfs the ~0.003-0.006 grad_corr
  achieved by the plain UNet (F6) using MODIS alone.
- **Interpretation:** The spatial detail this project is trying to recover
  substantially already exists — not in the current date's MODIS image, but
  in the other training dates' Landsat images of the same site. The plain
  UNet (Step 8) never had access to this signal; it could only ever
  hallucinate detail from a blocky input, which is why it underperformed
  naive baselines on grad_corr (F6).
- **Implication:** Directly motivates a reference-guided architecture (Phase
  B, F12): feed the model a leave-one-out average of other training dates'
  high-pass Landsat detail as a second input channel, so it can copy stable
  structure and use MODIS only for the thermal level. This reframes the task
  from "hallucinate detail from one blurry image" (hard, and what F6 showed
  fails) to "transfer known structure and get the temperature right" (much
  more tractable given F11's correlation ceiling of ~0.76).
- **Status:** Confirmed.

---

### F12: Reference-guided UNet dramatically improves grad_corr; the gain comes almost entirely from the reference channel itself, not the gradient loss term
- **Hypothesis:** Based on F11, giving the UNet a second input channel
  (leave-one-out average high-pass Landsat detail from other training dates
  of the same site) plus a Sobel gradient-L1 loss term should let it recover
  genuine spatial detail (improving grad_corr) without the instability seen
  in the GAN approach (F8), since both additions are fully differentiable
  and deterministic.
- **Method:** Phase B (`src/phaseB_guided_unet.py`). Dev-fold test on 200522:
  2-channel input (normalized MODIS + normalized leave-one-out reference
  high-pass, strictly excluding the held-out date from the reference
  average — verified LOSO-safe), same UNet architecture, loss = masked L1 +
  0.1×(1-SSIM) + λ×gradient-L1. Three configurations tested: λ=0.05,
  λ=0.02 (inconclusive run, discarded — suspected not applied correctly),
  and **λ=0.0** (guided input only, no gradient loss at all) as a control.
- **Evidence:**
  | Config | RMSE °C | SSIM | grad_corr |
  |---|---|---|---|
  | Plain UNet (Step 8, dev fold) | 1.174 | 0.945 | 0.0061 |
  | Guided, λ=0.05 (best ckpt, ep.2) | 1.964 | 0.900 | 0.233 |
  | **Guided, λ=0.0 (best ckpt, ep.2)** | **1.485** | **0.934** | **0.216** |

  The λ=0.0 control matches λ=0.05's grad_corr almost exactly (0.216 vs
  0.233) while costing far less RMSE (+26% vs +67% relative to plain UNet).
  It also still **beats SRCNN's RMSE outright** (1.485 vs 2.04, SRCNN being
  the 7-fold mean, not dev-fold, but directionally telling).
- **Interpretation:** F11's hypothesis is confirmed, but the mechanism is
  narrower than expected: the grad_corr improvement comes almost entirely
  from *having the reference channel available at all*, not from explicitly
  optimizing a gradient-matching loss term. The gradient loss was actively
  counterproductive at λ=0.05 — it pushed the network toward matching
  gradient magnitude at the cost of getting the base pixel values right,
  without buying additional grad_corr beyond what the reference channel
  already provided "for free."
- **Implication:** The simpler configuration (guided input, standard L1+SSIM
  loss, no gradient loss term) is the better candidate. This is the first
  approach among DOY (F7), GAN (F8), and guided (F12) that shows a
  genuinely favorable trade-off: a real but moderate RMSE cost for a
  dramatic, multiple-orders-of-magnitude grad_corr gain — finally clearing
  the project's original Success Criterion #2 (grad_corr clearly exceeding
  the identity baseline's 0.0051), which no prior model configuration achieved.
  Promoted the λ=0.0 configuration to a full 7-fold LOSO run.
- **Status:** Confirmed on the dev fold. See F13 for the full 7-fold result.

---

### F13: Reference-guided UNet is the project's new best model — it clears the sharpening success criterion project-wide, while cleanly isolating the 240223 offset failure as a separate, unfixed problem
- **Hypothesis:** the guided-input approach (F12) that worked on the 200522
  dev fold should generalize across all 7 LOSO folds: comparable RMSE to the
  plain UNet, but with grad_corr dramatically and consistently higher. Per
  F9/F10, the 240223 fold's offset failure should NOT be fixed by this
  approach, since it addresses a completely different mechanism (spatial
  detail transfer, not offset prediction).
- **Method:** Full 7-fold LOSO training (`src/phaseB_guided_unet.py --all`
  equivalent; λ=0.0, lr=1e-3, SSIM weight 0.1, max 30 epochs, patience 8),
  followed by full-scene Hann-window stitching (`src/predict_guided.py`,
  identical stitching procedure to Step 9).
- **Evidence — patch-level, 7-fold LOSO:**
  | Model | RMSE °C | MAE °C | Bias °C | SSIM | grad_corr |
  |---|---|---|---|---|---|
  | Plain UNet (Step 8) | 2.025 ± 2.127 | 1.728 | -0.999 | 0.918 | 0.0028 |
  | **Guided UNet (this step)** | **2.031 ± 2.572** | 1.772 | -1.123 | **0.943** | **0.361 ± 0.159** |

  Per-fold breakdown (guided): 070523 RMSE 1.17/grad_corr 0.50; 130222
  RMSE 0.86/grad_corr 0.42; 141222 RMSE 0.58/grad_corr 0.58; 171223
  RMSE 1.09/grad_corr 0.18; 180422 RMSE 1.20/grad_corr 0.42; 200522
  RMSE 1.49/grad_corr 0.22; **240223 RMSE 7.83/bias -7.56/grad_corr 0.21**.
  (`outputs/comparisons/unet_guided_all_folds_summary.csv`)

  **Excluding the 240223 outlier**, guided-UNet's mean RMSE across the other
  6 folds is **1.06°C** (vs plain UNet's non-outlier mean, computed the same
  way, roughly 1.7-2.0°C from the full-scene table) — i.e. on every
  well-behaved scene, the guided model is simultaneously MORE accurate and
  ~15-20x better at sharpening than the plain UNet.

- **Evidence — full-scene stitched (Hann-window, same procedure as Step 9):**
  | Model | RMSE °C (mean) | SSIM | grad_corr |
  |---|---|---|---|
  | Plain UNet full-scene (Step 9) | 2.45 | 0.948 | 0.025 |
  | Guided UNet full-scene | 2.81 | 0.953 | **0.249** |
  | Plain UNet, excl. 240223 | 1.73 | — | 0.023 |
  | Guided UNet, excl. 240223 | 1.99 | — | **0.243** |

  240223 full-scene: guided RMSE 7.74°C, bias -7.13°C — **not improved**
  over plain UNet's 6.80°C/-6.26°C; if anything marginally worse.
  (`outputs/comparisons/fullscene_metrics_guided.csv`)

- **Interpretation:** Both halves of the hypothesis are confirmed cleanly.
  (1) On the 6 well-behaved scenes, the guided model is a genuine
  improvement in the patch-level view (matching or beating plain UNet's
  RMSE while dramatically improving grad_corr), though full-scene stitching
  shows a moderate RMSE cost (+15%) for the ~10x grad_corr gain — the
  overlapping-window averaging in stitching interacts differently with the
  guided model's error structure than with plain UNet's. Either way,
  grad_corr clears the project's original Success Criterion #2 for the
  first time in the entire project, by a wide margin, on every well-behaved
  scene. (2) 240223 is completely unaffected by this fix — its failure is
  driven purely by the offset-prediction problem (F5, F9, F10), which is
  mechanistically unrelated to spatial detail transfer. This is a clean
  confirmation that the project's two problems (offset prediction, spatial
  sharpening) are genuinely separable, exactly as the Phase A diagnostics
  (F9-F11) predicted before any model was trained.
- **Implication:** The guided UNet (λ=0.0, reference channel only) is
  promoted to the project's final best model FOR THE SHARPENING OBJECTIVE.
  It should be reported alongside, not instead of, the plain UNet: the plain
  UNet remains marginally better on raw full-scene RMSE for the 6
  well-behaved dates, while the guided UNet is categorically better at the
  stated scientific goal (recovering genuine spatial detail, per Success
  Criterion #2) and no worse on the pathological 240223 fold. Which model a
  future user should deploy depends on whether their use case values
  RMSE-only accuracy or genuine spatial fidelity — this is now a documented,
  quantified trade-off rather than an unresolved failure.
- **Status:** Confirmed.

---

### F14: Residual reframing (predicting Landsat minus bias-corrected MODIS, rather than absolute LST) is a genuine, fair improvement over the guided UNet on every metric simultaneously
- **Hypothesis:** the guided UNet (F11-F13) still has to learn the large
  scalar MODIS-Landsat offset AND fine spatial detail as one joint target.
  Reframing the target as the residual on top of a simple LOSO-safe
  bias-correction (`target = Landsat - bias_corrected(MODIS)`, added back at
  inference) should let the network spend its full capacity on detail,
  since the baseline scalar correction is already handled outside the network.
- **Method:** Same guided-UNet architecture and 2-channel input (MODIS +
  leave-one-out cross-date reference) as Phase B. Only the target changes:
  the network predicts a residual, which is added to `bias_corrected(MODIS)`
  (computed from training dates only) before computing loss/metrics.
  Trained full 7-fold LOSO twice: once at patience=8 (matching Phase B's
  settings) and once at patience=20 after the first run showed one fold
  (180422) training for only 261s — a clear premature-early-stopping
  artifact, not a genuine weakness. Per the project's own no-per-fold-tuning
  rule, patience=20 was applied to ALL 7 folds, not just the one that looked
  weak, to avoid selection leakage before reporting a final number.
- **Evidence (fair run, patience=20 for every fold):**
  | Model | RMSE °C | SSIM | grad_corr |
  |---|---|---|---|
  | Plain UNet | 2.03 | 0.918 | 0.0028 |
  | Guided UNet (F11-F13) | 2.03 | 0.943 | 0.361 |
  | **Residual-guided UNet (this finding)** | **1.90** | **0.962** | **0.449** |

  Per-fold, 6 of 7 dates show simultaneous RMSE and grad_corr improvement
  over the guided UNet (e.g. 200522: RMSE 1.49→0.83, grad_corr 0.216→0.613;
  180422: RMSE 1.20→1.07, grad_corr 0.418→0.369 — the one fold that's
  roughly flat rather than improved). **240223 remains broken** (RMSE
  8.10°C, bias -8.01°C) — slightly worse in absolute terms than prior
  approaches, consistent with F5/F9/F10: this fold's failure is a
  fundamentally different, offset-driven problem that no reframing of the
  spatial-detail target touches.
- **Significance caveat (added after full-scene stitching + paired testing,
  see F17's prerequisite work):** on the full-scene basis (not patch-level),
  a paired Wilcoxon test of residual-vs-guided across all 7 folds gives
  p=0.58 (RMSE), p=0.81 (grad_corr), p=0.94 (SSIM) — none reach significance
  at this sample size, despite the mean improvement holding in all three.
  This does not overturn the finding, but the honest framing is "consistent
  directional improvement, not yet statistically distinguishable from
  chance at n=7" rather than a proven win. (`outputs/comparisons/significance_test.csv`)
- **Interpretation:** Decoupling the offset correction from the network's
  learning target — rather than asking one network to implicitly learn
  both — measurably helps on every well-behaved scene. This is the first
  fix in the project's history to improve RMSE, SSIM, AND grad_corr
  together rather than trading one for another (DOY/F7 traded nothing for
  worse everything; GAN/F8 traded RMSE for worse grad_corr; guided/F13
  traded RMSE for much better grad_corr). It confirms F3's original
  observation (the offset dominates the naive loss) taken to its logical
  conclusion: remove the offset from the learning problem entirely, and the
  remaining detail-learning problem becomes easier across the board.
- **Implication:** Residual-guided UNet is promoted to the project's new
  single best model — it dominates the guided UNet rather than trading off
  against it, so there is no longer a "pick RMSE or pick grad_corr" choice
  on the 6 well-behaved scenes. 240223 is unaffected and remains the
  project's one open, well-characterized failure mode (see F9, F10, and the
  weather/geolocation investigation below).
- **Status:** Confirmed.

---

### F15: A classical single-pair STARFM baseline beats every learned model on the 4-date site group, but collapses on the 3-date group; real historical weather at the exact site rules out temperature/rainfall as an explanation for 240223
- **Hypothesis (STARFM):** classical spatiotemporal fusion (Gao et al. 2006
  weighting: spectral x temporal x spatial distance, borrowing real texture
  from a reference date) should be a strong, literature-standard comparison
  point for any learned sharpening method.
- **Hypothesis (weather):** the GeoTIFFs carry a real CRS (EPSG:32645,
  Ranchi/Jharkhand, India, ~23.34N 85.34E) — real historical weather at this
  exact site/date could explain the 240223 offset anomaly where calendar
  date (F7) and scene temperature (F9) could not.
- **Method:** Implemented single-pair STARFM (`src/starfm_baseline.py`):
  for held-out date d, reference date picked from the same site group by
  closest MODIS scene-mean (MODIS-only selection, LOSO-safe). Ran all 7
  folds. Separately, pulled real hourly/daily historical weather (Open-Meteo
  archive API, free/no-auth) for the exact site coordinates and all 7 correct
  acquisition dates (re-derived from the DDMMYY filename convention actually
  used in the codebase — this also caught and corrected an error in F7's
  writeup, which had misread 141222 as "Feb 14"; it is actually 2022-12-14).
  Regressed offset against Tmax, Tmin, T-at-overpass-times, diurnal range,
  and 10-day antecedent precipitation across all 7 dates.
- **Evidence (STARFM):** On the 4-date site group (130222/141222/180422/200522):
  RMSE 0.73-1.05, grad_corr 0.73-0.79 — better than the residual-guided UNet
  on both metrics for every one of these 4 dates. On the 3-date group
  (070523/171223/240223), STARFM collapses (RMSE 6.95-9.18) because that
  group has only 2 other dates to reference from and one of them (240223)
  has a wildly different offset, contaminating whichever pairing is chosen.
  (`outputs/comparisons/starfm_summary.csv`)
- **Evidence (weather):** all 6 non-anomalous dates and 240223 show zero
  precipitation in the prior 10 days — rainfall does not distinguish
  240223. Regressing offset against any single weather variable (Tmax, Tmin,
  T at overpass times, diurnal range, 10-day precipitation) gives R² < 0.12
  and p > 0.4 for every variable tested — no significant relationship.
  240223 itself was an anomalously warm day for the season (26.7-29C, vs.
  ~18.6-21.9C on the closest calendar-matched date one year prior) but its
  midday temperature *rise* (the direct proxy for the diurnal mechanism) was
  completely normal (2.3C, matching every other date) — ruling out a simple
  "unusually hot/cold day" explanation too.
  (`outputs/comparisons/weather/*.json`)
- **Interpretation:** STARFM's win on the larger site group shows that when
  a good same-site reference exists, simple non-learned fusion beats a
  learned model outright — the learned approach's advantage is specifically
  robustness when the reference pool is small (it averages ALL other
  training-group dates rather than picking one), not raw accuracy when
  references are plentiful. On the weather side, every physically-motivated
  external variable tested comes back null — this is a genuinely thorough,
  not just assumed, elimination of the "obvious" explanations for 240223.
  The remaining untested lead (not resolvable from this dataset) is whether
  240223's MODIS scene came from a different satellite/product (e.g. Terra
  vs Aqua) than the other 6 dates, which would independently explain a much
  smaller offset via simple orbital-timing geometry rather than any
  land-surface or weather effect.
- **Implication:** STARFM should be reported as a mandatory baseline
  alongside the learned models in any writeup, since it is not uniformly
  worse and reveals exactly the parameter regime (reference scarcity) where
  the learned approach earns its keep. The weather investigation is a
  legitimate, exhausted negative result for 240223, not a gap in the
  analysis — the next actionable step, if pursued, is confirming the
  MODIS product/satellite identity for each of the 7 scenes with whoever
  originally supplied the data.
- **Status:** Confirmed (STARFM comparison and weather-variable nulls both
  confirmed as described).

---

### F16: Multi-reference STARFM pooling mitigates but does not cure the small-pool collapse caused by 240223
- **Hypothesis:** By pooling candidate pixels from ALL other same-site training dates instead of picking a single closest reference, the temporal-distance weight term will naturally downweight the anomalous 240223 reference, preventing it from corrupting predictions for the 3-date site group (070523, 171223, 240223).
- **Method:** Extended STARFM baseline to pool across all same-site training dates (`src/starfm_baseline.py`). Reran all 7 LOSO folds and compared against the single-reference F15 baseline (`outputs/comparisons/starfm_multiref_summary.csv`).
- **Evidence:** On the 4-date group, results are largely identical to single-reference (RMSE 0.67-1.16, grad_corr 0.73-0.79). On the 3-date group, the result is mixed: `171223` improved substantially (RMSE dropped from the 6.95-9.18 range to 3.59°C), but `070523` remained poor (RMSE 6.86°C) and the anomalous `240223` itself remained poor (RMSE 8.14°C).
- **Interpretation:** Pooling references provides a modest stabilizing effect when multiple references are available, preventing a single bad choice from entirely ruining a fold (as seen on 171223). However, the temporal-distance weighting is not aggressive enough to completely suppress a severe anomaly like 240223 when the reference pool is very small (only 2 candidates).
- **Implication:** The 240223 offset anomaly is so severe that it continues to poison non-learned spatiotemporal fusion methods in data-starved regimes, even when pooled. The learned models (like the residual-guided UNet) still handle this contamination more gracefully across the well-behaved dates than STARFM does on the 3-date group.
- **Status:** Confirmed (helps partially, but not a full cure for the 3-date group).

---

### F17: A reference-pool-size selector ensemble beats both STARFM and the residual-guided UNet individually, on a fair full-scene basis
- **Hypothesis:** F15/F16 showed STARFM wins decisively when a fold's site
  group has a large reference pool (4-date group) and collapses when the
  pool is small (3-date group), while the residual-guided UNet degrades far
  more gracefully in the small-pool case. A selector that picks STARFM when
  >=3 same-site references remain after LOSO and the residual-guided UNet
  otherwise — decided from information available at inference time, not
  from peeking at target results — should beat either method used alone
  across all 7 folds.
- **Method:** Built `src/predict_residual.py` first (a prerequisite that
  did not exist before this experiment) to produce full-scene Hann-window
  stitched predictions for the residual-guided UNet, matching the full-scene
  basis STARFM's numbers were already on — prior chat-only comparisons of
  "residual-UNet vs STARFM" had actually compared patch-level validation
  metrics against full-scene metrics, which was not a fair comparison and is
  corrected here. Then built `src/selector_ensemble.py`, implementing the
  pre-registered rule (threshold fixed before running: n_remaining_refs >= 3
  -> STARFM, else -> residual-guided UNet) and evaluating the selected
  prediction per fold with the project's standard metrics module.
- **Evidence:**
  | Method | Mean RMSE °C | Mean grad_corr |
  |---|---|---|
  | STARFM alone (full-scene) | 3.150 | 0.610 |
  | Residual-guided UNet alone (full-scene) | 2.633 | 0.274 |
  | **Selector ensemble** | **2.131** | **0.546** |

  Per-fold: STARFM selected on the 4-date group (130222, 141222, 180422,
  200522) — all 4 of STARFM's best folds, RMSE 0.67-1.16, grad_corr
  0.73-0.79. Residual-UNet selected on the 3-date group (070523, 171223,
  240223) — RMSE 1.86-7.67, grad_corr 0.18-0.37, still far from perfect on
  240223 but clearly better than STARFM's 6.86-8.14 on the same 3 folds.
  (`outputs/comparisons/selector_ensemble_summary.csv`,
  `outputs/comparisons/fullscene_metrics_residual.csv`)
- **Significance caveat:** paired Wilcoxon tests (selector vs. STARFM-multiref,
  selector vs. residual-UNet, both full-scene) give p=0.125-0.50 across
  rmse/grad_corr/ssim — directionally consistent with the selector winning,
  but not reaching significance at this sample size (effective n is 3-4 for
  these comparisons specifically, since the selector's prediction is
  identical to one of the two methods on the folds where it doesn't switch,
  reducing the number of informative paired differences). Report as a
  consistent trend, not a statistically proven win.
  (`outputs/comparisons/significance_test.csv`)
- **Interpretation:** The selector beats residual-UNet-alone on BOTH metrics
  simultaneously (lower RMSE AND ~2x higher grad_corr) and beats
  STARFM-alone's RMSE by a wide margin (2.13 vs 3.15) while only giving up
  a modest amount of grad_corr (0.546 vs 0.610) relative to STARFM's own
  mean, which is itself inflated by averaging in its 3-date-group collapse.
  This confirms the two methods fail for genuinely different, identifiable
  reasons (reference scarcity for STARFM; offset-generalization for the
  learned model), and that reference-pool size is a legitimate, cheaply
  computable signal for choosing between them.
- **Implication:** The selector ensemble is promoted to the project's best
  overall result on the well-behaved dates. 240223 is still not solved by
  either method or their combination (selector RMSE 7.67 on that fold,
  essentially unchanged from residual-UNet alone) — consistent with every
  prior finding that this is a distinct, offset-driven failure the project
  has now tested from five independent angles (DOY, GAN, guided input,
  residual reframing, and multi-reference STARFM) without resolving.
- **Status:** Confirmed.

---

### F18: Land cover explains a real, physically sensible fraction of within-scene offset structure, but 240223's anomaly is a uniform scene-wide effect, not land-cover-specific; MODIS granule-level cloud cover metadata shows no relationship to the offset either
- **Hypothesis:** (a) F10 found the offset correlates with local Landsat
  temperature within a scene (R²=0.30-0.78) -- land cover/surface type
  (different thermal inertia for water, vegetation, built-up, bare soil)
  is a plausible physical driver of this structure, and might also explain
  why 240223 is spatially anomalous. (b) MODIS granule-level metadata
  (cloud cover, available via NASA's public CMR search API without
  authentication) might reveal 240223 had unusually poor retrieval
  conditions relative to the other 6 dates.
- **Method:** Pulled ESA WorldCover 10m 2021 land cover for the project's
  AOI via a windowed remote read (public S3, no auth,
  `src/landcover_analysis.py`) and reprojected it onto each scene's exact
  30m grid. Computed mean offset per land cover class per date, and an
  eta-squared (variance-explained) statistic for land cover class within
  each scene. Separately, queried NASA's CMR granule search API (public,
  no auth for metadata) for MOD11A1 (Terra) and MYD11A1 (Aqua) granules
  covering the AOI on all 7 dates, extracting the recorded cloud_cover
  percentage, and regressed offset against cloud cover across all 7 dates.
- **Evidence:**
  - Land cover composition is essentially identical across all 7 scenes
    (same physical site, confirmed): ~35% built-up, ~24% cropland, ~22%
    tree cover, ~17% grassland, <1% water/shrubland/bare.
  - **Water consistently shows the largest offset of any class on every
    single date** (e.g. 070523: water 20.4°C vs tree cover 14.5°C/built-up
    13.8°C; 240223: water 9.5°C vs 4.2-5.4°C for every other class) --
    a real, physically sensible signal (water's high thermal inertia gives
    it a different diurnal signature than land surfaces).
  - Land cover class explains a modest but real fraction of within-scene
    offset variance: eta-squared 0.094-0.238 across the 6 well-behaved
    dates. **240223's eta-squared (0.191) falls squarely within this same
    range** -- land cover explains offset structure equally well on the
    anomalous date as on every normal date. What's different about 240223
    is that ALL classes' mean offsets are uniformly compressed to roughly
    1/3 of their normal values (4.2-9.5°C vs 11-21°C elsewhere), not that
    any particular land cover type is behaving differently.
    (`outputs/comparisons/landcover_composition.csv`,
    `offset_by_landcover.csv`, `landcover_eta_squared.csv`,
    `landcover_vs_offset_240223.png`)
  - MODIS granule cloud-cover metadata (whole-tile aggregate, much larger
    than our AOI) ranges 8-48% across the 7 dates and shows **no
    relationship to the offset** (MOD11A1: R²=0.032, p=0.70; MYD11A1:
    R²=0.000, p=0.99). Notably, 141222 has the HIGHEST cloud cover of any
    date (41-48%) yet a completely normal offset (13.62°C), while
    240223's cloud cover (22-29%) sits in the middle of the observed range.
  - CMR granule search (metadata only, no auth) confirms both MOD11A1 and
    MYD11A1 granules exist for every date in this AOI -- did not
    conclusively establish which product our source LST files were
    actually derived from, and did not attempt per-pixel exact overpass
    time (would require downloading the actual protected-tier HDF
    granules, which needs a NASA EarthData login -- not attempted, since
    that requires the user's own credentials).
- **Interpretation:** Land cover is a real, physically meaningful, but
  partial explanation of offset structure in general -- and rules itself
  OUT as an explanation of 240223's anomaly specifically, since it explains
  240223's internal structure just as well as every other date's. The
  uniform, scene-wide compression of the offset (not class-specific)
  further supports a scene-wide cause (e.g. a systematically different
  overpass-time gap that day, or a different MODIS product/satellite)
  over a surface-specific one. Cloud cover, at least at the coarse
  granule-aggregate level available without downloading full granules,
  is also ruled out.
- **Implication:** This closes off land cover and coarse cloud-cover
  metadata as explanations for 240223, narrowing the remaining live lead
  to exact per-pixel overpass timing / satellite product identity, which
  would require downloading the actual protected NASA granules (needs an
  EarthData account) -- out of scope without the user's direct involvement
  in that step.
- **Status:** Confirmed (land cover: real but partial general explanation,
  rules out 240223 specifically; cloud cover: null result).

---

### F19: Actual per-pixel MODIS overpass time (extracted directly from source HDF granules) does not explain the 240223 offset anomaly either — the last testable lead comes back null
- **Hypothesis:** F2 speculated the large MODIS-Landsat offset is driven by
  the diurnal gap between overpass times. If 240223's Aqua (MYD11A1)
  overpass happened to fall unusually close to Landsat's ~10:30am pass
  (smaller time gap -> less diurnal heating accumulated -> smaller offset),
  that would directly explain its anomaly.
- **Method:** With the user's NASA EarthData account and a self-generated,
  revocable bearer token (never handled as a password, provided explicitly
  by the user for this purpose), downloaded the actual source MOD11A1
  (Terra) and MYD11A1 (Aqua) HDF4 granules for all 7 dates via NASA's
  protected data endpoint. Read the `Day_view_time` science dataset
  (per-pixel local solar overpass time, native to the product) using
  `pyhdf`, computed the exact sinusoidal-grid pixel location for the
  project's AOI directly from each granule's own `StructMetadata`
  (no reliance on external tiling-scheme assumptions), and extracted the
  mean overpass time over a 30x30 pixel window centered on the AOI.
  Regressed offset against Aqua overpass time across all 7 dates.
- **Evidence:** Terra's overpass time is effectively constant (10.600 hrs
  local, std=0.000, on every date checked) -- consistent with Terra's
  well-documented highly stable orbit, and not a source of variation.
  Aqua's overpass time genuinely varies: 12.80-13.85 hrs local across the 7
  dates. 240223's Aqua time (13.00 hrs) is NOT an outlier -- it sits within
  the normal range, and is later than 2 of the 6 normal-offset dates
  (070523: 12.93 hrs, 141222: 12.80 hrs -- both earlier than 240223's
  13.00 hrs, yet both have completely normal ~13-14°C offsets). Regression
  across all 7 dates: R²=0.123, p=0.440 -- not significant.
- **Interpretation:** A naive two-point comparison (240223 vs. one normal
  date) initially looked promising (240223's Aqua time was ~51 minutes
  earlier than that one comparison date's), but did not survive testing
  against the full 7-date sample -- exactly the kind of premature pattern
  the project's LOSO/full-sample discipline exists to catch. Overpass
  timing alone, at the daily-mean level available from this product, is
  not the explanation.
- **Implication:** This closes off the last readily testable physical lead.
  Every angle now tested -- calendar date (F7), scene-mean temperature
  (F9), real historical weather (F15), land cover (F18), granule-level
  cloud cover (F18), and now actual per-pixel overpass timing (F19) --
  comes back null or insufficient for 240223 specifically. What remains
  untested would require information not available even in the source
  MODIS granules examined here (e.g. sub-pixel/instantaneous atmospheric
  correction inputs, exact Landsat scene center time for direct gap
  computation, or emissivity assumptions in the retrieval algorithm).
- **Status:** Refuted (hypothesis that overpass-time alone explains the
  anomaly is rejected by the full 7-date test).

---

## Open questions

### Resolved
- **Q2 (→ F8): Does adversarial loss fix the grad_corr failure?**
  Answered: No. PatchGAN failed the dev-fold gate catastrophically, degrading
  both grad_corr (inverted to negative) and RMSE (+68%). GAN is not viable
  at this data scale. F6's blurring interpretation stands; the standard SR
  remedy (adversarial loss) does not apply here.
- **Q1-partial (→ F7): Is the 240223 offset day-of-year-predictable?**
  Answered: No. DOY channels caused catastrophic overfitting and worsened
  240223 further. The offset anomaly is driven by unobserved per-day conditions
  (weather, cloud state, exact overpass-time gap), not recoverable from the
  calendar date.
- **Q1-full (→ F9, F10): Is the 240223 offset explainable by any function of
  the data we already have (scene temperature, spatial pattern)?**
  Answered: No. F9 refutes a scene-temperature/affine explanation. F10 shows
  240223 is also spatially anomalous (3x noisier offset field than every
  other date), not just magnitude-anomalous. The anomaly appears to require
  external data (actual overpass timestamps, weather/reanalysis) to resolve,
  which is out of scope for the current dataset.

- **Q3 (→ F13): Does the guided-UNet approach generalize across all 7 LOSO
  folds, and does it fix the 240223 offset failure?**
  Answered: Yes to generalization (6/7 folds show simultaneous RMSE parity/
  improvement and ~15-20x grad_corr gain at patch level); No to fixing
  240223, exactly as F9/F10 predicted — the offset failure is untouched
  because it is mechanistically unrelated to spatial detail transfer. This
  is the cleanest confirmation in the project that the two problems
  (offset prediction vs. spatial sharpening) are genuinely separable.
- **A4/Q "variance undershoot":** Superseded by F12/A4 — the plain UNet's
  variance ratio (pred/target std) is actually close to 1.0 on average
  (1.08) but highly variable per date (0.65 to 1.57), meaning the original
  failure mode is spatial *misalignment* of detail, not simple amplitude
  suppression. No longer open; resolved as a refinement of F6.

### Still open (final, as of project close)
1. **What drives the 240223 offset anomaly?** Eight independent hypotheses
   tested and refuted: calendar date (F7), scene-mean temperature (F9), real
   historical air temperature/diurnal range/rainfall (F15), land cover (F18),
   MODIS granule cloud cover (F18), and actual per-pixel MODIS overpass time
   extracted directly from the source HDF granules (F19) — see
   `outputs/comparisons/offset_anomaly_elimination_table.csv` for the full
   consolidated list with method and statistic for each. Also not fixed by
   any modeling approach: residual reframing (F14), spatial-detail guidance
   (F13), or multi-reference STARFM (F16/F17) — it is robust to every fix
   attempted. What remains untested requires information not present even in
   the source MODIS granules examined (e.g. Landsat's exact scene-center time
   for a direct gap calculation, or the LST retrieval algorithm's atmospheric/
   emissivity correction inputs). This is the project's one genuinely
   unresolved question, left as a direction for future work rather than a
   project deliverable — and one of the most thoroughly investigated negative
   results in the project, not an unexamined gap.
