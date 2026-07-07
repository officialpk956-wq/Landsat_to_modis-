"""
Phase A diagnostics — interrogate the data before building any new model.

Tests four things, cheaply, with data we already have:
  A1. Is the MODIS->Landsat offset additive (constant) or affine
      (scene-dependent slope, e.g. driven by absolute temperature level)?
  A2. Is the offset spatially flat within a scene, or structured
      (varies by surface/land-cover type)?
  A3. Temporal stability of high-frequency detail across dates — the
      ceiling on how much a "reference Landsat from another date" could
      help sharpen a held-out date.
  A4. Does the trained UNet's output variance undershoot the true
      Landsat variance (independent confirmation of the F6 blurring
      finding)?

Outputs: outputs/comparisons/phaseA_*.csv + phaseA_summary.png
"""
import numpy as np
import pandas as pd
import rasterio
from pathlib import Path
from scipy import stats
from skimage.filters import sobel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.data_io import load_scene, list_pairs

OUT = config.COMPARISONS_DIR
DATES = list_pairs()

print(f"Dates: {DATES}")

# ----------------------------------------------------------------------
# A1. Additive vs affine offset — does offset scale with scene temperature?
# ----------------------------------------------------------------------
print("\n=== A1: Additive vs affine offset ===")
rows = []
for d in DATES:
    landsat, lmask, _ = load_scene("landsat", d)
    modis, mmask, _ = load_scene("modis", d)
    mask = lmask & mmask
    l_valid = landsat[mask]
    m_valid = modis[mask]

    # Per-scene affine fit: Landsat = a + b * MODIS
    slope, intercept, r, p, se = stats.linregress(m_valid, l_valid)
    offset = np.mean(m_valid - l_valid)

    rows.append({
        "date": d,
        "landsat_mean": np.mean(l_valid),
        "modis_mean": np.mean(m_valid),
        "offset": offset,
        "affine_slope": slope,
        "affine_intercept": intercept,
        "affine_r2": r ** 2,
    })

df_a1 = pd.DataFrame(rows)
df_a1.to_csv(OUT / "phaseA_offset_affine.csv", index=False)
print(df_a1.to_string(index=False))

# Cross-scene test: does offset correlate with landsat_mean or modis_mean
# across the 7 dates? (n=7, so treat R^2 as suggestive, not conclusive)
slope_o, intercept_o, r_o, p_o, se_o = stats.linregress(df_a1["landsat_mean"], df_a1["offset"])
slope_om, intercept_om, r_om, p_om, se_om = stats.linregress(df_a1["modis_mean"], df_a1["offset"])
print(f"\noffset ~ landsat_mean: R^2={r_o**2:.4f}, slope={slope_o:.4f}, p={p_o:.4f}")
print(f"offset ~ modis_mean:   R^2={r_om**2:.4f}, slope={slope_om:.4f}, p={p_om:.4f}")

# Is 240223 an outlier under this regression, or does it fall on the line?
pred_from_landsat_mean = intercept_o + slope_o * df_a1["landsat_mean"]
df_a1["offset_pred_from_landsat_mean"] = pred_from_landsat_mean
df_a1["offset_residual"] = df_a1["offset"] - pred_from_landsat_mean
print("\nOffset residuals after regressing offset ~ landsat_mean (is 240223 still an outlier?):")
print(df_a1[["date", "offset", "offset_pred_from_landsat_mean", "offset_residual"]].to_string(index=False))

# ----------------------------------------------------------------------
# A2. Spatial structure of the offset within each scene
# ----------------------------------------------------------------------
print("\n=== A2: Spatial structure of the offset (surface-type dependence) ===")
rows2 = []
for d in DATES:
    landsat, lmask, _ = load_scene("landsat", d)
    modis, mmask, _ = load_scene("modis", d)
    mask = lmask & mmask
    l_valid = landsat[mask]
    m_valid = modis[mask]
    offset_px = m_valid - l_valid  # per-pixel offset

    # Does the per-pixel offset correlate with the Landsat pixel's own
    # temperature (i.e. is the offset bigger/smaller over hot vs cool surfaces)?
    slope_s, intercept_s, r_s, p_s, se_s = stats.linregress(l_valid, offset_px)

    rows2.append({
        "date": d,
        "offset_mean": np.mean(offset_px),
        "offset_std": np.std(offset_px),
        "offset_std_pct_of_mean": 100 * np.std(offset_px) / np.mean(offset_px),
        "offset_vs_landsat_temp_slope": slope_s,
        "offset_vs_landsat_temp_r2": r_s ** 2,
    })

df_a2 = pd.DataFrame(rows2)
df_a2.to_csv(OUT / "phaseA_offset_spatial_structure.csv", index=False)
print(df_a2.to_string(index=False))

# ----------------------------------------------------------------------
# A3. Temporal stability of high-frequency spatial detail across dates
# ----------------------------------------------------------------------
print("\n=== A3: Cross-date high-pass detail correlation (ceiling for reference-based sharpening) ===")
# Only compare scenes with the SAME shape (comparable pixel grid).
shape_groups = {}
for d in DATES:
    shape_groups.setdefault(config.SCENES[d], []).append(d)

hp_cache = {}
def get_highpass(d):
    if d not in hp_cache:
        landsat, lmask, _ = load_scene("landsat", d)
        filled = np.nan_to_num(landsat, nan=np.nanmean(landsat))
        # high-pass = image minus a heavy Gaussian-ish blur (box blur via uniform filter)
        from scipy.ndimage import uniform_filter
        low = uniform_filter(filled, size=31)  # ~ MODIS block size
        hp = filled - low
        hp_cache[d] = (hp, lmask)
    return hp_cache[d]

rows3 = []
for shape, dates_in_group in shape_groups.items():
    if len(dates_in_group) < 2:
        continue
    for i in range(len(dates_in_group)):
        for j in range(i + 1, len(dates_in_group)):
            d1, d2 = dates_in_group[i], dates_in_group[j]
            hp1, m1 = get_highpass(d1)
            hp2, m2 = get_highpass(d2)
            mask = m1 & m2
            if not np.any(mask):
                continue
            r, p = stats.pearsonr(hp1[mask], hp2[mask])
            rows3.append({"date_a": d1, "date_b": d2, "highpass_corr": r})

df_a3 = pd.DataFrame(rows3)
df_a3.to_csv(OUT / "phaseA_crossdate_highpass_corr.csv", index=False)
print(df_a3.to_string(index=False))
print(f"\nMean cross-date high-pass correlation: {df_a3['highpass_corr'].mean():.4f}")
print("(This is the ceiling on how much a same-area reference from another")
print(" date could help sharpen a held-out date's prediction.)")

# ----------------------------------------------------------------------
# A4. Variance undershoot check — does the UNet blur relative to truth?
# ----------------------------------------------------------------------
print("\n=== A4: Model output spatial variance vs Landsat target variance ===")
rows4 = []
for d in DATES:
    landsat, lmask, _ = load_scene("landsat", d)
    stitched_path = OUT / f"stitched_{d}.tif"
    if not stitched_path.exists():
        print(f"  [skip] no stitched prediction for {d}")
        continue
    with rasterio.open(stitched_path) as src:
        pred = src.read(1).astype(np.float32)
    mask = lmask & (pred > config.NODATA_THRESHOLD)
    if not np.any(mask):
        continue
    target_std = np.std(landsat[mask])
    pred_std = np.std(pred[mask])
    rows4.append({
        "date": d,
        "target_std": target_std,
        "pred_std": pred_std,
        "variance_ratio_pred_over_target": (pred_std / target_std) ** 2,
        "std_ratio_pred_over_target": pred_std / target_std,
    })

df_a4 = pd.DataFrame(rows4)
df_a4.to_csv(OUT / "phaseA_variance_undershoot.csv", index=False)
print(df_a4.to_string(index=False))
if len(df_a4):
    mean_ratio = df_a4["std_ratio_pred_over_target"].mean()
    print(f"\nMean std ratio (pred/target): {mean_ratio:.4f}")
    print("(<1.0 means the model's spatial variance undershoots truth -> blurring, confirms F6)")

# ----------------------------------------------------------------------
# Summary figure
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

ax = axes[0, 0]
ax.scatter(df_a1["landsat_mean"], df_a1["offset"])
for _, row in df_a1.iterrows():
    ax.annotate(row["date"], (row["landsat_mean"], row["offset"]))
xs = np.linspace(df_a1["landsat_mean"].min(), df_a1["landsat_mean"].max(), 10)
ax.plot(xs, intercept_o + slope_o * xs, "r--", label=f"R2={r_o**2:.3f}")
ax.set_xlabel("Landsat scene mean (C)")
ax.set_ylabel("MODIS-Landsat offset (C)")
ax.set_title("A1: Offset vs scene temperature")
ax.legend()

ax = axes[0, 1]
ax.bar(df_a2["date"], df_a2["offset_std_pct_of_mean"])
ax.set_ylabel("offset std as % of mean")
ax.set_title("A2: Spatial flatness of offset (lower = flatter)")
ax.tick_params(axis="x", rotation=45)

ax = axes[1, 0]
if len(df_a3):
    ax.bar(range(len(df_a3)), df_a3["highpass_corr"])
    ax.set_xticks(range(len(df_a3)))
    ax.set_xticklabels([f"{a}\nvs\n{b}" for a, b in zip(df_a3["date_a"], df_a3["date_b"])], fontsize=7)
ax.set_ylabel("high-pass correlation")
ax.set_title("A3: Cross-date detail stability")

ax = axes[1, 1]
if len(df_a4):
    ax.bar(df_a4["date"], df_a4["std_ratio_pred_over_target"])
    ax.axhline(1.0, color="r", linestyle="--")
ax.set_ylabel("pred_std / target_std")
ax.set_title("A4: Variance undershoot (UNet)")
ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(OUT / "phaseA_summary.png", dpi=120)
print(f"\nSaved: {OUT / 'phaseA_summary.png'}")
print("\n=== Phase A complete ===")
