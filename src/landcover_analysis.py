"""
Pulls ESA WorldCover (10m, 2021, public S3, no auth) for the project's AOI
via a windowed read (no full download), resamples it onto each scene's
30m Landsat grid, and tests F10's hypothesis directly: does land cover
class explain the spatial structure of the MODIS-Landsat offset?

ESA WorldCover classes: 10 Tree cover, 20 Shrubland, 30 Grassland,
40 Cropland, 50 Built-up, 60 Bare/sparse vegetation, 70 Snow/ice,
80 Water bodies, 90 Herbaceous wetland, 95 Mangroves, 100 Moss/lichen.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt

from src import config
from src.data_io import load_scene, list_pairs

WORLDCOVER_URL = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
                   "v200/2021/map/ESA_WorldCover_10m_2021_v200_N21E084_Map.tif")

CLASS_NAMES = {
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
    50: "Built-up", 60: "Bare/sparse veg", 70: "Snow/ice", 80: "Water",
    90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss/lichen", 0: "No data",
}

DATES = list_pairs()


def get_landcover_for_scene(date):
    """Reproject/resample WorldCover onto this scene's exact 30m grid."""
    with rasterio.open(f"Data/Landsat/Landsat_{date}_LST.tif") as ref:
        dst_crs, dst_transform = ref.crs, ref.transform
        h, w = ref.height, ref.width

    dst = np.zeros((h, w), dtype=np.uint8)
    with rasterio.open(WORLDCOVER_URL) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
        )
    return dst


def main():
    rows = []
    lc_cache = {}
    for d in DATES:
        print(f"Fetching land cover for {d} ...", flush=True)
        lc_cache[d] = get_landcover_for_scene(d)

    # Per-date class composition
    print("\n=== Land cover composition per scene ===")
    comp_rows = []
    for d in DATES:
        lc = lc_cache[d]
        _, mask, _ = load_scene("landsat", d)
        valid_lc = lc[mask]
        total = len(valid_lc)
        row = {"date": d}
        for cls, name in CLASS_NAMES.items():
            pct = 100 * np.sum(valid_lc == cls) / total if total else 0
            if pct > 0.5:
                row[name] = round(pct, 1)
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows).fillna(0)
    print(comp_df.to_string(index=False))
    comp_df.to_csv(config.COMPARISONS_DIR / "landcover_composition.csv", index=False)

    # Does land cover class explain per-pixel offset structure? (tests F10 directly)
    print("\n=== Offset (MODIS-Landsat) by land cover class, per date ===")
    offset_rows = []
    for d in DATES:
        landsat, lmask, _ = load_scene("landsat", d)
        modis, mmask, _ = load_scene("modis", d)
        mask = lmask & mmask
        offset = modis - landsat
        lc = lc_cache[d]
        for cls, name in CLASS_NAMES.items():
            cls_mask = mask & (lc == cls)
            if cls_mask.sum() < 100:  # skip classes with too few pixels to be meaningful
                continue
            offset_rows.append({
                "date": d, "class": name,
                "mean_offset": offset[cls_mask].mean(),
                "std_offset": offset[cls_mask].std(),
                "n_pixels": int(cls_mask.sum()),
            })
    offset_df = pd.DataFrame(offset_rows)
    print(offset_df.to_string(index=False))
    offset_df.to_csv(config.COMPARISONS_DIR / "offset_by_landcover.csv", index=False)

    # ANOVA-style check: does class membership explain offset variance within each scene?
    print("\n=== Within-scene offset variance explained by land cover class (eta-squared) ===")
    eta_rows = []
    for d in DATES:
        landsat, lmask, _ = load_scene("landsat", d)
        modis, mmask, _ = load_scene("modis", d)
        mask = lmask & mmask
        offset = modis - landsat
        lc = lc_cache[d]
        valid_offset = offset[mask]
        valid_lc = lc[mask]
        grand_mean = valid_offset.mean()
        ss_total = np.sum((valid_offset - grand_mean) ** 2)
        ss_between = 0.0
        for cls in np.unique(valid_lc):
            cls_vals = valid_offset[valid_lc == cls]
            if len(cls_vals) < 100:
                continue
            ss_between += len(cls_vals) * (cls_vals.mean() - grand_mean) ** 2
        eta_sq = ss_between / ss_total if ss_total > 0 else np.nan
        eta_rows.append({"date": d, "eta_squared": eta_sq})
        print(f"  {d}: eta^2 = {eta_sq:.4f}  ({'240223 anomaly fold' if d=='240223' else ''})")

    eta_df = pd.DataFrame(eta_rows)
    eta_df.to_csv(config.COMPARISONS_DIR / "landcover_eta_squared.csv", index=False)

    # Quicklook figure: land cover map for the 240223 scene alongside its offset map
    landsat, lmask, _ = load_scene("landsat", "240223")
    modis, mmask, _ = load_scene("modis", "240223")
    mask = lmask & mmask
    offset = np.where(mask, modis - landsat, np.nan)
    lc_viz = np.where(mask, lc_cache["240223"], np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im0 = axes[0].imshow(lc_viz, cmap="tab20")
    axes[0].set_title("Land cover (240223 scene)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(offset, cmap="RdBu_r", vmin=-10, vmax=10)
    axes[1].set_title("MODIS-Landsat offset (240223)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(config.COMPARISONS_DIR / "landcover_vs_offset_240223.png", dpi=150)
    print(f"\nSaved: {config.COMPARISONS_DIR / 'landcover_vs_offset_240223.png'}")


if __name__ == "__main__":
    main()
