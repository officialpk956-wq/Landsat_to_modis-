"""
Single combined comparison figure: MODIS | Guided UNet | STARFM | Landsat truth,
full scene on top, auto-located zoomed crop (highest-texture region) below --
built for showing the sharpness difference clearly even at LinkedIn's
compressed image size.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.ndimage import generic_filter

from src import config
from src.data_io import load_scene, list_pairs
from src.starfm_baseline import pick_references, starfm_predict

DATES = list_pairs()


def find_texture_crop(truth, mask, crop_size=160):
    """Locate the crop_size x crop_size window with the highest local std
    (most texture) within the valid area, via a coarse block scan."""
    h, w = truth.shape
    filled = np.where(mask, truth, np.nanmean(np.where(mask, truth, np.nan)))
    best_std, best_pos = -1, (0, 0)
    step = crop_size // 2
    for y in range(0, h - crop_size, step):
        for x in range(0, w - crop_size, step):
            block = filled[y:y+crop_size, x:x+crop_size]
            block_mask = mask[y:y+crop_size, x:x+crop_size]
            if block_mask.mean() < 0.9:
                continue
            s = block.std()
            if s > best_std:
                best_std, best_pos = s, (y, x)
    return best_pos


def make_comparison(heldout_date, crop_size=160):
    modis, mmask, _ = load_scene("modis", heldout_date)
    landsat, lmask, _ = load_scene("landsat", heldout_date)
    mask = mmask & lmask

    with rasterio.open(config.COMPARISONS_DIR / f"stitched_guided_{heldout_date}.tif") as src:
        unet_pred = src.read(1).astype(np.float32)

    train_dates = [d for d in DATES if d != heldout_date]
    ref_dates = pick_references(heldout_date, train_dates)
    fill = lambda a, m: np.where(m, a, np.nanmean(np.where(m, a, np.nan)))
    modis_f = fill(modis, mmask)
    reference_pairs = []
    for r in ref_dates:
        l_t0, m_t0, _ = load_scene("landsat", r)
        mo_t0, mm_t0, _ = load_scene("modis", r)
        reference_pairs.append((fill(l_t0, m_t0), fill(mo_t0, mm_t0)))
    starfm_pred = starfm_predict(reference_pairs, modis_f)

    y0, x0 = find_texture_crop(landsat, mask, crop_size)
    sl = (slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))

    panels_full = [modis, unet_pred, starfm_pred, landsat]
    titles = ["MODIS (input)", "Guided UNet", "STARFM", "Landsat (truth)"]

    vmin, vmax = np.nanpercentile(np.where(mask, landsat, np.nan), [2, 98])

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for i, (panel, title) in enumerate(zip(panels_full, titles)):
        viz = np.where(mask, panel, np.nan)
        axes[0, i].imshow(viz, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0, i].set_title(title, fontsize=14)
        axes[0, i].axis("off")
        rect = patches.Rectangle((x0, y0), crop_size, crop_size, linewidth=2,
                                  edgecolor="cyan", facecolor="none")
        axes[0, i].add_patch(rect)

        crop = panel[sl]
        axes[1, i].imshow(crop, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1, i].axis("off")
        for spine_ax in [axes[1, i]]:
            for side in ["top", "bottom", "left", "right"]:
                pass

    axes[1, 0].set_title("zoomed crop →", fontsize=11, loc="right", color="cyan")
    fig.suptitle(f"MODIS → Landsat thermal sharpening — scene {heldout_date}"
                 f"  (cyan box = zoom region below)", fontsize=16)
    plt.tight_layout()

    out_png = config.COMPARISONS_DIR / f"comparison_figure_{heldout_date}.png"
    plt.savefig(out_png, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_png}")
    return out_png


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="130222")
    parser.add_argument("--crop", type=int, default=160)
    args = parser.parse_args()
    make_comparison(args.date, args.crop)
