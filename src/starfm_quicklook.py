"""Generate a 4-panel quicklook (MODIS | STARFM prediction | Landsat truth |
error map) for one or more dates, reusing the multi-reference STARFM
functions in starfm_baseline.py without modifying that file."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt

from src import config
from src.data_io import load_scene, list_pairs
from src.starfm_baseline import pick_references, starfm_predict

DATES = list_pairs()


def make_quicklook(heldout_date):
    train_dates = [d for d in DATES if d != heldout_date]
    ref_dates = pick_references(heldout_date, train_dates)

    modis_d, mmask_d, _ = load_scene("modis", heldout_date)
    landsat_d, lmask_d, _ = load_scene("landsat", heldout_date)

    fill = lambda a, m: np.where(m, a, np.nanmean(np.where(m, a, np.nan)))
    modis_d_f = fill(modis_d, mmask_d)

    reference_pairs = []
    for r in ref_dates:
        landsat_t0, mask_t0, _ = load_scene("landsat", r)
        modis_t0, mmask_t0, _ = load_scene("modis", r)
        reference_pairs.append((fill(landsat_t0, mask_t0), fill(modis_t0, mmask_t0)))

    pred = starfm_predict(reference_pairs, modis_d_f)

    mask = mmask_d & lmask_d
    modis_viz = np.where(mask, modis_d, np.nan)
    pred_viz = np.where(mask, pred, np.nan)
    landsat_viz = np.where(mask, landsat_d, np.nan)
    error_viz = np.where(mask, pred - landsat_d, np.nan)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    vmin, vmax = np.nanpercentile(landsat_viz, [2, 98])

    im0 = axes[0].imshow(modis_viz, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"MODIS ({heldout_date})")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(pred_viz, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"STARFM prediction (refs: {','.join(ref_dates)})")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(landsat_viz, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[2].set_title("Landsat Target")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    abs_max = min(np.nanmax(np.abs(error_viz)), 10.0)
    im3 = axes[3].imshow(error_viz, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max)
    axes[3].set_title("Error (Pred - Target)")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    out_png = config.COMPARISONS_DIR / f"starfm_quicklook_{heldout_date}.png"
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_png}")
    return out_png


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", nargs="+", default=["141222"])
    args = parser.parse_args()
    for d in args.dates:
        make_quicklook(d)
