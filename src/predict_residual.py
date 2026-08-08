"""
Full-scene inference + re-stitching for the residual-reframed guided UNet
(Phase C, F14 -- the project's final best model).

Same Hann-window tiling/stitching as src/predict_guided.py, same 2-channel
(MODIS, cross-date reference) input as Phase B, but the model's raw output
is a RESIDUAL: final = raw_model_output + (MODIS_norm - offset_norm), where
offset_norm is the LOSO-safe bias-correction scalar (src/baselines.py,
same mechanism used during training in src/phaseC_residual_guided_unet.py).

Since the additive reconstruction term (MODIS_norm - offset_norm) is the
same at every pixel regardless of which overlapping tile predicted it, it's
mathematically equivalent (and simpler) to Hann-blend only the raw residual
outputs across tiles, then add the full-scene MODIS/offset term once at the
end, rather than reconstructing per-tile before blending.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src import config
from src.data_io import load_scene, HAS_RASTERIO, list_pairs
if HAS_RASTERIO:
    import rasterio
else:
    import tifffile

from src.models.unet import UNet
from src.metrics import evaluate_pairs
from src.phaseB_guided_unet import build_reference, DATES
from src.phaseC_residual_guided_unet import get_offset_norm


def get_pad(size, patch, stride):
    n = math.ceil(max(0, size - patch) / stride) + 1
    target = (n - 1) * stride + patch
    return target - size


def predict_residual_scene(model_ckpt_path, date):
    if str(date) not in Path(model_ckpt_path).name:
        raise ValueError(f"Checkpoint mismatch! Expected {date} in filename {model_ckpt_path}")

    train_dates = [d for d in DATES if d != date]
    offset_norm = get_offset_norm(train_dates)

    device = torch.device("cpu")
    model = UNet(in_channels=2).to(device)
    model.load_state_dict(torch.load(model_ckpt_path, map_location=device))
    model.eval()

    modis, valid_mask, meta = load_scene("modis", date)
    ref_full = build_reference(date, heldout_date=date)  # excludes `date` -> LOSO-safe for this fold

    modis_filled = np.nan_to_num(modis, nan=0.0)
    modis_norm = config.normalize(modis_filled)
    ref_norm = np.nan_to_num(ref_full, nan=0.0) / (config.T_MAX - config.T_MIN)

    h, w = modis_norm.shape
    pad_h = get_pad(h, config.PATCH, config.STRIDE_TRAIN)
    pad_w = get_pad(w, config.PATCH, config.STRIDE_TRAIN)

    modis_t = torch.from_numpy(modis_norm).unsqueeze(0).unsqueeze(0).float()
    ref_t = torch.from_numpy(ref_norm).unsqueeze(0).unsqueeze(0).float()
    input_t = torch.cat([modis_t, ref_t], dim=1)
    padded_input = torch.nn.functional.pad(input_t, (0, pad_w, 0, pad_h), mode="reflect")

    ph, pw = padded_input.shape[2], padded_input.shape[3]
    sum_buffer = torch.zeros((1, 1, ph, pw), device=device)
    weight_buffer = torch.zeros((1, 1, ph, pw), device=device)

    window_1d = np.hanning(config.PATCH)
    window_2d = torch.from_numpy(np.outer(window_1d, window_1d)).float().to(device)
    window_2d = window_2d.unsqueeze(0).unsqueeze(0)

    batch_size = config.BATCH
    patches, coords = [], []

    with torch.no_grad():
        for y in range(0, ph - config.PATCH + 1, config.STRIDE_TRAIN):
            for x in range(0, pw - config.PATCH + 1, config.STRIDE_TRAIN):
                patch = padded_input[:, :, y:y+config.PATCH, x:x+config.PATCH]
                patches.append(patch)
                coords.append((y, x))
                if len(patches) == batch_size:
                    batch_in = torch.cat(patches, dim=0)
                    raw_out = model(batch_in)  # residual, not final prediction
                    for i in range(len(patches)):
                        cy, cx = coords[i]
                        pred = raw_out[i:i+1]
                        sum_buffer[:, :, cy:cy+config.PATCH, cx:cx+config.PATCH] += pred * window_2d
                        weight_buffer[:, :, cy:cy+config.PATCH, cx:cx+config.PATCH] += window_2d
                    patches, coords = [], []
        if patches:
            batch_in = torch.cat(patches, dim=0)
            raw_out = model(batch_in)
            for i in range(len(patches)):
                cy, cx = coords[i]
                pred = raw_out[i:i+1]
                sum_buffer[:, :, cy:cy+config.PATCH, cx:cx+config.PATCH] += pred * window_2d
                weight_buffer[:, :, cy:cy+config.PATCH, cx:cx+config.PATCH] += window_2d

    weight_buffer = torch.clamp(weight_buffer, min=1e-8)
    blended_residual_padded = sum_buffer / weight_buffer
    blended_residual = blended_residual_padded[0, 0, :h, :w].cpu().numpy()

    # Reconstruct: residual + bias-corrected MODIS (same additive term at every pixel)
    final_pred_norm = blended_residual + (modis_norm - offset_norm)
    final_pred = config.denormalize(final_pred_norm)

    final_pred_out = final_pred.copy()
    final_pred_out[~valid_mask] = config.NODATA_THRESHOLD

    out_tif = config.COMPARISONS_DIR / f"stitched_residual_{date}.tif"
    out_png = config.COMPARISONS_DIR / f"stitched_residual_{date}.png"

    if HAS_RASTERIO:
        src_path = config.MODIS_DIR / f"Modis_{date}_LST.tif"
        with rasterio.open(src_path) as src:
            profile = src.profile
        profile.update(dtype=rasterio.float32, count=1, nodata=config.NODATA_THRESHOLD)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(final_pred_out, 1)
    else:
        tifffile.imwrite(out_tif, final_pred_out)

    landsat, landsat_mask, _ = load_scene("landsat", date)
    final_mask = valid_mask & landsat_mask

    modis_viz = np.where(final_mask, modis, np.nan)
    pred_viz = np.where(final_mask, final_pred, np.nan)
    landsat_viz = np.where(final_mask, landsat, np.nan)
    error_viz = np.where(final_mask, final_pred - landsat, np.nan)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    vmin, vmax = np.nanpercentile(landsat_viz, [2, 98])
    im0 = axes[0].imshow(modis_viz, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"MODIS ({date})")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].imshow(pred_viz, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[1].set_title("Stitched Residual-Guided UNet")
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
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    final_pred_norm_eval = config.normalize(final_pred)
    landsat_norm = config.normalize(landsat)
    metrics = evaluate_pairs(final_pred_norm_eval, landsat_norm, final_mask)
    metrics["heldout_date"] = date
    return metrics


if __name__ == "__main__":
    dates = list_pairs()
    all_metrics = []
    print("Starting residual-guided full-scene inference and re-stitching...")
    for d in dates:
        ckpt = config.MODELS_DIR / f"unet_residual_fold_{d}.pt"
        if not ckpt.exists():
            print(f"Skipping {d}, no checkpoint found.")
            continue
        print(f"Processing scene {d}...")
        m = predict_residual_scene(ckpt, d)
        all_metrics.append(m)

    if all_metrics:
        df = pd.DataFrame(all_metrics)
        mean_row = {"heldout_date": "MEAN"}
        std_row = {"heldout_date": "STD"}
        for col in df.columns:
            if col != "heldout_date":
                mean_row[col] = df[col].mean()
                std_row[col] = df[col].std()
        df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
        out_csv = config.COMPARISONS_DIR / "fullscene_metrics_residual.csv"
        df.to_csv(out_csv, index=False)
        print(f"Saved residual fullscene metrics to {out_csv}")
        print(df.to_string(index=False))
