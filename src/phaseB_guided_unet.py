"""
Phase B — Reference-guided UNet.

Motivated directly by Phase A finding A3: cross-date high-pass spatial
detail correlates at 0.66-0.89 (mean 0.76) between different dates of the
SAME site. The current UNet (Step 8) never sees this signal - it only sees
the current date's blocky MODIS. This experiment gives the model a second
input channel: a leave-one-out reference high-pass image built ONLY from
OTHER training dates of the same site (same scene shape/group), so the
model can copy stable spatial texture and use MODIS only for the thermal
level (offset), rather than hallucinating detail from a blocky image alone.

LOSO-safety: for fold heldout=h, the reference for ANY date d (train or val)
is built by averaging the high-pass Landsat of the other dates in d's
site-group, ALWAYS excluding both d itself and h. This guarantees the
held-out scene's true pixels are never seen at any point during that fold's
training, exactly as strict as the original LOSO protocol.

Also adds a small Sobel gradient-L1 loss term (Approach 3) - directly
optimizes the thing grad_corr measures, unlike the failed adversarial loss
in Step 10, and is fully differentiable/stable.
"""
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import uniform_filter

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_io import load_scene, list_pairs
from src.dataset import build_index, apply_dihedral_augment
from src.metrics import evaluate_pairs
from src.models.unet import UNet
from src.train import masked_loss

DATES = list_pairs()
SITE_GROUPS = {}
for d in DATES:
    SITE_GROUPS.setdefault(config.SCENES[d], []).append(d)
SITE_GROUPS = list(SITE_GROUPS.values())

_SCENE_CACHE = {}
_HP_CACHE = {}


def get_scene(sensor, date):
    key = (sensor, date)
    if key not in _SCENE_CACHE:
        data, mask, _ = load_scene(sensor, date)
        _SCENE_CACHE[key] = (data, mask)
    return _SCENE_CACHE[key]


def get_highpass(date):
    if date not in _HP_CACHE:
        landsat, mask = get_scene("landsat", date)
        filled = np.where(mask, landsat, np.nanmean(landsat[mask]))
        low = uniform_filter(filled, size=31)
        hp = filled - low
        _HP_CACHE[date] = hp
    return _HP_CACHE[date]


def group_of(date):
    for g in SITE_GROUPS:
        if date in g:
            return g
    raise ValueError(date)


def build_reference(date, heldout_date):
    """Leave-one-out average high-pass reference for `date`, excluding
    `date` itself AND the globally held-out date, from the same site group.
    """
    g = group_of(date)
    others = [d for d in g if d != date and d != heldout_date]
    if not others:
        # No other same-group date available (shouldn't happen: smallest
        # group has 3 members, so at most 1 is excluded as heldout, leaving >=1).
        return np.zeros_like(get_highpass(date))
    stack = np.stack([get_highpass(d) for d in others], axis=0)
    return np.mean(stack, axis=0)


# Sobel kernels for the gradient loss (fixed, not learned)
_SOBEL_X = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32).view(1, 1, 3, 3)


def gradient_l1_loss(pred, target, mask):
    gx_p = F.conv2d(pred, _SOBEL_X, padding=1)
    gy_p = F.conv2d(pred, _SOBEL_Y, padding=1)
    gx_t = F.conv2d(target, _SOBEL_X, padding=1)
    gy_t = F.conv2d(target, _SOBEL_Y, padding=1)
    grad_p = torch.sqrt(gx_p ** 2 + gy_p ** 2 + 1e-6)
    grad_t = torch.sqrt(gx_t ** 2 + gy_t ** 2 + 1e-6)
    diff = torch.abs(grad_p - grad_t)
    valid = diff[mask]
    if valid.numel() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return valid.mean()


class GuidedPatchDataset(Dataset):
    def __init__(self, dates, heldout_date, augment=False):
        self.dates = dates
        self.heldout_date = heldout_date
        self.augment = augment
        self.index, _ = build_index(dates)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        date, row, col = self.index[idx]
        patch_size = config.PATCH

        modis_data, _ = get_scene("modis", date)
        landsat_data, mask_data = get_scene("landsat", date)
        ref_full = build_reference(date, self.heldout_date)

        modis_patch = modis_data[row:row+patch_size, col:col+patch_size].copy()
        landsat_patch = landsat_data[row:row+patch_size, col:col+patch_size].copy()
        mask_patch = mask_data[row:row+patch_size, col:col+patch_size].copy()
        ref_patch = ref_full[row:row+patch_size, col:col+patch_size].copy()

        valid_modis = modis_patch[mask_patch]
        modis_patch[~mask_patch] = np.mean(valid_modis) if len(valid_modis) else 0
        valid_landsat = landsat_patch[mask_patch]
        landsat_patch[~mask_patch] = np.mean(valid_landsat) if len(valid_landsat) else 0
        valid_ref = ref_patch[mask_patch]
        ref_patch[~mask_patch] = np.mean(valid_ref) if len(valid_ref) else 0

        modis_patch = config.normalize(modis_patch)
        landsat_patch = config.normalize(landsat_patch)
        # Reference is a difference field (already ~zero mean); scale it by
        # the same denominator as normalize() but without the T_MIN shift.
        ref_patch = ref_patch / (config.T_MAX - config.T_MIN)

        if self.augment:
            import random
            aug_idx = random.randint(0, 7)
            modis_patch, landsat_patch, mask_patch = apply_dihedral_augment(
                modis_patch, landsat_patch, mask_patch, aug_idx)
            ref_patch, _, _ = apply_dihedral_augment(ref_patch, ref_patch, mask_patch, aug_idx)

        input_2c = np.stack([modis_patch, ref_patch], axis=0)
        input_tensor = torch.from_numpy(input_2c).float()
        landsat_tensor = torch.from_numpy(landsat_patch).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask_patch).unsqueeze(0).bool()
        return input_tensor, landsat_tensor, mask_tensor


def make_guided_loaders(heldout_date):
    config.set_seed()
    train_dates = [d for d in DATES if d != heldout_date]
    train_ds = GuidedPatchDataset(train_dates, heldout_date, augment=True)
    val_ds = GuidedPatchDataset([heldout_date], heldout_date, augment=False)
    train_loader = DataLoader(train_ds, batch_size=config.BATCH, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH, shuffle=False, drop_last=False)
    return train_loader, val_loader


def train_guided_fold(heldout_date, max_epochs=60, patience=10, grad_weight=0.05, lr=1e-3):
    config.set_seed()
    train_loader, val_loader = make_guided_loaders(heldout_date)
    model = UNet(in_channels=2)
    device = torch.device("cpu")
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val_l1 = float("inf")
    epochs_without_improvement = 0
    best_metrics = None
    log_rows = []

    ckpt_path = config.MODELS_DIR / f"unet_guided_fold_{heldout_date}.pt"
    json_path = config.MODELS_DIR / f"unet_guided_fold_{heldout_date}.json"
    with open(json_path, "w") as f:
        json.dump({
            "model": "unet_guided", "heldout_date": heldout_date, "lr": lr,
            "max_epochs": max_epochs, "patience": patience, "grad_weight": grad_weight,
        }, f, indent=4)

    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        train_losses = []
        for x, landsat, mask in train_loader:
            x, landsat, mask = x.to(device), landsat.to(device), mask.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = masked_loss(pred, landsat, mask, ssim_weight=config.UNET_SSIM_WEIGHT)
            loss = loss + grad_weight * gradient_l1_loss(pred, landsat, mask)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        model.eval()
        val_losses = []
        val_metrics_list = []
        with torch.no_grad():
            for x, landsat, mask in val_loader:
                x, landsat, mask = x.to(device), landsat.to(device), mask.to(device)
                pred = model(x)
                loss = masked_loss(pred, landsat, mask, ssim_weight=config.UNET_SSIM_WEIGHT)
                loss = loss + grad_weight * gradient_l1_loss(pred, landsat, mask)
                val_losses.append(loss.item())
                val_metrics_list.append(evaluate_pairs(pred, landsat, mask))

        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        agg_val_metrics = {k: np.nanmean([m[k] for m in val_metrics_list]) for k in val_metrics_list[0]}

        print(f"Epoch {epoch+1:03d}/{max_epochs} | Train {avg_train_loss:.4f} | Val {avg_val_loss:.4f} "
              f"| RMSE {agg_val_metrics['rmse']:.3f} | grad_corr {agg_val_metrics['grad_corr']:.4f}")

        row = {"epoch": epoch + 1, "train_loss": avg_train_loss, "val_loss": avg_val_loss}
        row.update(agg_val_metrics)
        log_rows.append(row)

        if avg_val_loss < best_val_l1:
            best_val_l1 = avg_val_loss
            epochs_without_improvement = 0
            best_metrics = agg_val_metrics
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    elapsed = time.time() - t0
    csv_path = config.COMPARISONS_DIR / f"curves_unet_guided_fold_{heldout_date}.csv"
    pd.DataFrame(log_rows).to_csv(csv_path, index=False)
    print(f"Fold {heldout_date} done in {elapsed:.1f}s. Best: {best_metrics}")
    return best_metrics, elapsed


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=str, default=None, help="single date to run (dev test)")
    parser.add_argument("--all", action="store_true", help="run all 7 LOSO folds")
    parser.add_argument("--max_epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    if args.all:
        results = []
        total_t0 = time.time()
        for d in DATES:
            print(f"\n=== Guided UNet fold: heldout={d} ===")
            m, elapsed = train_guided_fold(d, max_epochs=args.max_epochs, patience=args.patience)
            row = {"heldout_date": d, "train_seconds": elapsed}
            row.update(m)
            results.append(row)
        df = pd.DataFrame(results)
        mean_row = {"heldout_date": "MEAN"}
        std_row = {"heldout_date": "STD"}
        for col in df.columns:
            if col not in ("heldout_date",):
                mean_row[col] = df[col].mean()
                std_row[col] = df[col].std()
        df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
        df.to_csv(config.COMPARISONS_DIR / "unet_guided_all_folds_summary.csv", index=False)
        print(f"\nTotal time: {(time.time()-total_t0)/60:.1f} min")
        print(df.to_string(index=False))
    elif args.fold:
        train_guided_fold(args.fold, max_epochs=args.max_epochs, patience=args.patience)
    else:
        print("Specify --fold <date> for a dev run or --all for full LOSO.")
