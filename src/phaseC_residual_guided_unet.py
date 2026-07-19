"""
Phase C -- residual reframing (PRD fallback (b), never previously executed).

Same guided-UNet architecture/inputs as Phase B (MODIS + leave-one-out
cross-date reference channel), but the network no longer has to learn the
large scalar MODIS-Landsat offset itself. Instead:

    final_pred = model_output + bias_corrected(MODIS)

where bias_corrected(MODIS) = MODIS - mean_offset(train_dates only, LOSO-safe)
is the existing baseline (src/baselines.py). The network's raw output is
just the residual on top of that flat correction -- it only has to learn
local structure/detail, not the offset, which the previous end-to-end
target forced it to learn jointly.

Loss/metrics are computed on final_pred vs the true Landsat patch, exactly
as in Phase B -- only what the network's raw output represents changes.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from src import config
from src.data_io import list_pairs
from src.metrics import evaluate_pairs
from src.models.unet import UNet
from src.train import masked_loss
from src.baselines import _OFFSET_CACHE, bias_corrected  # reuse existing offset cache
from src.phaseB_guided_unet import make_guided_loaders, DATES


def get_offset_norm(train_dates):
    """Triggers baselines.py's cached offset computation, returns the scalar (normalized units)."""
    key = tuple(sorted(train_dates))
    if key not in _OFFSET_CACHE:
        dummy = torch.zeros(1)
        bias_corrected(dummy, train_dates)  # populates _OFFSET_CACHE as a side effect
    return _OFFSET_CACHE[key]


def train_residual_fold(heldout_date, max_epochs=30, patience=8, lr=1e-3):
    config.set_seed()
    train_dates = [d for d in DATES if d != heldout_date]
    offset_norm = get_offset_norm(train_dates)  # scalar, MODIS - Landsat, normalized units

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

    ckpt_path = config.MODELS_DIR / f"unet_residual_fold_{heldout_date}.pt"
    json_path = config.MODELS_DIR / f"unet_residual_fold_{heldout_date}.json"
    with open(json_path, "w") as f:
        json.dump({"model": "unet_residual", "heldout_date": heldout_date, "lr": lr,
                    "max_epochs": max_epochs, "patience": patience,
                    "offset_norm": float(offset_norm)}, f, indent=4)

    def reconstruct(x, raw_out):
        # x[:, 0:1] is the normalized MODIS channel; bias_corrected(MODIS) = MODIS - offset
        return raw_out + (x[:, 0:1, :, :] - offset_norm)

    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        train_losses = []
        for x, landsat, mask in train_loader:
            x, landsat, mask = x.to(device), landsat.to(device), mask.to(device)
            optimizer.zero_grad()
            raw_out = model(x)
            pred = reconstruct(x, raw_out)
            loss = masked_loss(pred, landsat, mask, ssim_weight=config.UNET_SSIM_WEIGHT)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        model.eval()
        val_losses, val_metrics_list = [], []
        with torch.no_grad():
            for x, landsat, mask in val_loader:
                x, landsat, mask = x.to(device), landsat.to(device), mask.to(device)
                raw_out = model(x)
                pred = reconstruct(x, raw_out)
                loss = masked_loss(pred, landsat, mask, ssim_weight=config.UNET_SSIM_WEIGHT)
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
    csv_path = config.COMPARISONS_DIR / f"curves_unet_residual_fold_{heldout_date}.csv"
    pd.DataFrame(log_rows).to_csv(csv_path, index=False)
    print(f"Fold {heldout_date} done in {elapsed:.1f}s. Best: {best_metrics}")
    return best_metrics, elapsed


if __name__ == "__main__":
    results = []
    t0 = time.time()
    for d in DATES:
        print(f"\n=== Residual-guided UNet fold: heldout={d} ===", flush=True)
        m, elapsed = train_residual_fold(d, max_epochs=30, patience=8, lr=1e-3)
        row = {"heldout_date": d, "train_seconds": elapsed}
        row.update(m)
        results.append(row)
        print(f"FOLD {d} DONE:", row, flush=True)

    df = pd.DataFrame(results)
    mean_row = {"heldout_date": "MEAN"}
    std_row = {"heldout_date": "STD"}
    for col in df.columns:
        if col != "heldout_date":
            mean_row[col] = df[col].mean()
            std_row[col] = df[col].std()
    df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    df.to_csv(config.COMPARISONS_DIR / "unet_residual_all_folds_summary.csv", index=False)
    print(f"\nTOTAL TIME MIN: {(time.time()-t0)/60}")
    print(df.to_string(index=False))
