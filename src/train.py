import sys
import json
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path

# Add project root
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_io import list_pairs
from src.dataset import make_loaders
from src.metrics import evaluate_pairs
from src.models import get_model
import math
import torch.nn.functional as F

def create_window(window_size, channel=1):
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss/gauss.sum()
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def masked_loss(pred, target, mask, ssim_weight=0.0):
    """
    Computes L1 loss only on valid pixels, with optional SSIM term.
    """
    # L1 Loss
    diff = torch.abs(pred - target)
    valid_diff = diff[mask]
    if valid_diff.numel() == 0:
        l1_loss = torch.tensor(0.0, device=pred.device, requires_grad=True)
    else:
        l1_loss = valid_diff.mean()
        
    if ssim_weight <= 0.0:
        return l1_loss
        
    # SSIM Loss
    window_size = 11
    channel = pred.size(1)
    window = create_window(window_size, channel).to(pred.device)
    
    mu1 = F.conv2d(pred, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(target, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    # Masking SSIM
    if mask is not None and mask.sum() > 0:
        # Avoid indexing issues by multiplying by float mask
        ssim_val = (ssim_map * mask.float()).sum() / mask.float().sum()
    else:
        ssim_val = ssim_map.mean()
        
    ssim_loss = 1 - ssim_val
    
    return l1_loss + ssim_weight * ssim_loss

def train_fold(model_name, heldout_date, max_epochs=None, patience=None, subset_limit=None, lr=None, ssim_weight=0.0, input_mode='plain'):
    config.set_seed()
    
    epochs = max_epochs if max_epochs is not None else config.MAX_EPOCHS
    pat = patience if patience is not None else config.PATIENCE
    
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\n--- Training Fold (heldout={heldout_date}) ---")
    
    train_loader, val_loader = make_loaders(heldout_date, input_mode=input_mode)
    
    # Optional subset limit for smoke tests
    if subset_limit is not None:
        print(f"SMOKE TEST: Limiting dataset to {subset_limit} batches")
        # Overriding loaders temporarily
        train_loader.dataset.index = train_loader.dataset.index[:subset_limit * config.BATCH]
        val_loader.dataset.index = val_loader.dataset.index[:subset_limit * config.BATCH]
        
    model = get_model(model_name, in_channels=3 if input_mode == 'doy' else 1)
    # CPU only
    device = torch.device('cpu')
    model = model.to(device)
    
    lr = lr if lr is not None else config.LR
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_l1 = float('inf')
    epochs_without_improvement = 0
    
    log_rows = []
    
    # Checkpoint paths
    prefix = f"{model_name}_doy" if input_mode == 'doy' else model_name
    ckpt_path = config.MODELS_DIR / f"{prefix}_fold_{heldout_date}.pt"
    json_path = config.MODELS_DIR / f"{prefix}_fold_{heldout_date}.json"
    
    # Save config
    run_config = {
        'model': model_name,
        'heldout_date': heldout_date,
        'lr': config.LR,
        'weight_decay': config.WEIGHT_DECAY,
        'batch_size': config.BATCH,
        'patch_size': config.PATCH,
        'stride': config.STRIDE_TRAIN,
        'max_epochs': epochs,
        'patience': pat,
        'seed': config.SEED
    }
    with open(json_path, 'w') as f:
        json.dump(run_config, f, indent=4)
        
    best_metrics = None
    
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for modis, landsat, mask in train_loader:
            modis, landsat, mask = modis.to(device), landsat.to(device), mask.to(device)
            
            optimizer.zero_grad()
            pred = model(modis)
            loss = masked_loss(pred, landsat, mask, ssim_weight=ssim_weight)
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
        scheduler.step()
        
        # Validation
        model.eval()
        val_losses = []
        val_metrics_list = []
        
        with torch.no_grad():
            for modis, landsat, mask in val_loader:
                modis, landsat, mask = modis.to(device), landsat.to(device), mask.to(device)
                pred = model(modis)
                loss = masked_loss(pred, landsat, mask, ssim_weight=ssim_weight)
                val_losses.append(loss.item())
                
                # evaluate_pairs internally denormalizes and computes physical metrics
                batch_metrics = evaluate_pairs(pred, landsat, mask)
                val_metrics_list.append(batch_metrics)
                
        # Aggregate val metrics
        avg_train_loss = np.mean(train_losses) if len(train_losses) > 0 else 0
        avg_val_loss = np.mean(val_losses) if len(val_losses) > 0 else 0
        
        agg_val_metrics = {}
        if len(val_metrics_list) > 0:
            for k in val_metrics_list[0].keys():
                agg_val_metrics[k] = np.nanmean([m[k] for m in val_metrics_list])
        else:
            agg_val_metrics = {'rmse': 0, 'mae': 0, 'bias': 0, 'psnr': 0, 'ssim': 0, 'grad_corr': 0}
            
        print(f"Epoch {epoch+1:03d}/{epochs:03d} | Train L1: {avg_train_loss:.4f} | Val L1: {avg_val_loss:.4f} | Val RMSE: {agg_val_metrics['rmse']:.4f}°C")
        
        row = {'epoch': epoch + 1, 'train_loss': avg_train_loss, 'val_loss': avg_val_loss}
        row.update(agg_val_metrics)
        log_rows.append(row)
        
        # Early stopping logic (based on normalized val L1 loss)
        if avg_val_loss < best_val_l1:
            best_val_l1 = avg_val_loss
            epochs_without_improvement = 0
            best_metrics = agg_val_metrics
            torch.save(model.state_dict(), ckpt_path)
            # print("  [New Best Checkpoint]")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= pat:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
                
    # Save log
    csv_path = config.COMPARISONS_DIR / f"curves_{prefix}_fold_{heldout_date}.csv"
    pd.DataFrame(log_rows).to_csv(csv_path, index=False)
    
    return best_metrics

def train_all_folds(model_name, subset_limit=None, max_epochs=None, patience=None, input_mode='plain'):
    all_dates = list_pairs()
    summary_results = []
    
    start_time = time.time()
    
    for i, heldout_date in enumerate(all_dates):
        print(f"\n[{i+1}/{len(all_dates)}] Training fold with heldout date: {heldout_date}")
        
        # Use UNet specific frozen config if applicable
        lr = config.UNET_LR if model_name == 'unet' else config.LR
        ssim_weight = config.UNET_SSIM_WEIGHT if model_name == 'unet' else 0.0
        
        best_metrics = train_fold(model_name, heldout_date, max_epochs=max_epochs, patience=patience, subset_limit=subset_limit, lr=lr, ssim_weight=ssim_weight, input_mode=input_mode)
        
        row = {'heldout_date': heldout_date}
        if best_metrics:
            row.update(best_metrics)
        summary_results.append(row)
        
        # Runtime guard after first fold
        if i == 0:
            fold_time = time.time() - start_time
            total_est = fold_time * len(all_dates)
            print(f"\n[RUNTIME GUARD] Fold 1 took {fold_time:.1f}s.")
            print(f"[RUNTIME GUARD] Extrapolated total for {len(all_dates)} folds: {total_est/60:.1f} mins ({total_est/3600:.2f} hours).")
            
    # Save summary
    df = pd.DataFrame(summary_results)
    
    # Compute mean/std row
    mean_row = {'heldout_date': 'MEAN'}
    std_row = {'heldout_date': 'STD'}
    for col in df.columns:
        if col != 'heldout_date':
            mean_row[col] = df[col].mean()
            std_row[col] = df[col].std()
            
    df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    prefix = f"{model_name}_doy" if input_mode == 'doy' else model_name
    summary_path = config.COMPARISONS_DIR / f"{prefix}_all_folds_summary.csv"
    df.to_csv(summary_path, index=False)
    print(f"\nSaved master summary: {summary_path}")
