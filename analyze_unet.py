import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from src import config
from src.data_io import load_scene
from src.models import get_model

def main():
    # 1. Master Table
    baselines_path = config.COMPARISONS_DIR / "baselines_summary.csv"
    srcnn_path = config.COMPARISONS_DIR / "srcnn_all_folds_summary.csv"
    unet_path = config.COMPARISONS_DIR / "unet_all_folds_summary.csv"
    
    if not unet_path.exists():
        print("unet_all_folds_summary.csv not found!")
        return
        
    df_base = pd.read_csv(baselines_path)
    df_srcnn = pd.read_csv(srcnn_path)
    df_unet = pd.read_csv(unet_path)
    
    metrics = ['rmse', 'mae', 'bias', 'psnr', 'ssim', 'grad_corr']
    comp_rows = []
    
    for _, row in df_base.iterrows():
        comp_row = {'Model': row['baseline']}
        for m in metrics:
            comp_row[f"{m}_mean"] = row[f"{m}_mean"]
            comp_row[f"{m}_std"] = row[f"{m}_std"]
        comp_rows.append(comp_row)
        
    srcnn_mean = df_srcnn[df_srcnn['heldout_date'] == 'MEAN'].iloc[0]
    srcnn_std = df_srcnn[df_srcnn['heldout_date'] == 'STD'].iloc[0]
    srcnn_row = {'Model': 'SRCNN'}
    for m in metrics:
        srcnn_row[f"{m}_mean"] = srcnn_mean[m]
        srcnn_row[f"{m}_std"] = srcnn_std[m]
    comp_rows.append(srcnn_row)
    
    unet_mean = df_unet[df_unet['heldout_date'] == 'MEAN'].iloc[0]
    unet_std = df_unet[df_unet['heldout_date'] == 'STD'].iloc[0]
    unet_row = {'Model': 'unet'}
    for m in metrics:
        unet_row[f"{m}_mean"] = unet_mean[m]
        unet_row[f"{m}_std"] = unet_std[m]
    comp_rows.append(unet_row)
    
    df_comp = pd.DataFrame(comp_rows)
    master_path = config.COMPARISONS_DIR / "master_table.csv"
    df_comp.to_csv(master_path, index=False)
    
    print("\n=== Master Table ===")
    print(df_comp.to_string(index=False))
    
    # 2. Per-fold bias inspection
    print("\n=== Per-Fold Bias Inspection ===")
    dates = [str(x) for x in df_unet['heldout_date'] if x not in ['MEAN', 'STD']]
    
    for date in dates:
        base_fold = pd.read_csv(config.COMPARISONS_DIR / f"baselines_fold_{date}.csv")
        raw_offset = base_fold[base_fold['baseline'] == 'identity'].iloc[0]['bias']
        
        unet_bias = df_unet[df_unet['heldout_date'] == date].iloc[0]['bias']
        print(f"Fold {date}: Raw Offset (MODIS-Landsat) = {raw_offset:.4f} °C  |  UNet Bias = {unet_bias:.4f} °C")
        
    # 3. 4-panel figures
    device = torch.device('cpu')
    model = get_model('unet').to(device)
    model.eval()
    
    print("\nGenerating figures...")
    for date in dates:
        ckpt_path = config.MODELS_DIR / f"unet_fold_{date}.pt"
        if not ckpt_path.exists():
            continue
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        
        modis, mask, _ = load_scene('modis', date)
        landsat, mask2, _ = load_scene('landsat', date)
        valid_mask = mask & mask2
        
        modis_t = torch.from_numpy(config.normalize(modis)).unsqueeze(0).unsqueeze(0).float()
        
        # Pad to multiple of 8 for UNet
        h, w = modis_t.shape[2:]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        modis_t = torch.nn.functional.pad(modis_t, (0, pad_w, 0, pad_h), mode='reflect')
        
        with torch.no_grad():
            pred_t = model(modis_t)
            
        # Crop back to original size
        pred_t = pred_t[:, :, :h, :w]
        pred = config.denormalize(pred_t.squeeze().numpy())
        
        modis_viz = np.where(valid_mask, modis, np.nan)
        pred_viz = np.where(valid_mask, pred, np.nan)
        landsat_viz = np.where(valid_mask, landsat, np.nan)
        error_viz = np.where(valid_mask, pred - landsat, np.nan)
        
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        vmin, vmax = np.nanpercentile(landsat_viz, [2, 98])
        
        im0 = axes[0].imshow(modis_viz, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[0].set_title(f"MODIS ({date})")
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
        
        im1 = axes[1].imshow(pred_viz, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[1].set_title("UNet Pred")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        
        im2 = axes[2].imshow(landsat_viz, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[2].set_title("Landsat Target")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        
        abs_max = np.nanmax(np.abs(error_viz))
        abs_max = min(abs_max, 10.0) 
        im3 = axes[3].imshow(error_viz, cmap='RdBu_r', vmin=-abs_max, vmax=abs_max)
        axes[3].set_title("Error (Pred - Target)")
        plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
        
        for ax in axes:
            ax.axis('off')
            
        plt.tight_layout()
        plt.savefig(config.COMPARISONS_DIR / f"unet_result_{date}.png", dpi=150)
        plt.close(fig)
    print("Done!")

if __name__ == "__main__":
    main()
