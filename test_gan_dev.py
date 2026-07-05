import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from src import config
from src.dataset import make_loaders
from src.models import get_model
from src.models.gan import PatchDiscriminator
from src.train import masked_loss
from src.metrics import evaluate_pairs

def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1. - logits_real))
    loss_fake = torch.mean(F.relu(1. + logits_fake))
    return loss_real + loss_fake

def hinge_g_loss(logits_fake):
    return -torch.mean(logits_fake)

def train_gan_dev():
    heldout_date = '200522'
    epochs = 40
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    gen = get_model('unet').to(device)
    warm_start_path = config.MODELS_DIR / f"unet_fold_{heldout_date}.pt"
    if not warm_start_path.exists():
        raise FileNotFoundError(f"Missing warm start UNet checkpoint: {warm_start_path}")
    gen.load_state_dict(torch.load(warm_start_path, map_location=device))
    
    disc = PatchDiscriminator().to(device)
    
    opt_g = optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
    
    train_loader, val_loader = make_loaders(heldout_date)
    
    best_metrics = None
    
    print(f"Starting GAN dev-fold training on {heldout_date}")
    for epoch in range(epochs):
        gen.train()
        disc.train()
        
        g_adv_losses = []
        d_losses = []
        
        for modis, landsat, mask in train_loader:
            modis, landsat, mask = modis.to(device), landsat.to(device), mask.to(device)
            
            # --- Train Discriminator ---
            opt_d.zero_grad()
            with torch.no_grad():
                fake_landsat = gen(modis)
                
            logits_real = disc(modis, landsat)
            logits_fake = disc(modis, fake_landsat)
            d_loss = hinge_d_loss(logits_real, logits_fake)
            
            d_loss.backward()
            opt_d.step()
            
            # --- Train Generator ---
            opt_g.zero_grad()
            fake_landsat = gen(modis)
            logits_fake = disc(modis, fake_landsat)
            
            g_adv_loss = hinge_g_loss(logits_fake)
            g_pixel_loss = masked_loss(fake_landsat, landsat, mask, ssim_weight=0.1)
            
            g_loss = g_pixel_loss + 0.01 * g_adv_loss
            
            g_loss.backward()
            opt_g.step()
            
            d_losses.append(d_loss.item())
            g_adv_losses.append(g_adv_loss.item())
            
        avg_d_loss = np.mean(d_losses)
        avg_g_adv = np.mean(g_adv_losses)
        
        # Validation
        gen.eval()
        val_metrics_list = []
        with torch.no_grad():
            for i, (modis, landsat, mask) in enumerate(val_loader):
                modis, landsat, mask = modis.to(device), landsat.to(device), mask.to(device)
                fake_landsat = gen(modis)
                
                batch_metrics = evaluate_pairs(fake_landsat, landsat, mask)
                val_metrics_list.append(batch_metrics)
                
                # Save samples every 10 epochs
                if (epoch + 1) % 10 == 0 and i == 0:
                    fig, axes = plt.subplots(4, 4, figsize=(15, 15))
                    n_samples = min(4, modis.size(0))
                    for idx in range(n_samples):
                        m_viz = modis[idx, 0].cpu().numpy()
                        f_viz = fake_landsat[idx, 0].cpu().numpy()
                        l_viz = landsat[idx, 0].cpu().numpy()
                        err = f_viz - l_viz
                        
                        axes[idx, 0].imshow(m_viz, cmap='inferno')
                        axes[idx, 0].set_title("MODIS")
                        axes[idx, 1].imshow(f_viz, cmap='inferno')
                        axes[idx, 1].set_title("Generated (GAN)")
                        axes[idx, 2].imshow(l_viz, cmap='inferno')
                        axes[idx, 2].set_title("Landsat Target")
                        axes[idx, 3].imshow(err, cmap='RdBu_r', vmin=-3, vmax=3)
                        axes[idx, 3].set_title("Error")
                        
                        for ax in axes[idx]:
                            ax.axis('off')
                    
                    plt.tight_layout()
                    plt.savefig(config.COMPARISONS_DIR / f"gan_dev_samples_epoch{epoch+1}.png")
                    plt.close(fig)
                    
        agg_val_metrics = {}
        for k in val_metrics_list[0].keys():
            agg_val_metrics[k] = np.nanmean([m[k] for m in val_metrics_list])
            
        print(f"Epoch {epoch+1:03d} | D Loss: {avg_d_loss:.4f} | G Adv Loss: {avg_g_adv:.4f} | Val RMSE: {agg_val_metrics['rmse']:.4f}°C | Val Grad_Corr: {agg_val_metrics['grad_corr']:.5f}")
        
        if avg_d_loss < 0.05:
            print("[WARNING] Discriminator loss is collapsing toward 0 (trivially winning).")
            
        best_metrics = agg_val_metrics
        torch.save(gen.state_dict(), config.MODELS_DIR / f"unet_gan_dev_fold_{heldout_date}.pt")

    print("\n--- FINAL DEV FOLD METRICS ---")
    print(f"GAN RMSE: {best_metrics['rmse']:.4f} (Plain: 1.1740)")
    print(f"GAN MAE:  {best_metrics['mae']:.4f} (Plain: 0.8955)")
    print(f"GAN SSIM: {best_metrics['ssim']:.4f} (Plain: 0.9454)")
    print(f"GAN Grad Corr: {best_metrics['grad_corr']:.5f} (Plain: 0.00609)")
    
    if best_metrics['grad_corr'] > 0.00609 and best_metrics['rmse'] < 1.1740 * 1.10:
        print("\n>>> GATE PASSED: Grad corr improved and RMSE didn't worsen by >10% <<<")
    else:
        print("\n>>> GATE FAILED: Grad corr didn't improve OR RMSE got much worse <<<")

if __name__ == "__main__":
    train_gan_dev()
