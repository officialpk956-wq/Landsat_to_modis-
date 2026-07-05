import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import random
import numpy as np
import matplotlib.pyplot as plt
from src import config
from src.data_io import list_pairs
from src.dataset import build_index, get_sample, apply_dihedral_augment

def main():
    config.set_seed()
    
    dates = list_pairs()
    print("Building index over all 7 dates...")
    index, counts = build_index(dates)
    
    total = sum(counts.values())
    print("Per-date patch counts:", counts)
    print("Total kept patches:", total)
    
    if 1500 <= total <= 2500:
        print("Total falls roughly within expected 1500-2500 range.")
    else:
        print("Total falls outside expected 1500-2500 range, but continuing.")
    
    config.COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Random 8 patches
    print("Generating patch_check.png with 8 random patches...")
    indices = random.sample(range(len(index)), 8)
    
    fig, axes = plt.subplots(8, 3, figsize=(10, 20))
    
    for i, idx in enumerate(indices):
        date, row, col = index[idx]
        # get_sample without augmentation
        m_t, l_t, mask_t = get_sample(date, row, col, augment=False)
        m = m_t.numpy()[0]
        l = l_t.numpy()[0]
        mask = mask_t.numpy()[0]
        
        # print sanity stats in denormalized space
        m_denorm = config.denormalize(m)
        l_denorm = config.denormalize(l)
        print(f"Sample {i+1} [{date} @ {row},{col}] Modis C: min={m_denorm.min():.1f}, max={m_denorm.max():.1f}, mean={m_denorm.mean():.1f}")
        print(f"Sample {i+1} [{date} @ {row},{col}] Landsat C: min={l_denorm.min():.1f}, max={l_denorm.max():.1f}, mean={l_denorm.mean():.1f}")
        
        # plot
        axes[i, 0].imshow(m, cmap='inferno')
        axes[i, 0].set_title(f'MODIS {date}')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(l, cmap='inferno')
        axes[i, 1].set_title(f'Landsat {date}')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(mask, cmap='gray')
        axes[i, 2].set_title(f'Mask')
        axes[i, 2].axis('off')
        
    plt.tight_layout()
    plt.savefig(config.COMPARISONS_DIR / 'patch_check.png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    
    # 8 variants of ONE patch
    print("Generating patch_check_augmentations.png...")
    idx = random.randint(0, len(index)-1)
    date, row, col = index[idx]
    
    m_t, l_t, mask_t = get_sample(date, row, col, augment=False)
    m_base = m_t.numpy()[0]
    l_base = l_t.numpy()[0]
    mask_base = mask_t.numpy()[0]
    
    fig, axes = plt.subplots(8, 2, figsize=(6, 20))
    for aug_idx in range(8):
        m_aug, l_aug, _ = apply_dihedral_augment(m_base, l_base, mask_base, aug_idx)
        axes[aug_idx, 0].imshow(m_aug, cmap='inferno')
        axes[aug_idx, 0].set_title(f'MODIS Aug {aug_idx}')
        axes[aug_idx, 0].axis('off')
        
        axes[aug_idx, 1].imshow(l_aug, cmap='inferno')
        axes[aug_idx, 1].set_title(f'Landsat Aug {aug_idx}')
        axes[aug_idx, 1].axis('off')
        
    plt.tight_layout()
    plt.savefig(config.COMPARISONS_DIR / 'patch_check_augmentations.png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    print("Done!")

if __name__ == "__main__":
    main()
