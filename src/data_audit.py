import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path so we can import src
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_io import list_pairs, load_scene

def estimate_block_size(data, mask):
    """Estimate MODIS block size by measuring run lengths along rows."""
    run_lengths = []
    # Sample a few rows evenly spaced
    rows = np.linspace(0, data.shape[0]-1, 10).astype(int)
    for r in rows:
        row_data = data[r, :]
        row_mask = mask[r, :]
        valid_pixels = row_data[row_mask]
        if len(valid_pixels) == 0:
            continue
            
        # Count consecutive identical values
        runs = []
        current_val = valid_pixels[0]
        current_run = 1
        for val in valid_pixels[1:]:
            if np.isclose(val, current_val, rtol=1e-5):
                current_run += 1
            else:
                runs.append(current_run)
                current_val = val
                current_run = 1
        runs.append(current_run)
        
        # Filter out trivial runs of 1 which might be noise or interpolation artifacts
        # We expect block sizes around 25
        valid_runs = [r for r in runs if r > 5]
        if valid_runs:
            run_lengths.extend(valid_runs)
            
    if run_lengths:
        return np.median(run_lengths)
    return 0

def run_audit():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
    
    pairs = list_pairs()
    print(f"Found {len(pairs)} pairs: {pairs}")
    
    results = []
    
    for date in pairs:
        print(f"--- Auditing date: {date} ---")
        expected_shape = config.SCENES[date]
        
        # 1. Load data
        landsat_data, landsat_mask, landsat_meta = load_scene('landsat', date)
        modis_data, modis_mask, modis_meta = load_scene('modis', date)
        
        # 2. Shape asserts
        if landsat_data.shape != expected_shape:
            raise AssertionError(f"[{date}] Landsat shape {landsat_data.shape} != expected {expected_shape}")
        if modis_data.shape != expected_shape:
            raise AssertionError(f"[{date}] MODIS shape {modis_data.shape} != expected {expected_shape}")
            
        # Record pixel size
        l_px = landsat_meta.get('pixel_size', 'unknown')
        m_px = modis_meta.get('pixel_size', 'unknown')
        print(f"Landsat pixel size: {l_px}, MODIS pixel size: {m_px}")
        if l_px != (30.0, 30.0) or m_px != (30.0, 30.0):
            print(f"Warning: pixel sizes might not be strictly 30m. Landsat: {l_px}, MODIS: {m_px}")
            
        # 3. Mask assert
        if not np.array_equal(landsat_mask, modis_mask):
            diff_count = np.sum(landsat_mask != modis_mask)
            raise AssertionError(f"[{date}] MASK MISMATCH! {diff_count} pixels differ between Landsat and MODIS masks.")
            
        mask = landsat_mask # They are identical
        
        # 4. Compute per-sensor stats
        l_valid = landsat_data[mask]
        m_valid = modis_data[mask]
        
        valid_frac = np.sum(mask) / mask.size
        
        for sensor, valid_px in [('landsat', l_valid), ('modis', m_valid)]:
            results.append({
                'date': date,
                'sensor': sensor,
                'min': np.min(valid_px),
                'max': np.max(valid_px),
                'mean': np.mean(valid_px),
                'std': np.std(valid_px),
                'valid_frac': valid_frac
            })
            
        # 5. Compute offset stats (MODIS - Landsat)
        offset = m_valid - l_valid
        
        # Spatial offset across 4x4 blocks
        diff_map = modis_data - landsat_data
        h, w = expected_shape
        h_step, w_step = h // 4, w // 4
        block_means = []
        for i in range(4):
            for j in range(4):
                b_diff = diff_map[i*h_step:(i+1)*h_step, j*w_step:(j+1)*w_step]
                b_mask = mask[i*h_step:(i+1)*h_step, j*w_step:(j+1)*w_step]
                b_valid = b_diff[b_mask]
                if len(b_valid) > 0:
                    block_means.append(np.mean(b_valid))
                    
        spatial_std = np.std(block_means) if block_means else 0
        
        # 6. Estimate MODIS block size
        block_size = estimate_block_size(modis_data, modis_mask)
        
        results.append({
            'date': date,
            'sensor': 'pair_offset',
            'mean': np.mean(offset),
            'median': np.median(offset),
            'std': np.std(offset),
            'spatial_block_std': spatial_std,
            'modis_block_size': block_size
        })
        
        # 8. Quicklook PNG
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        vmin = min(np.nanmin(landsat_data), np.nanmin(modis_data))
        vmax = max(np.nanmax(landsat_data), np.nanmax(modis_data))
        
        im0 = axes[0].imshow(modis_data, vmin=vmin, vmax=vmax, cmap='inferno')
        axes[0].set_title(f'MODIS {date}')
        
        im1 = axes[1].imshow(landsat_data, vmin=vmin, vmax=vmax, cmap='inferno')
        axes[1].set_title(f'Landsat {date}')
        
        diff_max = np.nanmax(np.abs(diff_map))
        im2 = axes[2].imshow(diff_map, vmin=-diff_max, vmax=diff_max, cmap='coolwarm')
        axes[2].set_title(f'MODIS - Landsat (Mean: {np.nanmean(diff_map):.1f}°C)')
        
        fig.colorbar(im1, ax=axes[:2], location='bottom', pad=0.1, label='LST (°C)')
        fig.colorbar(im2, ax=axes[2], location='bottom', pad=0.1, label='Offset (°C)')
        
        out_png = config.COMPARISONS_DIR / f'quicklook_{date}.png'
        plt.savefig(out_png, bbox_inches='tight', dpi=150)
        plt.close(fig)
        
    # 7. Save to CSV
    df = pd.DataFrame(results)
    csv_path = config.COMPARISONS_DIR / 'audit_summary.csv'
    df.to_csv(csv_path, index=False)
    print(f"Audit complete! Summary saved to {csv_path}")
    print("\nOffset Table (Mean per date):")
    offsets = df[df['sensor'] == 'pair_offset'][['date', 'mean', 'modis_block_size']]
    print(offsets.to_string(index=False))

if __name__ == '__main__':
    run_audit()
