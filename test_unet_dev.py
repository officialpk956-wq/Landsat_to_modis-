import sys
import time
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.train import train_fold
from src import config

def main():
    dev_fold = '200522'
    results = []
    
    # Run A: lr=1e-3, pure L1 loss
    print("=== Run A: lr=1e-3, SSIM=0.0 ===")
    start_a = time.time()
    res_a = train_fold('unet', dev_fold, lr=1e-3, ssim_weight=0.0)
    time_a = time.time() - start_a
    res_a['run'] = 'A_lr1e-3_L1'
    res_a['time_s'] = time_a
    results.append(res_a)
    
    # Run B: lr=3e-4, pure L1 loss
    print("\n=== Run B: lr=3e-4, SSIM=0.0 ===")
    start_b = time.time()
    res_b = train_fold('unet', dev_fold, lr=3e-4, ssim_weight=0.0)
    time_b = time.time() - start_b
    res_b['run'] = 'B_lr3e-4_L1'
    res_b['time_s'] = time_b
    results.append(res_b)
    
    # Run C: lr=1e-3, L1 + 0.1*(1-SSIM)
    print("\n=== Run C: lr=1e-3, SSIM=0.1 ===")
    start_c = time.time()
    res_c = train_fold('unet', dev_fold, lr=1e-3, ssim_weight=0.1)
    time_c = time.time() - start_c
    res_c['run'] = 'C_lr1e-3_L1+SSIM'
    res_c['time_s'] = time_c
    results.append(res_c)
    
    # Save comparison table
    df = pd.DataFrame(results)
    out_path = config.COMPARISONS_DIR / 'unet_dev_fold_tuning.csv'
    df.to_csv(out_path, index=False)
    
    print("\n=== UNet Dev-Fold Tuning Results ===")
    print(df[['run', 'rmse', 'ssim', 'grad_corr', 'time_s']].to_string(index=False))

if __name__ == "__main__":
    main()
