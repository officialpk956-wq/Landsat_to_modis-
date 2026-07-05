import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from src import config

def main():
    plain_csv = config.COMPARISONS_DIR / "unet_all_folds_summary.csv"
    doy_csv = config.COMPARISONS_DIR / "unet_doy_all_folds_summary.csv"
    
    if not plain_csv.exists() or not doy_csv.exists():
        print("Missing one or both summary files!")
        return
        
    plain_df = pd.read_csv(plain_csv)
    doy_df = pd.read_csv(doy_csv)
    
    # Merge on heldout_date
    merged = pd.merge(plain_df, doy_df, on="heldout_date", suffixes=('_plain', '_doy'))
    
    # Select columns
    cols = ['heldout_date', 
            'rmse_plain', 'rmse_doy', 
            'mae_plain', 'mae_doy',
            'bias_plain', 'bias_doy',
            'ssim_plain', 'ssim_doy',
            'grad_corr_plain', 'grad_corr_doy']
            
    out_df = merged[cols]
    
    out_path = config.COMPARISONS_DIR / "unet_doy_vs_plain.csv"
    out_df.to_csv(out_path, index=False)
    
    print(f"Saved DOY vs Plain comparison to {out_path}")
    print("\n--- DOY vs Plain UNet Comparison ---")
    print(out_df.to_string(index=False))

if __name__ == "__main__":
    main()
