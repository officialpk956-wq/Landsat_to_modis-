import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
from src import config

def main():
    baselines_path = config.COMPARISONS_DIR / "baselines_summary.csv"
    srcnn_path = config.COMPARISONS_DIR / "srcnn_all_folds_summary.csv"
    
    if not baselines_path.exists() or not srcnn_path.exists():
        print("Missing summary CSVs!")
        return
        
    df_base = pd.read_csv(baselines_path)
    df_srcnn = pd.read_csv(srcnn_path)
    
    srcnn_mean = df_srcnn[df_srcnn['heldout_date'] == 'MEAN'].iloc[0]
    srcnn_std = df_srcnn[df_srcnn['heldout_date'] == 'STD'].iloc[0]
    
    comp_rows = []
    metrics = ['rmse', 'mae', 'bias', 'psnr', 'ssim', 'grad_corr']
    
    for _, row in df_base.iterrows():
        comp_row = {'Model': row['baseline']}
        for m in metrics:
            comp_row[f"{m}_mean"] = row[f"{m}_mean"]
            comp_row[f"{m}_std"] = row[f"{m}_std"]
        comp_rows.append(comp_row)
        
    srcnn_row = {'Model': 'SRCNN'}
    for m in metrics:
        srcnn_row[f"{m}_mean"] = srcnn_mean[m]
        srcnn_row[f"{m}_std"] = srcnn_std[m]
    comp_rows.append(srcnn_row)
    
    df_comp = pd.DataFrame(comp_rows)
    out_path = config.COMPARISONS_DIR / "srcnn_vs_baselines.csv"
    df_comp.to_csv(out_path, index=False)
    
    print("\n=== SRCNN vs Baselines ===")
    print(df_comp.to_string(index=False))

if __name__ == "__main__":
    main()
