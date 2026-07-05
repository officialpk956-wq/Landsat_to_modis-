import sys
import pandas as pd
import numpy as np
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src import config
from src.data_io import list_pairs
from src.dataset import make_loaders
from src.metrics import evaluate_pairs
from src.baselines import identity, bias_corrected, smoothed_bicubic
from collections import defaultdict

def run_baselines():
    config.set_seed()
    all_dates = list_pairs()
    
    summary_results = defaultdict(list)
    
    for heldout_date in all_dates:
        print(f"--- Running LOSO Fold: heldout={heldout_date} ---")
        _, val_loader = make_loaders(heldout_date)
        train_dates = [d for d in all_dates if d != heldout_date]
        
        fold_results = {'identity': defaultdict(list), 'bias_corrected': defaultdict(list), 'smoothed_bicubic': defaultdict(list)}
        
        for m_t, l_t, mask_t in val_loader:
            # Identity
            pred_id = identity(m_t)
            res_id = evaluate_pairs(pred_id, l_t, mask_t)
            for k, v in res_id.items(): fold_results['identity'][k].append(v)
            
            # Bias corrected
            pred_bc = bias_corrected(m_t, train_dates)
            res_bc = evaluate_pairs(pred_bc, l_t, mask_t)
            for k, v in res_bc.items(): fold_results['bias_corrected'][k].append(v)
                
            # Smoothed bicubic
            pred_sb = smoothed_bicubic(m_t)
            res_sb = evaluate_pairs(pred_sb, l_t, mask_t)
            for k, v in res_sb.items(): fold_results['smoothed_bicubic'][k].append(v)
                
        # Aggregate across batches for this fold
        fold_rows = []
        for baseline, metrics_dict in fold_results.items():
            row = {'baseline': baseline}
            for metric, batch_vals in metrics_dict.items():
                mean_val = np.nanmean(batch_vals)
                row[metric] = mean_val
                summary_results[(baseline, metric)].append(mean_val)
            fold_rows.append(row)
            
        # Save fold CSV
        df_fold = pd.DataFrame(fold_rows)
        fold_csv = config.COMPARISONS_DIR / f'baselines_fold_{heldout_date}.csv'
        df_fold.to_csv(fold_csv, index=False)
        print(f"Saved {fold_csv}")
        
    # Aggregate across 7 folds for summary
    summary_rows = []
    baselines = ['identity', 'bias_corrected', 'smoothed_bicubic']
    metrics = ['rmse', 'mae', 'bias', 'psnr', 'ssim', 'grad_corr']
    
    for b in baselines:
        row = {'baseline': b}
        for m in metrics:
            vals = summary_results[(b, m)]
            row[f'{m}_mean'] = np.nanmean(vals)
            row[f'{m}_std'] = np.nanstd(vals)
        summary_rows.append(row)
        
    df_summary = pd.DataFrame(summary_rows)
    summary_csv = config.COMPARISONS_DIR / 'baselines_summary.csv'
    df_summary.to_csv(summary_csv, index=False)
    print(f"\nSaved {summary_csv}")
    print("\nSummary Results:")
    print(df_summary.to_string(index=False))

if __name__ == "__main__":
    run_baselines()
