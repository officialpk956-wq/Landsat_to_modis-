"""One master table for the paper: every model, every metric, 7-fold LOSO means.
Pulls straight from the existing per-experiment CSVs -- no recomputation."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src import config

C = config.COMPARISONS_DIR


def mean_row(path, name, level):
    df = pd.read_csv(path)
    row = df[df["heldout_date"] == "MEAN"].iloc[0]
    return {"model": name, "level": level,
            "rmse": row.get("rmse", row.get("rmse_mean")),
            "mae": row.get("mae", row.get("mae_mean")),
            "bias": row.get("bias", row.get("bias_mean")),
            "psnr": row.get("psnr", row.get("psnr_mean")),
            "ssim": row.get("ssim", row.get("ssim_mean")),
            "grad_corr": row.get("grad_corr", row.get("grad_corr_mean"))}


rows = []
mt = pd.read_csv(C / "master_table.csv")
for _, r in mt.iterrows():
    rows.append({"model": r["Model"], "level": "patch", "rmse": r["rmse_mean"],
                 "mae": r["mae_mean"], "bias": r["bias_mean"], "psnr": r["psnr_mean"],
                 "ssim": r["ssim_mean"], "grad_corr": r["grad_corr_mean"]})

rows.append(mean_row(C / "starfm_summary.csv", "STARFM (single-pair) [superseded]", "full-scene"))
rows.append(mean_row(C / "unet_doy_all_folds_summary.csv", "DOY-UNet [REJECTED]", "patch"))
rows.append(mean_row(C / "unet_guided_all_folds_summary.csv", "Guided UNet [superseded]", "patch"))
rows.append(mean_row(C / "fullscene_metrics.csv", "Plain UNet", "full-scene"))
rows.append(mean_row(C / "fullscene_metrics_guided.csv", "Guided UNet [superseded]", "full-scene"))
rows.append({"model": "UNet+GAN [GATE FAILED, dev fold only]", "level": "patch (dev fold)",
             "rmse": 1.97, "mae": None, "bias": None, "psnr": None, "ssim": None,
             "grad_corr": -0.0039})
rows.append(mean_row(C / "unet_residual_p20_all_folds_summary.csv", "Residual-guided UNet", "patch"))
rows.append(mean_row(C / "fullscene_metrics_residual.csv", "Residual-guided UNet", "full-scene"))
rows.append(mean_row(C / "starfm_multiref_summary.csv", "STARFM (multi-reference)", "full-scene"))
rows.append(mean_row(C / "selector_ensemble_summary.csv", "Selector ensemble [FINAL BEST]", "full-scene"))

df = pd.DataFrame(rows)[["model", "level", "rmse", "mae", "bias", "psnr", "ssim", "grad_corr"]]
df = df.round(4)
out_csv = C / "paper_master_table.csv"
df.to_csv(out_csv, index=False)
print(df.to_string(index=False))
print(f"\nSaved: {out_csv}")
