"""Paired Wilcoxon signed-rank test, guided UNet vs plain UNet, across the 7 LOSO folds."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
from scipy.stats import wilcoxon
from src import config

plain = pd.read_csv(config.COMPARISONS_DIR / "fullscene_metrics.csv")
guided = pd.read_csv(config.COMPARISONS_DIR / "fullscene_metrics_guided.csv")
plain = plain[~plain["heldout_date"].isin(["MEAN", "STD"])].set_index("heldout_date")
guided = guided[~guided["heldout_date"].isin(["MEAN", "STD"])].set_index("heldout_date")
dates = sorted(plain.index)

rows = []
for metric in ["rmse", "grad_corr", "ssim"]:
    p = plain.loc[dates, metric].values
    g = guided.loc[dates, metric].values
    stat, pval = wilcoxon(g, p)  # paired: guided vs plain
    rows.append({"metric": metric, "plain_mean": p.mean(), "guided_mean": g.mean(),
                 "wilcoxon_stat": stat, "p_value": pval, "n_pairs": len(dates)})

df = pd.DataFrame(rows)
out_csv = config.COMPARISONS_DIR / "significance_test.csv"
df.to_csv(out_csv, index=False)
print(df.to_string(index=False))
print(f"\nSaved: {out_csv}")
print("\nNote: n=7 paired folds -> Wilcoxon's minimum achievable two-sided p is 1/64=0.0156,")
print("so p=0.0156 here means 'maximally significant given this sample size', not literally p<0.05 in the usual sense.")
