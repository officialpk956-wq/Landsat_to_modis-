"""Paired Wilcoxon signed-rank tests across the 7 LOSO folds, for every
headline model comparison in the project (all on a full-scene basis)."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
from scipy.stats import wilcoxon
from src import config

C = config.COMPARISONS_DIR


def load(path):
    df = pd.read_csv(path)
    df = df[~df["heldout_date"].isin(["MEAN", "STD"])].set_index("heldout_date")
    return df


def compare(name_a, df_a, name_b, df_b, metrics=("rmse", "grad_corr", "ssim")):
    dates = sorted(set(df_a.index) & set(df_b.index))
    rows = []
    for metric in metrics:
        a = df_a.loc[dates, metric].values
        b = df_b.loc[dates, metric].values
        stat, pval = wilcoxon(a, b)
        rows.append({"comparison": f"{name_a} vs {name_b}", "metric": metric,
                     f"{name_a}_mean": a.mean(), f"{name_b}_mean": b.mean(),
                     "wilcoxon_stat": stat, "p_value": pval, "n_pairs": len(dates)})
    return rows


plain = load(C / "fullscene_metrics.csv")
guided = load(C / "fullscene_metrics_guided.csv")
residual = load(C / "fullscene_metrics_residual.csv")
starfm_multi = load(C / "starfm_multiref_summary.csv")
selector = load(C / "selector_ensemble_summary.csv")

all_rows = []
all_rows += compare("guided", guided, "plain", plain)
all_rows += compare("residual", residual, "guided", guided)
all_rows += compare("selector", selector, "starfm_multiref", starfm_multi)
all_rows += compare("selector", selector, "residual", residual)

df = pd.DataFrame(all_rows)
out_csv = C / "significance_test.csv"
df.to_csv(out_csv, index=False)
print(df.to_string(index=False))
print(f"\nSaved: {out_csv}")
print("\nNote: n=7 (or fewer, for comparisons restricted to the folds where a method changes,")
print("e.g. selector vs starfm_multiref only differs on 3 folds since the selector reuses")
print("STARFM's own prediction on the other 4) paired folds -> Wilcoxon's minimum achievable")
print("two-sided p at n=7 is 1/64=0.0156 ('maximally significant given this sample size'),")
print("and grows coarser as n shrinks -- interpret p-values here relative to that ceiling,")
print("not against the usual continuous p<0.05 assumption.")
