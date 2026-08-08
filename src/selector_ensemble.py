"""
Reference-pool-size selector ensemble: combines multi-reference STARFM
(F16) and the residual-guided UNet (F14) on a fair, full-scene basis.

Pre-registered rule (decided before looking at results, to avoid the same
selection leakage the project has explicitly avoided elsewhere -- see F14's
patience=20 fair-refit writeup): if a fold's site group has >=3 remaining
same-site training references after LOSO, use multi-reference STARFM;
otherwise (reference pool scarce -- 2 remaining), use the residual-guided
UNet. This threshold exactly separates the 4-date site group (3 remaining
refs) from the 3-date site group (2 remaining refs) already characterized
in F15/F16.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import rasterio

from src import config
from src.data_io import load_scene, list_pairs
from src.metrics import evaluate_pairs
from src.starfm_baseline import pick_references, starfm_predict, group_of

DATES = list_pairs()
REF_COUNT_THRESHOLD = 3


def run_fold(heldout_date):
    train_dates = [d for d in DATES if d != heldout_date]
    n_refs = len(group_of(heldout_date)) - 1  # same-site dates excluding heldout

    landsat, lmask, _ = load_scene("landsat", heldout_date)

    if n_refs >= REF_COUNT_THRESHOLD:
        method = "STARFM"
        modis_d, mmask_d, _ = load_scene("modis", heldout_date)
        fill = lambda a, m: np.where(m, a, np.nanmean(np.where(m, a, np.nan)))
        modis_d_f = fill(modis_d, mmask_d)
        ref_dates = pick_references(heldout_date, train_dates)
        reference_pairs = []
        for r in ref_dates:
            l_t0, m_t0, _ = load_scene("landsat", r)
            mo_t0, mm_t0, _ = load_scene("modis", r)
            reference_pairs.append((fill(l_t0, m_t0), fill(mo_t0, mm_t0)))
        pred = starfm_predict(reference_pairs, modis_d_f)
        mask = mmask_d & lmask
    else:
        method = "Residual-UNet"
        with rasterio.open(config.COMPARISONS_DIR / f"stitched_residual_{heldout_date}.tif") as src:
            pred = src.read(1).astype(np.float32)
        _, mmask_d, _ = load_scene("modis", heldout_date)
        mask = (pred > config.NODATA_THRESHOLD) & lmask & mmask_d

    pred_norm = config.normalize(pred)
    target_norm = config.normalize(landsat)
    metrics = evaluate_pairs(pred_norm, target_norm, mask)
    metrics["heldout_date"] = heldout_date
    metrics["selected_method"] = method
    metrics["n_refs"] = n_refs
    return metrics


if __name__ == "__main__":
    results = []
    for d in DATES:
        print(f"Selector fold heldout={d} ...", flush=True)
        m = run_fold(d)
        print(f"  selected={m['selected_method']} (n_refs={m['n_refs']}) "
              f"rmse={m['rmse']:.3f} grad_corr={m['grad_corr']:.4f}")
        results.append(m)

    df = pd.DataFrame(results)
    mean_row = {"heldout_date": "MEAN"}
    std_row = {"heldout_date": "STD"}
    for col in df.columns:
        if col not in ("heldout_date", "selected_method"):
            mean_row[col] = df[col].mean()
            std_row[col] = df[col].std()
    df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    out_csv = config.COMPARISONS_DIR / "selector_ensemble_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(df.to_string(index=False))

    # Comparison against each method alone (full-scene, fair basis)
    starfm = pd.read_csv(config.COMPARISONS_DIR / "starfm_multiref_summary.csv")
    residual = pd.read_csv(config.COMPARISONS_DIR / "fullscene_metrics_residual.csv")
    starfm = starfm[~starfm["heldout_date"].isin(["MEAN", "STD"])].set_index("heldout_date")
    residual = residual[~residual["heldout_date"].isin(["MEAN", "STD"])].set_index("heldout_date")
    sel = df[~df["heldout_date"].isin(["MEAN", "STD"])].set_index("heldout_date")

    print("\n=== Comparison: STARFM-only vs Residual-UNet-only vs Selector ===")
    comp = pd.DataFrame({
        "starfm_rmse": starfm["rmse"], "starfm_grad_corr": starfm["grad_corr"],
        "residual_rmse": residual["rmse"], "residual_grad_corr": residual["grad_corr"],
        "selector_rmse": sel["rmse"], "selector_grad_corr": sel["grad_corr"],
        "selected": sel["selected_method"],
    })
    print(comp.to_string())
    print("\nMeans:")
    print(comp[["starfm_rmse", "residual_rmse", "selector_rmse",
                 "starfm_grad_corr", "residual_grad_corr", "selector_grad_corr"]].mean())
