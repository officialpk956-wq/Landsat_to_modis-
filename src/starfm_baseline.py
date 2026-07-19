"""
Single-pair STARFM baseline (Gao et al. 2006 weighting, one reference date
instead of the classic two bracketing dates -- a standard, citable STARFM
variant when only one clean prior pair is available per fold).

For held-out date d: pick a reference date t0 from the same site group
(same scene shape) whose MODIS scene-mean is closest to d's MODIS scene-mean
-- selection uses ONLY MODIS (available for d at inference), never Landsat(d).

Prediction per pixel, over a spatial window of candidates i:
    pred(d) = sum_i[ w_i * (Landsat_t0[i] + (MODIS_d[pixel] - MODIS_t0[i])) ] / sum_i[w_i]
    w_i = 1 / (spectral_dist_i * temporal_dist_i * spatial_dist_i)
    spectral_dist_i = |Landsat_t0[center] - Landsat_t0[i]|   (surface similarity)
    temporal_dist_i = |MODIS_t0[i] - MODIS_d[i]|             (local change reliability)
    spatial_dist_i  = euclidean distance from window center, normalized

ponytail: single-reference STARFM, not full multi-pair/land-cover-class
variant -- sufficient as a comparison baseline, not a from-scratch
reimplementation of the full 2006 algorithm.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import config
from src.data_io import load_scene, list_pairs
from src.metrics import evaluate_pairs

DATES = list_pairs()
SITE_GROUPS = {}
for d in DATES:
    SITE_GROUPS.setdefault(config.SCENES[d], []).append(d)
SITE_GROUPS = list(SITE_GROUPS.values())


def group_of(date):
    for g in SITE_GROUPS:
        if date in g:
            return g
    raise ValueError(date)


def pick_reference(heldout_date, train_dates):
    """Same-site date whose MODIS mean is closest to heldout's MODIS mean."""
    candidates = [d for d in group_of(heldout_date) if d in train_dates]
    modis_d, mask_d, _ = load_scene("modis", heldout_date)
    target_mean = np.nanmean(np.where(mask_d, modis_d, np.nan))
    best, best_diff = None, np.inf
    for c in candidates:
        modis_c, mask_c, _ = load_scene("modis", c)
        c_mean = np.nanmean(np.where(mask_c, modis_c, np.nan))
        diff = abs(c_mean - target_mean)
        if diff < best_diff:
            best, best_diff = c, diff
    return best


def starfm_predict(landsat_t0, modis_t0, modis_d, window=15):
    """Vectorized single-pair STARFM. All inputs 2D float arrays, same shape."""
    H, W = landsat_t0.shape
    half = window // 2
    pad = half

    l_t0 = np.pad(landsat_t0, pad, mode="reflect")
    m_t0 = np.pad(modis_t0, pad, mode="reflect")
    m_d = np.pad(modis_d, pad, mode="reflect")

    num = np.zeros((H, W), dtype=np.float64)
    den = np.zeros((H, W), dtype=np.float64)

    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            l_shift = l_t0[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
            m0_shift = m_t0[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
            md_shift = m_d[pad + dy:pad + dy + H, pad + dx:pad + dx + W]

            spectral = np.abs(landsat_t0 - l_shift) + 1e-3
            temporal = np.abs(m0_shift - md_shift) + 1e-3
            spatial = np.sqrt(dx**2 + dy**2) / (half * np.sqrt(2)) + 1.0

            w = 1.0 / (spectral * temporal * spatial)
            pred_candidate = l_shift + (md_shift - m0_shift)

            num += w * pred_candidate
            den += w

    return (num / den).astype(np.float32)


def run_fold(heldout_date, train_dates):
    ref_date = pick_reference(heldout_date, train_dates)

    landsat_t0, mask_t0, _ = load_scene("landsat", ref_date)
    modis_t0, mmask_t0, _ = load_scene("modis", ref_date)
    modis_d, mmask_d, _ = load_scene("modis", heldout_date)
    landsat_d, lmask_d, _ = load_scene("landsat", heldout_date)

    fill = lambda a, m: np.where(m, a, np.nanmean(np.where(m, a, np.nan)))
    landsat_t0_f = fill(landsat_t0, mask_t0)
    modis_t0_f = fill(modis_t0, mmask_t0)
    modis_d_f = fill(modis_d, mmask_d)

    pred = starfm_predict(landsat_t0_f, modis_t0_f, modis_d_f)

    mask = mmask_d & lmask_d
    pred_norm = config.normalize(pred)
    target_norm = config.normalize(landsat_d)
    metrics = evaluate_pairs(pred_norm, target_norm, mask)
    metrics["heldout_date"] = heldout_date
    metrics["reference_date"] = ref_date
    return metrics


if __name__ == "__main__":
    results = []
    for d in DATES:
        train_dates = [x for x in DATES if x != d]
        print(f"STARFM fold heldout={d} ...", flush=True)
        m = run_fold(d, train_dates)
        print(f"  ref={m['reference_date']} rmse={m['rmse']:.3f} grad_corr={m['grad_corr']:.4f}")
        results.append(m)

    df = pd.DataFrame(results)
    mean_row = {"heldout_date": "MEAN"}
    std_row = {"heldout_date": "STD"}
    for col in df.columns:
        if col not in ("heldout_date", "reference_date"):
            mean_row[col] = df[col].mean()
            std_row[col] = df[col].std()
    df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    out_csv = config.COMPARISONS_DIR / "starfm_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(df.to_string(index=False))
