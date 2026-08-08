"""
Multi-reference STARFM baseline (Gao et al. 2006 weighting, pooled across
ALL other same-site training dates rather than a single hand-picked
reference -- closer to the multi-pair spirit of ESTARFM without the
land-cover-class machinery).

For held-out date d: use every other training date in the same site group
(same scene shape) as a candidate reference -- selection no longer needs to
pick "the best one" ahead of time, because the existing temporal-distance
term in the weight formula already downweights a bad reference's candidates
pixel-by-pixel (large |MODIS_t0 - MODIS_d| -> large distance -> small weight).

Prediction per pixel, pooled over all reference dates t0 and all window
candidates i:
    pred(d) = sum_t0 sum_i[ w_i,t0 * (Landsat_t0[i] + (MODIS_d[pixel] - MODIS_t0[i])) ]
              / sum_t0 sum_i[w_i,t0]
    w_i,t0 = 1 / (spectral_dist_i,t0 * temporal_dist_i,t0 * spatial_dist_i)
    spectral_dist = |Landsat_t0[center] - Landsat_t0[i]|   (surface similarity)
    temporal_dist = |MODIS_t0[i] - MODIS_d[i]|             (local change reliability)
    spatial_dist  = euclidean distance from window center, normalized

ponytail: pooled-candidate multi-reference STARFM, not the full
land-cover-classified ESTARFM -- sufficient as a comparison baseline.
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


def pick_references(heldout_date, train_dates):
    """All same-site dates to be used as candidate references."""
    candidates = [d for d in group_of(heldout_date) if d in train_dates]
    return candidates


def starfm_predict(reference_pairs, modis_d, window=15):
    """Vectorized multi-pair STARFM. Inputs: list of (landsat_t0, modis_t0) arrays, and modis_d."""
    H, W = modis_d.shape
    half = window // 2
    pad = half

    m_d = np.pad(modis_d, pad, mode="reflect")

    num = np.zeros((H, W), dtype=np.float64)
    den = np.zeros((H, W), dtype=np.float64)

    for landsat_t0, modis_t0 in reference_pairs:
        l_t0 = np.pad(landsat_t0, pad, mode="reflect")
        m_t0 = np.pad(modis_t0, pad, mode="reflect")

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
    ref_dates = pick_references(heldout_date, train_dates)

    modis_d, mmask_d, _ = load_scene("modis", heldout_date)
    landsat_d, lmask_d, _ = load_scene("landsat", heldout_date)

    fill = lambda a, m: np.where(m, a, np.nanmean(np.where(m, a, np.nan)))
    modis_d_f = fill(modis_d, mmask_d)

    reference_pairs = []
    for r in ref_dates:
        landsat_t0, mask_t0, _ = load_scene("landsat", r)
        modis_t0, mmask_t0, _ = load_scene("modis", r)
        landsat_t0_f = fill(landsat_t0, mask_t0)
        modis_t0_f = fill(modis_t0, mmask_t0)
        reference_pairs.append((landsat_t0_f, modis_t0_f))

    pred = starfm_predict(reference_pairs, modis_d_f)

    mask = mmask_d & lmask_d
    pred_norm = config.normalize(pred)
    target_norm = config.normalize(landsat_d)
    metrics = evaluate_pairs(pred_norm, target_norm, mask)
    metrics["heldout_date"] = heldout_date
    metrics["reference_dates"] = ",".join(ref_dates)
    return metrics


if __name__ == "__main__":
    results = []
    for d in DATES:
        train_dates = [x for x in DATES if x != d]
        print(f"STARFM fold heldout={d} ...", flush=True)
        m = run_fold(d, train_dates)
        print(f"  refs={m['reference_dates']} rmse={m['rmse']:.3f} grad_corr={m['grad_corr']:.4f}")
        results.append(m)

    df = pd.DataFrame(results)
    mean_row = {"heldout_date": "MEAN"}
    std_row = {"heldout_date": "STD"}
    for col in df.columns:
        if col not in ("heldout_date", "reference_dates"):
            mean_row[col] = df[col].mean()
            std_row[col] = df[col].std()
    df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    out_csv = config.COMPARISONS_DIR / "starfm_multiref_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(df.to_string(index=False))
