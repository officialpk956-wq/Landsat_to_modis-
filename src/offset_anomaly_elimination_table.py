"""
Consolidates every hypothesis tested (and rejected) for the 240223 offset
anomaly into one table -- the numbers are already established in FINDINGS.md
(F7, F9, F15, F18, F19); this just pulls them together for the paper rather
than recomputing anything.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src import config

rows = [
    {
        "hypothesis": "Calendar date / day-of-year",
        "method": "DOY sin/cos auxiliary channels (full 7-fold retrain); "
                  "calendar-adjacency check (130222, 11 days from 240223)",
        "statistic": "7-fold mean RMSE 2.03->4.15C (worse); "
                     "130222 offset=13.06C (normal) despite adjacency",
        "source_finding": "F7",
        "verdict": "Refuted",
    },
    {
        "hypothesis": "Scene-mean temperature (affine offset)",
        "method": "Linear regression: offset ~ Landsat/MODIS scene-mean temperature, 7 dates",
        "statistic": "R2=0.028 (Landsat mean), R2=0.056 (MODIS mean), p=0.72/0.61",
        "source_finding": "F9",
        "verdict": "Refuted",
    },
    {
        "hypothesis": "Real historical air temperature",
        "method": "Open-Meteo archive API, exact site coords, Tmax/Tmin/overpass-time temps, 7 dates",
        "statistic": "R2<0.10 for all temperature variables, p>0.4",
        "source_finding": "F15",
        "verdict": "Refuted",
    },
    {
        "hypothesis": "Diurnal temperature range",
        "method": "Open-Meteo archive API, daily max-min air temperature, 7 dates",
        "statistic": "R2=0.099, p=0.49",
        "source_finding": "F15",
        "verdict": "Refuted",
    },
    {
        "hypothesis": "Antecedent rainfall / soil moisture proxy",
        "method": "Open-Meteo archive API, 10-day precipitation sum before acquisition, 7 dates",
        "statistic": "R2=0.113, p=0.46; 240223 had zero rain, same as 2 normal-offset dates",
        "source_finding": "F15",
        "verdict": "Refuted",
    },
    {
        "hypothesis": "Land cover / surface type",
        "method": "ESA WorldCover 10m, reprojected to each scene's grid; "
                  "eta-squared of offset variance explained by land cover class",
        "statistic": "240223 eta2=0.191, within normal range (0.094-0.238) of the other 6 dates -- "
                     "explains internal structure equally well, not the overall anomaly",
        "source_finding": "F18",
        "verdict": "Refuted (as anomaly explanation; land cover has real but general explanatory power)",
    },
    {
        "hypothesis": "MODIS granule cloud cover (metadata)",
        "method": "NASA CMR API, MOD11A1/MYD11A1 granule-level cloud_cover, 7 dates",
        "statistic": "R2=0.032 (Terra), R2=0.000 (Aqua), p=0.70/0.99; "
                     "highest-cloud date (141222, 41-48%) has a normal offset",
        "source_finding": "F18",
        "verdict": "Refuted",
    },
    {
        "hypothesis": "Actual per-pixel MODIS overpass time",
        "method": "Downloaded source MOD11A1/MYD11A1 HDF granules (NASA EarthData), "
                  "extracted Day_view_time at the exact AOI pixel, 7 dates",
        "statistic": "Terra time constant (10.60hrs, std=0.000) across all dates; "
                     "Aqua time varies (12.80-13.85hrs) but R2=0.123, p=0.44 vs offset",
        "source_finding": "F19",
        "verdict": "Refuted",
    },
]

df = pd.DataFrame(rows)
out_csv = config.COMPARISONS_DIR / "offset_anomaly_elimination_table.csv"
df.to_csv(out_csv, index=False)
print(df.to_string(index=False))
print(f"\nSaved: {out_csv}")
print(f"\n{len(df)} independent hypotheses tested; {sum(1 for r in rows if r['verdict'].startswith('Refuted'))} refuted.")
print("Remaining untested lead: exact Landsat scene-center time for a direct overpass-gap")
print("calculation, and the LST retrieval algorithm's atmospheric/emissivity inputs --")
print("neither obtainable from the data examined so far.")
