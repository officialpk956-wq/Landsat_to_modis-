import os
import re
import numpy as np
from pathlib import Path
from . import config

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    import tifffile

def list_pairs():
    """Find date codes present in both Landsat and MODIS directories."""
    def extract_date(filename, prefix):
        # Expected pattern: {prefix}_<date>_LST.tif
        match = re.match(fr"{prefix}_(\d{{6}})_LST\.tif", filename, re.IGNORECASE)
        return match.group(1) if match else None

    landsat_dates = set()
    if config.LANDSAT_DIR.exists():
        for f in os.listdir(config.LANDSAT_DIR):
            date = extract_date(f, "Landsat")
            if date:
                landsat_dates.add(date)
    
    modis_dates = set()
    if config.MODIS_DIR.exists():
        for f in os.listdir(config.MODIS_DIR):
            date = extract_date(f, "Modis")
            if date:
                modis_dates.add(date)
    
    pairs = sorted(list(landsat_dates.intersection(modis_dates)))
    
    # Assert all expected dates are found
    expected_dates = set(config.SCENES.keys())
    
    for date in pairs:
        if date not in expected_dates:
            raise ValueError(f"Found unexpected date pair {date} not in config.SCENES")
            
    if not pairs:
        raise ValueError("No date pairs found!")
        
    for date in expected_dates:
        if date not in pairs:
            raise ValueError(f"Expected date {date} missing from pairs!")
            
    # Check for unpaired files
    unpaired_landsat = landsat_dates - modis_dates
    if unpaired_landsat:
        raise ValueError(f"Found unpaired Landsat files for dates: {unpaired_landsat}")
        
    unpaired_modis = modis_dates - landsat_dates
    if unpaired_modis:
        raise ValueError(f"Found unpaired MODIS files for dates: {unpaired_modis}")

    return pairs

def load_scene(sensor, date):
    """
    Loads LST tif for a given sensor ('landsat' or 'modis') and date.
    Returns: (float32_array, valid_mask, meta_dict)
    """
    if sensor.lower() == 'landsat':
        path = config.LANDSAT_DIR / f"Landsat_{date}_LST.tif"
    elif sensor.lower() == 'modis':
        path = config.MODIS_DIR / f"Modis_{date}_LST.tif"
    else:
        raise ValueError(f"Unknown sensor: {sensor}")
        
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    meta = {}
    if HAS_RASTERIO:
        with rasterio.open(path) as src:
            data = src.read(1).astype(np.float32)
            meta['crs'] = src.crs
            meta['transform'] = src.transform
            if src.transform:
                meta['pixel_size'] = (src.transform.a, -src.transform.e)
    else:
        # Fallback to tifffile
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            data = page.asarray().astype(np.float32)
            # Try to extract pixel scale from tags if available
            if hasattr(page, 'tags'):
                scale_tag = page.tags.get('ModelPixelScaleTag')
                if scale_tag:
                    meta['pixel_size'] = tuple(scale_tag.value[:2])
    
    # Masking
    mask = data >= config.NODATA_THRESHOLD
    data[~mask] = np.nan
    
    return data, mask, meta
