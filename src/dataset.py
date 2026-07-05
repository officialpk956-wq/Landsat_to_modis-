import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from . import config
from .data_io import load_scene, list_pairs

# Global cache to hold loaded scenes in memory so we don't load from disk per patch
_SCENE_CACHE = {}

def get_scene(sensor, date):
    key = (sensor, date)
    if key not in _SCENE_CACHE:
        data, mask, _ = load_scene(sensor, date)
        _SCENE_CACHE[key] = (data, mask)
    return _SCENE_CACHE[key]

def build_index(dates):
    """
    Slide a PATCH x PATCH window over each date's mask at STRIDE_TRAIN.
    Keep position if fraction of valid pixels >= VALID_FRAC_MIN.
    Returns: list of (date, row, col)
    """
    index = []
    counts_per_date = {}
    patch_size = config.PATCH
    stride = config.STRIDE_TRAIN
    min_frac = config.VALID_FRAC_MIN

    for date in dates:
        _, mask = get_scene('landsat', date)
        h, w = mask.shape
        count = 0
        for r in range(0, h - patch_size + 1, stride):
            for c in range(0, w - patch_size + 1, stride):
                mask_patch = mask[r:r+patch_size, c:c+patch_size]
                if np.sum(mask_patch) / mask_patch.size >= min_frac:
                    index.append((date, r, c))
                    count += 1
        counts_per_date[date] = count
        
    return index, counts_per_date

def apply_dihedral_augment(modis, landsat, mask, aug_idx):
    """Apply one of 8 dihedral transforms deterministically based on aug_idx."""
    # aug_idx: 0 to 7
    # bit 0: transpose
    # bit 1: flip up-down
    # bit 2: flip left-right
    if aug_idx & 1:
        modis = modis.T
        landsat = landsat.T
        mask = mask.T
    if aug_idx & 2:
        modis = np.flipud(modis)
        landsat = np.flipud(landsat)
        mask = np.flipud(mask)
    if aug_idx & 4:
        modis = np.fliplr(modis)
        landsat = np.fliplr(landsat)
        mask = np.fliplr(mask)
    
    # Must copy after flip to ensure positive strides for torch
    return modis.copy(), landsat.copy(), mask.copy()

def get_sample(date, row, col, augment=False, input_mode='plain'):
    patch_size = config.PATCH
    modis_data, _ = get_scene('modis', date)
    landsat_data, mask_data = get_scene('landsat', date)
    
    modis_patch = modis_data[row:row+patch_size, col:col+patch_size].copy()
    landsat_patch = landsat_data[row:row+patch_size, col:col+patch_size].copy()
    mask_patch = mask_data[row:row+patch_size, col:col+patch_size].copy()
    
    # Fill remaining NaNs with valid-pixel mean
    valid_modis = modis_patch[mask_patch]
    if len(valid_modis) > 0:
        modis_patch[~mask_patch] = np.mean(valid_modis)
    else:
        modis_patch[~mask_patch] = 0
        
    valid_landsat = landsat_patch[mask_patch]
    if len(valid_landsat) > 0:
        landsat_patch[~mask_patch] = np.mean(valid_landsat)
    else:
        landsat_patch[~mask_patch] = 0
        
    # Normalize
    modis_patch = config.normalize(modis_patch)
    landsat_patch = config.normalize(landsat_patch)
    
    # Augment
    if augment:
        import random
        aug_idx = random.randint(0, 7)
        modis_patch, landsat_patch, mask_patch = apply_dihedral_augment(modis_patch, landsat_patch, mask_patch, aug_idx)
        
    # Add DOY channels if requested
    if input_mode == 'doy':
        day = int(date[:2])
        month = int(date[2:4])
        year = int(date[4:6]) + 2000
        import datetime
        doy = datetime.date(year, month, day).timetuple().tm_yday
        
        sin_plane = np.full_like(modis_patch, np.sin(2 * np.pi * doy / 365.0))
        cos_plane = np.full_like(modis_patch, np.cos(2 * np.pi * doy / 365.0))
        
        modis_patch_3c = np.stack([modis_patch, sin_plane, cos_plane], axis=0)
    else:
        modis_patch_3c = np.expand_dims(modis_patch, axis=0)

    # Return shape [C, PATCH, PATCH]
    modis_tensor = torch.from_numpy(modis_patch_3c).float()
    landsat_tensor = torch.from_numpy(landsat_patch).unsqueeze(0).float()
    mask_tensor = torch.from_numpy(mask_patch).unsqueeze(0).bool()
    
    return modis_tensor, landsat_tensor, mask_tensor

class PatchDataset(Dataset):
    def __init__(self, dates, augment=False, input_mode='plain'):
        self.dates = dates
        self.augment = augment
        self.input_mode = input_mode
        self.index, _ = build_index(dates)
        
    def __len__(self):
        return len(self.index)
        
    def __getitem__(self, idx):
        date, row, col = self.index[idx]
        return get_sample(date, row, col, augment=self.augment, input_mode=self.input_mode)

def make_loaders(heldout_date, input_mode='plain'):
    config.set_seed()
    all_dates = list_pairs()
    
    train_dates = [d for d in all_dates if d != heldout_date]
    val_dates = [heldout_date]
    
    train_dataset = PatchDataset(train_dates, augment=True, input_mode=input_mode)
    val_dataset = PatchDataset(val_dates, augment=False, input_mode=input_mode)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH, 
        shuffle=True, 
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH, 
        shuffle=False, 
        drop_last=False
    )
    
    return train_loader, val_loader
