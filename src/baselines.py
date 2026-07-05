import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from . import config
from .data_io import load_scene

# Cache the train offset to avoid recomputing it repeatedly
_OFFSET_CACHE = {}

def identity(x):
    """Returns x unchanged."""
    return x

def bias_corrected(x, train_dates):
    """
    Computes the mean (MODIS - Landsat) offset using ONLY the train_dates,
    and returns x minus that offset.
    """
    train_dates_tuple = tuple(sorted(train_dates))
    
    if train_dates_tuple not in _OFFSET_CACHE:
        # Compute mean offset in Celsius over all train dates
        offsets = []
        for d in train_dates:
            m_data, m_mask, _ = load_scene('modis', d)
            l_data, l_mask, _ = load_scene('landsat', d)
            mask = m_mask & l_mask
            
            m_valid = m_data[mask]
            l_valid = l_data[mask]
            
            offsets.append(m_valid - l_valid)
            
        all_offsets = np.concatenate(offsets)
        mean_offset_celsius = np.mean(all_offsets)
        
        # Convert offset from Celsius to normalized units
        # Since normalize is affine: normalize(x) = (x - T_MIN) / (T_MAX - T_MIN)
        mean_offset_norm = mean_offset_celsius / (config.T_MAX - config.T_MIN)
        _OFFSET_CACHE[train_dates_tuple] = mean_offset_norm
        
    offset_norm = _OFFSET_CACHE[train_dates_tuple]
    
    # Return x minus the normalized offset
    return x - offset_norm

def smoothed_bicubic(x):
    """
    Applies a Gaussian blur to smooth the blocky input.
    From the Step 2 audit CSV, MODIS block size is ~31 pixels.
    We use sigma = block_size / 4 = 31 / 4 ≈ 7.75.
    
    Input x is a PyTorch tensor of shape [1, H, W] or [B, 1, H, W].
    """
    sigma = 7.75
    
    is_tensor = isinstance(x, torch.Tensor)
    if is_tensor:
        x_np = x.detach().cpu().numpy()
    else:
        x_np = x

    # Handle batched or unbatched
    if x_np.ndim == 4:
        res = np.zeros_like(x_np)
        for i in range(x_np.shape[0]):
            res[i, 0] = gaussian_filter(x_np[i, 0], sigma=sigma)
    elif x_np.ndim == 3:
        res = np.zeros_like(x_np)
        res[0] = gaussian_filter(x_np[0], sigma=sigma)
    else:
        res = gaussian_filter(x_np, sigma=sigma)
        
    if is_tensor:
        return torch.from_numpy(res).to(x.device)
    return res
