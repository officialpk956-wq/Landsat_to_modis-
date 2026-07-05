import numpy as np
import torch
from skimage.metrics import structural_similarity
from skimage.filters import sobel
from scipy.stats import pearsonr
from scipy.ndimage import binary_erosion
from . import config

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.squeeze(x)

def _prepare(pred, target, mask):
    """Denormalize and convert to numpy."""
    p = config.denormalize(to_numpy(pred))
    t = config.denormalize(to_numpy(target))
    m = to_numpy(mask).astype(bool)
    return p, t, m

def rmse(pred, target, mask):
    p, t, m = _prepare(pred, target, mask)
    if not np.any(m): return np.nan
    mse = np.mean((p[m] - t[m])**2)
    return np.sqrt(mse)

def mae(pred, target, mask):
    p, t, m = _prepare(pred, target, mask)
    if not np.any(m): return np.nan
    return np.mean(np.abs(p[m] - t[m]))

def bias(pred, target, mask):
    p, t, m = _prepare(pred, target, mask)
    if not np.any(m): return np.nan
    return np.mean(p[m] - t[m])

def psnr(pred, target, mask):
    p, t, m = _prepare(pred, target, mask)
    if not np.any(m): return np.nan
    mse = np.mean((p[m] - t[m])**2)
    if mse == 0:
        return float('inf')
    data_range = config.T_MAX - config.T_MIN
    return 10 * np.log10((data_range ** 2) / mse)

def ssim(pred, target, mask):
    p, t, m = _prepare(pred, target, mask)
    # skimage SSIM requires full images.
    # Invalid pixels are filled with local mean to avoid structural artifacts.
    if np.any(~m):
        t_mean = np.mean(t[m]) if np.any(m) else 0
        p_mean = np.mean(p[m]) if np.any(m) else 0
        t_copy = t.copy()
        p_copy = p.copy()
        t_copy[~m] = t_mean
        p_copy[~m] = p_mean
    else:
        t_copy, p_copy = t, p
        
    data_range = config.T_MAX - config.T_MIN
    val = structural_similarity(p_copy, t_copy, data_range=data_range)
    return val

def grad_corr(pred, target, mask):
    p, t, m = _prepare(pred, target, mask)
    
    grad_p = sobel(p)
    grad_t = sobel(t)
    
    # Erode the mask by 2 pixels to avoid edge effects where Sobel uses invalid data
    valid_interior = binary_erosion(m, iterations=2)
    
    if not np.any(valid_interior):
        return np.nan
        
    gp_flat = grad_p[valid_interior]
    gt_flat = grad_t[valid_interior]
    
    if np.std(gp_flat) == 0 or np.std(gt_flat) == 0:
        return 0.0
        
    corr, _ = pearsonr(gp_flat, gt_flat)
    return corr

def evaluate_pairs(pred_batch, target_batch, mask_batch):
    """
    Computes mean metrics across a batch.
    Inputs can be tensors or numpy arrays.
    """
    if isinstance(pred_batch, torch.Tensor):
        pred_batch = pred_batch.detach().cpu().numpy()
        target_batch = target_batch.detach().cpu().numpy()
        mask_batch = mask_batch.detach().cpu().numpy()
        
    # Ensure B dimension exists
    if pred_batch.ndim == 2:
        pred_batch = pred_batch[None, ...]
        target_batch = target_batch[None, ...]
        mask_batch = mask_batch[None, ...]
    
    # Handle optional channel dim
    if pred_batch.ndim == 4:
        pred_batch = pred_batch[:, 0, :, :]
        target_batch = target_batch[:, 0, :, :]
        mask_batch = mask_batch[:, 0, :, :]
        
    B = pred_batch.shape[0]
    
    results = {
        'rmse': [], 'mae': [], 'bias': [], 'psnr': [], 'ssim': [], 'grad_corr': []
    }
    
    for i in range(B):
        p, t, m = pred_batch[i], target_batch[i], mask_batch[i]
        
        results['rmse'].append(rmse(p, t, m))
        results['mae'].append(mae(p, t, m))
        results['bias'].append(bias(p, t, m))
        results['psnr'].append(psnr(p, t, m))
        results['ssim'].append(ssim(p, t, m))
        results['grad_corr'].append(grad_corr(p, t, m))
        
    return {k: np.nanmean(v) for k, v in results.items()}
