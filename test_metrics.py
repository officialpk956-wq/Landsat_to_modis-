import sys
import numpy as np
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src import config
from src.metrics import evaluate_pairs

def main():
    # 1. Target vs Target (Identity)
    np.random.seed(42)
    # generate a target patch in [0, 1]
    target = np.random.rand(2, 64, 64).astype(np.float32)
    # Apply a little blur so it's not pure noise (Sobel likes smooth stuff)
    from scipy.ndimage import gaussian_filter
    target[0] = gaussian_filter(target[0], sigma=1.5)
    target[1] = gaussian_filter(target[1], sigma=1.5)
    
    mask = np.ones((2, 64, 64), dtype=bool)
    mask[:, 0:2, :] = False  # just to test masking
    
    print("=== Identity Test (Target vs Target) ===")
    res_id = evaluate_pairs(target, target, mask)
    for k, v in res_id.items():
        print(f"{k}: {v:.4f}")
        
    # 2. Target vs Random Noise
    pred = np.random.rand(2, 64, 64).astype(np.float32)
    
    print("\n=== Random Noise Test ===")
    res_noise = evaluate_pairs(pred, target, mask)
    for k, v in res_noise.items():
        print(f"{k}: {v:.4f}")
        
    # Validation logic for automated script checking
    assert res_id['rmse'] < 1e-5
    assert res_id['mae'] < 1e-5
    assert abs(res_id['bias']) < 1e-5
    assert res_id['psnr'] > 100 or np.isinf(res_id['psnr'])
    assert abs(res_id['ssim'] - 1.0) < 1e-5
    assert abs(res_id['grad_corr'] - 1.0) < 1e-5
    
    assert res_noise['rmse'] > 5.0  # Should be significant in Celsius
    assert res_noise['ssim'] < 0.2  # Should be low
    assert abs(res_noise['grad_corr']) < 0.2 # Should be uncorrelated
    
    print("\nAll metrics sanity checks passed!")

if __name__ == "__main__":
    main()
