from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
LANDSAT_DIR = DATA_DIR / "Landsat"
MODIS_DIR = DATA_DIR / "MODIS"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
COMPARISONS_DIR = OUTPUT_DIR / "comparisons"

# Data constants
NODATA_THRESHOLD = -1e30
PIXEL_SIZE_M = 30

# Scene configurations
SCENES = {
    '130222': (716, 562),
    '141222': (716, 562),
    '180422': (716, 562),
    '200522': (716, 562),
    '070523': (728, 1427),
    '240223': (728, 1427),
    '171223': (728, 1427)
}

# Normalization constants
T_MIN = -10.0
T_MAX = 60.0

def normalize(x):
    """Affine map from [T_MIN, T_MAX] to [0, 1]."""
    return (x - T_MIN) / (T_MAX - T_MIN)

def denormalize(x):
    """Affine map from [0, 1] to [T_MIN, T_MAX]."""
    return x * (T_MAX - T_MIN) + T_MIN

# Patch constants
PATCH = 64
STRIDE_TRAIN = 32
VALID_FRAC_MIN = 0.95

# Training constants
BATCH = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 200
PATIENCE = 15
SEED = 42

# UNet specific config frozen after dev-fold tuning
UNET_LR = 1e-3
UNET_SSIM_WEIGHT = 0.1

def set_seed(seed=SEED):
    """Seed random, numpy, and torch for reproducibility."""
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
