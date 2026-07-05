import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))
import src.config as cfg
import math

def test_roundtrip(x):
    normalized = cfg.normalize(x)
    denormalized = cfg.denormalize(normalized)
    assert math.isclose(x, denormalized, rel_tol=1e-5, abs_tol=1e-5), f"Failed for {x}: got {denormalized}"
    print(f"Roundtrip for {x:5.1f} °C passed! (normalized = {normalized:.2f})")

if __name__ == "__main__":
    print("Testing config imports...")
    print(f"Data dir: {cfg.DATA_DIR}")
    print("Testing normalization roundtrip...")
    test_roundtrip(cfg.T_MIN)
    test_roundtrip(cfg.T_MAX)
    test_roundtrip(20.0)
    print("All config tests passed.")
