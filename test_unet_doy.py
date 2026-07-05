import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.train import train_all_folds

if __name__ == "__main__":
    train_all_folds("unet", input_mode="doy")
    print("Full DOY UNet training finished!")
