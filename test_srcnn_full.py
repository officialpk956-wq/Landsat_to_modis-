import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.train import train_all_folds

def main():
    print("Running FULL 7-fold LOSO training for SRCNN...")
    train_all_folds('srcnn')
    print("Full SRCNN training finished!")

if __name__ == "__main__":
    main()
