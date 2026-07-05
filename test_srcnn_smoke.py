import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.train import train_fold
from src.data_io import list_pairs

def main():
    dates = list_pairs()
    heldout = dates[0]
    
    print(f"Running SMOKE TEST on fold {heldout} using 'srcnn' model...")
    # 2 epochs, subset limited to 2 batches per date just to run fast
    train_fold('srcnn', heldout, max_epochs=2, subset_limit=2)
    
    print("Smoke test finished!")

if __name__ == "__main__":
    main()
