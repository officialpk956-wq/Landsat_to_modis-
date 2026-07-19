"""Stack the existing best-case (141222) and worst-case (240223) stitched
panels into one 2-row qualitative comparison figure for the paper."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from PIL import Image
from src import config

C = config.COMPARISONS_DIR
top = Image.open(C / "stitched_guided_141222.png")
bottom = Image.open(C / "stitched_guided_240223.png")

w = max(top.width, bottom.width)
h = top.height + bottom.height
canvas = Image.new("RGB", (w, h), "white")
canvas.paste(top, (0, 0))
canvas.paste(bottom, (0, top.height))

out = C / "figure_qualitative_best_worst.png"
canvas.save(out)
print(f"Saved: {out} ({w}x{h}) -- top: 141222 (best case), bottom: 240223 (worst case)")
