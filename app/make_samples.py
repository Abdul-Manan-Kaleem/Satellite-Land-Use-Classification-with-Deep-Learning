"""Save a few held-out TEST tiles per class as demo images for the web app."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_arrays, make_splits
x, y, classes = load_arrays()
_, _, te = make_splits(y)
out = ROOT / "app" / "static" / "samples"; out.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(7)
for ci, c in enumerate(classes):
    ids = rng.choice([i for i in te if y[i] == ci], 3, replace=False)
    for k, i in enumerate(ids):
        Image.fromarray(x[i]).resize((256, 256), Image.BICUBIC).save(out / f"{c}_{k+1}.png")
print("saved", len(list(out.glob('*.png'))), "samples")
