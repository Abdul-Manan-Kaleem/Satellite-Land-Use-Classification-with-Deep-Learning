"""Data loading, stratified splitting, normalization and augmentation for EuroSAT."""
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "EuroSAT" / "EuroSAT_RGB"
CACHE = ROOT / "data" / "eurosat_cache.npz"
SEED = 42

# Channel statistics computed in explore.py (on a 3000-image sample).
MEAN = torch.tensor([0.3506, 0.3848, 0.4163]).view(1, 3, 1, 1)
STD = torch.tensor([0.2030, 0.1377, 0.1164]).view(1, 3, 1, 1)


def load_arrays():
    """Read every image once into a uint8 array (N,64,64,3) and cache to disk."""
    classes = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    if CACHE.exists():
        z = np.load(CACHE)
        return z["x"], z["y"], classes
    xs, ys = [], []
    for ci, c in enumerate(classes):
        for f in sorted((DATA / c).glob("*.jpg")):
            xs.append(np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8))
            ys.append(ci)
    x, y = np.stack(xs), np.array(ys, dtype=np.int64)
    np.savez_compressed(CACHE, x=x, y=y)
    return x, y, classes


def make_splits(y):
    """Stratified 70/15/15 split (train / val / test). The test set is never used for tuning."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    return tr, va, te


def to_tensor(x_uint8):
    """uint8 NHWC -> float NCHW in [0,1] (min-max normalization, x/255)."""
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x):
    """Standardize with dataset mean/std."""
    return (x - MEAN) / STD


def augment(x):
    """Batch-wise augmentation on [0,1] tensors (N,3,H,W).

    Satellite imagery has no canonical orientation, so random flips and 90-degree
    rotations are label-preserving. Mild brightness/contrast jitter simulates
    atmospheric / seasonal variation.
    """
    n = x.shape[0]
    flip = torch.rand(n) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    flip = torch.rand(n) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(2), x)
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    b = 1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.3   # brightness +-15%
    c = 1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.3   # contrast +-15%
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * c + m) * b
    return x.clamp_(0, 1)


def get_data():
    """Return dict of tensors for train/val/test plus class names."""
    x, y, classes = load_arrays()
    tr, va, te = make_splits(y)
    out = {"classes": classes}
    for name, ix in (("train", tr), ("val", va), ("test", te)):
        out[name] = (to_tensor(x[ix]), torch.from_numpy(y[ix]))
    out["idx"] = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}
    return out


if __name__ == "__main__":
    d = get_data()
    for k in ("train", "val", "test"):
        print(k, tuple(d[k][0].shape), torch.bincount(d[k][1]).tolist())
    json.dump(d["idx"], open(ROOT / "outputs" / "split_indices.json", "w"))
