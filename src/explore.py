"""Phase 1: dataset exploration for EuroSAT (RGB). Saves figures + a stats json."""
import json, random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "EuroSAT" / "EuroSAT_RGB"
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
random.seed(0)

classes = sorted(p.name for p in DATA.iterdir() if p.is_dir())
files = {c: sorted((DATA / c).glob("*.jpg")) for c in classes}
counts = {c: len(v) for c, v in files.items()}
print(counts, sum(counts.values()))

# --- class distribution
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(classes, [counts[c] for c in classes], color="#4f6df5")
ax.set_xlabel("Number of images"); ax.set_title("EuroSAT class distribution")
for i, c in enumerate(classes):
    ax.text(counts[c] + 30, i, str(counts[c]), va="center", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "class_distribution.png", dpi=150); plt.close()

# --- sample grid (5 per class)
fig, axes = plt.subplots(len(classes), 6, figsize=(10, 17))
for r, c in enumerate(classes):
    axes[r, 0].text(0.95, 0.5, c, ha="right", va="center", fontsize=10); axes[r, 0].axis("off")
    for k, f in enumerate(random.sample(files[c], 5)):
        axes[r, k + 1].imshow(Image.open(f)); axes[r, k + 1].axis("off")
plt.tight_layout(); plt.savefig(FIG / "sample_grid.png", dpi=110); plt.close()

# --- sizes, modes, per-channel stats on a 3000 image subset
allf = [f for v in files.values() for f in v]
sizes, modes = set(), set()
sub = random.sample(allf, 3000)
arr = []
for f in sub:
    im = Image.open(f); sizes.add(im.size); modes.add(im.mode)
    arr.append(np.asarray(im.convert("RGB"), dtype=np.float32) / 255)
arr = np.stack(arr)
mean, std = arr.mean((0, 1, 2)).tolist(), arr.std((0, 1, 2)).tolist()
print("sizes", sizes, "modes", modes, "mean", mean, "std", std)

# --- bad-file check across everything
bad = []
for f in allf:
    try:
        with Image.open(f) as im: im.verify()
    except Exception as e:
        bad.append(str(f))
print("corrupt files:", len(bad))

# --- per-class mean colour
fig, ax = plt.subplots(figsize=(9, 4))
cm = []
for c in classes:
    xs = [np.asarray(Image.open(f).convert("RGB"), dtype=np.float32).mean((0, 1)) / 255 for f in random.sample(files[c], 100)]
    cm.append(np.mean(xs, 0))
ax.imshow(np.array(cm)[:, None, :], aspect="auto")
ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes); ax.set_xticks([])
ax.set_title("Average colour per class")
plt.tight_layout(); plt.savefig(FIG / "class_mean_colour.png", dpi=150); plt.close()

json.dump({"classes": classes, "counts": counts, "total": sum(counts.values()),
           "image_sizes": [list(s) for s in sizes], "modes": list(modes),
           "mean": mean, "std": std, "corrupt": bad},
          open(ROOT / "outputs" / "dataset_stats.json", "w"), indent=2)
