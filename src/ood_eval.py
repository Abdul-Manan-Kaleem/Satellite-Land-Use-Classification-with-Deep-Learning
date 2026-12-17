"""Evaluate the OOD guard on non-satellite images that were NOT used to set the threshold.

Sets: (1) ordinary photos (a portrait of a person, a street scene, a flower; matplotlib/sklearn sample photos)
      (2) Windows default landscape wallpapers, if present  (3) random noise  (4) CIFAR-10 objects, if downloaded
Each photo is converted exactly like an upload in the web app (random square crop -> 64x64).
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, Path(__file__).parent.as_posix())
import matplotlib, sklearn
from sklearn.metrics import roc_auc_score
from data import get_data, to_tensor
from ood import load_model, layer_features, OODGuard

ROOT = Path(__file__).resolve().parents[1]
model, guard = load_model(), OODGuard(); thr = guard.hard  # 'out of scope' threshold = 99.5th percentile of validation tiles
rng = np.random.RandomState(0)
S = lambda arr: guard.score(layer_features(model, to_tensor(arr)))


def photo_crops(paths, n=40):
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB"); W, H = im.size
        for _ in range(n):
            s = int(min(W, H) * rng.uniform(0.55, 1.0)); x0, y0 = rng.randint(0, W - s + 1), rng.randint(0, H - s + 1)
            out.append(np.asarray(im.crop((x0, y0, x0 + s, y0 + s)).resize((64, 64), Image.BICUBIC)))
    return np.stack(out)


mpl = Path(matplotlib.__file__).parent / "mpl-data" / "sample_data"; skl = Path(sklearn.__file__).parent / "datasets" / "images"
sets = {"sample photos (person portrait, street, flower)": photo_crops([mpl / "grace_hopper.jpg", skl / "china.jpg", skl / "flower.jpg"], 60)}
wall = glob.glob("C:/Windows/Web/Wallpaper/Windows/*.jpg") + glob.glob("C:/Windows/Web/Wallpaper/Theme*/*.jpg")
if wall: sets[f"Windows default landscape wallpapers ({len(wall)} photos)"] = photo_crops(wall, 25)
sets["random noise"] = rng.randint(0, 256, (200, 64, 64, 3)).astype(np.uint8)
try:
    import torchvision
    c = torchvision.datasets.CIFAR10(str(ROOT / "data" / "ood_cifar"), train=False, download=False)
    idx = rng.choice(len(c), 1500, replace=False)
    sets["CIFAR-10 object photos (1500)"] = np.stack([np.asarray(c[i][0].resize((64, 64), Image.BICUBIC)) for i in idx])
except Exception:
    pass

ste = guard.score(layer_features(model, get_data()["test"][0]))
res = {"threshold": thr, "tiles_caution_or_worse_pct": float((ste > guard.threshold).mean() * 100), "caution_threshold": guard.threshold, "test_tiles_accepted_pct": float((ste <= thr).mean() * 100), "sets": {}}
print(f"{'genuine satellite test tiles (should be accepted)':58s} accepted {(ste<=thr).mean()*100:5.1f}%")
alls = []
for name, arr in sets.items():
    s = S(arr); alls.append(s)
    res["sets"][name] = {"n": int(len(s)), "flagged_pct": float((s > thr).mean() * 100), "caution_or_worse_pct": float((s > guard.threshold).mean() * 100)}
    print(f"{name:58s} n={len(s):5d} out-of-scope: {(s>thr).mean()*100:5.1f}%  | caution-or-worse: {(s>guard.threshold).mean()*100:5.1f}%")
oo = np.concatenate(alls)
res["auroc"] = float(roc_auc_score(np.r_[np.zeros(len(ste)), np.ones(len(oo))], np.r_[ste, oo]))
print("AUROC tiles vs non-tiles:", round(res["auroc"], 4))
json.dump(res, open(ROOT / "outputs" / "ood_eval.json", "w"), indent=2)
