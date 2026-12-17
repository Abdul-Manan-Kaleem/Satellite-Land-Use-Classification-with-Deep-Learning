"""Out-of-distribution (OOD) guard: "does this image look like a satellite tile at all?"

Problem: a softmax classifier must spread 100% over its 10 classes, so a photo of two people can still
come out as "River, 100%". Confidence from the softmax / max-logit is therefore NOT a reliable detector
(AUROC only ~0.83 here).  Instead we measure how far the image's *internal features* are from the
training-tile feature distribution:

  * features = global-average-pooled activations of ResNet18 layer2, layer3 and layer4
  * per layer: Mahalanobis distance to the nearest class mean with a tied covariance (Lee et al., 2018)
  * each layer's distance is standardised with the validation median / IQR, then we take the MAX over layers
  * two thresholds from VALIDATION tiles only: 'caution' = 99th percentile, 'out of scope' = 99.5th percentile
    (so ~99.5% of genuine tiles are never rejected). No OOD data is used to choose them.

Usage:  python src/ood.py   -> fits and saves models/ood_stats.npz
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, Path(__file__).parent.as_posix())
from data import get_data, normalize
from models import resnet18_transfer

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ("layer2", "layer3", "layer4")


def load_model():
    m = resnet18_transfer(pretrained=False)
    m.load_state_dict(torch.load(ROOT / "models" / "resnet18_tl.pt", map_location="cpu")); m.eval()
    return m


@torch.no_grad()
def layer_features(model, x, bs=500):
    """Pooled features of layer2/3/4 for x (float [0,1] NCHW). Returns list of 3 arrays (N, C)."""
    outs = [[], [], []]
    for i in range(0, len(x), bs):
        h = normalize(x[i:i + bs]); h = model.maxpool(model.relu(model.bn1(model.conv1(h)))); h = model.layer1(h)
        for k, layer in enumerate((model.layer2, model.layer3, model.layer4)):
            h = layer(h); outs[k].append(h.mean((2, 3)))
    return [torch.cat(o).double().numpy() for o in outs]


def fit_layer(f, y, shrink=1e-3):
    mus = np.stack([f[y == c].mean(0) for c in range(10)])
    c = f - mus[y]; cov = c.T @ c / len(f)
    cov += shrink * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    return mus, np.linalg.inv(cov)


def maha(f, mus, prec):
    return np.stack([np.einsum("ij,jk,ik->i", f - m, prec, f - m) for m in mus], 1).min(1)


class OODGuard:
    """Loads models/ood_stats.npz and scores features; score > threshold means 'not a satellite tile'."""

    def __init__(self, path=ROOT / "models" / "ood_stats.npz"):
        z = np.load(path)
        self.mus = [z[f"mus{k}"] for k in range(3)]; self.prec = [z[f"prec{k}"] for k in range(3)]
        self.med = z["med"]; self.iqr = z["iqr"]; self.threshold = float(z["threshold"]); self.hard = float(z["hard"])

    def score(self, feats):
        """feats: list of 3 arrays (N, C) -> (N,) combined z-score (max over layers)."""
        zs = [(maha(f, self.mus[k], self.prec[k]) - self.med[k]) / self.iqr[k] for k, f in enumerate(feats)]
        return np.maximum.reduce(zs)


if __name__ == "__main__":
    data = get_data(); model = load_model(); ytr = data["train"][1].numpy()
    ftr, fva, fte = (layer_features(model, data[s][0]) for s in ("train", "val", "test"))
    fits = [fit_layer(ftr[k], ytr) for k in range(3)]
    raw_va = [maha(fva[k], *fits[k]) for k in range(3)]
    med = np.array([np.median(v) for v in raw_va]); iqr = np.array([np.subtract(*np.percentile(v, [75, 25])) for v in raw_va])
    stats = {f"mus{k}": fits[k][0] for k in range(3)} | {f"prec{k}": fits[k][1] for k in range(3)} | {"med": med, "iqr": iqr, "threshold": 0.0, "hard": 0.0}
    np.savez(ROOT / "models" / "ood_stats.npz", **stats)
    g = OODGuard(); sva = g.score(fva); thr = float(np.percentile(sva, 99))
    stats["threshold"] = thr; stats["hard"] = float(np.percentile(sva, 99.5)); np.savez(ROOT / "models" / "ood_stats.npz", **stats)
    g = OODGuard(); ste = g.score(fte)
    print(f"threshold (99th percentile of validation z-scores): {thr:.2f}")
    print(f"hard (out-of-scope) threshold, 99.5th percentile: {g.hard:.2f}")
    print(f"validation tiles accepted: {(sva <= thr).mean()*100:.2f}% | TEST tiles accepted: {(ste <= thr).mean()*100:.2f}%")
    json.dump({"threshold": thr, "hard": g.hard, "test_tiles_accepted": float((ste <= thr).mean()), "test_tiles_not_out_of_scope": float((ste <= g.hard).mean())}, open(ROOT / "outputs" / "ood_fit.json", "w"), indent=2)
