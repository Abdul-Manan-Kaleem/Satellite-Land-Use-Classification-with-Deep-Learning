"""Evaluate saved models on the held-out test set and produce all figures/tables.

Outputs (outputs/figures, outputs/metrics.json):
  training curves, baseline-vs-main comparison, regularization ablation, LR sweep,
  confusion matrices, per-class F1, misclassified samples, sample predictions.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

sys.path.insert(0, Path(__file__).parent.as_posix())
from data import get_data
from models import MLPBaseline, EuroCNN, resnet18_transfer
from train import predict

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"; RUNS = ROOT / "outputs" / "runs"; MODELS = ROOT / "models"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25})
COL = {"mlp_baseline": "#9aa0a6", "cnn_noreg": "#f59e0b", "cnn_reg": "#4f6df5", "resnet18_tl": "#10b981"}
NICE = {"mlp_baseline": "MLP baseline", "cnn_noreg": "CNN (no reg.)", "cnn_reg": "CNN (all reg.)",
        "resnet18_tl": "ResNet18 (transfer)"}

data = get_data(); classes = data["classes"]
xte, yte = data["test"]; yte_np = yte.numpy()
H = lambda n: json.load(open(RUNS / f"{n}_history.json"))

builders = {"mlp_baseline": lambda: MLPBaseline(), "cnn_noreg": lambda: EuroCNN(dropout=0.0),
            "cnn_reg": lambda: EuroCNN(dropout=0.3), "resnet18_tl": lambda: resnet18_transfer(pretrained=False)}
metrics, probs = {}, {}
for n, mk in builders.items():
    f = MODELS / f"{n}.pt"
    if not f.exists():
        continue
    m = mk(); m.load_state_dict(torch.load(f, map_location="cpu")); m.eval()
    p = torch.softmax(predict(m, xte), 1).numpy(); probs[n] = p
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(yte_np, pred, average="macro")
    metrics[n] = {"test_acc": accuracy_score(yte_np, pred), "macro_precision": pr, "macro_recall": rc,
                  "macro_f1": f1, "params": H(n)["params"], "test_loss": float(-np.log(p[np.arange(len(p)), yte_np] + 1e-12).mean()),
                  "per_class_f1": dict(zip(classes, precision_recall_fscore_support(yte_np, pred)[2].tolist()))}
    print(n, {k: round(v, 4) for k, v in metrics[n].items() if k != "per_class_f1"})
json.dump(metrics, open(ROOT / "outputs" / "metrics.json", "w"), indent=2)
names = list(metrics)

# ---- 1. training curves (all main models)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in names:
    h = H(n); e = range(1, len(h["val_acc"]) + 1)
    ax[0].plot(e, h["train_loss"], "--", color=COL[n], alpha=.6); ax[0].plot(e, h["val_loss"], color=COL[n], label=NICE[n])
    ax[1].plot(e, h["train_acc"], "--", color=COL[n], alpha=.6); ax[1].plot(e, h["val_acc"], color=COL[n], label=NICE[n])
ax[0].set(title="Loss (dashed = train, solid = validation)", xlabel="Epoch", ylabel="Cross-entropy")
ax[1].set(title="Accuracy (dashed = train, solid = validation)", xlabel="Epoch", ylabel="Accuracy")
ax[1].legend(); plt.tight_layout(); plt.savefig(FIG / "training_curves.png"); plt.close()

# ---- 2. baseline vs main validation accuracy (slide 16 style) + test bar chart
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in names:
    ax[0].plot(range(1, len(H(n)["val_acc"]) + 1), H(n)["val_acc"], color=COL[n], label=NICE[n], lw=2)
ax[0].set(title="Baseline vs main models: validation accuracy", xlabel="Epoch", ylabel="Validation accuracy"); ax[0].legend()
accs = [metrics[n]["test_acc"] * 100 for n in names]
b = ax[1].bar([NICE[n] for n in names], accs, color=[COL[n] for n in names])
ax[1].bar_label(b, fmt="%.1f%%"); ax[1].set(title="Held-out test accuracy", ylim=(0, 105)); ax[1].tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.savefig(FIG / "model_comparison.png"); plt.close()

# ---- 3. regularization ablation (val acc + generalization gap)
abl = [("cnn_noreg", "None"), ("cnn_only_dropout", "Dropout"), ("cnn_only_wd", "Weight decay"),
       ("cnn_only_aug", "Augmentation"), ("cnn_reg", "All combined")]
abl = [(n, l) for n, l in abl if (RUNS / f"{n}_history.json").exists()]
va = [max(H(n)["val_acc"]) * 100 for n, _ in abl]
gap = [(H(n)["train_acc"][-1] - H(n)["val_acc"][-1]) * 100 for n, _ in abl]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
b = ax[0].bar([l for _, l in abl], va, color="#4f6df5"); ax[0].bar_label(b, fmt="%.1f"); ax[0].set(title="Best validation accuracy (%)", ylim=(80, 100))
b = ax[1].bar([l for _, l in abl], gap, color="#f59e0b"); ax[1].bar_label(b, fmt="%.1f"); ax[1].set(title="Train - validation accuracy gap (pts)")
for a in ax: a.tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.savefig(FIG / "regularization_ablation.png"); plt.close()
json.dump({l: {"val_acc": v, "gap": g} for (n, l), v, g in zip(abl, va, gap)}, open(ROOT / "outputs" / "ablation.json", "w"), indent=2)

# ---- 4. learning-rate sweep
lrs = [3e-4, 1e-3, 3e-3, 1e-2]
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); res = {}
for lr in lrs:
    f = RUNS / f"cnn_lr_{lr:g}_history.json"
    if f.exists():
        h = json.load(open(f)); ax[0].plot(range(1, len(h["val_acc"]) + 1), h["val_acc"], label=f"lr={lr:g}", lw=2)
        res[lr] = max(h["val_acc"]) * 100
ax[0].set(title="Learning-rate sweep: validation accuracy", xlabel="Epoch", ylabel="Val accuracy"); ax[0].legend()
b = ax[1].bar([f"{k:g}" for k in res], list(res.values()), color="#4f6df5"); ax[1].bar_label(b, fmt="%.1f")
ax[1].set(title="Best validation accuracy (%)", xlabel="Learning rate", ylim=(70, 100))
plt.tight_layout(); plt.savefig(FIG / "lr_sweep.png"); plt.close()
json.dump({str(k): v for k, v in res.items()}, open(ROOT / "outputs" / "lr_sweep.json", "w"), indent=2)

# ---- 5. confusion matrices for every model + a large one for the best
best = max(names, key=lambda n: metrics[n]["test_acc"])
fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 5))
for a, n in zip(np.atleast_1d(axes), names):
    cm = confusion_matrix(yte_np, probs[n].argmax(1), normalize="true")
    sns.heatmap(cm, ax=a, cmap="Blues", cbar=False, xticklabels=range(10), yticklabels=range(10), annot=True, fmt=".2f", annot_kws={"size": 6})
    a.set(title=f"{NICE[n]} ({metrics[n]['test_acc']*100:.1f}%)", xlabel="Predicted", ylabel="True"); a.grid(False)
plt.tight_layout(); plt.savefig(FIG / "confusion_all.png"); plt.close()
cm = confusion_matrix(yte_np, probs[best].argmax(1))
fig, a = plt.subplots(figsize=(8.5, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=a)
a.set(title=f"Confusion matrix - {NICE[best]} (test set)", xlabel="Predicted", ylabel="True"); a.grid(False)
plt.xticks(rotation=40, ha="right"); plt.tight_layout(); plt.savefig(FIG / "confusion_best.png"); plt.close()

# ---- 6. per-class F1 of best vs others
fig, a = plt.subplots(figsize=(11, 4)); w = .8 / len(names)
for i, n in enumerate(names):
    a.bar(np.arange(10) + i * w, [metrics[n]["per_class_f1"][c] for c in classes], w, label=NICE[n], color=COL[n])
a.set_xticks(np.arange(10) + .4 - w / 2); a.set_xticklabels(classes, rotation=30, ha="right"); a.set(title="Per-class F1 (test)", ylim=(0, 1.05)); a.legend(ncol=4, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "per_class_f1.png"); plt.close()

# ---- 7. error analysis for best model
pred = probs[best].argmax(1); conf = probs[best].max(1)
wrong = np.where(pred != yte_np)[0]
pairs = {}
for i in wrong:
    k = f"{classes[yte_np[i]]} -> {classes[pred[i]]}"; pairs[k] = pairs.get(k, 0) + 1
top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
json.dump({"model": best, "n_errors": int(len(wrong)), "top_confusions": top,
           "mean_conf_correct": float(conf[pred == yte_np].mean()), "mean_conf_wrong": float(conf[wrong].mean()),
           "report": classification_report(yte_np, pred, target_names=classes, output_dict=True)},
          open(ROOT / "outputs" / "error_analysis.json", "w"), indent=2)
print("errors", len(wrong), top)
sel = wrong[np.argsort(-conf[wrong])][:18]  # most confident mistakes
fig, axes = plt.subplots(3, 6, figsize=(13, 7.2))
for a, i in zip(axes.ravel(), sel):
    a.imshow(xte[i].permute(1, 2, 0).numpy()); a.axis("off")
    a.set_title(f"True: {classes[yte_np[i]]}\nPred: {classes[pred[i]]} ({conf[i]*100:.0f}%)", fontsize=7.5, color="#b91c1c")
plt.suptitle(f"{NICE[best]}: most confident misclassifications", y=.99); plt.tight_layout(); plt.savefig(FIG / "misclassified.png"); plt.close()

# ---- 8. random sample predictions
rng = np.random.RandomState(1); sel = rng.choice(len(yte_np), 18, replace=False)
fig, axes = plt.subplots(3, 6, figsize=(13, 7.2))
for a, i in zip(axes.ravel(), sel):
    ok = pred[i] == yte_np[i]; a.imshow(xte[i].permute(1, 2, 0).numpy()); a.axis("off")
    a.set_title(f"{classes[pred[i]]} ({conf[i]*100:.0f}%)\ntrue: {classes[yte_np[i]]}", fontsize=7.5, color="#15803d" if ok else "#b91c1c")
plt.suptitle(f"{NICE[best]}: random test predictions (green = correct)", y=.99); plt.tight_layout(); plt.savefig(FIG / "sample_predictions.png"); plt.close()
print("done; best =", best)
