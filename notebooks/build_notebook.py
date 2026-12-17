"""Builds the capstone notebook (unexecuted). Execute with run_notebook.py.

The notebook is self-contained: the pipeline code from src/ is embedded into cells so the
professor sees every line, and all training is executed live when the notebook runs.
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
NAME = "Abdul_Manan_Kaleem_55762_ANN_DL_Lab12_Capstone"
nb = nbf.v4.new_notebook()
C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: C.append(nbf.v4.new_code_cell(t.strip()))


def src_text(name, drop=()):
    """Return a source file with some import lines removed and __main__ block cut."""
    t = (SRC / name).read_text(encoding="utf-8")
    t = t.split('if __name__ == "__main__":')[0]
    out = []
    for line in t.splitlines():
        if any(line.startswith(d) for d in drop):
            continue
        out.append(line)
    return "\n".join(out).strip()


# ------------------------------------------------------------------ Deliverable 1
md(f"""
# Capstone Project: Satellite Land-Use Classification with Deep Learning
### Lab 12 · Artificial Neural Networks and Deep Learning

| | |
|---|---|
| **Student Name** | Abdul Manan Kaleem |
| **SAP ID** | 55762 |
| **Program** | BS Computer Science (BSCS) |
| **Course** | Artificial Neural Networks and Deep Learning |
| **Lab Number** | Lab 12 (Capstone) |
| **Instructor** | Mr. Tajamul Shahzad |
| **University** | Riphah International University, Islamabad Campus |

## Deliverable 1: Project Proposal

I chose **Track A (Image Classification)**. The dataset is **EuroSAT (RGB)**, which contains 27,000 labelled 64×64 Sentinel-2 satellite tiles in 10 land-use classes (AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake). The problem is to automatically recognise what a patch of the Earth's surface is used for, which supports land-cover mapping, urban planning, agricultural monitoring and environmental change detection. Success criteria are: (1) a clear gain of a convolutional model over a plain MLP baseline, (2) at least 95% test accuracy and macro-F1 for the final model, and (3) a justified understanding of which classes are confused and why. I will build an MLP baseline, a custom CNN, and a transfer-learned ResNet18, apply L2 weight decay, dropout, data augmentation and early stopping, and compare them fairly on a held-out test set that is never used for tuning. I will also run a learning-rate experiment, and finally deploy the best model as a web application.
""")

md("## Setup: imports, device and reproducibility")
code("""
import os, sys, json, time, copy, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from PIL import Image
import torch, torch.nn as nn, torchvision
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             precision_recall_fscore_support)

# Use the best available accelerator: CUDA (e.g. Colab) -> DirectML (AMD/Intel GPU on Windows) -> CPU.
if not torch.cuda.is_available():
    try:
        import torch_directml            # AMD GPU on Windows
        os.environ["EURO_DEVICE"] = "dml"
    except ImportError:
        pass

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
(ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| EURO_DEVICE:", os.environ.get("EURO_DEVICE", "auto"))
""")

md("""
## Deliverable 2: Data Preprocessing

**Download (if needed).** EuroSAT is publicly available on Zenodo (Helber et al., 2019). The cell below downloads and unzips it the first time.
""")
code("""
DATA_DIR = ROOT / "data" / "EuroSAT" / "EuroSAT_RGB"
if not DATA_DIR.exists():
    (ROOT / "data").mkdir(exist_ok=True)
    z = ROOT / "data" / "EuroSAT_RGB.zip"
    print("downloading EuroSAT (95 MB)..."); urllib.request.urlretrieve("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", z)
    zipfile.ZipFile(z).extractall(ROOT / "data" / "EuroSAT")
classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
counts = {c: len(list((DATA_DIR / c).glob("*.jpg"))) for c in classes}
print(pd.Series(counts, name="images").to_frame().assign(share=lambda d: (d.images / d.images.sum() * 100).round(1)))
print("total:", sum(counts.values()))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].barh(classes, list(counts.values()), color="#4f6df5"); ax[0].set(title="Class distribution", xlabel="images")
rng = np.random.RandomState(0); tiles = []
for c in classes:
    fs = sorted((DATA_DIR / c).glob("*.jpg")); tiles.append(np.concatenate([np.asarray(Image.open(fs[i])) for i in rng.choice(len(fs), 4, replace=False)], 1))
ax[1].remove()
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(11, 8))
for k, (a_, sl) in enumerate(zip(ax, (slice(0, 5), slice(5, 10)))):
    a_.imshow(np.concatenate(tiles[sl], 0)); a_.set_yticks([32 + 64 * i for i in range(5)]); a_.set_yticklabels(classes[sl]); a_.set_xticks([]); a_.grid(False)
ax[0].set_title("4 random tiles per class"); plt.tight_layout(); plt.show()
""")
md("""
**Cleaning checks.** All images must be readable, RGB and 64×64. We verify this over the whole dataset (the slides ask us to *fix missing values and bad samples*).
""")
code("""
bad, sizes = [], set()
for c in classes:
    for f in (DATA_DIR / c).glob("*.jpg"):
        try:
            with Image.open(f) as im: im.verify(); sizes.add(im.size)
        except Exception: bad.append(f)
print("image sizes found:", sizes, "| corrupt files:", len(bad))
""")
md("""
**Preprocessing decisions (and why)**

* **Min-max scaling** `x' = x/255` maps pixels to [0,1]; then **per-channel standardisation** with the training mean/std puts all inputs on a similar scale, so gradient descent converges faster (slide 8). ImageNet-pretrained ResNet18 also expects standardised inputs.
* **Stratified 70 / 15 / 15 split** (train / validation / test, fixed seed 42). Stratification keeps the class proportions identical in each split (Pasture has only 2,000 images versus 3,000 for others). *The test set is touched only for the final evaluation.*
* **Augmentation (training only):** random horizontal/vertical flips, random 90° rotations and ±15% brightness/contrast. A satellite tile has no canonical "up", so these transformations do not change the label; the brightness/contrast jitter imitates atmospheric and seasonal variation.
* **Tokenisation / missing values:** not applicable (image data, no missing values).

Below is the data pipeline code (`src/data.py`), embedded so every line can be inspected.
""")
code(src_text("data.py", drop=("from pathlib import Path",)).replace(
    'ROOT = Path(__file__).resolve().parents[1]\n',
    'ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()\n'))
code("""
data = get_data(); classes = data["classes"]
for k in ("train", "val", "test"):
    x, y = data[k]; print(f"{k:5s} images {tuple(x.shape)}  per-class: {torch.bincount(y).tolist()}")
print("channel mean/std used:", MEAN.flatten().tolist(), STD.flatten().tolist())
""")
code("""
# Visualise the augmentation on a few training tiles (top row original, rows below: random augmentations)
xs = data["train"][0][:6]
fig, ax = plt.subplots(4, 6, figsize=(11, 7.5)); torch.manual_seed(1)
for j in range(6):
    ax[0, j].imshow(xs[j].permute(1, 2, 0)); ax[0, j].set_title(classes[data["train"][1][j]][:10], fontsize=8)
    for r in range(1, 4): ax[r, j].imshow(augment(xs[j:j+1])[0].permute(1, 2, 0))
for a in ax.ravel(): a.axis("off")
ax[0, 0].set_ylabel("original"); plt.suptitle("Original (top) vs three random augmentations"); plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------ models / training
md("""
## Model, training utilities and device

The next two cells embed `src/models.py` (all three architectures) and `src/train.py` (generic training loop with validation, early stopping and checkpointing).
""")
code(src_text("models.py"))
code(src_text("train.py", drop=("from data import", "from pathlib import Path")).replace(
    'ROOT = Path(__file__).resolve().parents[1]\n',
    'ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()\n'))
code("""
print("training device:", DEVICE)
RUNS = ROOT / "outputs" / "runs"; MODELS = ROOT / "models"; RUNS.mkdir(parents=True, exist_ok=True)
summary = {}

def _log(m):
    # print every 5th epoch (and any early-stopping message) to keep the output readable
    if " ep " not in m or int(m.split(" ep ")[1][:2]) % 5 == 0: print(m)

def run(name, model, save=False, **kw):
    \"\"\"Train one configuration, save its history (+ weights if save=True) and log a summary row.\"\"\"
    seed_everything(42); t0 = time.time()
    h = fit(model, data, name=name, save_dir=MODELS if save else None, log=_log, **kw)
    h["train_time_s"] = time.time() - t0; h["params"] = count_params(model)
    json.dump(h, open(RUNS / f"{name}_history.json", "w"))
    summary[name] = {"best_val_acc": max(h["val_acc"]), "best_val_loss": min(h["val_loss"]), "final_train_acc": h["train_acc"][-1],
                     "epochs": h["epochs_run"], "params": h["params"], "time_s": h["train_time_s"]}
    json.dump(summary, open(RUNS / "summary.json", "w"), indent=2)
    print(f"==> {name}: best val acc {summary[name]['best_val_acc']:.4f} | train acc {summary[name]['final_train_acc']:.4f} | {h['params']:,} params | {h['train_time_s']/60:.1f} min\\n")
    return h
""")

# ------------------------------------------------------------------ D3 baseline
md("""
## Deliverable 3: Baseline model (shallow MLP)

Exactly the reference model from the slides: **Flatten → Dense(64, ReLU) → Softmax** (the softmax is folded into the cross-entropy loss for numerical stability).

* **Loss:** cross-entropy for integer labels (equivalent to Keras *sparse categorical cross-entropy*), the standard choice for multi-class classification.
* **Optimizer:** Adam, learning rate 1e-3: adaptive per-parameter steps, robust default, no manual momentum tuning.
* A OneCycle learning-rate schedule (warm-up then cosine decay) is used throughout so that every model gets the same schedule.
""")
code("""
baseline = MLPBaseline()
print(baseline, "\\nparameters:", f"{count_params(baseline):,}")
h_mlp = run("mlp_baseline", baseline, save=True, epochs=20, lr=1e-3, use_aug=False)
""")

# ------------------------------------------------------------------ D4 main model
md("""
## Deliverable 4: Main models

**Why a CNN?** An MLP flattens the 64×64×3 image into 12,288 numbers and destroys the spatial layout; it must learn every pattern at every position separately (787k parameters in the baseline above). A CNN uses *shared local filters*, so a "field edge" or "road" detector is learned once and applied everywhere (translation equivariance). Pooling makes features progressively more abstract and position-tolerant, which is what land-use recognition needs.

**Model A: custom CNN (`EuroCNN`, 84k parameters)**

| Stage | Layers | Reason |
|---|---|---|
| Stem | 3×3 Conv stride 2 + BN + ReLU (64→32 px) | Cuts compute ~4× with little accuracy loss on small tiles |
| 3 conv blocks | [Conv3×3-BN-ReLU]×2 + MaxPool, filters 16 → 32 → 64 | Stacked small kernels = large receptive field with few weights; BatchNorm stabilises and speeds training |
| Head | Global Average Pooling → Dropout → Dense(128) → Dropout → Dense(10) | GAP removes the huge flatten-dense layer (far fewer weights ⇒ less overfitting) |

**Model B: ResNet18 with transfer learning (11.2M parameters, final model).** Pretrained on ImageNet, its early layers already detect edges, textures and colour blobs, which also appear in aerial imagery. Residual (skip) connections make a deep network easy to optimise. We replace the classifier with `Dropout(0.3) → Linear(512, 10)` and fine-tune **all** layers (the domain gap from photographs to satellite tiles is large enough that freezing the backbone would hurt).

First, Model A **without any regularization** (no dropout, no weight decay, no augmentation, no early stopping):
""")
code("""
cnn_noreg_model = EuroCNN(dropout=0.0)
print(cnn_noreg_model)
h_noreg = run("cnn_noreg", cnn_noreg_model, save=True, epochs=15, lr=3e-3, use_aug=False)
""")

# ------------------------------------------------------------------ D5 regularisation
md("""
## Deliverable 5: Regularization (with vs without)

We study four regularizers on the CNN, individually and combined:

* **Dropout** (0.3): randomly switches off neurons so they cannot co-depend.
* **L2 weight decay** (1e-2, applied through AdamW's decoupled decay): keeps weights small.
* **Data augmentation**: flips / rotations / jitter, effectively more training data.
* **Early stopping** (patience 5 on validation loss, restoring the best weights).

Every run uses the same seed, schedule and epochs, so differences come from the regularizer only.
""")
code("""
h_dropout = run("cnn_only_dropout", EuroCNN(dropout=0.3), epochs=12, lr=3e-3, use_aug=False)
h_wd      = run("cnn_only_wd",      EuroCNN(dropout=0.0), epochs=12, lr=3e-3, weight_decay=1e-2, use_aug=False)
h_aug     = run("cnn_only_aug",     EuroCNN(dropout=0.0), epochs=12, lr=3e-3, use_aug=True)
h_reg     = run("cnn_reg",          EuroCNN(dropout=0.3), save=True, epochs=15, lr=3e-3, weight_decay=1e-2, use_aug=True, patience=5)
""")
code("""
H = lambda n: json.load(open(RUNS / f"{n}_history.json"))
rows = [("None", "cnn_noreg"), ("Dropout only", "cnn_only_dropout"), ("Weight decay only", "cnn_only_wd"),
        ("Augmentation only", "cnn_only_aug"), ("All combined (+early stop)", "cnn_reg")]
abl = pd.DataFrame([{"Regularization": l, "Epochs": H(n)["epochs_run"], "Final train acc": H(n)["train_acc"][-1],
                     "Best val acc": max(H(n)["val_acc"]), "Best val loss": min(H(n)["val_loss"]),
                     "Train-val gap": H(n)["train_acc"][-1] - H(n)["val_acc"][-1]} for l, n in rows]).set_index("Regularization")
display(abl.style.format({c: "{:.4f}" for c in abl.columns if c != "Epochs"}).background_gradient(subset=["Best val acc"], cmap="Greens"))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for l, n in rows:
    e = range(1, H(n)["epochs_run"] + 1); ax[0].plot(e, H(n)["val_acc"], label=l, lw=2); ax[1].plot(e, H(n)["val_loss"], lw=2)
ax[0].set(title="Validation accuracy", xlabel="epoch"); ax[1].set(title="Validation loss", xlabel="epoch"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
md("""
**Reading the table.** Without any regularization this 84k-parameter CNN already reaches the highest validation accuracy (94.8%) with only a small train-validation gap (+3.2 points): a network this small has little capacity to memorise 18,900 images. Weight decay matched it (94.7%) with a slightly smaller gap (+2.6), while augmentation (93.5%) and dropout (89.4%) *lowered* accuracy within the fixed 12-epoch budget (a negative gap means the training accuracy, measured with dropout/augmentation switched on, is below the validation accuracy, a sign of under-fitting rather than over-fitting). Combining everything under-fits clearly (90.7%). So regularization has to be matched to model capacity: it is essential for the 11-million-parameter ResNet18 (whose final model uses all four techniques) but unnecessary, even harmful, for this compact CNN.
""")

# ------------------------------------------------------------------ ResNet
md("""
### Model B training: ResNet18 transfer learning (all regularizers)

Settings: AdamW, lr 2e-3 with OneCycle schedule, weight decay 1e-2, Dropout 0.3 in the head, augmentation on, early stopping (patience 4), 10 epochs.
""")
code("""
resnet = resnet18_transfer(dropout=0.3)
h_res = run("resnet18_tl", resnet, save=True, epochs=10, lr=2e-3, weight_decay=1e-2, use_aug=True, patience=4)
""")

# ------------------------------------------------------------------ D7 LR sweep
md("""
## Deliverable 7: Hyperparameter experiment: learning rate

We vary **one** hyperparameter, the **learning rate**, over four values (3e-4, 1e-3, 3e-3, 1e-2), keeping everything else fixed (CNN with dropout 0.3, weight decay 1e-2, augmentation, 8 epochs).
""")
code("""
LRS = (3e-4, 1e-3, 3e-3, 1e-2)
for lr in LRS:
    run(f"cnn_lr_{lr:g}", EuroCNN(dropout=0.3), epochs=8, lr=lr, weight_decay=1e-2)
sweep = pd.DataFrame([{"learning rate": lr, "best val acc": max(H(f"cnn_lr_{lr:g}")["val_acc"]), "final train acc": H(f"cnn_lr_{lr:g}")["train_acc"][-1],
                       "best val loss": min(H(f"cnn_lr_{lr:g}")["val_loss"])} for lr in LRS]).set_index("learning rate")
display(sweep.style.format("{:.4f}").highlight_max(subset=["best val acc"], color="#bbf7d0"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for lr in LRS: ax[0].plot(range(1, 9), H(f"cnn_lr_{lr:g}")["val_acc"], lw=2, label=f"lr={lr:g}")
ax[0].set(title="Validation accuracy per epoch", xlabel="epoch"); ax[0].legend()
ax[1].bar([f"{l:g}" for l in LRS], sweep["best val acc"], color="#4f6df5"); ax[1].set(title="Best validation accuracy", xlabel="learning rate", ylim=(0.6, 1))
plt.tight_layout(); plt.show()
""")
md("""
**Effect of the learning rate.** Within the fixed 8-epoch budget, accuracy rises with the learning rate: 3e-4 is clearly too slow (78.9%), while 1e-3, 3e-3 and 1e-2 are close together (83.5%, 83.8%, 85.3%) and the largest rate learns fastest. The sweep is short and each setting was run once, so differences of about 1-2 points between the three higher rates are within run-to-run noise; the clear conclusion is that very small steps (the slide's "too small is slow") waste the budget and that a rate in the 1e-3 to 1e-2 range is a safe choice. The longer 15-epoch CNN runs above used 3e-3, which sits on this plateau.
""")

# ------------------------------------------------------------------ D6 evaluation
md("""
## Deliverable 6: Evaluation and comparison

All four main models are now evaluated **once** on the untouched **test set** (4,050 images): accuracy, macro precision / recall / F1, test cross-entropy, plus loss curves, a confusion matrix and per-class results.
""")
code("""
builders = {"mlp_baseline": lambda: MLPBaseline(), "cnn_noreg": lambda: EuroCNN(dropout=0.0),
            "cnn_reg": lambda: EuroCNN(dropout=0.3), "resnet18_tl": lambda: resnet18_transfer(pretrained=False)}
NICE = {"mlp_baseline": "MLP baseline", "cnn_noreg": "CNN (no reg.)", "cnn_reg": "CNN (all reg.)", "resnet18_tl": "ResNet18 (transfer)"}
COL = {"mlp_baseline": "#9aa0a6", "cnn_noreg": "#f59e0b", "cnn_reg": "#4f6df5", "resnet18_tl": "#10b981"}
xte, yte = data["test"]; yt = yte.numpy(); probs, metrics = {}, {}
for n, mk in builders.items():
    m = mk(); m.load_state_dict(torch.load(MODELS / f"{n}.pt", map_location="cpu")); m.to(DEVICE)
    p = torch.softmax(predict(m, xte), 1).numpy(); probs[n] = p; pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(yt, pred, average="macro")
    metrics[n] = {"test_acc": accuracy_score(yt, pred), "macro_precision": pr, "macro_recall": rc, "macro_f1": f1,
                  "test_loss": float(-np.log(p[np.arange(len(p)), yt] + 1e-12).mean()), "params": H(n)["params"],
                  "per_class_f1": dict(zip(classes, precision_recall_fscore_support(yt, pred)[2].tolist()))}
json.dump(metrics, open(ROOT / "outputs" / "metrics.json", "w"), indent=2)
res = pd.DataFrame({NICE[n]: {k: v for k, v in metrics[n].items() if k != "per_class_f1"} for n in metrics}).T
display(res.style.format({"test_acc": "{:.4f}", "macro_precision": "{:.4f}", "macro_recall": "{:.4f}", "macro_f1": "{:.4f}", "test_loss": "{:.4f}", "params": "{:,.0f}"}).highlight_max(subset=["test_acc", "macro_f1"], color="#bbf7d0"))
""")
md("**Visualization 1: loss and accuracy curves** (dashed = training, solid = validation; the gap between them shows overfitting, slide 13).")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for n in builders:
    h = H(n); e = range(1, len(h["val_acc"]) + 1)
    ax[0].plot(e, h["train_loss"], "--", color=COL[n], alpha=.6); ax[0].plot(e, h["val_loss"], color=COL[n], label=NICE[n])
    ax[1].plot(e, h["train_acc"], "--", color=COL[n], alpha=.6); ax[1].plot(e, h["val_acc"], color=COL[n], label=NICE[n])
ax[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy"); ax[1].set(title="Accuracy", xlabel="epoch"); ax[1].legend()
plt.tight_layout(); plt.show()
""")
md("**Visualization 2: baseline vs main model** (validation-accuracy curves as in the slides' starter code, and final test accuracy).")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for n in builders: ax[0].plot(range(1, len(H(n)["val_acc"]) + 1), H(n)["val_acc"], lw=2, color=COL[n], label=NICE[n])
ax[0].set(title="Baseline vs Main Model", xlabel="Epoch", ylabel="Validation accuracy"); ax[0].legend()
b = ax[1].bar([NICE[n] for n in builders], [metrics[n]["test_acc"] * 100 for n in builders], color=[COL[n] for n in builders])
ax[1].bar_label(b, fmt="%.1f%%"); ax[1].set(title="Test accuracy", ylim=(0, 105)); ax[1].tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.show()
""")
md("**Visualization 3: confusion matrices** (row-normalised) for all four models, then the raw counts for the best one.")
code("""
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for a, n in zip(axes, builders):
    cm = confusion_matrix(yt, probs[n].argmax(1), normalize="true")
    sns.heatmap(cm, ax=a, cmap="Blues", cbar=False, annot=True, fmt=".2f", annot_kws={"size": 6}, xticklabels=range(10), yticklabels=range(10))
    a.set(title=f"{NICE[n]} ({metrics[n]['test_acc']*100:.1f}%)", xlabel="predicted class id", ylabel="true class id"); a.grid(False)
plt.tight_layout(); plt.show(); print({i: c for i, c in enumerate(classes)})
best = max(metrics, key=lambda n: metrics[n]["test_acc"]); pred = probs[best].argmax(1)
fig, a = plt.subplots(figsize=(8.5, 7))
sns.heatmap(confusion_matrix(yt, pred), annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=a)
a.set(title=f"{NICE[best]}: confusion matrix (test)", xlabel="Predicted", ylabel="True"); a.grid(False); plt.xticks(rotation=40, ha="right"); plt.tight_layout(); plt.show()
print(classification_report(yt, pred, target_names=classes, digits=3))
""")
md("""
### Error analysis of the final model

Which classes does it confuse, how confident is it when it is wrong, and what do the failures look like?
""")
code("""
conf = probs[best].max(1); wrong = np.where(pred != yt)[0]
pairs = pd.Series([f"{classes[yt[i]]} -> {classes[pred[i]]}" for i in wrong]).value_counts().head(8)
print(f"{len(wrong)} errors out of {len(yt)} test images ({len(wrong)/len(yt)*100:.2f}%)")
print(f"mean confidence when correct: {conf[pred == yt].mean():.3f} | when wrong: {conf[wrong].mean():.3f}")
display(pairs.to_frame("count"))
sel = wrong[np.argsort(-conf[wrong])][:12]
fig, axes = plt.subplots(2, 6, figsize=(13, 5))
for a, i in zip(axes.ravel(), sel):
    a.imshow(xte[i].permute(1, 2, 0)); a.axis("off"); a.set_title(f"true: {classes[yt[i]]}\\npred: {classes[pred[i]]} ({conf[i]*100:.0f}%)", fontsize=7.5, color="#b91c1c")
plt.suptitle("Most confident mistakes of " + NICE[best]); plt.tight_layout(); plt.show()
""")
md("""
**Interpretation.** Almost all residual errors are between visually similar *agricultural / vegetation* classes (AnnualCrop ↔ PermanentCrop, Pasture ↔ AnnualCrop, PermanentCrop ↔ HerbaceousVegetation). At 10 m resolution the difference between an annual field and a permanent orchard or vineyard is subtle texture, and many tiles contain mixed land cover, so some labels are genuinely ambiguous. Water and built-up classes (Forest, SeaLake, Residential) are almost perfect, and a few River ↔ Highway errors come from long thin linear structures that look alike from above. The model is, on average, less confident when it is wrong, which is useful for deployment (low-confidence predictions can be flagged for human review).
""")

# ------------------------------------------------------------------ reflections
md("""
## Deliverable 8: Deployment reflection (Lab 11)

The trained ResNet18 (45 MB, `models/resnet18_tl.pt`) is already deployed as a **web application** (`app/app.py`): a Flask REST API (`POST /api/predict`) that receives an image, applies exactly the same preprocessing as training (resize to 64×64, scale to [0,1], standardise), runs the network in `eval()` mode on CPU (well under a second per image) and returns class probabilities and a Grad-CAM heat-map; a single-page frontend calls it. For production, the model could be exported to **ONNX / TorchScript** and served behind a containerised (Docker) API with request batching, or run in a **batch pipeline** that tiles a whole Sentinel-2 scene and classifies each tile for land-cover maps. Because the network is small, it could also run on-device (mobile / drone) after INT8 quantisation. Production monitoring should track input distribution drift (new sensors, seasons, regions) and prediction confidence, with periodic re-training.

## Deliverable 9: Ethical reflection

* **Geographic / sensor bias.** EuroSAT covers European cities and landscapes only. Applying the model to regions with different building styles, crops or climates (e.g. South Asia) would likely lower accuracy and could produce misleading land-use statistics. *Mitigation:* validate on local data before use, fine-tune on regional samples, and report per-region accuracy.
* **Privacy and dual-use.** Land-use classification is benign, but the same technology supports surveillance of settlements or infrastructure. *Mitigation:* use a coarse 10 m sensor (which cannot identify individuals), restrict use cases, and keep humans in the loop for decisions affecting people (e.g. taxation, evictions, subsidies).
* **Over-trust.** Residual errors cluster in specific classes; policy decisions should not rely on a single prediction. *Mitigation:* show confidence, flag low-confidence tiles for review, and communicate the known weak classes.

## Deliverable 10: Final summary and short questions
""")
md("FINAL_SUMMARY_PLACEHOLDER")
md("""
**Q1. Which concepts from this course were most directly useful, and why?**
*Convolutional layers and pooling* (the CNN's 33-point jump over the MLP shows why spatial structure matters), *transfer learning / fine-tuning* (the largest single accuracy gain, with far fewer epochs), *regularization* (dropout, L2, augmentation, early stopping, whose effects we measured individually) and *optimizers with learning-rate schedules* (the learning-rate sweep showed how sensitive training is). Train/validation/test discipline and confusion-matrix error analysis were what made the comparison trustworthy.

**Q2. What would I try next with more time?**
(1) Use the **13-band multispectral** EuroSAT data (infrared bands separate crops from pasture much better than RGB); (2) try modern architectures such as EfficientNet or a Vision Transformer, and higher input resolution; (3) test-time augmentation and model ensembling; (4) a **domain-shift** test on imagery from another continent; (5) calibration (temperature scaling) so the confidence scores used for human-review flagging are reliable.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = ROOT / "notebooks" / f"{NAME}.ipynb"
nbf.write(nb, out)
print("wrote", out)
