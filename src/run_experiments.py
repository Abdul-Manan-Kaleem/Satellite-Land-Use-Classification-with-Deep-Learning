"""Run all experiments for the capstone and save histories + checkpoints.

Experiments
  1. MLP baseline                         (Deliverable 3)
  2. CNN without regularization           (Deliverable 4/5: "without")
  3. CNN with dropout+weight decay+aug+early stopping ("with")
  4. Ablation: each regularizer alone     (Deliverable 5)
  5. Learning-rate sweep on the CNN       (Deliverable 7)
  6. ResNet18 transfer learning           (main model / best model)
"""
import json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, Path(__file__).parent.as_posix())
from data import get_data
from models import MLPBaseline, EuroCNN, resnet18_transfer, count_params
from train import fit, seed_everything

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "runs"
MODELS = ROOT / "models"
only = set(sys.argv[1:])  # optionally run a subset: baseline cnn ablation lr resnet


def want(k):
    return not only or k in only


def log(msg):
    print(msg, flush=True)


data = get_data()
summary_path = OUT / "summary.json"
OUT.mkdir(parents=True, exist_ok=True)
summary = json.load(open(summary_path)) if summary_path.exists() else {}


def run(name, model, save=False, **kw):
    seed_everything(42)
    t0 = time.time()
    h = fit(model, data, name=name, save_dir=MODELS if save else None, log=log, **kw)
    h["train_time_s"] = time.time() - t0
    h["params"] = count_params(model)
    h["config"] = {k: v for k, v in kw.items()}
    json.dump(h, open(OUT / f"{name}_history.json", "w"))
    summary[name] = {"best_val_acc": max(h["val_acc"]), "best_val_loss": min(h["val_loss"]),
                     "final_train_acc": h["train_acc"][-1], "epochs": h["epochs_run"],
                     "params": h["params"], "time_s": h["train_time_s"]}
    json.dump(summary, open(summary_path, "w"), indent=2)
    return h


if want("baseline"):
    run("mlp_baseline", MLPBaseline(), save=True, epochs=20, lr=1e-3, use_aug=False)

if want("cnn"):
    # Without regularization: no dropout, no weight decay, no augmentation, no early stopping.
    run("cnn_noreg", EuroCNN(dropout=0.0), save=True, epochs=15, lr=3e-3, use_aug=False)
    # With regularization: dropout 0.3 + weight decay + augmentation + early stopping.
    run("cnn_reg", EuroCNN(dropout=0.3), save=True, epochs=15, lr=3e-3,
        weight_decay=1e-2, use_aug=True, patience=5)

if want("ablation"):
    run("cnn_only_dropout", EuroCNN(dropout=0.3), epochs=12, lr=3e-3, use_aug=False)
    run("cnn_only_wd", EuroCNN(dropout=0.0), epochs=12, lr=3e-3, weight_decay=1e-2, use_aug=False)
    run("cnn_only_aug", EuroCNN(dropout=0.0), epochs=12, lr=3e-3, use_aug=True)

if want("lr"):
    for lr in (3e-4, 1e-3, 3e-3, 1e-2):
        run(f"cnn_lr_{lr:g}", EuroCNN(dropout=0.3), epochs=8, lr=lr, weight_decay=1e-2)

if want("resnet"):
    run("resnet18_tl", resnet18_transfer(dropout=0.3), save=True, epochs=10, lr=2e-3,
        weight_decay=1e-2, use_aug=True, patience=4)
