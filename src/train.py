"""Generic training / evaluation loop with validation, early stopping and checkpointing."""
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from data import augment, normalize

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(8)

# Device selection. EURO_DEVICE=cpu|cuda|dml forces a device; default = CUDA if present, else CPU.
# "dml" = AMD/Intel GPU through DirectML (use the .venv-dml interpreter on Windows).
import os
_dev = os.environ.get("EURO_DEVICE", "auto")
if _dev == "dml":
    import torch_directml
    DEVICE = torch_directml.device()
elif _dev == "cuda" or (_dev == "auto" and torch.cuda.is_available()):
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


def seed_everything(s=42):
    torch.manual_seed(s)
    np.random.seed(s)


@torch.no_grad()
def predict(model, x, bs=512):
    """Return logits for all of x (float [0,1] tensor)."""
    model.eval()
    return torch.cat([model(normalize(x[i:i + bs]).to(DEVICE)).cpu() for i in range(0, len(x), bs)])


def evaluate(model, x, y, loss_fn):
    logits = predict(model, x)
    return loss_fn(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def fit(model, data, *, epochs=20, lr=1e-3, weight_decay=0.0, batch_size=128,
        use_aug=True, patience=None, optimizer="adam", name="model", save_dir=None,
        label_smoothing=0.0, log=print):
    """Train `model` and return a history dict.

    Loss: cross-entropy (integer labels, same as Keras sparse categorical CE).
    Optimizer: Adam (AdamW when weight_decay > 0 so L2 is decoupled) + cosine LR decay.
    Early stopping (if patience): stop when val loss has not improved for `patience`
    epochs and restore the best-val-loss weights.
    """
    xtr, ytr = data["train"]; xva, yva = data["val"]
    model.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_loss = nn.CrossEntropyLoss()
    if optimizer == "adam":
        opt = (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
               if weight_decay > 0 else torch.optim.Adam(model.parameters(), lr=lr))
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    steps = epochs * ((len(xtr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time": []}
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        t0 = time.time(); model.train()
        perm = torch.randperm(len(xtr))
        tl = tc = 0.0
        for i in range(0, len(xtr), batch_size):
            ix = perm[i:i + batch_size]
            xb, yb = xtr[ix], ytr[ix]
            if use_aug:
                xb = augment(xb)
            xb, yb = normalize(xb).to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(ix); tc += (out.argmax(1) == yb).sum().item()
        vl, va = evaluate(model, xva, yva, eval_loss)
        hist["train_loss"].append(tl / len(xtr)); hist["train_acc"].append(tc / len(xtr))
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        hist["epoch_time"].append(time.time() - t0)
        log(f"[{name}] ep {ep+1:02d}/{epochs} train_loss {tl/len(xtr):.4f} acc {tc/len(xtr):.4f} | "
            f"val_loss {vl:.4f} acc {va:.4f} | {time.time()-t0:.1f}s")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; hist["best_epoch"] = ep + 1
        else:
            bad += 1
            if patience and bad >= patience:
                log(f"[{name}] early stopping at epoch {ep+1} (best epoch {hist['best_epoch']})")
                break
    if patience and best_state is not None:
        model.load_state_dict(best_state)
    hist["epochs_run"] = len(hist["val_loss"])
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        model.cpu(); torch.save(model.state_dict(), Path(save_dir) / f"{name}.pt")
        json.dump(hist, open(Path(save_dir) / f"{name}_history.json", "w"))
    return hist
