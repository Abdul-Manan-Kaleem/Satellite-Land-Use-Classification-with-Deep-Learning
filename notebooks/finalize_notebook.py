"""After the notebook has been executed: fill the Deliverable-10 summary with the real numbers,
then export to HTML and PDF (headless Edge)."""
import json, subprocess, sys
from pathlib import Path
import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "Abdul_Manan_Kaleem_55762_ANN_DL_Lab12_Capstone.ipynb"
M = json.load(open(ROOT / "outputs" / "metrics.json")); RUNS = ROOT / "outputs" / "runs"
H = lambda n: json.load(open(RUNS / f"{n}_history.json"))
pc = lambda v: f"{v*100:.1f}%"
R, B, C0, CR = M["resnet18_tl"], M["mlp_baseline"], M["cnn_noreg"], M["cnn_reg"]
single = {k: max(H(n)["val_acc"]) for k, n in (("dropout", "cnn_only_dropout"), ("weight decay", "cnn_only_wd"), ("augmentation", "cnn_only_aug"))}
best_single = max(single, key=single.get)
lrs = {lr: max(H(f"cnn_lr_{lr:g}")["val_acc"]) for lr in (3e-4, 1e-3, 3e-3, 1e-2)}
summary = f"""
**Project goal.** Classify 64×64 Sentinel-2 satellite tiles into 10 land-use classes (EuroSAT) and deploy the best model as a web app.

**Approach.** Stratified 70/15/15 split, standardisation and augmentation (flips, rotations, brightness/contrast); an MLP baseline, a compact custom CNN and an ImageNet-pretrained ResNet18 fine-tuned with dropout, weight decay, augmentation and early stopping; the CNN was studied with and without each regularizer and under four learning rates.

**Key results (held-out test set, 4,050 images).**

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| MLP baseline | {pc(B['test_acc'])} | {B['macro_f1']:.3f} |
| CNN, no regularization | {pc(C0['test_acc'])} | {C0['macro_f1']:.3f} |
| CNN, all regularizers | {pc(CR['test_acc'])} | {CR['macro_f1']:.3f} |
| **ResNet18 (transfer learning)** | **{pc(R['test_acc'])}** | **{R['macro_f1']:.3f}** |

The CNN beats the MLP by {(C0['test_acc']-B['test_acc'])*100:.1f} points; transfer learning adds {(R['test_acc']-C0['test_acc'])*100:.1f} more. Regularization did not help the small CNN: the unregularized model scored {max(H('cnn_noreg')['val_acc'])*100:.1f}% validation accuracy versus {single[best_single]*100:.1f}% for the best single regularizer ({best_single}) and {max(H('cnn_reg')['val_acc'])*100:.1f}% with all of them combined (under-fitting), so regularization must be matched to capacity (it is used in full for the much larger ResNet18). In the learning-rate study the smallest rate ({min(lrs):g}) was clearly too slow ({lrs[min(lrs)]*100:.1f}%) while 1e-3 to 1e-2 were close together (best {max(lrs, key=lrs.get):g}: {max(lrs.values())*100:.1f}%).

**Limitations.** RGB-only input and 10 m resolution make annual crops, permanent crops, pasture and herbaceous vegetation hard to separate (they account for most remaining errors); the data cover Europe only; a single random split was used and no out-of-region test was performed; the small CNN was kept compact for compute reasons.
"""
nb = nbformat.read(NB, 4)
for c in nb.cells:
    if c.cell_type == "markdown" and (c.source.strip() == "FINAL_SUMMARY_PLACEHOLDER" or c.source.startswith("**Project goal.**")):
        c.source = summary.strip()
nbformat.write(nb, NB)
unexec = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.get("execution_count") is None]
errs = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and any(o.get("output_type") == "error" for o in c.get("outputs", []))]
print("code cells:", sum(c.cell_type == "code" for c in nb.cells), "| not executed:", unexec, "| with errors:", errs)

body, _ = HTMLExporter().from_notebook_node(nb)
body = body.replace("</head>", "<style>@page{size:A4;margin:12mm} body{font-size:12px} .jp-Notebook{padding:0!important} .jp-RenderedImage img{max-width:100%!important;height:auto!important} pre{white-space:pre-wrap!important}</style></head>")
html = NB.with_suffix(".html"); html.write_text(body, encoding="utf-8")
pdf = NB.with_suffix(".pdf")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()], check=True, timeout=300)
print("wrote", pdf, pdf.stat().st_size // 1024, "KB")
