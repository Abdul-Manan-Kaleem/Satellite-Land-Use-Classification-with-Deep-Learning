"""Build the project presentation (.pptx) from the final result files."""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; FIG = OUT / "figures"; SHOT = OUT / "screenshots"
J = lambda p: json.load(open(p))
M = J(OUT / "metrics.json"); ABL = J(OUT / "ablation.json"); LR = J(OUT / "lr_sweep.json"); ERR = J(OUT / "error_analysis.json"); DS = J(OUT / "dataset_stats.json")
pc = lambda v: f"{v*100:.1f}%"
R, B, C0, CR = M["resnet18_tl"], M["mlp_baseline"], M["cnn_noreg"], M["cnn_reg"]

NAVY = RGBColor(0x0D, 0x12, 0x35); INDIGO = RGBColor(0x1B, 0x2A, 0x6B); ACC = RGBColor(0x6D, 0x7D, 0xFF); CYAN = RGBColor(0x22, 0xD3, 0xEE)
INK = RGBColor(0x1D, 0x24, 0x33); MUT = RGBColor(0x5B, 0x64, 0x83); LIGHT = RGBColor(0xF4, 0xF6, 0xFD); WHITE = RGBColor(255, 255, 255); GREEN = RGBColor(0x10, 0xB9, 0x81)

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def rect(s, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid(); r.fill.fore_color.rgb = fill
    if line: r.line.color.rgb = line; r.line.width = Pt(1)
    else: r.line.fill.background()
    r.shadow.inherit = False
    return r


def text(s, x, y, w, h, t, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font="Calibri"):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = t if isinstance(t, list) else [t]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = font
        if i: p.space_before = Pt(size * 0.45)
    return tb


def bullets(s, x, y, w, h, items, size=19, color=INK):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(9)
        r0 = p.add_run(); r0.text = "▸  "; r0.font.color.rgb = ACC; r0.font.size = Pt(size); r0.font.bold = True
        if isinstance(it, tuple):
            r = p.add_run(); r.text = it[0] + " "; r.font.bold = True; r.font.size = Pt(size); r.font.color.rgb = INDIGO; r.font.name = "Calibri"
            r = p.add_run(); r.text = it[1]; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = "Calibri"
        else:
            r = p.add_run(); r.text = it; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = "Calibri"
    return tb


n_slide = [0]


def slide(title, kicker=None):
    s = prs.slides.add_slide(blank); n_slide[0] += 1
    rect(s, 0, 0, 13.333, 7.5, WHITE); rect(s, 0, 0, 0.22, 7.5, INDIGO)
    if kicker: text(s, 0.7, 0.38, 9, 0.35, kicker.upper(), 12, True, ACC)
    text(s, 0.7, 0.68, 12, 0.9, title, 32, True, INDIGO)
    text(s, 12.2, 7.0, 0.9, 0.3, str(n_slide[0] + 1), 11, False, MUT, PP_ALIGN.RIGHT)
    return s


def pic(s, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def stat(s, x, y, big, small, w=2.9, color=INDIGO):
    rect(s, x, y, w, 1.45, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x, y + 0.14, w, 0.8, big, 36, True, color, PP_ALIGN.CENTER)
    text(s, x, y + 0.92, w, 0.4, small, 13, False, MUT, PP_ALIGN.CENTER)


# 1. Title ---------------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
rect(s, 0, 0, 13.333, 7.5, NAVY); rect(s, 8.3, -1.5, 7, 7, RGBColor(0x1B, 0x2A, 0x6B), MSO_SHAPE.OVAL); rect(s, 9.6, 3.6, 5.5, 5.5, RGBColor(0x0E, 0x74, 0x90), MSO_SHAPE.OVAL)
text(s, 0.9, 1.5, 9, 0.4, "LAB 12 · CAPSTONE PROJECT", 14, True, CYAN)
text(s, 0.9, 2.0, 9.2, 2.2, ["Satellite Land-Use", "Classification with Deep Learning"], 44, True, WHITE)
text(s, 0.9, 4.15, 9, 0.6, "From an MLP baseline to a fine-tuned ResNet18, deployed as a web app", 20, False, RGBColor(0xC7, 0xCE, 0xFF))
text(s, 0.9, 5.4, 9, 1.2, ["Abdul Manan Kaleem  ·  SAP 55762  ·  BS Computer Science", "Artificial Neural Networks and Deep Learning  ·  Instructor: Mr. Tajamul Shahzad", "Riphah International University, Islamabad Campus"], 15, False, RGBColor(0xDD, 0xE2, 0xFF))

# 2. Problem -------------------------------------------------------------------------------
s = slide("What is this land used for?", "Problem")
bullets(s, 0.7, 1.9, 7.2, 4.5, [("Task:", "classify a 64×64 satellite tile into 1 of 10 land-use classes."),
        ("Why it matters:", "land-cover maps drive urban planning, farming, flood and deforestation monitoring."),
        ("Challenge:", "labelling whole countries by hand is impossible; Sentinel-2 imagery is free but unlabelled."),
        ("Success criteria:", "CNN clearly beats an MLP; ≥ 95% test accuracy; explain the errors; ship a working app.")], 20)
stat(s, 8.6, 2.0, "10", "land-use classes", 4.0); stat(s, 8.6, 3.7, "27,000", "labelled satellite tiles", 4.0); stat(s, 8.6, 5.4, "Track A", "image classification (MLP vs CNN)", 4.0)

# 3. Dataset -------------------------------------------------------------------------------
s = slide("EuroSAT: real satellite data, 10 classes", "Dataset")
pic(s, FIG / "class_distribution.png", 0.6, 1.8, w=6.4)
bullets(s, 7.4, 1.9, 5.5, 4.8, [("Source:", "EuroSAT (Helber et al. 2019), Sentinel-2, 34 European countries; public on Zenodo."),
        ("Size:", f"{DS['total']:,} RGB images, 64×64 px, 0 corrupt files."),
        ("Balance:", "2,000–3,000 images per class; Pasture is the smallest."),
        ("Why it fits:", "real-world, non-toy, public, and small enough to train on a student PC.")], 18)

# 4. Samples -------------------------------------------------------------------------------
s = slide("What the model has to tell apart", "Dataset exploration")
pic(s, FIG / "sample_grid.png", 0.7, 1.55, h=5.65)
bullets(s, 6.1, 2.0, 6.8, 4.5, [("Easy:", "Forest, SeaLake, Residential, Industrial have distinctive colour and texture."),
        ("Hard:", "AnnualCrop, PermanentCrop, Pasture and HerbaceousVegetation look alike at 10 m per pixel."),
        ("Hint for later:", "this is where we expect, and later find, the errors.")], 19)

# 5. Preprocessing -------------------------------------------------------------------------
s = slide("Preprocessing: scale, split, augment", "Data pipeline")
for i, (t, d) in enumerate([("Scale", "x/255 → [0,1], then per-channel mean/std standardisation"), ("Split 70/15/15", "Stratified: 18,900 train · 4,050 val · 4,050 test. Test set touched once"),
                            ("Augment (train only)", "flips, 90° rotations, ±15% brightness/contrast. Tiles have no ‘up’")]):
    x = 0.7 + i * 4.1
    rect(s, x, 2.0, 3.85, 3.3, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE); rect(s, x, 2.0, 3.85, 0.12, ACC)
    text(s, x + 0.25, 2.35, 3.4, 0.6, t, 24, True, INDIGO); text(s, x + 0.25, 3.15, 3.4, 2.0, d, 17, False, INK)
text(s, 0.7, 5.8, 12, 0.6, "No tokenisation or missing-value handling needed: image data with no gaps.", 16, False, MUT)

# 6. Approach ------------------------------------------------------------------------------
s = slide("Three models, one fair comparison", "Approach")
cards = [("1 · MLP baseline", "Flatten → Dense 64 → Softmax", f"{B['params']:,} params", "Ignores spatial structure", RGBColor(0x9A, 0xA0, 0xA6)),
         ("2 · Custom CNN", "Conv blocks + BatchNorm + GAP", f"{C0['params']:,} params", "Shared filters keep spatial structure", RGBColor(0xF5, 0x9E, 0x0B)),
         ("3 · ResNet18 (transfer)", "ImageNet-pretrained, fine-tuned", f"{R['params']:,} params", "Pretrained edges/textures + skip connections", GREEN)]
for i, (t, a, b, c, col) in enumerate(cards):
    x = 0.7 + i * 4.1; rect(s, x, 1.9, 3.85, 4.3, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE); rect(s, x, 1.9, 3.85, 0.14, col)
    text(s, x + 0.25, 2.25, 3.4, 0.6, t, 22, True, INDIGO); text(s, x + 0.25, 3.0, 3.4, 0.8, a, 17, False, INK)
    text(s, x + 0.25, 3.9, 3.4, 0.5, b, 18, True, col); text(s, x + 0.25, 4.6, 3.4, 1.2, c, 16, False, MUT)
text(s, 0.7, 6.4, 12, 0.5, "Same data, split, loss, optimizer family and LR schedule for all three, so differences come from the model.", 15, False, MUT)

# 7. Architecture --------------------------------------------------------------------------
s = slide("Final model: ResNet18 with transfer learning", "Architecture")
blocks = [("Input", "64×64×3\nstandardised"), ("Conv stem\n+ pool", "ImageNet weights"), ("4 residual\nstages", "64→512 ch\nskip connections"), ("Global\navg pool", "512-d vector"), ("Dropout 0.3", "regularize head"), ("Linear 10\nSoftmax", "class probs")]
for i, (t, d) in enumerate(blocks):
    x = 0.55 + i * 2.1; col = ACC if i in (1, 2) else INDIGO
    r = rect(s, x, 2.2, 1.85, 1.6, col, MSO_SHAPE.ROUNDED_RECTANGLE); text(s, x, 2.3, 1.85, 1.4, t, 16, True, WHITE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(s, x - 0.1, 3.9, 2.05, 0.9, d, 12.5, False, MUT, PP_ALIGN.CENTER)
    if i < 5: text(s, x + 1.8, 2.7, 0.4, 0.5, "›", 28, True, ACC, PP_ALIGN.CENTER)
bullets(s, 0.7, 5.0, 12, 2, [("Why ResNet18:", "skip connections make deep nets easy to optimise; ImageNet features (edges, textures) transfer to aerial imagery."),
        ("Fine-tune all layers:", "photos → satellite is a big domain gap, so freezing the backbone would cap accuracy.")], 17)

# 8. Training ------------------------------------------------------------------------------
s = slide("Training setup, and why", "Training")
rows = [("Loss", "Cross-entropy", "standard for multi-class; integer labels"), ("Optimizer", "Adam / AdamW", "adaptive steps; decoupled L2 weight decay"),
        ("Learning rate", "1e-3 · 3e-3 · 2e-3", "MLP · CNN · ResNet18 (CNN value on the LR plateau)"), ("Schedule", "OneCycle", "warm-up then cosine decay, same for all models"),
        ("Regularization", "Dropout 0.3 · L2 1e-2 · augmentation · early stopping", "tested one by one"), ("Hardware", "AMD RX 560 via DirectML", "≈7× faster than CPU for ResNet18")]
for i, (a, b, c) in enumerate(rows):
    y = 1.85 + i * 0.82; rect(s, 0.7, y, 11.9, 0.7, LIGHT if i % 2 == 0 else WHITE)
    text(s, 0.85, y + 0.1, 2.4, 0.5, a, 17, True, INDIGO); text(s, 3.3, y + 0.1, 4.4, 0.5, b, 17, True, INK); text(s, 7.8, y + 0.1, 4.8, 0.5, c, 14.5, False, MUT)

# 9. Results -------------------------------------------------------------------------------
s = slide(f"ResNet18 reaches {pc(R['test_acc'])} test accuracy", "Results")
pic(s, FIG / "model_comparison.png", 0.5, 1.7, w=8.2)
stat(s, 9.2, 1.8, pc(R["test_acc"]), "test accuracy", 3.6, GREEN); stat(s, 9.2, 3.5, f"{R['macro_f1']:.3f}", "macro-F1", 3.6); stat(s, 9.2, 5.2, f"+{(R['test_acc']-B['test_acc'])*100:.0f} pts", "over the MLP baseline", 3.6)
text(s, 0.7, 5.5, 8, 1.2, [f"MLP {pc(B['test_acc'])}  →  CNN {pc(C0['test_acc'])}  →  ResNet18 {pc(R['test_acc'])}", f"Only {ERR['n_errors']} of 4,050 test images misclassified."], 17, False, INK)

# 10. Regularization -----------------------------------------------------------------------
s = slide("Regularization must match capacity", "Experiment · regularization")
pic(s, FIG / "regularization_ablation.png", 0.5, 1.75, w=7.8)
ab = max((k for k in ABL if k not in ("None", "All combined")), key=lambda k: ABL[k]["val_acc"])
bullets(s, 8.5, 1.95, 4.5, 4.8, [("No regularizer:", f"already {ABL['None']['val_acc']:.1f}% val: the 84k-param CNN has little capacity to overfit."), ("Dropout / aug:", f"{ABL['Dropout']['val_acc']:.1f}% / {ABL['Augmentation']['val_acc']:.1f}%, they cost accuracy in a short budget."), ("All combined:", f"{ABL['All combined']['val_acc']:.1f}%, it under-fits."),
        ("Lesson:", "match regularization to capacity: essential for ResNet18, not for the small CNN.")], 16.5)

# 11. LR -----------------------------------------------------------------------------------
s = slide("Learning-rate experiment", "Experiment · hyperparameter")
pic(s, FIG / "lr_sweep.png", 0.5, 1.75, w=8.0)
lb = max(LR, key=lambda k: LR[k]); lw = min(LR, key=lambda k: LR[k])
bullets(s, 8.7, 1.95, 4.3, 4.8, [("4 values:", "3e-4, 1e-3, 3e-3, 1e-2, all else fixed, 8 epochs."), ("Too small:", f"{float(lw):g} learns too slowly ({LR[lw]:.1f}%)."), ("Plateau:", f"1e-3 to 1e-2 are within ~2 pts (best {float(lb):g}: {LR[lb]:.1f}%)."), ("Used:", "3e-3 for the longer CNN runs.")], 17)

# 12. Error analysis -----------------------------------------------------------------------
s = slide("Where the model still fails", "Error analysis")
pic(s, FIG / "confusion_best.png", 0.5, 1.6, h=5.4)
top = ERR["top_confusions"]
bullets(s, 7.3, 1.9, 5.7, 4.8, [("Top confusions:", "; ".join(f"{k.replace('->', '→')} ({c})" for k, c in top[:3]) + "."),
        ("Why:", "annual field vs orchard vs meadow differ only by subtle texture at 10 m; many tiles mix land cover."),
        ("Reliable:", "Forest, SeaLake, Residential near-perfect."), ("Useful:", f"confidence {ERR['mean_conf_correct']:.2f} when right vs {ERR['mean_conf_wrong']:.2f} when wrong → flag low-confidence tiles.")], 16.5)

# 13. App ----------------------------------------------------------------------------------
from PIL import Image
def crop_shot(name):
    im = Image.open(SHOT / f"app_result_{name}.png"); out = SHOT / f"crop_{name}.png"
    im.crop((165, 520, 1275, 1445 if name.startswith("ood") else 1275)).save(out); return out
s = slide("Demo: the web app", "Web application")
pic(s, crop_shot("industrial"), 0.6, 1.75, w=7.4)
bullets(s, 8.3, 1.9, 4.7, 4.8, [("Stack:", "Flask API + custom single-page UI."), ("UX:", "drag-and-drop, loading animation, animated confidence ring."),
        ("Shows:", "class, top-5 probabilities, description."), ("Explains:", "Grad-CAM: where the network looked."), ("Safe:", "non-satellite photos are refused.")], 16.5)

s = slide("More live predictions", "Web application")
pic(s, crop_shot("river"), 0.5, 1.85, w=6.1); pic(s, crop_shot("forest"), 6.75, 1.85, w=6.1)
text(s, 0.7, 6.15, 12, 0.6, "Grad-CAM follows the water body for River and the canopy texture for Forest, so the model's focus is sensible, not a shortcut.", 16, False, MUT)


s = slide("A classifier says River 100% for a flower", "Safety check · out-of-distribution")
pic(s, crop_shot("ood_flower"), 0.5, 1.75, w=6.6)
OE = J(OUT / "ood_eval.json"); st = OE["sets"]; k0 = list(st)[0]
bullets(s, 7.4, 1.85, 5.6, 4.9, [("Problem:", "softmax must sum to 100% over 10 classes, so it can never say 'none of these'."),
        ("Fix:", "a separate guard checks how far the image's features are from training tiles (multi-layer Mahalanobis)."),
        ("Calibrated on tiles only:", "thresholds from validation tiles; no photos used."),
        ("Result:", f"{st[k0]['flagged_pct']:.0f}% of ordinary photos and {st['random noise']['flagged_pct']:.0f}% of noise flagged; {100-OE['test_tiles_accepted_pct']:.1f}% of real tiles wrongly flagged; AUROC {OE['auroc']:.3f}."),
        ("Honest limit:", "landscape photos look like pasture, so some slip through.")], 16)

# 14. Deployment & ethics ------------------------------------------------------------------
s = slide("Deployment and ethics", "Reflection")
for i, (t, items) in enumerate([("Deployment", ["REST API + web UI (built)", "ONNX/TorchScript in Docker for scale", "Batch pipeline: tile a whole Sentinel-2 scene", "Monitor drift and confidence; retrain"]),
                                ("Ethics", ["Geographic bias: Europe-only data", "Dual use: keep humans in the loop", "Over-trust: show confidence, flag doubt", "Validate locally before real use"])]):
    x = 0.7 + i * 6.2; rect(s, x, 1.9, 5.9, 4.6, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE); rect(s, x, 1.9, 5.9, 0.14, ACC if i == 0 else GREEN)
    text(s, x + 0.3, 2.2, 5, 0.6, t, 24, True, INDIGO); bullets(s, x + 0.3, 3.0, 5.4, 3.4, items, 17)

# 15. Conclusion ---------------------------------------------------------------------------
s = slide("Conclusion", "Takeaways")
bullets(s, 0.7, 1.9, 7.4, 4.8, [("Convolutions matter most:", f"MLP {pc(B['test_acc'])} → CNN {pc(C0['test_acc'])}."), ("Transfer learning wins:", f"ResNet18 {pc(R['test_acc'])}, macro-F1 {R['macro_f1']:.3f}."),
        ("Regularization must fit capacity:", "the full recipe over-regularized the small CNN."), ("Errors are explainable:", "similar crop / vegetation classes."), ("Delivered:", "notebook, report, app, deck.")], 19)
rect(s, 8.5, 1.9, 4.3, 4.6, INDIGO, MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 8.8, 2.1, 3.8, 0.5, "NEXT STEPS", 13, True, CYAN); text(s, 8.8, 2.7, 3.8, 3.6, ["13-band multispectral input", "EfficientNet / ViT, ensembles", "Cross-region robustness test", "Probability calibration"], 17, False, WHITE)

# 16. Thanks -------------------------------------------------------------------------------
s = prs.slides.add_slide(blank); rect(s, 0, 0, 13.333, 7.5, NAVY); rect(s, 8.3, -1.5, 7, 7, INDIGO, MSO_SHAPE.OVAL)
text(s, 0.9, 2.6, 9, 1.2, "Thank you", 54, True, WHITE); text(s, 0.9, 3.9, 10, 0.6, "Questions?  ·  Live demo: python app/app.py → http://127.0.0.1:5000", 20, False, RGBColor(0xC7, 0xCE, 0xFF))
text(s, 0.9, 5.6, 10, 0.5, "Abdul Manan Kaleem · SAP 55762 · Riphah International University", 14, False, RGBColor(0xDD, 0xE2, 0xFF))

out = ROOT / "presentation" / "Capstone_Presentation.pptx"; prs.save(out); print("saved", out, len(prs.slides._sldIdLst), "slides")
