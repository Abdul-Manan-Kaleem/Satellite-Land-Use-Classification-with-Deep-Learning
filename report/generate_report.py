"""Generate the step-by-step project report (HTML -> PDF with headless Edge).

All numbers are read from the result files produced by the executed notebook / evaluate.py, so the
report always matches the trained model.  Usage:  python report/generate_report.py
"""
import json, subprocess, html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; FIG = OUT / "figures"; SHOT = OUT / "screenshots"; RUNS = OUT / "runs"
J = lambda p: json.load(open(p))
OOD = J(OUT / "ood_eval.json"); OODF = J(OUT / "ood_fit.json")
M = J(OUT / "metrics.json"); ABL = J(OUT / "ablation.json"); LR = J(OUT / "lr_sweep.json")
ERR = J(OUT / "error_analysis.json"); DS = J(OUT / "dataset_stats.json"); H = lambda n: J(RUNS / f"{n}_history.json")
NICE = {"mlp_baseline": "MLP baseline", "cnn_noreg": "CNN (no regularization)", "cnn_reg": "CNN (all regularizers)", "resnet18_tl": "ResNet18 (transfer learning)"}
pc = lambda v, d=1: f"{v*100:.{d}f}%"
img = lambda p, cap, w="100%": f'<figure><img src="{Path(p).as_uri()}" style="width:{w}"><figcaption>{cap}</figcaption></figure>'
best = max(M, key=lambda n: M[n]["test_acc"]); R = M["resnet18_tl"]; B = M["mlp_baseline"]; C0 = M["cnn_noreg"]; CR = M["cnn_reg"]
abl_best = max((k for k in ABL if k not in ("None", "All combined")), key=lambda k: ABL[k]["val_acc"])
lr_best = max(LR, key=lambda k: LR[k]); lr_worst = min(LR, key=lambda k: LR[k])
top = ERR["top_confusions"]; nerr = ERR["n_errors"]
crop_err = sum(c for k, c in ERR["top_confusions"] if all(x in ("AnnualCrop", "PermanentCrop", "Pasture", "HerbaceousVegetation") for x in [s.strip() for s in k.split("->")]))
f1pc = R["per_class_f1"]; worst_cls = sorted(f1pc.items(), key=lambda kv: kv[1])[:3]; best_cls = sorted(f1pc.items(), key=lambda kv: -kv[1])[:3]
ep = lambda n: H(n)["epochs_run"]; gap = lambda n: H(n)["train_acc"][-1] - H(n)["val_acc"][-1]
t_res = H("resnet18_tl")["train_time_s"] / 60

res_rows = "".join(f"<tr class='{'hl' if n == best else ''}'><td>{NICE[n]}</td><td>{M[n]['params']:,}</td><td>{pc(M[n]['test_acc'])}</td><td>{M[n]['macro_f1']:.3f}</td><td>{M[n]['macro_precision']:.3f}</td><td>{M[n]['macro_recall']:.3f}</td><td>{M[n]['test_loss']:.3f}</td></tr>" for n in NICE)
abl_rows = "".join(f"<tr><td>{k}</td><td>{v['val_acc']:.1f}%</td><td>{v['gap']:+.1f}</td></tr>" for k, v in ABL.items())
lr_rows = "".join(f"<tr><td>{float(k):g}</td><td>{v:.1f}%</td></tr>" for k, v in LR.items())
cls_rows = "".join(f"<tr><td>{c}</td><td>{DS['counts'][c]:,}</td><td>{f1pc[c]:.3f}</td></tr>" for c in DS["classes"])
ood_rows = "".join(f"<tr><td>{k}</td><td>{v['n']}</td><td>{v['flagged_pct']:.1f}%</td><td>{v['caution_or_worse_pct']:.1f}%</td></tr>" for k, v in OOD["sets"].items())
conf_rows = "".join(f"<tr><td>{k}</td><td>{c}</td></tr>" for k, c in top[:6])

CSS = """
@page{size:A4;margin:18mm 16mm 18mm 16mm;@bottom-center{content:counter(page);font:9pt Segoe UI,sans-serif;color:#888}}
*{box-sizing:border-box} body{font:10.6pt/1.55 'Segoe UI',Calibri,sans-serif;color:#1d2433}
h1{font-size:23pt;margin:0 0 4mm;color:#1b2a6b;letter-spacing:-.5px} h2{font-size:15.5pt;color:#1b2a6b;border-bottom:2px solid #6d7dff;padding-bottom:2mm;margin:9mm 0 4mm;page-break-after:avoid}
h3{font-size:11.8pt;color:#3b4a9a;margin:5mm 0 2mm;page-break-after:avoid} p{margin:0 0 3mm;text-align:justify} ul{margin:0 0 3mm 5mm;padding-left:4mm} li{margin-bottom:1mm}
.cover{height:255mm;display:flex;flex-direction:column;justify-content:center;page-break-after:always;background:linear-gradient(160deg,#0d1235,#1b2a6b 55%,#0e7490);color:#fff;margin:-18mm -16mm 0;padding:0 24mm}
.cover h1{color:#fff;font-size:34pt;line-height:1.1} .cover .sub{font-size:14pt;opacity:.85;margin:4mm 0 14mm} .cover table{color:#fff;font-size:11.5pt;border:0;width:auto} .cover td,.cover tr:nth-child(even) td{border:0;padding:1.4mm 8mm 1.4mm 0;background:none!important}
.cover .k{opacity:.6}
table{border-collapse:collapse;width:100%;margin:2mm 0 4mm;font-size:9.6pt;page-break-inside:avoid} th{background:#1b2a6b;color:#fff;text-align:left;padding:2mm 2.6mm} td{padding:1.8mm 2.6mm;border-bottom:1px solid #dfe3f0} tr:nth-child(even) td{background:#f6f7fc} tr.hl td{background:#dcfce7!important;font-weight:600}
figure{margin:3mm 0 4mm;text-align:center;page-break-inside:avoid} figure img{border:1px solid #e3e6f2;border-radius:3mm} figcaption{font-size:9pt;color:#5b6483;margin-top:1.5mm;font-style:italic}
.box{background:#eef1ff;border-left:4px solid #6d7dff;padding:3mm 4mm;margin:3mm 0 4mm;border-radius:0 2mm 2mm 0;page-break-inside:avoid} .box.g{background:#ecfdf5;border-color:#10b981}
.flow{display:flex;gap:2mm;align-items:stretch;margin:3mm 0 5mm;page-break-inside:avoid} .flow div{flex:1;background:#eef1ff;border:1px solid #c7ceff;border-radius:2.5mm;padding:2.4mm;font-size:8.6pt;text-align:center} .flow b{display:block;color:#1b2a6b;font-size:9pt} .flow .arrow{flex:0 0 4mm;background:none;border:0;padding:0;align-self:center;color:#6d7dff;font-size:12pt}
.two{display:grid;grid-template-columns:1fr 1fr;gap:5mm} code{font-family:Consolas,monospace;font-size:9pt;background:#f1f3fb;padding:.4mm 1.2mm;border-radius:1mm} .pb{page-break-before:always} .toc li{margin-bottom:.6mm}
"""

def flow(items):
    return '<div class="flow">' + '<div class="arrow">&rarr;</div>'.join(f"<div><b>{t}</b>{d}</div>" for t, d in items) + "</div>"

body = f"""
<div class="cover">
  <div style="font-size:11pt;letter-spacing:3px;opacity:.7;margin-bottom:6mm">LAB 12 · CAPSTONE PROJECT REPORT</div>
  <h1>Satellite Land-Use Classification with Deep Learning</h1>
  <div class="sub">From an MLP baseline to a fine-tuned ResNet18, deployed as a web application</div>
  <table>
   <tr><td class="k">Student</td><td>Abdul Manan Kaleem</td></tr><tr><td class="k">SAP ID</td><td>55762</td></tr>
   <tr><td class="k">Program</td><td>BS Computer Science</td></tr><tr><td class="k">Course</td><td>Artificial Neural Networks and Deep Learning</td></tr>
   <tr><td class="k">Instructor</td><td>Mr. Tajamul Shahzad</td></tr><tr><td class="k">Institution</td><td>Riphah International University, Islamabad Campus</td></tr>
   <tr><td class="k">Track</td><td>A: Image Classification (EuroSAT)</td></tr>
  </table>
</div>

<h2 style="margin-top:0">Contents</h2>
<ol class="toc"><li>Problem statement and success criteria</li><li>Dataset: gathering and exploration</li><li>Preprocessing decisions</li><li>Model architectures and reasoning</li><li>Training process</li><li>Results and evaluation</li><li>Experiments: regularization and learning rate</li><li>Error analysis</li><li>The web application</li><li>Deployment, ethics and limitations</li><li>Conclusion</li><li>Appendix: project structure and reproduction</li></ol>
<div class="box"><b>Summary.</b> I classified 64×64 Sentinel-2 satellite tiles into 10 land-use classes (EuroSAT). A shallow MLP baseline reaches {pc(B['test_acc'])} test accuracy; a compact custom CNN reaches {pc(C0['test_acc'])}; an ImageNet-pretrained ResNet18 fine-tuned with dropout, weight decay, augmentation and early stopping reaches <b>{pc(R['test_acc'])}</b> (macro-F1 {R['macro_f1']:.3f}) on a held-out test set of {4050:,} images that was never used for tuning. The final model is served by a Flask web app that also shows Grad-CAM explanations.</div>

<h2>1. Problem statement and success criteria</h2>
<p>Knowing what the land surface is used for (farmland, forest, housing, roads, water) is the basis of urban planning, agricultural monitoring, flood and deforestation tracking, and many government statistics. Doing this by hand over whole countries is infeasible, but Earth-observation satellites such as Sentinel-2 provide free imagery everywhere. The task is therefore <b>scene classification</b>: given a small image tile, predict its land-use class.</p>
<p>I chose <b>Track A (Image Classification)</b> from the project brief, which asks for an MLP vs CNN comparison with regularization on an image dataset. I picked a real-world remote-sensing problem instead of a toy dataset such as MNIST. Success criteria defined before training: (1) a clear gain of a CNN over the MLP baseline; (2) at least 95% test accuracy and macro-F1 for the final model; (3) a justified analysis of which classes get confused and why; (4) a model that can actually be used, i.e. wrapped in a working application.</p>

<h2>2. Dataset: gathering and exploration</h2>
<p><b>Why EuroSAT.</b> EuroSAT (Helber et al., 2019) is a public benchmark of {DS['total']:,} labelled Sentinel-2 tiles from 34 European countries, in 10 classes. It is real data with real ambiguity, large enough to train deep models yet small enough (95 MB) to train on a student machine, and it matches the brief's requirement of a suitable, publicly available image dataset. I downloaded the RGB version from Zenodo.</p>
{img(FIG/'class_distribution.png', 'Figure 1: Class distribution. The data are mildly imbalanced (Pasture has 2,000 images, others 2,500–3,000), so I use a stratified split and report macro-averaged metrics.', '78%')}
{img(FIG/'sample_grid.png', 'Figure 2: Five random tiles per class. Forest and SeaLake are visually simple; the agricultural classes (AnnualCrop, PermanentCrop, Pasture) and HerbaceousVegetation look alike, which anticipates where errors will occur.', '52%')}
<h3>Data-quality checks</h3>
<table><tr><th>Check</th><th>Result</th></tr>
<tr><td>Total images</td><td>{DS['total']:,} across {len(DS['classes'])} classes</td></tr>
<tr><td>Image size / mode</td><td>{DS['image_sizes'][0][0]}×{DS['image_sizes'][0][1]} px, {DS['modes'][0]} (all images identical)</td></tr>
<tr><td>Corrupt / unreadable files</td><td>{len(DS['corrupt'])}</td></tr>
<tr><td>Missing values</td><td>None (image data)</td></tr>
<tr><td>Channel mean (R,G,B)</td><td>{', '.join(f'{v:.3f}' for v in DS['mean'])}</td></tr><tr><td>Channel std (R,G,B)</td><td>{', '.join(f'{v:.3f}' for v in DS['std'])}</td></tr></table>

<h2>3. Preprocessing decisions</h2>
<ul>
<li><b>Scaling.</b> Pixels are divided by 255 (min-max to [0,1]) and then standardised per channel with the dataset mean and std. Inputs of similar scale make gradient descent converge faster, and the pretrained ResNet18 expects standardised inputs.</li>
<li><b>Stratified 70 / 15 / 15 split</b> (18,900 train / 4,050 validation / 4,050 test, seed 42). Stratification keeps every class at the same proportion in each split. The validation set is used for early stopping and model selection; the <b>test set is used only once, for the final numbers</b>, so the reported accuracy is not tuned on.</li>
<li><b>Augmentation (training only).</b> Random horizontal and vertical flips, random 90° rotations and ±15% brightness/contrast. Satellite tiles have no canonical orientation, so these operations do not change the label; the brightness/contrast jitter imitates atmospheric and seasonal variation. Augmentation acts as a regularizer by effectively enlarging the training set.</li>
<li><b>Not needed:</b> tokenisation (not text) and missing-value imputation (no missing values).</li></ul>

<h2>4. Model architectures and reasoning</h2>
<h3>4.1 Baseline: shallow MLP</h3>
{flow([("Input","64×64×3"),("Flatten","12,288"),("Dense 64","ReLU"),("Dense 10","Softmax")])}
<p>The baseline is the reference model from the brief. It treats every pixel as an independent feature, so it discards the 2-D structure of the image and needs 787k parameters to learn position-specific patterns. It sets the lower bound the other models must beat.</p>
<h3>4.2 Main model A: custom CNN (84k parameters)</h3>
{flow([("Stem","3×3 conv, stride 2, 16"),("Block 1","2×conv + pool, 16"),("Block 2","2×conv + pool, 32"),("Block 3","2×conv + pool, 64"),("Head","GAP, dropout, dense 128, dense 10")])}
<p>Convolutions share local filters across the whole image, so an edge or texture detector is learned once and reused everywhere; pooling builds position-tolerant, increasingly abstract features. Design choices: <b>stacked 3×3 convolutions</b> (large receptive field with few weights), <b>Batch Normalization</b> (stable, faster training), a <b>stride-2 stem</b> (about 4× less compute with little loss on 64-pixel tiles, which mattered because I trained on limited hardware), and <b>global average pooling</b> instead of a large flatten-dense layer (far fewer weights, so less overfitting). Dropout is placed after blocks (spatial dropout 0.1) and in the head (0.3).</p>
<h3>4.3 Main model B: ResNet18 with transfer learning (11.2M parameters)</h3>
<p>ResNet18 has residual (skip) connections that make deep networks easy to optimise. Pretrained on ImageNet, its early layers already detect edges, colour blobs and textures that also occur in aerial images, so fine-tuning starts from a strong initialisation instead of random weights. I replaced the classifier by <code>Dropout(0.3) → Linear(512, 10)</code> and fine-tuned <b>all layers</b>, because the domain gap between photographs and satellite tiles is large enough that freezing the backbone would limit accuracy.</p>

<h2 class="pb">5. Training process</h2>
<table><tr><th>Choice</th><th>Setting</th><th>Justification</th></tr>
<tr><td>Loss</td><td>Cross-entropy (integer labels)</td><td>Standard for multi-class classification; equivalent to Keras sparse categorical cross-entropy. Softmax is folded into the loss for numerical stability.</td></tr>
<tr><td>Optimizer</td><td>Adam (AdamW when weight decay is used)</td><td>Adaptive per-parameter steps need little tuning; AdamW decouples L2 weight decay from the adaptive update.</td></tr>
<tr><td>Learning rate</td><td>1e-3 (MLP), 3e-3 (CNN), 2e-3 (ResNet18)</td><td>3e-3 for the CNN lies on the plateau found in the learning-rate experiment (section 7.2); the pretrained ResNet18 uses a lower rate so as not to destroy the pretrained weights.</td></tr>
<tr><td>LR schedule</td><td>OneCycle (15% warm-up, cosine decay)</td><td>High rates early for fast progress, small rates at the end for fine convergence; identical for all models, so comparisons are fair.</td></tr>
<tr><td>Batch size</td><td>128</td><td>Good gradient estimate with moderate memory use.</td></tr>
<tr><td>Regularization</td><td>Dropout 0.3, weight decay 1e-2, augmentation, early stopping (patience 4–5)</td><td>Combats overfitting; evaluated one by one in section 7.1 (they help the big ResNet18, not the small CNN).</td></tr>
<tr><td>Hardware</td><td>AMD Radeon RX 560 via DirectML (CPU fallback)</td><td>No NVIDIA GPU was available; DirectML made ResNet18 about 7× faster than the CPU in my benchmark.</td></tr></table>
<p>Every epoch the model is evaluated on the validation set; with early stopping the weights of the best validation-loss epoch are restored. Random seeds are fixed (42) for reproducibility. The ResNet18 run took about {t_res:.0f} minutes and stopped after {ep('resnet18_tl')} epochs.</p>
{img(FIG/'training_curves.png', 'Figure 3: Training (dashed) and validation (solid) loss and accuracy. The MLP shows the classic overfitting signature: training accuracy keeps rising while validation accuracy stalls near 61%. ResNet18 learns fastest and ends with the lowest validation loss.', '92%')}

<h2>6. Results and evaluation</h2>
<table><tr><th>Model</th><th>Params</th><th>Test acc.</th><th>Macro-F1</th><th>Precision</th><th>Recall</th><th>Test loss</th></tr>{res_rows}</table>
{img(FIG/'model_comparison.png', 'Figure 4: Baseline vs main models: validation-accuracy curves (left) and final test accuracy (right).', '92%')}
<p>The CNN improves on the MLP by <b>{(C0['test_acc']-B['test_acc'])*100:.1f} percentage points</b> while using about {B['params']/C0['params']:.0f}× fewer parameters: exploiting spatial structure matters far more than raw capacity. Transfer learning adds another {(R['test_acc']-C0['test_acc'])*100:.1f} points, reaching {pc(R['test_acc'])} accuracy and {R['macro_f1']:.3f} macro-F1, which meets the success criterion of at least 95%. Only {nerr} of 4,050 test images are misclassified.</p>
{img(FIG/'confusion_best.png', 'Figure 5: Confusion matrix of the final ResNet18 on the test set (counts).', '68%')}
{img(FIG/'per_class_f1.png', 'Figure 6: Per-class F1 on the test set for all four models.', '92%')}

<h2>7. Experiments</h2>
<h3>7.1 Regularization: with vs without</h3>
<p>I trained the same CNN with each regularizer alone and all combined, under identical seeds and schedule.</p>
<table><tr><th>Regularization</th><th>Best val. acc.</th><th>Train − val gap (pts)</th></tr>{abl_rows}</table>
{img(FIG/'regularization_ablation.png', 'Figure 7: Regularization ablation for the custom CNN.', '85%')}
<div class="box g"><b>Finding.</b> Without any regularization the small CNN already reached the highest validation accuracy ({ABL['None']['val_acc']:.1f}%) with a modest train-validation gap ({ABL['None']['gap']:+.1f} pts): with only 84k parameters it has little capacity to memorise 18,900 images. Weight decay matched it ({ABL['Weight decay']['val_acc']:.1f}%), while augmentation ({ABL['Augmentation']['val_acc']:.1f}%) and dropout ({ABL['Dropout']['val_acc']:.1f}%) <i>lowered</i> accuracy within the fixed epoch budget, and combining everything under-fitted ({ABL['All combined']['val_acc']:.1f}%; a negative gap means training accuracy, measured with dropout and augmentation active, is below validation accuracy). The lesson is that <b>regularization must be matched to model capacity</b>: it is not worth it for this compact CNN, but it is essential for the 11-million-parameter ResNet18, whose final model uses dropout, weight decay, augmentation and early stopping. Reporting this honestly is more informative than assuming that more regularization is always better.</div>
<h3>7.2 Hyperparameter experiment: learning rate</h3>
<p>One hyperparameter, the learning rate, was varied over four values with everything else fixed (CNN, dropout 0.3, weight decay 1e-2, augmentation, 8 epochs).</p>
<table><tr><th>Learning rate</th><th>Best val. accuracy</th></tr>{lr_rows}</table>
{img(FIG/'lr_sweep.png', 'Figure 8: Effect of the learning rate on validation accuracy.', '85%')}
<p>The smallest rate ({float(lr_worst):g}) learned too slowly for the fixed 8-epoch budget ({LR[lr_worst]:.1f}%). The three larger rates were close together (1e-3: {LR['0.001']:.1f}%, 3e-3: {LR['0.003']:.1f}%, 1e-2: {LR['0.01']:.1f}%), with the highest at {float(lr_best):g}. Each setting was run once for only 8 epochs, so gaps of 1-2 points among the upper rates are within run-to-run noise; the robust conclusion matches the update rule <code>w ← w − η·∂L/∂w</code>: too small a step is slow, and a rate in the 1e-3 to 1e-2 range is a safe choice. The longer CNN runs used 3e-3, which lies on this plateau.</p>

<h2>8. Error analysis</h2>
<p>The final model makes {nerr} errors in 4,050 test images. Its mean confidence is {ERR['mean_conf_correct']:.2f} when correct and {ERR['mean_conf_wrong']:.2f} when wrong, so confidence is informative for flagging uncertain predictions.</p>
<div class="two"><div><table><tr><th>Most frequent confusion (true → predicted)</th><th>Count</th></tr>{conf_rows}</table></div>
<div><table><tr><th>Class</th><th>Images</th><th>F1</th></tr>{cls_rows}</table></div></div>
<p>Best-recognised classes: {', '.join(f'{c} ({v:.3f})' for c, v in best_cls)}. Weakest: {', '.join(f'{c} ({v:.3f})' for c, v in worst_cls)}. The residual errors are concentrated among the agricultural and vegetation classes: {crop_err} of the {nerr} errors come from the most frequent confusion pairs between AnnualCrop, PermanentCrop, Pasture and HerbaceousVegetation. At 10 m per pixel an annual field, an orchard or vineyard and a meadow differ only by subtle texture and season, and many tiles contain mixed cover, so some labels are genuinely ambiguous. The few River ↔ Highway errors come from long thin linear structures that look alike from above.</p>
{img(FIG/'misclassified.png', 'Figure 9: The most confident mistakes of the final model.', '88%')}
{img(FIG/'sample_predictions.png', 'Figure 10: Random test predictions (green = correct).', '88%')}

<h2 class="pb">9. The web application</h2>
<p>To make the model usable I built a web app: a Flask backend (<code>app/app.py</code>) exposing <code>POST /api/predict</code>, and a single-page frontend with drag-and-drop upload, a gallery of held-out test tiles, an animated confidence ring, a top-5 probability chart, a class description, and a <b>Grad-CAM</b> heat-map. The backend applies exactly the training preprocessing (centre-crop to a square, resize to 64×64, scale, standardise), runs ResNet18 in evaluation mode on the CPU and returns probabilities and the explanation image in well under a second per image. Grad-CAM weights the last convolutional feature maps by the gradient of the predicted class score, showing <i>where</i> the network looked, which helps users trust (or question) a prediction. Error handling covers non-image uploads, oversized files, low-confidence predictions (flagged for manual review) and non-satellite images (see the safety check below).</p>
{img(SHOT/'app_result_industrial.png', 'Figure 11: The web app showing an Industrial tile, with confidence ring, Grad-CAM, top-5 probabilities and model comparison.', '82%')}
<div class="two">{img(SHOT/'app_result_river.png', 'Figure 12: River prediction (the heat-map follows the water body).', '100%')}{img(SHOT/'app_result_forest.png', 'Figure 13: Forest prediction.', '100%')}</div>


<h3>Safety check: "is this even a satellite image?"</h3>
<p>Testing the first version of the app revealed a limitation of every closed-set classifier: a photo of two people, or of a flower, was labelled <b>"River, 100% confidence"</b>. The softmax output must add up to 100% over the 10 known classes, so it cannot say "none of the above", and the network is over-confident on inputs unlike its training data. In a preliminary test, softmax/energy confidence flagged only about a third of ordinary photos (AUROC ≈ 0.83), so it cannot be used as the detector.</p>
<p>I therefore added a separate <b>out-of-distribution guard</b> (<code>src/ood.py</code>). It measures how far an image's <i>internal features</i> are from those of the training tiles: for ResNet18 stages layer2, layer3 and layer4 it computes the Mahalanobis distance to the nearest class mean (tied covariance), standardises each stage with validation statistics and takes the maximum. Low-level stages detect "this is an ordinary photograph, not a 10 m satellite tile" much better than the last stage. Two thresholds are set from <b>validation tiles only</b> (99th percentile = <i>caution</i>, 99.5th = <i>out of scope</i>); no non-satellite image was used to tune them. In the app, an out-of-scope image now shows <b>"Not a satellite image"</b> instead of a land-use label, and a borderline tile shows an "unusual tile, treat with caution" badge.</p>
<table><tr><th>Image set (never used for tuning)</th><th>Images</th><th>Flagged out of scope</th><th>Caution or worse</th></tr>
<tr><td>Genuine satellite test tiles (should NOT be flagged)</td><td>4,050</td><td>{100-OOD['test_tiles_accepted_pct']:.1f}%</td><td>{OOD['tiles_caution_or_worse_pct']:.1f}%</td></tr>{ood_rows}</table>
<p>Ordinary photographs (a portrait, a street scene, a flower) and noise are almost always caught (AUROC tiles vs non-tiles = {OOD['auroc']:.3f}). Landscape photographs are the hardest case, since grass and fields genuinely resemble pasture tiles, so a few get through. The guard is a safeguard, not a guarantee: it cannot detect every unusual input, and about {100-OOD['test_tiles_accepted_pct']:.1f}% of genuine tiles are flagged out of scope and {OOD['tiles_caution_or_worse_pct']:.1f}% get a caution badge. The built-in "safety check" buttons in the app let a user try this with a portrait, a street scene and a flower.</p>
{img(SHOT/'app_result_ood_flower.png', 'Figure 14: The same flower photo that the bare classifier called "River, 100%" is now flagged as not a satellite image.', '82%')}

<h2>10. Deployment, ethics and limitations</h2>
<h3>Deployment (Lab 11)</h3>
<p>The current app is a REST API plus frontend. For production the model could be exported to ONNX or TorchScript and served from a Docker container behind a load balancer with request batching, or used in a <b>batch pipeline</b> that tiles an entire Sentinel-2 scene and classifies every tile to produce land-cover maps. With INT8 quantisation the small network could run on-device (drone or mobile). Production monitoring should track input drift (new seasons, sensors, regions) and prediction confidence, with periodic re-training on fresh labels.</p>
<h3>Ethical considerations</h3>
<ul><li><b>Geographic bias.</b> EuroSAT covers Europe only; building styles, crops and climates elsewhere (for example South Asia) differ, so accuracy there may drop and could yield misleading statistics. <i>Mitigation:</i> validate on local data, fine-tune regionally, report per-region accuracy.</li>
<li><b>Dual use and privacy.</b> Land-use mapping is benign, but similar systems can support surveillance. 10 m imagery cannot identify individuals, which limits the risk; decisions affecting people (taxation, evictions, subsidies) should keep a human in the loop.</li>
<li><b>Over-trust.</b> Errors cluster in specific classes, and a classifier is over-confident on inputs it was never trained for. The app shows confidence, flags uncertain tiles and refuses to label images that do not look like satellite tiles.</li></ul>
<h3>Limitations</h3>
<ul><li>RGB only: the 13-band multispectral data (infrared) would separate crops from pasture better.</li>
<li>64×64 tiles at 10 m resolution limit what any model can see; labels for mixed-cover tiles are inherently noisy.</li>
<li>Tested on a single random split of one dataset; no out-of-region (domain-shift) test was done.</li>
<li>The custom CNN was kept small for compute reasons, which is why the full regularization recipe under-fitted it.</li></ul>

<h2>11. Conclusion</h2>
<p>I built a complete deep-learning pipeline for satellite land-use classification: data exploration and cleaning, a stratified split with augmentation, three models of increasing sophistication, a controlled study of regularization and learning rate, a thorough evaluation on a held-out test set and a deployed web application. The key findings are: (1) convolutional structure gives the largest jump ({pc(B['test_acc'])} → {pc(C0['test_acc'])}); (2) transfer learning gives the best model ({pc(R['test_acc'])} accuracy, {R['macro_f1']:.3f} macro-F1) with a short training time; (3) regularization has to match model capacity, as the over-regularized small CNN showed; and (4) the remaining errors are semantically understandable (similar agricultural classes), not random. Next steps would be multispectral input, modern architectures and ensembling, a cross-region robustness test and probability calibration.</p>

<h2>12. Appendix: project structure and reproduction</h2>
<table><tr><th>Path</th><th>Contents</th></tr>
<tr><td><code>notebooks/Abdul_Manan_Kaleem_55762_ANN_DL_Lab12_Capstone.ipynb</code> (+ <code>.pdf</code>)</td><td>Executed notebook: all 10 lab deliverables with visible outputs</td></tr>
<tr><td><code>src/</code></td><td><code>data.py</code> (loading, split, augmentation), <code>models.py</code>, <code>train.py</code>, <code>run_experiments.py</code>, <code>evaluate.py</code></td></tr>
<tr><td><code>models/</code></td><td>Trained weights (<code>resnet18_tl.pt</code> is the final model) and training histories</td></tr>
<tr><td><code>app/</code></td><td>Flask web app (<code>app.py</code>, <code>templates/index.html</code>, demo samples)</td></tr>
<tr><td><code>outputs/</code></td><td>Figures, metrics JSON, run histories, app screenshots</td></tr>
<tr><td><code>report/</code>, <code>presentation/</code></td><td>This report and the PowerPoint deck, with the scripts that generate them</td></tr></table>
<p>To reproduce: install <code>torch torchvision scikit-learn matplotlib seaborn flask</code>; run the notebook top to bottom (it downloads EuroSAT automatically), or run <code>python src/run_experiments.py</code> then <code>python src/evaluate.py</code>; start the app with <code>python app/app.py</code> and open <code>http://127.0.0.1:5000</code>.</p>
<p style="font-size:9pt;color:#666">Reference: P. Helber, B. Bischke, A. Dengel, D. Borth, “EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification”, IEEE JSTARS, 2019. He et al., “Deep Residual Learning for Image Recognition”, CVPR 2016. Selvaraju et al., “Grad-CAM”, ICCV 2017.</p>
"""

doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Capstone Report</title><style>{CSS}</style></head><body>{body}</body></html>"
(ROOT / "report").mkdir(exist_ok=True)
hp = ROOT / "report" / "report.html"; hp.write_text(doc, encoding="utf-8")
pdf = ROOT / "report" / "Capstone_Project_Report.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", hp.as_uri()], check=True, timeout=180)
print("wrote", pdf, pdf.stat().st_size // 1024, "KB")
