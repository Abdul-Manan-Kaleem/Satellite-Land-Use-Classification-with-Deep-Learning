"""Satellite Land-Use Classification with Deep Learning: serverless (Vercel) edition of the web app.

Same product as app/app.py, but PyTorch is replaced by ONNX Runtime + NumPy so the function stays small
(PyTorch alone exceeds serverless size limits).  One ONNX forward pass returns the logits, the layer4
feature map and pooled layer2/3/4 features; Grad-CAM and the out-of-distribution guard are then computed
in NumPy (see src/export_onnx.py and src/ood.py for the derivations).
"""
import base64, io, json, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, render_template, request
from PIL import Image

HERE = Path(__file__).resolve().parent
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
MEAN = np.array([0.3506, 0.3848, 0.4163], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2030, 0.1377, 0.1164], np.float32).reshape(1, 3, 1, 1)
INFO = {
    "AnnualCrop": ("Annual Crop", "🌾", "#f59e0b", "Fields planted and harvested every year (wheat, maize, vegetables). Look for sharp rectangular parcels with bare-soil or uniform green tones."),
    "Forest": ("Forest", "🌲", "#16a34a", "Dense tree canopy. Dark, uniform green texture with little visible structure."),
    "HerbaceousVegetation": ("Herbaceous Vegetation", "🌿", "#84cc16", "Natural grassland and shrubs without regular field boundaries; irregular, mottled brownish-green texture."),
    "Highway": ("Highway", "🛣️", "#64748b", "Major roads and interchanges: thin grey linear structures crossing the landscape, often with ramps."),
    "Industrial": ("Industrial", "🏭", "#8b5cf6", "Large warehouses, factories and logistics areas: big bright rectangular roofs and paved yards."),
    "Pasture": ("Pasture", "🐄", "#22c55e", "Managed grazing land: smooth, rich-green patches with soft boundaries."),
    "PermanentCrop": ("Permanent Crop", "🍇", "#ec4899", "Orchards, vineyards and olive groves: regular row patterns that persist for many years."),
    "Residential": ("Residential", "🏘️", "#f97316", "Housing areas: dense small buildings, streets and gardens forming a fine mosaic."),
    "River": ("River", "🏞️", "#0ea5e9", "Flowing water: elongated, winding dark-blue or turquoise bands, often with banks of vegetation."),
    "SeaLake": ("Sea / Lake", "🌊", "#2563eb", "Open standing water: smooth dark-blue surface with almost no texture."),
}

app = Flask(__name__, static_folder="public/static", static_url_path="/static")   # on Vercel the CDN serves public/ directly
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024        # Vercel functions accept request bodies up to ~4.5 MB

_sess = _head = _ood = None


def load():
    """Lazy-load the model once per warm function instance."""
    global _sess, _head, _ood
    if _sess is None:
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        _sess = ort.InferenceSession(str(HERE / "model" / "resnet18_tl.onnx"), so, providers=["CPUExecutionProvider"])
        _head = np.load(HERE / "model" / "head.npz")["w"]                       # (10, 512) classifier weights
        z = np.load(HERE / "model" / "ood_stats.npz")
        _ood = {"mus": [z[f"mus{k}"] for k in range(3)], "prec": [z[f"prec{k}"] for k in range(3)],
                "med": z["med"], "iqr": z["iqr"], "thr": float(z["threshold"]), "hard": float(z["hard"])}
    return _sess


def preprocess(img):
    """Centre-crop to a square, resize to 64x64 (training resolution), scale to [0,1] and standardise."""
    img = img.convert("RGB"); w, h = img.size; s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((64, 64), Image.BICUBIC)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return img, (x - MEAN) / STD


def ood_score(g):
    """Multi-layer Mahalanobis z-score (max over ResNet stages); mirrors src/ood.py."""
    zs = []
    for k in range(3):
        f = g[k].astype(np.float64)
        d = min(float((f - m) @ _ood["prec"][k] @ (f - m)) for m in _ood["mus"][k])
        zs.append((d - _ood["med"][k]) / _ood["iqr"][k])
    return max(zs)


def gradcam(a4, cls):
    """Grad-CAM for the GAP -> Linear head: gradient weights are w[cls]/(H*W), so CAM = ReLU(sum_k w[cls,k] A_k)."""
    cam = np.maximum((_head[cls][:, None, None] * a4[0]).sum(0), 0).astype(np.float32)
    cam = np.asarray(Image.fromarray(cam, mode="F").resize((64, 64), Image.BILINEAR))
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def jet(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1); g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1); b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def to_b64(arr_or_img, size=256):
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    buf = io.BytesIO(); im.resize((size, size), Image.BICUBIC).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/samples")
def samples():
    names = sorted(p.stem for p in (HERE / "samples_src").glob("*.png") if not p.stem.startswith("ood_"))
    return jsonify([{"name": n, "cls": n.rsplit("_", 1)[0], "url": f"/static/samples/{n}.png"} for n in names])


@app.route("/api/metrics")
def metrics():
    m = json.load(open(HERE / "data" / "metrics.json"))
    return jsonify({k: {kk: vv for kk, vv in v.items() if kk != "per_class_f1"} | {"per_class_f1": v.get("per_class_f1", {})} for k, v in m.items()})


@app.route("/api/info")
def info():
    return jsonify({k: {"label": v[0], "icon": v[1], "color": v[2], "desc": v[3]} for k, v in INFO.items()})


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        if "file" in request.files and request.files["file"].filename:
            img = Image.open(request.files["file"].stream)
        elif request.form.get("sample"):
            name = Path(request.form["sample"]).name
            img = Image.open(HERE / "samples_src" / f"{name}.png")
        else:
            return jsonify({"error": "No image received."}), 400
    except Exception:
        return jsonify({"error": "Could not read that file as an image."}), 400
    sess = load()
    t0 = time.perf_counter()
    small, x = preprocess(img)
    logits, a4, g2, g3, g4 = sess.run(None, {"x": x})
    e = np.exp(logits[0] - logits[0].max()); p = e / e.sum()
    top = int(p.argmax())
    score = ood_score([g2[0], g3[0], g4[0]])
    cam = gradcam(a4, top)
    base = np.asarray(small.resize((256, 256), Image.BICUBIC)).astype(np.float32)
    heat = jet(np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((256, 256), Image.BICUBIC)) / 255.0).astype(np.float32)
    overlay = (0.55 * base + 0.45 * heat).clip(0, 255).astype(np.uint8)
    order = np.argsort(-p)
    return jsonify({
        "top": CLASSES[top], "confidence": float(p[top]),
        "ranking": [{"cls": CLASSES[i], "p": float(p[i])} for i in order[:5]],
        "all": {CLASSES[i]: float(p[i]) for i in range(10)},
        "input": to_b64(small), "gradcam": to_b64(overlay),
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "low_confidence": bool(p[top] < 0.6),
        "ood": {"flagged": bool(score > _ood["hard"]), "caution": bool(score > _ood["thr"]), "score": round(score, 2),
                "threshold": round(_ood["thr"], 2), "hard": round(_ood["hard"], 2)},
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
