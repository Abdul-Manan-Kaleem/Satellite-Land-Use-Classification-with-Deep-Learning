"""EuroSAT Land-Use Classifier: Flask web app serving the fine-tuned ResNet18.

Run:  python app/app.py     then open http://127.0.0.1:5000
API:  POST /api/predict  (multipart 'file' OR form field 'sample')  -> JSON
"""
import base64, io, json, sys
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import resnet18_transfer          # noqa: E402
from data import MEAN, STD                    # noqa: E402
from ood import OODGuard, layer_features      # noqa: E402  ("is this even a satellite tile?" check)

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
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

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
torch.set_num_threads(4)

model = resnet18_transfer(pretrained=False)
model.load_state_dict(torch.load(ROOT / "models" / "resnet18_tl.pt", map_location="cpu"))
model.eval()
guard = OODGuard()
_feat, _grad = {}, {}
model.layer4.register_forward_hook(lambda m, i, o: _feat.__setitem__("a", o))
model.layer4.register_full_backward_hook(lambda m, gi, go: _grad.__setitem__("g", go[0]))


def preprocess(img: Image.Image):
    """Centre-crop to a square, resize to 64x64 (training resolution), scale and standardise."""
    img = img.convert("RGB"); w, h = img.size; s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((64, 64), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return img, x, (x - MEAN) / STD


def gradcam(x, cls):
    """Grad-CAM heat-map (64x64, values 0-1) for class `cls` from the last conv stage."""
    model.zero_grad(); x = x.clone().requires_grad_(True)
    out = model(x); out[0, cls].backward()
    w = _grad["g"].mean((2, 3), keepdim=True)
    cam = torch.relu((w * _feat["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy()


def jet(v):
    """Tiny jet-like colormap, v in [0,1] -> RGB uint8."""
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
    d = ROOT / "app" / "static" / "samples"
    return jsonify([{"name": p.stem, "cls": p.stem.rsplit("_", 1)[0], "url": f"/static/samples/{p.name}"} for p in sorted(d.glob("*.png"))])


@app.route("/api/metrics")
def metrics():
    f = ROOT / "outputs" / "metrics.json"
    m = json.load(open(f)) if f.exists() else {}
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
            if name.startswith("ood_"):          # non-satellite demo photos used to show the guard
                img = Image.open(ROOT / "app" / "static" / "ood" / f"{name[4:]}.png")
            else:
                img = Image.open(ROOT / "app" / "static" / "samples" / f"{name}.png")
        else:
            return jsonify({"error": "No image received."}), 400
    except Exception:
        return jsonify({"error": "Could not read that file as an image."}), 400
    t0 = __import__("time").perf_counter()
    small, raw, x = preprocess(img)
    ood_score = float(guard.score(layer_features(model, raw))[0])   # distance from training-tile features
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].numpy()
    top = int(p.argmax())
    cam = gradcam(x, top)
    base = np.asarray(small.resize((256, 256), Image.BICUBIC)).astype(np.float32)
    heat = jet(np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((256, 256), Image.BICUBIC)) / 255.0).astype(np.float32)
    overlay = (0.55 * base + 0.45 * heat).clip(0, 255).astype(np.uint8)
    order = np.argsort(-p)
    return jsonify({
        "top": CLASSES[top], "confidence": float(p[top]),
        "ranking": [{"cls": CLASSES[i], "p": float(p[i])} for i in order[:5]],
        "all": {CLASSES[i]: float(p[i]) for i in range(10)},
        "input": to_b64(small), "gradcam": to_b64(overlay),
        "ms": round((__import__("time").perf_counter() - t0) * 1000, 1),
        "low_confidence": bool(p[top] < 0.6),
        "ood": {"flagged": bool(ood_score > guard.hard), "caution": bool(ood_score > guard.threshold), "score": round(ood_score, 2), "threshold": round(guard.threshold, 2), "hard": round(guard.hard, 2)},
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
