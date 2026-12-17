# Vercel deployment: Satellite Land-Use Classification with Deep Learning

Serverless edition of the web app. PyTorch is too large for a Vercel function, so inference uses
**ONNX Runtime + NumPy** (`model/resnet18_tl.onnx`, exported by `src/export_onnx.py`). Grad-CAM and the
"not a satellite image" safety check are reimplemented in NumPy and give the same results as the PyTorch app
(33/33 identical predictions and safety flags, max probability difference 1.5e-6).

## Deploy (dashboard)
1. vercel.com → **Add New… → Project** → import this GitHub repository.
2. Set **Root Directory** to `vercel_app` (important: the repo root contains the PyTorch app, which will not fit).
3. Framework preset: **Flask** (auto-detected from `app.py`). No build command, no environment variables.
4. Click **Deploy**. Python 3.12 is pinned by `.python-version`.

## Deploy (CLI)
```
npm i -g vercel
cd vercel_app
vercel --prod
```

## Notes
- Request body limit on Vercel is about 4.5 MB, so uploads are capped at 4 MB.
- The first request after idle time is slower (cold start loads the 45 MB model); later requests take ~50 ms of model time.
- Local test: `pip install -r requirements.txt && python app.py` then open http://127.0.0.1:5001
