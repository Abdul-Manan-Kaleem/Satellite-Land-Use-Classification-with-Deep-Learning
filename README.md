# Satellite Land-Use Classification with Deep Learning
### EuroSAT · Lab 12 Capstone

**Abdul Manan Kaleem · SAP 55762 · BSCS** · Artificial Neural Networks and Deep Learning, Riphah International University

Track A (image classification): MLP baseline → custom CNN → ResNet18 transfer learning, deployed as a Flask web app.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| MLP baseline | 61.9% | 0.615 |
| CNN (no regularization) | 94.9% | 0.948 |
| CNN (all regularizers) | 91.5% | 0.913 |
| **ResNet18 (transfer learning)** | **98.2%** | **0.981** |

**Safety check:** the app refuses images that do not look like satellite tiles (`src/ood.py`, evaluated in `src/ood_eval.py`), because a softmax classifier otherwise answers e.g. "River, 100%" for a photo of a person.

## Deliverables
| What | Where |
|---|---|
| Executed notebook (all 10 lab deliverables) | `notebooks/Abdul_Manan_Kaleem_55762_ANN_DL_Lab12_Capstone.ipynb` |
| PDF of the executed notebook | `notebooks/Abdul_Manan_Kaleem_55762_ANN_DL_Lab12_Capstone.pdf` |
| Step-by-step project report (PDF) | `report/Capstone_Project_Report.pdf` |
| Presentation (PowerPoint) | `presentation/Capstone_Presentation.pptx` |
| Web app | `app/` (run `python app/app.py`, open http://127.0.0.1:5000) |
| Trained models | `models/` (`resnet18_tl.pt` is the final model) |
| Figures, metrics, screenshots | `outputs/` |

## Structure
```
src/        data.py (load, split, augment) · models.py · train.py · run_experiments.py · evaluate.py · explore.py
notebooks/  build_notebook.py · run_notebook.py · finalize_notebook.py  (+ the executed .ipynb/.html/.pdf)
app/        app.py (Flask + Grad-CAM) · templates/index.html · static/samples (held-out test tiles)
report/     generate_report.py (HTML -> PDF)        presentation/  build_pptx.py
data/       EuroSAT (downloaded automatically by the notebook)
outputs/    figures/ runs/ (training histories) metrics.json screenshots/ backup_cpu_runs/ (earlier CPU-only run)
```

## Reproduce
```
pip install -r requirements.txt
python src/run_experiments.py baseline cnn ablation lr resnet   # train everything (or just run the notebook)
python src/evaluate.py                                          # test metrics + figures
python app/app.py                                               # web app
```
GPU: CUDA is used automatically if present. On Windows with an AMD/Intel GPU install `torch==2.4.1 torch-directml`
in a separate venv and set `EURO_DEVICE=dml` (this is how the final models were trained on an RX 560).
