<div align="center">

# 🛡️ AEGIS — Vehicle Damage Diagnostics with Uncertainty Checks

**Frequency-domain enhancement · Temperature scaling · Conformal prediction sets · Abstention to human review**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![CI](https://github.com/AMEER0801/AEGIS/actions/workflows/ci.yml/badge.svg)

**[▶ Web console](https://ameer0801.github.io/AEGIS/)** · [Quickstart](#-quickstart) · [Architecture](#-architecture) · [Results](#-results)

Built by **Mohamed Ameer** · [GitHub](https://github.com/AMEER0801) · [LinkedIn](https://www.linkedin.com/in/mrmma)

<sub>The hosted page shows the UI only. The model runs on a local FastAPI backend. Without it, the page shows a clearly labelled SIMULATED result.</sub>

</div>

---

## The problem

A damage classifier can look good on its benchmark and do worse on new photos. This model reached **82% on the CarDD validation set**, but **70% on 692 separate photos**.

AEGIS is built around that gap: it calibrates confidence, returns a prediction set, and sends uncertain photos to human review.

## What it does

- **Classifies** four damage types: dent, glass shatter, scratch, flat tyre.
- **Calibrates** probabilities with temperature scaling.
- **Abstains** ("Needs human review") on low-confidence or high-entropy predictions.
- **Returns a conformal prediction set** (90% target, measured on validation).
- **Explains** with a Grad-CAM heatmap and a view of the FDE-enhanced image.
- **Records** each case in a SQLite audit log and can export a PDF report with the input's SHA-256.
- **Saves user corrections** for future retraining (not automated yet).

## 🧭 Architecture

```mermaid
flowchart LR
    A["📷 Photo"] --> B["FDE high-pass layer<br/>alpha = 0.10"]
    B --> C["MobileNetV3-Large<br/>+ flip TTA"]
    C --> D["Temperature scaling<br/>T = 0.54"]
    D --> G["Conformal set<br/>q-hat = 0.73"]
    G --> E{"conf below 0.75 or<br/>entropy above 0.57?"}
    E -->|yes| R["👤 Needs human review"]
    E -->|no| V["✅ Verdict"]
    R --> H["Grad-CAM · PDF · audit log"]
    V --> H
    H -->|user reports wrong| I["corrections folder"]
```

## 📊 Results

### Accuracy

| Test set | Images | Used for model selection? | Accuracy | Macro-F1 |
|---|---|---|---|---|
| CarDD validation (with flip TTA) | 1107 | Yes, so optimistic | 81.8% | — |
| Separate photos | 692 | No | **70.1%** | **0.61** |

The 692 photos are 674 from a Kaggle car-damage dataset (dataset labels, checked for near-duplicates of training images) and 18 flat-tyre photos from Openverse.

### Per-class accuracy (692 photos)

| Class | Accuracy | Notes |
|---|---|---|
| Glass shatter | 87% (116 of 133) | Strongest class |
| Scratch | 72% (166 of 230) | 54 predicted as dent |
| Dent | 64% (200 of 311) | 106 predicted as scratch |
| Flat tyre | 17% (3 of 18) | Weak; very small sample |

### Abstention (692 photos)

- 47.8% were sent to human review.
- On the other 52.2%, accuracy was **86.4%**.

### Calibration and robustness (validation only)

- Temperature scaling: ECE **0.144 → 0.022**.
- Conformal sets: **90.2%** coverage, average set size 1.22.
- JPEG quality 95, 70, 50, 30: accuracy stayed at 81–82%.

## ⚠️ Limitations

- Flat-tyre performance is poor.
- There is no "no damage" class, so an undamaged car still gets a damage label.
- Calibration and coverage are not verified outside the validation set.
- FDE alpha is fixed at 0.10 because the trained value was not saved.
- The backend has two model slots; both currently hold the same weights, so it behaves as a single model.
- The optional CLIP "not a car" gate is off by default.
- Response time is about 0.3–1 second per image on a laptop, including Grad-CAM.
- The hosted page has no backend yet.

## 🚀 Quickstart

```bash
git clone https://github.com/AMEER0801/AEGIS && cd AEGIS
pip install -r requirements.txt
uvicorn backend:app --host 0.0.0.0 --port 8000
```

Weights are not included. Place them like this before starting:

```
weights/Holdout/best_model.pth
weights/Holdout/latest_checkpoint.pth
weights/CV_5Fold/fold_3/best_model.pth   # currently a copy of the Holdout model
```

Then open `index.html` in a browser. API docs are at `http://localhost:8000/docs`.

## 📁 Structure

```
AEGIS/
├── index.html            # web console (vanilla JS)
├── backend.py            # FastAPI: /predict, /report/{id}, /cases, /feedback
├── week1_upgrade.py      # calibration, conformal q-hat, abstain threshold, JPEG test
├── calibration.json      # fitted values loaded by backend.py
├── colab_get_weights.py  # fetches weights from Google Drive
├── requirements.txt
└── .github/workflows/ci.yml
```

## 🗺️ Roadmap

- [x] Calibration, conformal sets, abstention
- [x] Grad-CAM, PDF reports, audit log
- [x] Test on 692 separate photos
- [ ] More flat-tyre data
- [ ] Save the learned FDE alpha
- [ ] "No damage" class
- [ ] Retraining from saved corrections
- [ ] Hosted backend
