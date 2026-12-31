<div align="center">

# 🛡️ AEGIS — Vehicle Damage Diagnostics with Uncertainty Checks

**Frequency-domain enhancement · Temperature scaling · Conformal prediction sets · Abstention to human review**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![CI](https://github.com/AMEER0801/aegis/actions/workflows/ci.yml/badge.svg)

**[▶ Web console](https://AMEER0801.github.io/aegis/)** · [Quickstart](#-quickstart) · [How it works](#-architecture) · [Honest results](#-results)

<sub>The hosted page shows the UI. The model runs on the local FastAPI backend (see Quickstart). Without a running backend, the page shows a clearly labelled SIMULATED result.</sub>

</div>

---

## The problem

A damage classifier can score well on its benchmark and still fail on real photos. My model reached **82% on the CarDD validation set**, but only **70% on 692 real-world photos** it had never seen.

AEGIS is built around that gap. Instead of forcing every photo into a damage class, it:
- calibrates its confidence,
- returns a prediction set with a target coverage,
- sends uncertain photos to a human review instead of guessing.

## What it does

| Typical damage-detection repo | AEGIS |
|---|---|
| Softmax confidence taken at face value | **Temperature-scaled** probabilities (ECE 0.144 → 0.022 on validation) |
| Always outputs one class | **Abstains** ("Needs human review") on low-confidence or high-entropy predictions |
| Single label | **Conformal prediction set** (90% target coverage, measured on validation) |
| Black-box prediction | **Grad-CAM heatmap** and a view of the FDE-enhanced image |
| Accuracy screenshot | **PDF report with SHA-256 of the input image**, SQLite audit log, session dashboard |
| Static model | User corrections are **saved for future retraining** (retraining is not automated yet) |
| Needs GPU / cloud | Runs on CPU; GPU optional |

## 🧭 Architecture

```mermaid
flowchart LR
    A[📷 Photo upload] --> B[FDE layer\nlearnable Gaussian high-pass\nα = 0.10 in app]
    B --> C[MobileNetV3-Large\n+ horizontal-flip TTA]
    C --> D[Temperature scaling\nT = 0.54]
    D --> E{Confident?\nconf ≥ 0.75 and\nentropy ≤ 0.57}
    E -->|no| R[👤 Needs human review]
    E -->|yes| G[Conformal set\nq̂ = 0.73]
    G --> H[🔥 Grad-CAM · 📄 PDF with SHA-256 · 🗒️ audit log]
    R --> I[corrections/ folder]
    I -. manual retraining .-> C
```

## 📊 Results

All numbers below are measured. Nothing is estimated.

### Accuracy

| Test set | Images | Used for training or model selection? | Accuracy | Macro-F1 |
|---|---|---|---|---|
| CarDD validation | 1107 | Yes (model selection), so optimistic | 81.8% (with flip TTA) | — |
| Real-world test (Kaggle + Wikimedia Commons + Openverse) | 692 | No | **70.1%** | **0.61** |

### Real-world per-class accuracy (692 photos)

| Class | Accuracy | Notes |
|---|---|---|
| Glass shatter | 87% (116 of 133) | Strongest class |
| Scratch | 72% (166 of 230) | Often confused with dent |
| Dent | 64% (200 of 311) | Most dent photos predicted as scratch |
| Tire flat | 17% (3 of 18) | Very small sample, unreliable |

### Abstention on real-world test

- 47.8% of photos were sent to human review.
- On the 52.2% the model answered, accuracy was **86.4%**.

### Calibration and coverage (validation set)

- Temperature scaling: ECE **0.144 → 0.022**.
- Conformal sets at the 90% target: empirical coverage **90.2%**, average set size 1.22.
- JPEG compression test (q = 95, 70, 50, 30) on validation: 81–82% at every quality, so no drop was seen.

> The conformal coverage and calibration were measured on validation only. I have not yet measured coverage on the real-world test set.

## ⚠️ Limitations

- **Tire flat is weak.** Only 18 real-world photos and 3 correct. Treat that score as unreliable until more photos are tested.
- **No "no damage" class.** A photo of an undamaged car still gets a damage label.
- **Validation numbers are optimistic**, because that set was used to choose the model.
- **Calibration is not verified on real-world photos.**
- **FDE alpha is fixed at 0.10 in the app.** The training run learned a different value, but it was not saved in the checkpoint.
- **Ensemble was removed.** The second model file was a copy of the first, so the app runs a single MobileNetV3 model.
- **Gate not enabled.** The optional CLIP "not a car" check exists in the code but is off by default.
- **Latency** measured in the local app is roughly 0.3–1 second per request, including Grad-CAM and PDF preparation.
- **Hosted page needs a backend.** GitHub Pages cannot reach `localhost`, so the hosted page shows the simulated result until a backend is deployed.

## 🚀 Quickstart

```bash
git clone https://github.com/AMEER0801/aegis && cd aegis
pip install -r requirements.txt

# place model weights at weights/Holdout/ (not included in this repo)
uvicorn backend:app --host 0.0.0.0 --port 8000

# open index.html in a browser and set USE_BACKEND = true
```

Swagger docs are at `http://localhost:8000/docs`.

Weights, test photos and the audit database are not included in this repo. Test photos come from sources with different licences, so they are used only for private testing.

## 📁 Structure

```
aegis/
├── index.html          # web console (vanilla JS, no framework)
├── backend.py          # FastAPI: /predict, /report/{id}, /cases, /feedback
├── week1_upgrade.py    # temperature scaling, conformal q̂, abstain threshold, JPEG test
├── calibration.json    # fitted values loaded by backend.py
├── requirements.txt
└── .github/workflows/ci.yml
```

## 🗺️ Roadmap

- [x] MobileNetV3 with fixed FDE front-end
- [x] Temperature scaling, conformal sets, abstention
- [x] Grad-CAM, PDF reports with SHA-256, audit log
- [x] Honest real-world test (692 photos, 70.1%)
- [ ] More real-world tyre photos (currently 18)
- [ ] Save the learned FDE alpha in the checkpoint
- [ ] "No damage" class (Stanford Cars negatives)
- [ ] Automated retraining from `corrections/`
- [ ] Fourier Domain Adaptation for the lab-to-real-world gap
- [ ] Hosted backend so the public page works end-to-end

## 💸 Zero-cost stack

GitHub Pages (web console) · Colab free GPU (training and evaluation) · Kaggle and Wikimedia Commons (public datasets) · shields.io (badges) · Mermaid (diagrams, rendered by GitHub).

<sub>Suggested repo topics: `computer-vision` `pytorch` `explainable-ai` `conformal-prediction` `uncertainty-estimation` `fastapi` `fourier-transform` `mlops`</sub>