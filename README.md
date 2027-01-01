<div align="center">

<img src="logo.svg" width="120" alt="AEGIS logo">

# AEGIS — Vehicle Damage Diagnostics

**Car damage classification that runs in your browser and says when it is unsure**

![CI](https://github.com/AMEER0801/AEGIS/actions/workflows/ci.yml/badge.svg)

**[▶ Live app](https://ameer0801.github.io/AEGIS/)** · [Results](#-results) · [How it works](#-how-it-works) · [Run it](#-run-it)

Built by **Mohamed Ameer** · [GitHub](https://github.com/AMEER0801) · [LinkedIn](https://www.linkedin.com/in/mrmma)

</div>

---

## What it does

Upload a car photo and AEGIS classifies it as **dent, glass shatter, scratch or flat tyre**.

- **On-device inference:** the model runs in the browser with ONNX Runtime Web. Photos are not uploaded.
- **Knows when to abstain:** uncertain photos are marked "Needs human review".
- **Calibrated confidence** and a **conformal prediction set**.
- **Explanations:** Grad-CAM heatmap and a view of the enhanced image.
- **Report:** printable PDF with the input's SHA-256.

## 🧭 How it works

```mermaid
flowchart LR
    A["📷 Photo in browser"] --> B["High-pass enhancement<br/>alpha = 0.10"]
    B --> C["MobileNetV3-Large<br/>+ flip TTA"]
    C --> D["Temperature scaling<br/>T = 0.54"]
    D --> E{"conf below 0.75 or<br/>entropy above 0.57?"}
    E -->|yes| R["👤 Needs human review"]
    E -->|no| V["✅ Verdict"]
```

The original model applies its high-pass filter with an FFT. For the web model, the same filter is rewritten as matrix multiplications, so the whole pipeline fits in one 17.4 MB ONNX file. Grad-CAM is computed inside the model graph, because the browser runtime has no gradients.

**Export check (20 validation images):** largest probability difference from PyTorch was 0.000007.

## 📊 Results

Measured with the PyTorch pipeline on 692 photos that were not used for training or model selection.

| Metric | Value |
|---|---|
| Accuracy | **70.1%** |
| Macro-F1 | **0.61** |
| Sent to human review | 47.8% |
| Accuracy on the photos it answered | 86.4% |

| Class | Accuracy | Notes |
|---|---|---|
| Glass shatter | 87% (116 of 133) | Strongest class |
| Scratch | 72% (166 of 230) | 54 predicted as dent |
| Dent | 64% (200 of 311) | 106 predicted as scratch |
| Flat tyre | 17% (3 of 18) | Weak; very small sample |

The 692 photos are 674 from a Kaggle car-damage dataset (checked for near-duplicates of training images) and 18 flat-tyre photos from Openverse.

**Validation set (1107 images, also used for model selection, so optimistic):** 81.8% accuracy. Calibration error went from 0.144 to 0.022, and conformal coverage was 90.2%.

## ⚠️ Limitations

- Flat-tyre performance is poor.
- No "no damage" class, so an undamaged car still gets a damage label.
- Calibration and coverage are verified on validation data only.
- The browser's image preprocessing was not re-tested on the full 692 photos.
- About 200 ms per image on my laptop; low-end phones are not benchmarked.
- The trained enhancement weight was not saved, so a fixed 0.10 is used.

## 🚀 Run it

**Web app (no Python packages needed):**

```bash
git clone https://github.com/AMEER0801/AEGIS && cd AEGIS
python -m http.server 5500
# open http://localhost:5500
```

**Optional REST API** (`backend.py`) needs the PyTorch weights, which are not included:

```bash
pip install -r requirements.txt
uvicorn backend:app --port 8000   # API docs at /docs
```

## 📁 Files

| File | Purpose |
|---|---|
| `index.html` | Web interface |
| `web-model.js` | In-browser inference and report |
| `aegis.onnx` | Exported model |
| `calibration.json` | Temperature and thresholds |
| `logo.svg` | App logo |
| `export_web.py` | PyTorch to ONNX export and check |
| `backend.py` | Optional FastAPI server |
| `week1_upgrade.py` | Calibration and threshold fitting |
| `colab_get_weights.py` | Fetches weights from Google Drive |
| `requirements.txt` | Python packages for the API |

## 🗺️ Next

- [ ] More flat-tyre data
- [ ] "No damage" class
- [ ] Smaller quantized model, tested on low-end phones

<sub>Trained on the CarDD dataset. Check its terms before reusing the model.</sub>
