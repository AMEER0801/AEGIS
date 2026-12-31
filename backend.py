"""
AEGIS backend v2 — Grad-CAM + PDF inspection reports + server-side reliability logic.
Runs locally in VS Code (no Colab / Gradio / Streamlit). Zero cloud cost, CPU is enough.

    pip install fastapi uvicorn python-multipart torch torchvision timm pillow numpy matplotlib reportlab
    uvicorn backend:app --host 0.0.0.0 --port 8000 --reload

Frontend: set USE_BACKEND = true in index.html.
API docs (free, auto): http://localhost:8000/docs
Phone demo: same Wi-Fi -> http://<laptop-LAN-IP>:8000
If week1_upgrade.py produced calibration.json, it is loaded automatically.
Corrections POSTed to /feedback are saved under corrections/<label>/ and logged
(with every diagnosis) to aegis_audit.db (SQLite). Optional CLIP gate:
pip install open_clip_torch, then set ENABLE_CLIP_GATE = True.
"""
import io, json, time, uuid, base64, hashlib, sqlite3
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import torch, torch.nn as nn
import torch.nn.functional as Fn
import torchvision.transforms as T
import timm

# ══════════════════════════════════════════════════════════════════
#  CONFIG + CALIBRATION (auto-loaded from week1_upgrade.py output)
# ══════════════════════════════════════════════════════════════════
MODEL_VERSION = "aegis-mnv3-fde v2.4.0"
HOLDOUT_DIR = Path("weights/Holdout")
CV_DIR      = Path("weights/CV_5Fold/fold_3")
CLASSES     = ["dent", "glass_shatter", "scratch", "tire_flat"]
NICE        = ["Dent", "Glass shatter", "Scratch", "Tire flat"]
NUM_CLS     = len(CLASSES)

ENABLE_CLIP_GATE = False   # pip install open_clip_torch, then set True for a not-a-car / clean-car pre-check

CAL = {"temperature": 1.4, "qhat": 0.35, "abstain_conf": 0.55,
       "abstain_entropy": 0.85, "alpha": 0.10}
if Path("calibration.json").exists():
    CAL.update(json.loads(Path("calibration.json").read_text()))
    print(f"[AEGIS] calibration.json loaded: {CAL}")

device_type = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device_type)
_MEAN, _STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Matches TRAINING eval transform (236 -> 224). The old Gradio app used 256 — that was a bug.
TF = T.Compose([T.Resize(236), T.CenterCrop(224), T.ToTensor(), T.Normalize(_MEAN, _STD)])

# ══════════════════════════════════════════════════════════════════
#  MODEL STACK — your exact BatchFDE + MobileNetV3 ensemble
# ══════════════════════════════════════════════════════════════════
class BatchFDE(nn.Module):
    def __init__(self, alpha=0.1, d0=60, size=224):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([alpha], dtype=torch.float32))
        r = torch.arange(size, dtype=torch.float32); c = torch.arange(size, dtype=torch.float32)
        gr, gc = torch.meshgrid(r, c, indexing="ij")
        mask = 1.0 - torch.exp(-((gr - size//2)**2 + (gc - size//2)**2) / (2*(d0**2)))
        self.register_buffer("mask", mask.unsqueeze(0).unsqueeze(0))
    def forward(self, x):
        gray = 0.2989*x[:,0:1] + 0.5870*x[:,1:2] + 0.1140*x[:,2:3]
        F_ = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2,-1))
        I  = torch.abs(torch.fft.ifft2(torch.fft.ifftshift(F_*self.mask, dim=(-2,-1))))
        B = x.shape[0]; f = I.view(B,-1)
        mn = f.min(1,keepdim=True)[0].view(B,1,1,1); mx = f.max(1,keepdim=True)[0].view(B,1,1,1)
        a = torch.clamp(self.alpha, 0.0, 1.0)
        enh = (I-mn)/torch.clamp(mx-mn, min=0.1)
        return torch.clamp((1-a)*x + a*enh.repeat(1,3,1,1), 0.0, 1.0)

fde    = BatchFDE().to(device).eval()
m_hold = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=NUM_CLS).to(device).eval()
m_cv   = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=NUM_CLS).to(device).eval()

def _try_load():
    try:
        ck = torch.load(HOLDOUT_DIR/"latest_checkpoint.pth", map_location=device)
        if "fde_state_dict" in ck: fde.load_state_dict(ck["fde_state_dict"])
        m_hold.load_state_dict(torch.load(HOLDOUT_DIR/"best_model.pth", map_location=device))
        m_cv.load_state_dict(torch.load(CV_DIR/"best_model.pth", map_location=device))
        print("[AEGIS] real weights loaded")
    except Exception as e:
        print(f"[AEGIS] WARNING running with random weights ({e})")
_try_load()

# ══════════════════════════════════════════════════════════════════
#  PERSISTENT AUDIT TRAIL (SQLite, stdlib only)
# ══════════════════════════════════════════════════════════════════
DB_PATH = Path("aegis_audit.db")

def _db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS audit(
        case_id TEXT PRIMARY KEY, time TEXT, pred_label TEXT, confidence REAL,
        review INTEGER, entropy REAL, latency_ms INTEGER, sha256 TEXT, model_version TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS feedback(
        id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT, time TEXT,
        prev_label TEXT, corrected_label TEXT)""")
    return con

def _audit(case):
    try:
        con = _db()
        con.execute("INSERT OR REPLACE INTO audit VALUES(?,?,?,?,?,?,?,?,?)",
                    (case["case_id"], case["time"], case["pred_label"], case["confidence"],
                     int(case["review"]), case["entropy"], case["latency_ms"],
                     case["sha256"], case["model_version"]))
        con.commit(); con.close()
    except Exception as e:
        print(f"[AEGIS] audit db write failed ({e})")

# ══════════════════════════════════════════════════════════════════
#  OPTIONAL CLIP ZERO-SHOT GATE (rejects not-a-car / clean-car early)
# ══════════════════════════════════════════════════════════════════
_CLIP = {}
def _clip_gate(pil):
    try:
        if not _CLIP:
            import open_clip
            model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
            tok = open_clip.get_tokenizer("ViT-B-32")
            prompts = ["a photo of a damaged car", "a photo of a car in good condition",
                       "a photo that does not contain a car"]
            with torch.no_grad():
                tfeat = model.encode_text(tok(prompts))
                tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
            _CLIP.update(model=model.to(device).eval(), pre=pre, tfeat=tfeat.to(device))
        with torch.no_grad():
            v = _CLIP["model"].encode_image(_CLIP["pre"](pil).unsqueeze(0).to(device))
            v = v / v.norm(dim=-1, keepdim=True)
            p = (100 * v @ _CLIP["tfeat"].T).softmax(-1)[0].tolist()
        return {"damaged": p[0], "clean": p[1], "not_car": p[2]}
    except Exception as e:
        print(f"[AEGIS] CLIP gate unavailable ({e})")
        return None

# ══════════════════════════════════════════════════════════════════
#  GRAD-CAM (manual hooks — no external lib). We average the CAMs of
#  BOTH ensemble members: an "ensemble Grad-CAM" — evidence both
#  models agree on lights up strongest.
# ══════════════════════════════════════════════════════════════════
class GradCAM:
    def __init__(self, model, layer):
        self.model = model; self.act = None; self.grad = None
        layer.register_forward_hook(lambda m,i,o: setattr(self, "act", o))
        layer.register_full_backward_hook(lambda m,gi,go: setattr(self, "grad", go[0]))
    def cam(self, logits, idx, retain=False):
        self.model.zero_grad(set_to_none=True)
        logits[0, idx].backward(retain_graph=retain)
        w = self.grad.mean(dim=(2,3), keepdim=True)
        c = torch.relu((w*self.act).sum(1, keepdim=True))
        c = Fn.interpolate(c, size=(224,224), mode="bilinear", align_corners=False)[0,0]
        c = c - c.min(); c = c / (c.max() + 1e-8)
        return c.detach().cpu().numpy()

cam_hold = GradCAM(m_hold, m_hold.blocks[-1])
cam_cv   = GradCAM(m_cv,   m_cv.blocks[-1])

# ══════════════════════════════════════════════════════════════════
#  IMAGE HELPERS (torch-free ones are unit-tested separately)
# ══════════════════════════════════════════════════════════════════
def denorm_to_pil(t):
    img = t.detach().cpu().float().squeeze(0).clone()
    for ch, m, s in zip(img, _MEAN, _STD): ch.mul_(s).add_(m)
    img = img.clamp(0,1).permute(1,2,0).numpy()
    return Image.fromarray((img*255).astype(np.uint8))

def overlay_cam(base_pil, cam_arr, alpha=0.45):
    """Blend a [0,1] cam array as a jet heatmap over a PIL image (pure numpy/PIL)."""
    from matplotlib import cm
    heat = (cm.jet(np.clip(cam_arr,0,1))[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(heat).resize(base_pil.size)
    return Image.blend(base_pil.convert("RGB"), heat, alpha)

def pil_b64(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ══════════════════════════════════════════════════════════════════
#  CORE DIAGNOSIS
# ══════════════════════════════════════════════════════════════════
CASES = OrderedDict()   # case_id -> dict (last 40 kept for /report)

def diagnose(img: Image.Image, raw_bytes: bytes = b""):
    t0 = time.time()
    x = TF(img.convert("RGB")).unsqueeze(0).to(device)

    # --- probabilities: hflip TTA + temperature scaling (no_grad) ---
    with torch.no_grad():
        p = torch.zeros(NUM_CLS, device=device)
        for v in (x, torch.flip(x, dims=[3])):
            f = fde(v)
            logits = (m_hold(f) + m_cv(f)) / 2.0
            p += torch.softmax(logits / CAL["temperature"], dim=1)[0]
        probs = (p/2).cpu().numpy().astype(float)

    idx  = int(probs.argmax()); conf = float(probs[idx])
    ent  = float(-(probs*np.log(probs+1e-12)).sum() / np.log(NUM_CLS))
    review = (conf < CAL["abstain_conf"]) or (ent > CAL["abstain_entropy"])

    gate = _clip_gate(img.convert("RGB")) if ENABLE_CLIP_GATE else None
    gate_reason = None
    if gate:
        if gate["not_car"] > 0.50:  gate_reason = "input does not appear to be a vehicle"
        elif gate["clean"] > 0.65:  gate_reason = "no visible damage detected by the gate"
        if gate_reason: review = True
    cset = [i for i in range(NUM_CLS) if probs[i] >= 1 - CAL["qhat"]] or [idx]
    cset = sorted(cset, key=lambda i: -probs[i])

    # --- ensemble Grad-CAM (needs grad) ---
    with torch.enable_grad():
        f  = fde(x)
        l1 = m_hold(f); l2 = m_cv(f)
        cam = (cam_hold.cam(l1, idx, retain=True) + cam_cv.cam(l2, idx)) / 2.0

    original = denorm_to_pil(x)
    fde_img  = denorm_to_pil(f)
    cam_img  = overlay_cam(original, cam)

    case_id = "CX-" + uuid.uuid4().hex[:6].upper()
    case = {
        "case_id": case_id, "time": datetime.now().isoformat(timespec="seconds"),
        "classes": CLASSES, "nice": NICE, "probs": probs.tolist(),
        "pred_idx": idx, "pred_label": NICE[idx], "confidence": conf,
        "entropy": ent, "review": bool(review),
        "conformal_set": cset, "conformal_labels": [NICE[i] for i in cset],
        "coverage": 1 - 0.10, "temperature": CAL["temperature"], "qhat": CAL["qhat"],
        "latency_ms": int((time.time()-t0)*1000), "model_version": MODEL_VERSION,
        "gate": gate, "gate_reason": gate_reason,
        "sha256": hashlib.sha256(raw_bytes or b"none").hexdigest(),
        "_imgs": {"original": original, "fde": fde_img, "gradcam": cam_img},
        "_raw": raw_bytes,
    }
    CASES[case_id] = case
    while len(CASES) > 40: CASES.popitem(last=False)
    _audit(case)
    return case

# ══════════════════════════════════════════════════════════════════
#  PDF INSPECTION REPORT (reportlab, pure-python, tamper-evident hash)
# ══════════════════════════════════════════════════════════════════
def make_pdf(case) -> io.BytesIO:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas as pdfcanvas
    W, H = A4; buf = io.BytesIO()
    c = pdfcanvas.Canvas(buf, pagesize=A4)

    INK=(0.043,0.071,0.125); AMBER=(1.0,0.69,0.125); CYAN=(0.22,0.88,0.78); RED=(1.0,0.365,0.424)
    c.setFillColorRGB(*INK); c.rect(0, H-90, W, 90, stroke=0, fill=1)
    c.setFillColorRGB(*AMBER); c.setFont("Helvetica-Bold", 20); c.drawString(40, H-45, "AEGIS")
    c.setFillColorRGB(1,1,1);  c.setFont("Helvetica-Bold", 13)
    c.drawString(105, H-45, "Vehicle Damage Inspection Report")
    c.setFont("Helvetica", 8.5); c.setFillColorRGB(*CYAN)
    c.drawString(40, H-65, f"Case {case['case_id']}   ·   {case['time']}   ·   {case['model_version']}")

    # verdict band
    y = H-135
    ok = not case["review"]
    c.setFillColorRGB(*(CYAN if ok else RED)); c.setFont("Helvetica-Bold", 15)
    verdict = case["pred_label"] if ok else "NEEDS HUMAN REVIEW"
    c.drawString(40, y, f"Verdict: {verdict}")
    c.setFillColorRGB(0,0,0); c.setFont("Helvetica", 9.5)
    c.drawString(40, y-16, f"Calibrated confidence {case['confidence']*100:.1f}%   ·   "
                           f"Normalized entropy {case['entropy']:.2f}   ·   Latency {case['latency_ms']} ms")
    if case.get("gate_reason"):
        c.setFillColorRGB(*RED); c.setFont("Helvetica-Bold", 9)
        c.drawString(40, y-32, f"Gate: {case['gate_reason']}")
        c.setFillColorRGB(0, 0, 0)

    # three images
    labels = [("ORIGINAL","original"), ("FDE / HIGH-PASS","fde"), ("ENSEMBLE GRAD-CAM","gradcam")]
    iw = 158; x0 = 40; iy = y-210
    for i,(lab,key) in enumerate(labels):
        b = io.BytesIO(); case["_imgs"][key].save(b, format="PNG"); b.seek(0)
        c.drawImage(ImageReader(b), x0+i*(iw+20), iy, width=iw, height=iw)
        c.setFont("Helvetica-Bold", 7.5); c.setFillColorRGB(.35,.4,.5)
        c.drawString(x0+i*(iw+20), iy-11, lab)

    # probability table
    ty = iy-45; c.setFillColorRGB(0,0,0); c.setFont("Helvetica-Bold", 10)
    c.drawString(40, ty, "Class probabilities (temperature-scaled)")
    c.setFont("Helvetica", 9.5)
    for i, name in enumerate(case["nice"]):
        yy = ty-18-i*15; p = case["probs"][i]
        c.drawString(52, yy, name); c.drawRightString(210, yy, f"{p*100:5.1f}%")
        c.setFillColorRGB(*CYAN); c.rect(220, yy-1.5, 200*p, 7, stroke=0, fill=1)
        c.setFillColorRGB(0,0,0)

    # conformal set
    cy = ty-18-4*15-18; c.setFont("Helvetica-Bold", 10)
    c.drawString(40, cy, f"Conformal prediction set — {int(case['coverage']*100)}% coverage guarantee")
    c.setFont("Helvetica", 9.5)
    c.drawString(52, cy-15, " · ".join(case["conformal_labels"]) +
                 f"      (q-hat = {case['qhat']:.3f}, T = {case['temperature']:.2f})")

    # footer / integrity
    c.setFillColorRGB(.35,.4,.5); c.setFont("Helvetica", 7)
    c.drawString(40, 58, f"Input SHA-256: {case['sha256']}")
    c.drawString(40, 46, "Tamper-evident: recompute the hash of the submitted image to verify this report.")
    c.drawString(40, 34, "Auto-generated by AEGIS. Predictions are decision support, not a certified assessment.")
    c.showPage(); c.save(); buf.seek(0)
    return buf

# ══════════════════════════════════════════════════════════════════
#  API
# ══════════════════════════════════════════════════════════════════
app = FastAPI(title="AEGIS Diagnostics API", version="2.4.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def health():
    return {"status":"online", "model":MODEL_VERSION, "device":device_type, "calibration":CAL}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    try: img = Image.open(io.BytesIO(raw))
    except Exception: raise HTTPException(400, "Not a readable image")
    case = diagnose(img, raw)
    out = {k: v for k, v in case.items() if not k.startswith("_")}
    out["images"] = {k: pil_b64(v) for k,v in case["_imgs"].items()}
    return out

@app.get("/report/{case_id}")
def report(case_id: str):
    if case_id not in CASES: raise HTTPException(404, "Unknown or expired case id")
    pdf = make_pdf(CASES[case_id])
    return StreamingResponse(pdf, media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="AEGIS_{case_id}.pdf"'})

@app.get("/cases")
def cases(limit: int = 50):
    try:
        con = _db()
        rows = con.execute("SELECT case_id,time,pred_label,confidence,review FROM audit "
                           "ORDER BY time DESC LIMIT ?", (limit,)).fetchall()
        con.close()
        return [{"case_id": r[0], "time": r[1], "pred_label": r[2],
                 "confidence": r[3], "review": bool(r[4])} for r in rows]
    except Exception:
        return [{k: c[k] for k in ("case_id","time","pred_label","confidence","review")}
                for c in list(CASES.values())[::-1]]

@app.post("/feedback")
async def feedback(case_id: str = Form(...), corrected_label: str = Form(...)):
    """HITL flywheel: saves the ORIGINAL uploaded bytes under corrections/<label>/
    (full fidelity for retraining) and logs the correction to the audit DB."""
    if corrected_label not in CLASSES:
        raise HTTPException(400, f"corrected_label must be one of {CLASSES}")
    case = CASES.get(case_id)
    if case is None:
        raise HTTPException(404, "case expired — only the last 40 are kept in memory")
    outdir = Path("corrections") / corrected_label
    outdir.mkdir(parents=True, exist_ok=True)
    raw = case.get("_raw") or b""
    if raw:
        ext = ".jpg" if raw[:3] == b"\xff\xd8\xff" else ".png"
        fp = outdir / f"{case_id}{ext}"; fp.write_bytes(raw)
    else:
        fp = outdir / f"{case_id}.png"; case["_imgs"]["original"].save(fp)
    try:
        con = _db()
        con.execute("INSERT INTO feedback(case_id,time,prev_label,corrected_label) VALUES(?,?,?,?)",
                    (case_id, datetime.now().isoformat(timespec="seconds"),
                     case["pred_label"], corrected_label))
        con.commit(); con.close()
    except Exception as e:
        print(f"[AEGIS] feedback db write failed ({e})")
    return {"saved": str(fp), "status": "queued for next fine-tune"}
