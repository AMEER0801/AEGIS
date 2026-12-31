"""
AEGIS week1_upgrade.py — zero-retraining accuracy & trust upgrades.
Run on Colab free tier (weights/data on Drive) or locally in VS Code.

WHAT IT DOES (in order):
  A. Fixes the eval transform (236 vs the app's buggy 256) and measures flip-TTA gains
  B. Fits TEMPERATURE SCALING on your holdout set (honest confidence, lower ECE)
  C. Computes the split-CONFORMAL q-hat (90% coverage prediction sets)
  D. Sweeps ABSTAIN thresholds -> picks one hitting your target selective accuracy
  E. Saves calibration.json  (backend.py auto-loads it)
  F. (flag) JPEG STRESS TEST -> the "real-world robustness" table for your README
  G. (flag) CLIP zero-shot GATE -> rejects not-a-car / clean-car images before the classifier

Usage:
  pip install torch torchvision timm pillow numpy scikit-learn
  python week1_upgrade.py
Colab: set CAL_DIR to your Drive holdout/val folder, e.g.
  /content/drive/MyDrive/CarDD_Project/data1/val
"""
from pathlib import Path
import io, json, numpy as np
import torch, torch.nn as nn
import torch.nn.functional as Fn
import torchvision.transforms as T
import timm
from PIL import Image

# ══════════════ CONFIG ══════════════
CAL_DIR     = Path("../val")                    # <- class subdirs; NEVER train data. For STRICT conformal
                                                  #    guarantees use a split not touched by model selection
                                                  #    (e.g., half of your test set, stratified).
HOLDOUT_DIR = Path("weights/Holdout")
CV_DIR      = Path("weights/CV_5Fold/fold_3")
CLASSES     = ["dent", "glass_shatter", "scratch", "tire_flat"]
ALPHA_CONF  = 0.10        # conformal miscoverage -> 90% coverage sets
TARGET_SELECTIVE_ACC = 0.90
BATCH       = 32
MULTI_CROP      = False   # add 4-corner crops to TTA (catches off-center damage; ~3x slower)
RUN_JPEG_STRESS = True
RUN_CLIP_GATE   = False   # needs: pip install open_clip_torch
SEED = 42

torch.manual_seed(SEED); np.random.seed(SEED)
NUM_CLS = len(CLASSES)
device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MEAN, _STD = [0.485,0.456,0.406], [0.229,0.224,0.225]

# ══════════════ MODEL STACK (same as backend.py) ══════════════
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

ck = torch.load(HOLDOUT_DIR/"latest_checkpoint.pth", map_location=device)
if "fde_state_dict" in ck: fde.load_state_dict(ck["fde_state_dict"])
m_hold.load_state_dict(torch.load(HOLDOUT_DIR/"best_model.pth", map_location=device))
m_cv.load_state_dict(torch.load(CV_DIR/"best_model.pth", map_location=device))
print(f"[OK] weights loaded | device={device} | learned FDE alpha={float(fde.alpha):.3f}")

# ══════════════ DATA ══════════════
EXTS = {".jpg",".jpeg",".png",".bmp",".JPG",".JPEG",".PNG",".BMP"}
samples = []
for ci, cls in enumerate(CLASSES):
    d = CAL_DIR/cls
    assert d.is_dir(), f"Missing class folder: {d}"
    samples += [(p, ci) for p in d.iterdir() if p.suffix in EXTS]
labels_np = np.array([l for _, l in samples]); N = len(samples)
print(f"[OK] calibration/eval pool: {N} images from {CAL_DIR}")

def load_pils():
    for p, l in samples:
        yield Image.open(p).convert("RGB"), l

@torch.no_grad()
def ensemble_logits(batch):                       # batch: normalized tensor [B,3,224,224]
    f = fde(batch)
    return (m_hold(f) + m_cv(f)) / 2.0

@torch.no_grad()
def collect(view_tfs, jpeg_q=None):
    """Average logits over the given list of PIL->tensor transforms (TTA)."""
    all_logits = torch.zeros(N, NUM_CLS)
    for start in range(0, N, BATCH):
        chunk = samples[start:start+BATCH]
        pils = []
        for p, _ in chunk:
            im = Image.open(p).convert("RGB")
            if jpeg_q is not None:                # in-memory JPEG round-trip (real-world simulation)
                buf = io.BytesIO(); im.save(buf, "JPEG", quality=jpeg_q)
                im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
            pils.append(im)
        acc = torch.zeros(len(chunk), NUM_CLS, device=device)
        for tf in view_tfs:
            x = torch.stack([tf(im) for im in pils]).to(device)
            acc += ensemble_logits(x)
        all_logits[start:start+len(chunk)] = (acc/len(view_tfs)).cpu()
    return all_logits

def acc_of(logits): return float((logits.argmax(1).numpy() == labels_np).mean())

def ece_of(probs, n_bins=15):
    conf, pred = probs.max(1); correct = (pred.numpy() == labels_np).astype(float)
    conf = conf.numpy(); edges = np.linspace(0,1,n_bins+1); e = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i+1])
        if m.any(): e += m.mean()*abs(correct[m].mean() - conf[m].mean())
    return e

# view transforms
def base_tf(resize):
    return T.Compose([T.Resize(resize), T.CenterCrop(224), T.ToTensor(), T.Normalize(_MEAN,_STD)])
def flip_tf(resize):
    return T.Compose([T.Resize(resize), T.CenterCrop(224), T.RandomHorizontalFlip(p=1.0),
                      T.ToTensor(), T.Normalize(_MEAN,_STD)])

def corner_tfs(resize=256):
    """Four corner 224-crops after resize — real-world damage is rarely centered."""
    def make(pos):
        def crop(im):
            im = T.functional.resize(im, resize)
            w, h = im.size
            x = 0 if pos in ("tl","bl") else w-224
            y = 0 if pos in ("tl","tr") else h-224
            return im.crop((x, y, x+224, y+224))
        return T.Compose([T.Lambda(crop), T.ToTensor(), T.Normalize(_MEAN,_STD)])
    return [make(p) for p in ("tl","tr","bl","br")]

# ══════════════ A) TRANSFORM FIX + TTA ══════════════
print("\n===== A) EVAL TRANSFORM + TTA =====")
lg_256  = collect([base_tf(256)])                     # the old Gradio-app pipeline (buggy)
lg_236  = collect([base_tf(236)])                     # training-matched (correct)
lg_tta  = collect([base_tf(236), flip_tf(236)])       # + horizontal-flip TTA
print(f"  old app (256 crop)     acc = {acc_of(lg_256)*100:6.2f}%")
print(f"  fixed   (236 crop)     acc = {acc_of(lg_236)*100:6.2f}%")
print(f"  fixed + flip TTA       acc = {acc_of(lg_tta)*100:6.2f}%   <- use this everywhere")
best_logits = lg_tta
if MULTI_CROP:
    lg_mc = collect([base_tf(236), flip_tf(236)] + corner_tfs())
    print(f"  + 4-corner crops       acc = {acc_of(lg_mc)*100:6.2f}%   (off-center damage)")
    if acc_of(lg_mc) > acc_of(lg_tta): best_logits = lg_mc

# ══════════════ B) TEMPERATURE SCALING ══════════════
print("\n===== B) TEMPERATURE SCALING =====")
lab_t = torch.tensor(labels_np)
T_param = torch.nn.Parameter(torch.ones(1))
opt = torch.optim.LBFGS([T_param], lr=0.05, max_iter=200)
def _closure():
    opt.zero_grad()
    loss = Fn.cross_entropy(best_logits / T_param.clamp(min=0.05), lab_t)
    loss.backward(); return loss
opt.step(_closure)
TEMP = float(T_param.clamp(min=0.05).detach())
p_raw, p_cal = best_logits.softmax(1), (best_logits/TEMP).softmax(1)
print(f"  fitted T = {TEMP:.3f}")
print(f"  ECE  before = {ece_of(p_raw):.4f}   after = {ece_of(p_cal):.4f}")
print(f"  NLL  before = {Fn.cross_entropy(best_logits, lab_t):.4f}   "
      f"after = {Fn.cross_entropy(best_logits/TEMP, lab_t):.4f}")

# ══════════════ C) SPLIT CONFORMAL q-hat ══════════════
print("\n===== C) CONFORMAL PREDICTION =====")
p_true = p_cal[torch.arange(N), lab_t].numpy()
scores = 1.0 - p_true
q_level = min(1.0, np.ceil((N+1)*(1-ALPHA_CONF))/N)
QHAT = float(np.quantile(scores, q_level, method="higher"))
sets = (p_cal.numpy() >= 1-QHAT)
sets[np.arange(N), p_cal.argmax(1).numpy()] = True           # never-empty guarantee
cover = sets[np.arange(N), labels_np].mean()
print(f"  q-hat = {QHAT:.4f}  ->  empirical coverage {cover*100:.1f}% "
      f"(target {(1-ALPHA_CONF)*100:.0f}%) | avg set size {sets.sum(1).mean():.2f}")

# ══════════════ D) ABSTAIN THRESHOLD SWEEP ══════════════
print("\n===== D) ABSTAIN SWEEP (selective prediction) =====")
conf = p_cal.max(1).values.numpy(); pred = p_cal.argmax(1).numpy()
ent  = -(p_cal.numpy()*np.log(p_cal.numpy()+1e-12)).sum(1)/np.log(NUM_CLS)
print(f"  {'thr':>5} {'answered%':>10} {'selective-acc%':>15}")
ABSTAIN_CONF = None
for thr in [0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80]:
    m = conf >= thr
    sel = (pred[m]==labels_np[m]).mean() if m.any() else 0.0
    mark = ""
    if sel >= TARGET_SELECTIVE_ACC and ABSTAIN_CONF is None:
        ABSTAIN_CONF = thr; mark = "  <- chosen"
    print(f"  {thr:5.2f} {m.mean()*100:10.1f} {sel*100:15.2f}{mark}")
if ABSTAIN_CONF is None:
    ABSTAIN_CONF = 0.55
    print("  (no threshold met the target — keeping default 0.55; consider lowering TARGET_SELECTIVE_ACC)")
ABSTAIN_ENT = float(np.quantile(ent[pred==labels_np], 0.90))
print(f"  entropy threshold (90th pct of correct cases) = {ABSTAIN_ENT:.3f}")

# ══════════════ E) SAVE calibration.json ══════════════
cal = {"temperature": round(TEMP,4), "qhat": round(QHAT,4),
       "abstain_conf": round(float(ABSTAIN_CONF),3), "abstain_entropy": round(ABSTAIN_ENT,3),
       "alpha": ALPHA_CONF, "n_cal": int(N), "fitted_on": str(CAL_DIR)}
Path("calibration.json").write_text(json.dumps(cal, indent=2))
print(f"\n[SAVED] calibration.json -> {cal}\n(backend.py picks this up automatically)")

# ══════════════ F) JPEG STRESS TEST (README robustness table) ══════════════
if RUN_JPEG_STRESS:
    print("\n===== F) JPEG ROBUSTNESS (simulates Google-image compression) =====")
    print(f"  {'quality':>8} {'accuracy%':>10}")
    for q in [95, 70, 50, 30]:
        a = acc_of(collect([base_tf(236), flip_tf(236)], jpeg_q=q))
        print(f"  {q:8d} {a*100:10.2f}")
    print("  If accuracy craters at q<=50: add the JPEG augmentation below to TRAIN_TF and retrain:")
    print("    class RandomJPEG:  # insert before ToTensor()")
    print("        def __init__(self, qmin=40, qmax=95, p=0.5): self.qmin,self.qmax,self.p=qmin,qmax,p")
    print("        def __call__(self, im):")
    print("            import io, random")
    print("            if random.random()>self.p: return im")
    print("            b=io.BytesIO(); im.save(b,'JPEG',quality=random.randint(self.qmin,self.qmax))")
    print("            return Image.open(io.BytesIO(b.getvalue())).convert('RGB')")

# ══════════════ G) CLIP ZERO-SHOT GATE (optional, no training) ══════════════
if RUN_CLIP_GATE:
    print("\n===== G) CLIP GATE =====")
    import open_clip
    clip_model, _, clip_pre = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip_model = clip_model.to(device).eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    PROMPTS = ["a photo of a damaged car", "a photo of a car in good condition",
               "a photo that does not contain a car"]
    with torch.no_grad():
        tfeat = clip_model.encode_text(tok(PROMPTS).to(device))
        tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
    @torch.no_grad()
    def gate(pil):
        v = clip_model.encode_image(clip_pre(pil).unsqueeze(0).to(device))
        v = v / v.norm(dim=-1, keepdim=True)
        p = (100*v @ tfeat.T).softmax(-1)[0].cpu().numpy()
        return {"damaged": float(p[0]), "clean": float(p[1]), "not_car": float(p[2])}
    demo = next(load_pils())[0]
    print("  sample gate output:", gate(demo))
    print("  Wire into backend.diagnose(): if not_car>0.5 or clean>0.6 -> return early with review/clean verdict.")

print("\nDone. Next (free): Stanford Cars negatives as a 5th 'no_damage' class, "
      "then FDA-style spectrum swap for the lab->wild gap.")
