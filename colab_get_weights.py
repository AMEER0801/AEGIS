"""
AEGIS — Colab weight fetcher (run this INSIDE Google Colab, CPU runtime is fine)

WHAT IT DOES
  1. Mounts your Drive
  2. Auto-searches for the 3 weight files backend.py needs
  3. VERIFIES them (fde_state_dict present? learned alpha value? 4-class head?)
  4. Packs them in the EXACT folder structure and downloads ONE zip:
         aegis_weights.zip
            └── weights/
                ├── Holdout/best_model.pth
                ├── Holdout/latest_checkpoint.pth
                └── CV_5Fold/fold_3/best_model.pth

HOW TO USE
  - Paste this whole file into one Colab cell (or upload it and run: %run colab_get_weights.py)
  - Edit ONE line: PROJECT_DIR (narrower = faster search)
  - Run. When aegis_weights.zip downloads, extract it INSIDE your local aegis/ folder
    so that aegis/weights/Holdout/... exists. (If Windows Extract-All creates an
    aegis_weights/ wrapper folder, just move the inner `weights` folder into aegis/.)
"""

# ═══════════════ EDIT THIS ONE LINE ═══════════════
PROJECT_DIR = "/content/drive/MyDrive"     # narrow it, e.g. "/content/drive/MyDrive/CarDD_Project"
# ══════════════════════════════════════════════════

import os, shutil, zipfile
from google.colab import drive, files

drive.mount("/content/drive")
assert os.path.isdir(PROJECT_DIR), f"PROJECT_DIR not found: {PROJECT_DIR}"

TARGETS = {  # zip-relative destination  ->  path suffixes to match on Drive
    "weights/Holdout/best_model.pth":         ["Holdout/best_model.pth"],
    "weights/Holdout/latest_checkpoint.pth":  ["Holdout/latest_checkpoint.pth"],
    "weights/CV_5Fold/fold_3/best_model.pth": ["CV_5Fold/fold_3/best_model.pth",
                                               "fold_3/best_model.pth"],
}

print(f"\n[SEARCH] walking {PROJECT_DIR} … (narrow PROJECT_DIR if this is slow)")
found = {k: None for k in TARGETS}
for root, dirs, fnames in os.walk(PROJECT_DIR):
    dirs[:] = [d for d in dirs if d not in (".Trash", ".ipynb_checkpoints")]
    for fn in fnames:
        full = os.path.join(root, fn)
        for key, sufs in TARGETS.items():
            if found[key] is None and any(full.endswith(s) for s in sufs):
                found[key] = full
                print(f"[FOUND ] {key}\n         <- {full}")
    if all(found.values()):
        break

missing = [k for k, v in found.items() if v is None]
if missing:
    print("\n[HELP] Could not find:", *missing, sep="\n   - ")
    print("\nAll .pth files under PROJECT_DIR (first 40) — spot your files & fix names/paths:")
    n = 0
    for root, dirs, fnames in os.walk(PROJECT_DIR):
        for fn in fnames:
            if fn.endswith(".pth"):
                print("   ", os.path.join(root, fn)); n += 1
                if n >= 40: break
        if n >= 40: break
    raise SystemExit("Fix PROJECT_DIR (point it at your CarDD project folder) and re-run.")

# ─────────────── VERIFY before packing ───────────────
print("\n[VERIFY]")
import torch
ck = torch.load(found["weights/Holdout/latest_checkpoint.pth"], map_location="cpu")
if isinstance(ck, dict) and "fde_state_dict" in ck:
    try:
        alpha = float(ck["fde_state_dict"]["alpha"].flatten()[0])
        print(f"  fde_state_dict OK  ->  learned FDE alpha = {alpha:.4f}")
    except Exception:
        print("  fde_state_dict present (alpha key layout differs — backend handles it)")
else:
    print("  NOTE: no fde_state_dict in checkpoint — backend will use default alpha=0.10 (still works)")

for key in ("weights/Holdout/best_model.pth", "weights/CV_5Fold/fold_3/best_model.pth"):
    try:
        sd = torch.load(found[key], map_location="cpu")
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        head = [v.shape[0] for k, v in sd.items() if k.endswith("classifier.weight")]
        print(f"  {key.split('/')[-2]}/best_model.pth: "
              f"{'4-class head OK' if head and head[0] == 4 else f'head={head} (expected [4]) — check file!'}")
    except Exception as e:
        print(f"  {key}: could not inspect ({e}) — packing anyway")

# ─────────────── PACK + DOWNLOAD ───────────────
stage = "/content/aegis_weights"
shutil.rmtree(stage, ignore_errors=True)
total = 0
for rel, src in found.items():
    dst = os.path.join(stage, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    mb = os.path.getsize(src) / 1e6; total += mb
    print(f"[PACK  ] {rel}  ({mb:.1f} MB)")

zpath = "/content/aegis_weights.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fns in os.walk(stage):
        for fn in fns:
            full = os.path.join(root, fn)
            z.write(full, os.path.relpath(full, stage))
print(f"\n[DONE] aegis_weights.zip ready ({total:.1f} MB) — downloading…")
print("Extract INSIDE your local aegis/ folder -> aegis/weights/Holdout/... should exist.")
files.download(zpath)
