import tempfile
import numpy as np, torch, torch.nn as nn, timm, onnx, onnxruntime as ort
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import backend as b          # unga app pipeline (comparison-ku)

N, D0 = 224, 60
T = float(b.CAL["temperature"])
ALPHA = float(b.fde.alpha.detach().clamp(0, 1))

def lowpass_matrix():        # FFT-ku badhila matrix (same maths)
    k = np.arange(N) - N // 2
    g = np.exp(-(k ** 2) / (2 * D0 ** 2))
    d = np.subtract.outer(np.arange(N), np.arange(N))
    return torch.tensor((np.cos(2*np.pi*d[..., None]*k/N) * g).sum(-1) / N, dtype=torch.float32)

class Web(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.norm = getattr(net, "norm_head", nn.Identity())
        self.register_buffer("L", lowpass_matrix())

    def fde(self, x):
        gray = 0.2989*x[:, 0:1] + 0.5870*x[:, 1:2] + 0.1140*x[:, 2:3]
        I = torch.abs(gray - torch.matmul(torch.matmul(self.L, gray), self.L))
        mn, mx = I.amin((1, 2, 3), keepdim=True), I.amax((1, 2, 3), keepdim=True)
        enh = (I - mn) / torch.clamp(mx - mn, min=0.1)
        return torch.clamp((1 - ALPHA)*x + ALPHA*enh.repeat(1, 3, 1, 1), 0.0, 1.0)

    def forward(self, x):
        f = self.fde(torch.cat([x, torch.flip(x, [3])], 0))     # normal + flip
        A = self.net.forward_features(f)
        z = self.norm(self.net.conv_head(A.mean((2, 3), keepdim=True)))
        logits = self.net.classifier(self.net.flatten(self.net.act2(z.clone())))
        probs = torch.softmax(logits / T, dim=1).mean(0)
        # Grad-CAM (browser-la gradient illa, so formula-a ezhudhirukken)
        z0 = z[0, :, 0, 0]
        slope = torch.where(z0 < -3, torch.zeros_like(z0),
                torch.where(z0 > 3, torch.ones_like(z0), (2*z0 + 3) / 6))
        grad = (self.net.classifier.weight * slope) @ self.net.conv_head.weight[:, :, 0, 0]
        cam = torch.relu(grad @ A[0].flatten(1)).view(4, A.shape[2], A.shape[3])
        return probs, f[0], cam

net = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=4)
net.load_state_dict(torch.load(b.HOLDOUT_DIR / "best_model.pth", map_location="cpu"))
web = Web(net).eval()

with tempfile.TemporaryDirectory() as tmp:
    torch.onnx.export(web, (torch.randn(1, 3, N, N),), f"{tmp}/m.onnx",
                      input_names=["image"], output_names=["probs", "fde", "cam"])
    onnx.save_model(onnx.load(f"{tmp}/m.onnx"), "aegis.onnx", save_as_external_data=False)

# ---- CHECK: web model == app model? ----
sess = ort.InferenceSession("aegis.onnx", providers=["CPUExecutionProvider"])
files = [p for c in b.CLASSES for p in sorted(Path("../val", c).iterdir())[:5]]
worst_p = worst_c = 0.0
for path in files:
    x = b.TF(Image.open(path).convert("RGB")).unsqueeze(0)
    probs, _, cam = sess.run(None, {"image": x.numpy()})
    xd = x.to(b.device)
    with torch.no_grad():
        ref = sum(torch.softmax((b.m_hold(b.fde(v)) + b.m_cv(b.fde(v))) / 2 / T, 1)[0]
                  for v in (xd, torch.flip(xd, [3]))) / 2
    idx = int(ref.argmax())
    ref_cam = b.cam_hold.cam(b.m_hold(b.fde(xd)), idx)
    c = F.interpolate(torch.tensor(cam[idx])[None, None], size=(N, N),
                      mode="bilinear", align_corners=False)[0, 0]
    c = (c - c.min()) / (c.max() - c.min() + 1e-8)
    worst_p = max(worst_p, float(np.abs(probs - ref.cpu().numpy()).max()))
    worst_c = max(worst_c, float(np.abs(c.numpy() - ref_cam).mean()))

print(f"Images checked : {len(files)}")
print(f"Max prob diff  : {worst_p:.6f}")
print(f"Grad-CAM diff  : {worst_c:.6f}")
print(f"File size      : {Path('aegis.onnx').stat().st_size/1e6:.1f} MB")
print("PASS ✅" if worst_p < 0.001 and worst_c < 0.01 else "FAIL ❌")