"""
07 - Verificarea profesorului (cameră + LiDAR + radar) pe un sample real, înainte de antrenare.

Ce face:
  1. citește sample-ul cu LiDAR ca intrare (cheia 'lidar_bev') și desenează cele 8 canale ale imaginii
     BEV LiDAR, cu centrele GT peste ele. Cercurile verzi trebuie să cadă pe puncte LiDAR; dacă nu,
     sistemul de coordonate e greșit.
  2. afișează cât ar ocupa imaginea BEV pe disc (uint8 comprimat), ca estimare pentru tot setul.
  3. încarcă checkpoint-ul CARMA în profesor și verifică că, înainte de antrenare, profesorul dă exact
     aceleași predicții ca CARMA (ramura LiDAR pornește „invizibilă”).

Rulare (din CARMA_setup, cu .venv activ):
  python explorare\\07_teacher_check.py --index 10
  python explorare\\07_teacher_check.py --index 10 --skip-model      # doar imaginea LiDAR
"""
import contextlib
import io
import os
import sys

from _setup import base_parser, CARMA_DIR, OUT_DIR, check_index, sample_title

p = base_parser("Verificarea profesorului cu LiDAR")
p.add_argument("--checkpoint", default=str(CARMA_DIR / "checkpoints" / "CARMA_map0.4922.pth"))
p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
p.add_argument("--skip-model", action="store_true")
args = p.parse_args()

# ca _setup.init, dar cu profilul profesorului (setează USE_LIDAR_INPUT=1, CARMA_MODEL=teacher etc.)
os.environ["CARMA_TRAINVAL_ROOT"] = str(args.data_root)
os.environ["CARMA_TRAINVAL_VERSION"] = str(args.version)
sys.path.insert(0, str(CARMA_DIR))
import run_train_module as rtm
with contextlib.redirect_stdout(io.StringIO()):
    rtm.apply_profile("teacher_clr")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from config import cfg
from processing import NuScenesDataset

OUT_DIR.mkdir(parents=True, exist_ok=True)
ds = NuScenesDataset(args.split)
idx = check_index(ds, args.index)
item = ds[idx]
assert "lidar_bev" in item, "lipsește 'lidar_bev': verifică modificarea din processing.py și USE_LIDAR_INPUT=1"
lb = item["lidar_bev"]
print(f"[1] {sample_title(ds, idx)}")
print(f"    lidar_bev {tuple(lb.shape)} | celule ocupate: {(lb[0] > 0).float().mean() * 100:.1f}%")

pr = cfg.data.point_cloud_range
cell = (pr[3] - pr[0]) / lb.shape[1]
gt = item["gt_center"].numpy()
names = ["densitate", "z_max", "z_min", "intensitate"] + [f"felie înălțime {i}" for i in range(lb.shape[0] - 4)]
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for ch, a in enumerate(axes.flat):
    if ch >= lb.shape[0]:
        a.axis("off"); continue
    a.imshow(lb[ch].numpy(), origin="lower", cmap="magma", vmin=0, vmax=1)
    if len(gt):
        a.scatter((gt[:, 1] - pr[1]) / cell, (gt[:, 0] - pr[0]) / cell, s=14,
                  facecolors="none", edgecolors="lime", linewidths=0.8)
    a.invert_xaxis(); a.set_title(names[ch]); a.axis("off")
fig.suptitle(f"LiDAR BEV - {sample_title(ds, idx)} - cercuri verzi = centre GT (trebuie să cadă pe puncte LiDAR)")
out_png = OUT_DIR / f"07_lidar_bev_{args.split}{idx:04d}.png"
fig.savefig(out_png, dpi=100, bbox_inches="tight")
print(f"    figura: {out_png}")

buf = io.BytesIO()
np.savez_compressed(buf, bev=(lb.numpy() * 255).round().astype(np.uint8))
print(f"[2] pe disc (uint8 comprimat): {buf.tell() / 1024:.0f} KB/sample "
      f"-> ~{buf.tell() * 34149 / 1024 ** 3:.1f} GB pentru tot trainval")

if args.skip_model:
    raise SystemExit

from model_fusion import CARMADet
from model_lidar import CARMATeacher

dev = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}


def load(model):
    ms = model.state_dict()
    ok = {k: v for k, v in state.items() if k in ms and ms[k].shape == v.shape}
    ms.update(ok)
    model.load_state_dict(ms)
    return len(ok), len(ms)


teacher, carma = CARMATeacher(), CARMADet()
nt, mt = load(teacher)
nc, mc = load(carma)
print(f"[3] checkpoint: profesor {nt}/{mt} tensori (restul = ramura LiDAR nouă) | CARMA {nc}/{mc}")
teacher.to(dev).eval()
carma.to(dev).eval()

b = {k: v.unsqueeze(0).to(dev) for k, v in item.items()
     if torch.is_tensor(v) and k in ("imgs", "cam2ego", "intrinsics", "radar", "lidar_bev")}
with torch.no_grad():
    hT, rT = teacher(b["imgs"], b["cam2ego"], b["intrinsics"], b["radar"], lidar_bev=b["lidar_bev"])
    hC, rC = carma(b["imgs"], b["cam2ego"], b["intrinsics"], b["radar"])
dh, dr = (hT - hC).abs().max().item(), (rT - rC).abs().max().item()
print(f"    diferență profesor vs CARMA înainte de antrenare: heatmap {dh:.2e}, regresie {dr:.2e}")
print("    OK: profesorul pornește exact din CARMA" if max(dh, dr) < 1e-3 else
      "    ATENȚIE: diferența ar trebui să fie ~0")
