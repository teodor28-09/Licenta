"""
03 - O camera, pas cu pas: JPEG -> resize -> /255 -> normalizare -> CHW.

Refacem de mana ce face NuScenesDataset._load_cameras si comparam cu tensorul
produs de codul original (trebuie sa iasa diferenta ~0).
La final proiectam punctele radar in imagine (ideea din spatele "radar depth hint").

Rulare:  python explorare/03_camera_steps.py --index 10 --cam CAM_FRONT --pixel 160 448
"""
from _setup import base_parser, init, load_dataset, check_index, sample_title, OUT_DIR
import os
import numpy as np
from PIL import Image

np.set_printoptions(suppress=True, precision=3)


def main():
    p = base_parser(__doc__)
    p.add_argument("--cam", default="CAM_FRONT")
    p.add_argument("--pixel", type=int, nargs=2, default=[160, 448], metavar=("RAND", "COLOANA"),
                   help="pixelul urmarit, in imaginea de 320x896")
    args = p.parse_args()
    cfg = init(args)
    ds = load_dataset(args.split)
    i = check_index(ds, args.index)
    nusc, s = ds.nusc, ds.samples[i]
    H, W = cfg.data.img_size
    cam_idx = cfg.data.camera_names.index(args.cam)
    r, c = args.pixel
    print(f"\n{sample_title(ds, i)} | {args.cam} (index {cam_idx} in tensor)\n")

    # 1. JPEG-ul original
    sd = nusc.get("sample_data", s["data"][args.cam])
    path = os.path.join(nusc.dataroot, sd["filename"])
    img = Image.open(path).convert("RGB")
    print(f"1. JPEG: {sd['filename']}\n   {img.size[0]}x{img.size[1]} pixeli, fiecare cu 3 valori 0..255 (uint8)")

    # 2. resize (exact ca in processing.py: PIL, (W, H))
    small = img.resize((W, H))
    a = np.array(small)
    print(f"2. resize la {W}x{H}: array {a.shape} = (randuri, coloane, culoare)")
    print(f"   pixelul [{r},{c}] RGB = {a[r, c]}")

    # 3. /255
    f = a.astype(np.float32) / 255.0
    print(f"3. /255  -> {f[r, c]}")

    # 4. normalizare ImageNet
    mean, std = np.array(cfg.data.img_mean, np.float32), np.array(cfg.data.img_std, np.float32)
    n = (f - mean) / std
    print(f"4. (x - {mean}) / {std}  -> {n[r, c]}")
    print(f"   pe toata imaginea: min {n.min():.2f}, max {n.max():.2f}, medie {n.mean():.2f}")

    # 5. HWC -> CHW
    chw = n.transpose(2, 0, 1)
    print(f"5. transpose(2,0,1): {n.shape} -> {chw.shape} = (culoare, randuri, coloane)")

    # Comparatie cu codul original
    item = ds[i]
    orig = item["imgs"][cam_idx].numpy()
    print(f"\n   Comparatie cu NuScenesDataset: item['imgs'][{cam_idx}] are forma {orig.shape}, "
          f"diferenta maxima = {np.abs(orig - chw).max():.2e}")
    print(f"   item['imgs'][{cam_idx}, :, {r}, {c}] = {orig[:, r, c]}")

    # K: original vs scalat
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    K0 = np.array(cs["camera_intrinsic"], np.float32)
    K = item["intrinsics"][cam_idx].numpy()
    print(f"\nK original (1600x900):\n{K0}\nK scalat ({W}x{H}) din item['intrinsics']:\n{K}")
    print(f"   rand 0 inmultit cu {W}/{sd['width']} = {W / sd['width']:.3f}, rand 1 cu {H}/{sd['height']} = {H / sd['height']:.3f}")
    E = item["cam2ego"][cam_idx].numpy()
    print(f"cam2ego (camera -> ego RADAR_FRONT):\n{E}")
    print(f"   translatia {E[:3, 3]} difera putin de calibrated_sensor {np.round(cs['translation'], 3)}:\n"
          f"   referinta e masina in momentul RADAR_FRONT, iar intre timp masina s-a mai miscat (vezi 01_json_chain.py)")

    # Bonus: radar proiectat in imagine (ce face _build_radar_depth_hint)
    radar = item["radar"].numpy()
    pts = radar[np.abs(radar[:, :3]).sum(1) > 1e-5, :3]
    pts_h = np.c_[pts, np.ones(len(pts))]
    cam = (np.linalg.inv(E) @ pts_h.T).T[:, :3]          # ego -> camera
    front = cam[:, 2] > 0.5                                # doar ce e in fata camerei
    uvw = (K @ cam[front].T).T
    u, v, depth = uvw[:, 0] / uvw[:, 2], uvw[:, 1] / uvw[:, 2], cam[front, 2]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    print(f"\nRadar proiectat in {args.cam}: {inside.sum()} din {len(pts)} puncte cad in imagine "
          f"(adancimi {depth[inside].min():.1f}..{depth[inside].max():.1f} m)" if inside.any()
          else f"\nNiciun punct radar nu cade in {args.cam}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(16, 7))
        ax[0, 0].imshow(img); ax[0, 0].set_title(f"1. original {img.size[0]}x{img.size[1]}")
        ax[0, 1].imshow(small); ax[0, 1].plot(c, r, "c+", ms=14, mew=2)
        ax[0, 1].set_title(f"2. resize {W}x{H}, pixelul [{r},{c}]")
        ax[0, 2].imshow(small)
        if inside.any():
            sc = ax[0, 2].scatter(u[inside], v[inside], c=depth[inside], cmap="turbo", s=18, vmin=0, vmax=50)
            fig.colorbar(sc, ax=ax[0, 2], label="adancime [m]", shrink=0.8)
        ax[0, 2].set_title("radar proiectat (= ideea de depth hint)")
        for k, name in enumerate(["R", "G", "B"]):
            im = ax[1, k].imshow(orig[k], cmap="coolwarm", vmin=-2.2, vmax=2.7)
            ax[1, k].set_title(f"canalul {name} din tensor (normalizat)")
        fig.colorbar(im, ax=ax[1, :], shrink=0.8)
        for a_ in ax.flat:
            a_.set_xticks([]); a_.set_yticks([])
        fig.suptitle(f"{sample_title(ds, i)} | {args.cam}")
        out = OUT_DIR / f"03_camera_{args.cam}_{args.split}_{i}.png"
        fig.savefig(out, dpi=100, bbox_inches="tight")
        print(f"\nImagine salvata: {out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
