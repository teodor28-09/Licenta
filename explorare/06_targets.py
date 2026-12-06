"""
06 - Tintele: cum devine o adnotare 3D -> heatmap + 10 numere de regresie, si inapoi.

1. ia un obiect din sample_annotation.json si il muta in cadrul ego
2. arata celula lui, gaussiana din heatmap si cele 10 numere din reg_targets
3. decodeaza tintele inapoi in cutii cu functia ORIGINALA visualize.gt_boxes_from_targets
   si verifica ca iese acelasi obiect (asta face si decodorul la predictii)

Rulare:  python explorare/06_targets.py --index 10 --object car
"""
from _setup import base_parser, init, load_dataset, check_index, sample_title, OUT_DIR
import numpy as np
from pyquaternion import Quaternion

np.set_printoptions(suppress=True, precision=3)
REG_NAMES = ["dx", "dy", "z_jos", "log(w/prior)", "log(l/prior)", "log(h/prior)", "sin(yaw)", "cos(yaw)", "vx", "vy"]


def main():
    p = base_parser(__doc__)
    p.add_argument("--object", default="car", help="clasa obiectului urmarit (car, pedestrian, truck, ...)")
    args = p.parse_args()
    cfg = init(args)
    ds = load_dataset(args.split)
    i = check_index(ds, args.index)
    s, nusc = ds.samples[i], ds.nusc
    from processing import _category_to_class, CLASS_NAMES, _class_size_prior_np
    from visualize import gt_boxes_from_targets
    print(f"\n{sample_title(ds, i)}\n")

    item = ds[i]
    hm, reg, mask = item["heatmaps"].numpy(), item["reg_targets"].numpy(), item["reg_masks"].numpy()[0]

    ref_sd = nusc.get("sample_data", s["data"][ds._reference_sensor_name(s)])
    pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
    q = Quaternion(pose["rotation"]); e_rot = q.rotation_matrix; e_tr = np.array(pose["translation"])
    pr, H, W = ds.pc_range, ds.bev_h, ds.bev_w

    # Gasim cel mai apropiat obiect din clasa ceruta
    best = None
    for tok in s["anns"]:
        a = nusc.get("sample_annotation", tok)
        c = _category_to_class(a["category_name"])
        if c is None or CLASS_NAMES[c] != args.object:
            continue
        ce = e_rot.T @ (np.array(a["translation"]) - e_tr)
        if np.abs(ce[:2]).max() < 51.2 and (best is None or np.hypot(*ce[:2]) < np.hypot(*best[2][:2])):
            best = (a, c, ce)
    if best is None:
        raise SystemExit(f"Niciun '{args.object}' in zona BEV pentru acest sample. Clase: {CLASS_NAMES}")
    a, c, ce = best

    yaw = (q.inverse * Quaternion(a["rotation"])).yaw_pitch_roll[0]
    gx = (ce[0] - pr[0]) / (pr[3] - pr[0]) * H
    gy = (ce[1] - pr[1]) / (pr[4] - pr[1]) * W
    row, col = int(gx), int(gy)
    print(f"1. Adnotarea: {a['category_name']} -> clasa {c} '{CLASS_NAMES[c]}'")
    print(f"   centru global {np.round(a['translation'], 2)} -> in ego {ce}  (la {np.hypot(*ce[:2]):.1f} m de masina)")
    print(f"   size w,l,h = {np.round(a['size'], 2)}, yaw in ego = {np.degrees(yaw):.1f} grade")
    print(f"\n2. Pe grid: pozitie continua ({gx:.2f}, {gy:.2f}) -> celula [{row}, {col}], restul ({gx - row:.3f}, {gy - col:.3f}) = dx, dy")

    win = hm[c, row - 3:row + 4, col - 3:col + 4]
    print(f"   heatmaps[{c}] in jurul celulei (7x7), varful = 1 in centru:\n{np.round(win, 2)}")
    print(f"   reg_masks in jurul celulei (1 = centru, mai mic pe marginea discului):\n{mask[row - 2:row + 3, col - 2:col + 3]}")

    r = reg[:, row, col]
    prior = _class_size_prior_np(c)
    print(f"\n3. reg_targets[:, {row}, {col}] (cele 10 numere de regresie):")
    for name, v in zip(REG_NAMES, r):
        print(f"   {name:<14}{v:8.3f}")
    print(f"   prior-ul de marime pentru '{CLASS_NAMES[c]}' = {prior}; exp(log(w/prior))*prior = {np.exp(r[3:6]) * prior}")

    boxes = gt_boxes_from_targets(item["heatmaps"], item["reg_targets"], item["reg_masks"])
    dec = min(boxes, key=lambda b: np.hypot(b["center"][0] - ce[0], b["center"][1] - ce[1]))
    print(f"\n4. Decodare inapoi cu visualize.gt_boxes_from_targets ({len(boxes)} cutii in sample):")
    print(f"   clasa {dec['class']}, centru {np.round(dec['center'], 3)}, size {np.round(dec['size'], 3)}, "
          f"yaw {np.degrees(dec['yaw']):.1f} grade, viteza {np.round(dec['velocity'], 2)}")
    print(f"   eroare centru fata de adnotare: {np.hypot(dec['center'][0] - ce[0], dec['center'][1] - ce[1]):.4f} m")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.6))
        ax[0].imshow(hm.max(0)[::-1, ::-1], cmap="magma"); ax[0].set_title("heatmaps (max pe 10 clase), fata = sus")
        z0, z1 = max(row - 10, 0), max(col - 10, 0)
        ax[1].imshow(hm[c, z0:row + 11, z1:col + 11], cmap="magma")
        ax[1].plot(gy - z1 - 0.5, gx - z0 - 0.5, "c+", ms=16, mew=2)
        ax[1].set_title(f"zoom pe '{args.object}': gaussiana + centrul exact (+)")
        ax[2].imshow(mask[z0:row + 11, z1:col + 11], cmap="viridis")
        ax[2].set_title("reg_masks: unde se invata cele 10 numere")
        for a_ in ax:
            a_.set_xticks([]); a_.set_yticks([])
        fig.suptitle(sample_title(ds, i))
        out = OUT_DIR / f"06_targets_{args.split}_{i}_{args.object}.png"
        fig.savefig(out, dpi=100, bbox_inches="tight")
        print(f"\nImagine salvata: {out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
