"""
02 - Ce scoate NuScenesDataset.__getitem__ (codul ORIGINAL din processing.py).

Asta e exact dictionarul pe care il primeste modelul la antrenare/validare.
Pentru fiecare cheie: forma, tipul, min/max, cat la suta e nenul.

Rulare:  python explorare/02_dataset_item.py --index 10
         python explorare/02_dataset_item.py --split train --index 0   (include si tintele LiDAR)
"""
from _setup import base_parser, init, load_dataset, check_index, sample_title, OUT_DIR
import time
import numpy as np

EXPLAIN = {
    "imgs": "cele 6 imagini normalizate (camera, RGB, H, W)       -> INTRARE",
    "intrinsics": "matricea K scalata la 320x896, per camera          -> INTRARE",
    "cam2ego": "camera -> cadrul ego (4x4), per camera              -> INTRARE",
    "radar": "puncte radar x 13 feature-uri, restul zero-padding  -> INTRARE",
    "heatmaps": "tinta: gaussiene pe centrele obiectelor, per clasa",
    "reg_targets": "tinta: dx,dy,z,w,l,h,sin,cos,vx,vy in jurul centrelor",
    "reg_masks": "unde se aplica loss-ul de regresie (ponderi 0..1)",
    "lidar_bev_occ": "tinta aux (doar train): unde are LiDAR puncte, in BEV",
    "lidar_focus_occ": "tinta aux (doar train): LiDAR doar pe obiecte",
    "camera_2d_heatmaps": "tinta aux (doar train): centre de obiecte in imagine",
    "camera_2d_box_targets": "tinta aux (doar train): cutii 2D in imagine",
    "camera_2d_box_masks": "tinta aux (doar train): unde se aplica cutiile 2D",
    "camera_2d_instance_masks": "tinta aux (doar train): masca obiectelor in imagine",
    "lidar_depth_targets": "tinta aux (doar train): bin-ul de adancime din LiDAR (-1 = fara tinta)",
    "gt_class_idx": "doar val: clasa fiecarui obiect GT (pt. metrici)",
    "gt_center": "doar val: centrul fiecarui obiect GT in ego (pt. metrici)",
}


def main():
    args = base_parser(__doc__).parse_args()
    cfg = init(args)
    ds = load_dataset(args.split)
    i = check_index(ds, args.index)
    print(f"\n{sample_title(ds, i)}")

    t = time.time()
    item = ds[i]
    print(f"__getitem__ a durat {1000 * (time.time() - t):.0f} ms\n")

    print(f"{'cheie':<26}{'forma':<22}{'dtype':<9}{'min':>9}{'max':>9}{'nenul%':>8}   ce e")
    for k, v in item.items():
        a = v.float().numpy() if hasattr(v, "numpy") else np.asarray(v)
        mn, mx = (a.min(), a.max()) if a.size else (0, 0)
        nz = 100 * (a != 0).mean() if a.size else 0
        print(f"{k:<26}{str(tuple(v.shape)):<22}{str(v.dtype).replace('torch.', ''):<9}"
              f"{mn:9.2f}{mx:9.2f}{nz:8.2f}   {EXPLAIN.get(k, '')}")

    radar = item["radar"].numpy()
    n_valid = int((np.abs(radar).sum(1) > 1e-5).sum())
    total = sum(v.numel() for k, v in item.items() if k in ("imgs", "intrinsics", "cam2ego", "radar"))
    print(f"\nRadar: {n_valid} puncte reale din {radar.shape[0]} randuri.")
    print(f"Intrarea modelului la inferenta = imgs + intrinsics + cam2ego + radar = {total:,} numere "
          f"(~{total * 4 / 1e6:.1f} MB float32).")

    hm = item["heatmaps"].numpy()
    from processing import CLASS_NAMES
    print("\nVarfuri in heatmap (=1.0 la centrul fiecarui obiect), pe clase:")
    for c, name in enumerate(CLASS_NAMES):
        peaks = int((hm[c] > 0.999).sum())
        if peaks:
            print(f"  {name:<22}{peaks}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
        ax[0].imshow(hm.max(0)[::-1, ::-1], cmap="magma")
        ax[0].set_title("heatmaps.max(clase): tinta pe gridul 192x192")
        valid = radar[np.abs(radar).sum(1) > 1e-5]
        ax[1].scatter(-valid[:, 1], valid[:, 0], s=6, c=valid[:, 11], cmap="viridis")
        ax[1].set_xlim(-51.2, 51.2); ax[1].set_ylim(-51.2, 51.2); ax[1].set_aspect("equal")
        ax[1].set_title("radar (culoare = rcs_n), fata = sus")
        for a_ in ax:
            a_.set_xticks([]); a_.set_yticks([])
        fig.suptitle(sample_title(ds, i))
        out = OUT_DIR / f"02_item_{args.split}_{i}.png"
        fig.savefig(out, dpi=110, bbox_inches="tight")
        print(f"\nImagine salvata: {out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
