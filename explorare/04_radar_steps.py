"""
04 - Radarul, pas cu pas: .pcd (18 campuri) -> filtre -> cadrul ego -> 13 feature-uri -> (3000, 13).

Refacem NuScenesDataset._load_radar si comparam cu tensorul produs de codul original.
Cu --sweeps N vezi ce s-ar intampla daca profilul ar folosi N sweep-uri.

Rulare:  python explorare/04_radar_steps.py --index 10
         python explorare/04_radar_steps.py --index 10 --sweeps 6
"""
from _setup import base_parser, init, load_dataset, check_index, sample_title, OUT_DIR, RADAR_NAMES, RADAR_FEATURES
import os
import numpy as np
from nuscenes.utils.data_classes import RadarPointCloud, Box
from pyquaternion import Quaternion

np.set_printoptions(suppress=True, precision=2, linewidth=150)
PCD_FIELDS = ["x", "y", "z", "dyn_prop", "id", "rcs", "vx", "vy", "vx_comp", "vy_comp",
              "is_quality_valid", "ambig_state", "x_rms", "y_rms", "invalid_state", "pdh0", "vx_rms", "vy_rms"]


def features_13(ds, cfg, sample, n_sweeps, align):
    """Copie fidela a logicii din NuScenesDataset._load_radar (fara subesantionarea la >3000 puncte)."""
    pr = np.asarray(ds.pc_range, np.float32)
    max_xy = float(np.linalg.norm([pr[3] - pr[0], pr[4] - pr[1]]) * 0.5)
    max_time = max(1e-6, n_sweeps * 0.08)
    out, per_radar = [], {}
    for radar in RADAR_NAMES:
        pc, times = RadarPointCloud.from_file_multisweep(ds.nusc, sample, radar, radar,
                                                         nsweeps=n_sweeps, min_distance=1.0)
        P = pc.points.T
        pts6 = P[:, [0, 1, 2, 5, 8, 9]].astype(np.float32)          # x y z rcs vx_comp vy_comp
        t = np.asarray(times, np.float32).reshape(-1)
        T = ds._sensor_to_refego_transform(sample, radar)
        rot, tr = T[:3, :3], T[:3, 3]
        pts6[:, :3] = pts6[:, :3] @ rot.T + tr                        # pozitie: senzor -> ego
        pts6[:, 4:6] = (np.c_[pts6[:, 4:6], np.zeros(len(pts6))] @ rot.T)[:, :2]   # viteza: doar rotatie
        if align:
            shift = pts6[:, 4:6] * (cfg.data.radar_temp_align_sign * t[:, None])
            norm = np.linalg.norm(shift, axis=1, keepdims=True)
            shift *= np.minimum(1.0, cfg.data.radar_temp_align_max_shift / np.maximum(norm, 1e-6))
            pts6[:, :2] += shift
        m = ((pts6[:, 0] > pr[0]) & (pts6[:, 0] < pr[3]) & (pts6[:, 1] > pr[1]) & (pts6[:, 1] < pr[4])
             & (pts6[:, 2] > pr[2]) & (pts6[:, 2] < pr[5]))
        per_radar[radar] = (len(P), int(m.sum()))
        pts6, t = pts6[m], t[m]
        dist = np.hypot(pts6[:, 0], pts6[:, 1]); speed = np.hypot(pts6[:, 4], pts6[:, 5])
        out.append(np.c_[pts6,
                         np.clip(dist / max_xy, 0, 1), np.clip(speed / 30, 0, 1),
                         np.clip(np.abs(t) / max_time, 0, 1),
                         np.clip(pts6[:, 4] / 30, -1, 1), np.clip(pts6[:, 5] / 30, -1, 1),
                         1 / (1 + np.exp(-np.clip(pts6[:, 3], -50, 50) / 10)),
                         np.clip((pts6[:, 2] - pr[2]) / (pr[5] - pr[2]), 0, 1)].astype(np.float32))
    return np.concatenate(out), per_radar


def main():
    p = base_parser(__doc__)
    p.add_argument("--sweeps", type=int, default=None, help="implicit: valoarea din profil (1)")
    p.add_argument("--no-align", action="store_true", help="dezactiveaza alinierea temporala v*dt")
    args = p.parse_args()
    cfg = init(args)
    ds = load_dataset(args.split)
    i = check_index(ds, args.index)
    s, nusc = ds.samples[i], ds.nusc
    n_sweeps = args.sweeps or cfg.data.num_radar_sweeps
    align = bool(cfg.data.radar_temporal_alignment) and not args.no_align
    print(f"\n{sample_title(ds, i)} | sweeps={n_sweeps} | aliniere temporala={align}\n")

    # 1. Fisierul brut
    sd = nusc.get("sample_data", s["data"]["RADAR_FRONT"])
    path = os.path.join(nusc.dataroot, sd["filename"])
    header = open(path, "rb").read(800).split(b"DATA")[0].decode(errors="ignore")
    print("1. Antetul fisierului .pcd (RADAR_FRONT):\n   " + "\n   ".join(header.strip().splitlines()[1:4]))
    RadarPointCloud.disable_filters()
    raw = RadarPointCloud.from_file(path).points
    RadarPointCloud.default_filters()
    filt = RadarPointCloud.from_file(path).points
    print(f"\n2. Filtrele devkit-ului: {raw.shape[1]} puncte in fisier -> {filt.shape[1]} raman "
          f"(invalid_state==0, ambig_state==3)")
    print("   primul punct brut:", {k: round(float(v), 2) for k, v in zip(PCD_FIELDS, filt[:, 0])})

    # 3-6. Transformari si feature-uri
    feats, per_radar = features_13(ds, cfg, s, n_sweeps, align)
    print(f"\n3-5. Pe radar (dupa filtre devkit -> dupa taierea la zona BEV):")
    for r, (a, b) in per_radar.items():
        T = ds._sensor_to_refego_transform(s, r)
        yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        print(f"   {r:<18} {a:4d} -> {b:4d}   montat la ({T[0, 3]:5.2f}, {T[1, 3]:5.2f}) m, priveste la {yaw:6.1f} grade")
    print(f"   total: {len(feats)} puncte")

    print(f"\n6. Primele 5 puncte cu cele 13 feature-uri:\n   " + " ".join(f"{n:>7}" for n in RADAR_FEATURES))
    for row in feats[:5]:
        print("   " + " ".join(f"{v:7.2f}" for v in row))
    print(f"   time_n are valorile unice: {np.unique(feats[:, 8].round(2))}")

    # Comparatie cu codul original
    item = ds[i]
    orig = item["radar"].numpy()
    n_orig = int((np.abs(orig).sum(1) > 1e-5).sum())
    print(f"\n7. Padding: tensor final {tuple(orig.shape)}, {n_orig} randuri reale + {orig.shape[0] - n_orig} randuri zero")
    if n_sweeps == cfg.data.num_radar_sweeps and len(feats) <= orig.shape[0]:
        diff = np.abs(orig[:len(feats)] - feats).max()
        print(f"   Comparatie cu NuScenesDataset._load_radar: diferenta maxima = {diff:.2e}")
    else:
        print(f"   (comparatia directa se face doar cu --sweeps {cfg.data.num_radar_sweeps}, ca in profil)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8))
        sc = ax.scatter(-feats[:, 1], feats[:, 0], s=8 + 30 * feats[:, 11], c=feats[:, 8] if n_sweeps > 1 else feats[:, 7],
                        cmap="viridis_r" if n_sweeps > 1 else "plasma")
        fig.colorbar(sc, ax=ax, shrink=0.7, label="time_n (vechime)" if n_sweeps > 1 else "speed_n")
        moving = feats[:, 7] > 1 / 30
        ax.quiver(-feats[moving, 1], feats[moving, 0], -feats[moving, 5], feats[moving, 4],
                  angles="xy", scale_units="xy", scale=0.5, width=0.003, color="k")
        ref = nusc.get("ego_pose", nusc.get("sample_data", s["data"][ds._reference_sensor_name(s)])["ego_pose_token"])
        for tok in s["anns"]:
            a = nusc.get("sample_annotation", tok)
            b = Box(a["translation"], a["size"], Quaternion(a["rotation"]))
            b.translate(-np.array(ref["translation"])); b.rotate(Quaternion(ref["rotation"]).inverse)
            if np.abs(b.center[:2]).max() > 51.2:
                continue
            c = b.bottom_corners()[:2]
            ax.plot(np.r_[-c[1], -c[1][0]], np.r_[c[0], c[0][0]],
                    color="#D4537E" if "pedestrian" in a["category_name"] else "0.5", lw=0.8)
        ax.add_patch(plt.Rectangle((-0.95, -1.0), 1.9, 4.6, color="k"))
        ax.set_xlim(-52, 52); ax.set_ylim(-52, 52); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("y [m] (stanga <- -> dreapta)"); ax.set_ylabel("x [m] (spate <- -> fata)")
        ax.set_title(f"{sample_title(ds, i)}\n{len(feats)} puncte radar, {n_sweeps} sweep(uri); "
                     f"marime = RCS, sageata = viteza, contur = GT (roz = pietoni)", fontsize=9)
        out = OUT_DIR / f"04_radar_{args.split}_{i}_sw{n_sweeps}{'' if align else '_noalign'}.png"
        fig.savefig(out, dpi=110, bbox_inches="tight")
        print(f"\nImagine salvata: {out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
