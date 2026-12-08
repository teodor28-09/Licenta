"""
08 - Feliile de înălțime pe un nor LiDAR REAL, trecut prin pipeline-ul nostru.

Este varianta reală a imaginii simulate cu feliile: ia un sample nuScenes, citește norul LiDAR cu
load_lidar_points_ref (aceeași funcție ca la antrenare) și ia imaginea 'lidar_bev' direct din
NuScenesDataset (exact ce primește profesorul). Peste ele desenează cutiile GT.

Ce produce (în explorare/output):
  08_lidar_slices_<split><idx>.png
    rândul 1: vedere laterală pe un culoar în fața/spatele mașinii (puncte colorate după felie)
              + vedere de sus cu toate punctele
    rândul 2: cele 4 felii + densitatea, luate din item['lidar_bev'] (ieșirea pipeline-ului),
              cu conturul cutiilor GT
    rândul 3: zoom pe câteva obiecte (implicit pietoni): profilul lor în înălțime, colorat pe felii
  În consolă:
    - verificarea că item['lidar_bev'] == rasterize_lidar_bev(puncte) (pipeline-ul e consecvent)
    - pentru fiecare clasă: în ce procent din obiecte e aprinsă fiecare felie în interiorul cutiei
      (asta arată dacă feliile chiar separă pietonii de mașini, borduri, stâlpi etc.)

Rulare (din rădăcina repo-ului, cu venv activ):
  python explorare/08_lidar_slices_real.py --index 10
  python explorare/08_lidar_slices_real.py --index 10 --sweeps 5     # 5 cadre adunate + comparație cu 1
  python explorare/08_lidar_slices_real.py --index 60 --zoom-class car --thin
"""
import contextlib
import io
import os
import sys

import numpy as np

SLICE_COLORS = ["#888780", "#1D9E75", "#534AB7", "#D85A30", "#BA7517", "#185FA5"]
CLASS_COLORS = {"pedestrian": "#E24B4A", "car": "#185FA5", "truck": "#0F6E56", "bus": "#0F6E56",
                "trailer": "#0F6E56", "construction_vehicle": "#0F6E56", "bicycle": "#BA7517",
                "motorcycle": "#BA7517", "barrier": "#5F5E5A", "traffic_cone": "#D4537E"}


def short_class(category_name):
    """'human.pedestrian.adult' -> 'pedestrian', 'vehicle.car' -> 'car' etc. (clasele de detecție nuScenes)."""
    c = category_name
    if c.startswith("human.pedestrian"):
        return "pedestrian"
    for key, name in (("vehicle.car", "car"), ("vehicle.truck", "truck"), ("vehicle.bus", "bus"),
                      ("vehicle.trailer", "trailer"), ("vehicle.construction", "construction_vehicle"),
                      ("vehicle.bicycle", "bicycle"), ("vehicle.motorcycle", "motorcycle"),
                      ("movable_object.barrier", "barrier"), ("movable_object.trafficcone", "traffic_cone")):
        if c.startswith(key):
            return name
    return None


def boxes_in_ref(nusc, sample, ref_sensor):
    """Cutiile GT ale sample-ului, aduse în același sistem ca punctele LiDAR (poza senzorului de referință)."""
    from pyquaternion import Quaternion
    sd = nusc.get("sample_data", sample["data"][ref_sensor])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    q_inv = Quaternion(pose["rotation"]).inverse
    out = []
    for tok in sample["anns"]:
        ann = nusc.get("sample_annotation", tok)
        cls = short_class(ann["category_name"])
        if cls is None:
            continue
        b = nusc.get_box(tok)
        b.translate(-np.asarray(pose["translation"]))
        b.rotate(q_inv)
        out.append(dict(cls=cls, center=np.asarray(b.center, float), wlh=np.asarray(b.wlh, float),
                        yaw=float(b.orientation.yaw_pitch_roll[0]), n_lidar=int(ann["num_lidar_pts"])))
    return out


def box_corners_xy(b):
    w, l = b["wlh"][0], b["wlh"][1]
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    loc = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2], [l / 2, w / 2]])
    return b["center"][:2] + loc @ np.array([[c, s], [-s, c]])


def points_in_box(xy, b, margin=0.0):
    d = xy - b["center"][:2]
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    lx, ly = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    return (np.abs(lx) <= b["wlh"][1] / 2 + margin) & (np.abs(ly) <= b["wlh"][0] / 2 + margin), lx


def cells_in_box(b, pr, H, W):
    """Indicii (rând, coloană) ai celulelor BEV al căror centru cade în cutie."""
    cx, cy = (pr[3] - pr[0]) / H, (pr[4] - pr[1]) / W
    R = np.hypot(*b["wlh"][:2]) / 2 + max(cx, cy)
    r0, r1 = [int(np.clip((b["center"][0] + k * R - pr[0]) / cx, 0, H - 1)) for k in (-1, 1)]
    c0, c1 = [int(np.clip((b["center"][1] + k * R - pr[1]) / cy, 0, W - 1)) for k in (-1, 1)]
    rr, cc = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
    xy = np.c_[pr[0] + (rr.ravel() + 0.5) * cx, pr[1] + (cc.ravel() + 0.5) * cy]
    m, _ = points_in_box(xy, b)
    if not m.any():  # obiect mai mic decât o celulă: ia celula centrului
        return (np.array([int(np.clip((b["center"][0] - pr[0]) / cx, 0, H - 1))]),
                np.array([int(np.clip((b["center"][1] - pr[1]) / cy, 0, W - 1))]))
    return rr.ravel()[m], cc.ravel()[m]


DIST_BINS = (0.0, 15.0, 30.0, 52.0)


def dist_bin(b):
    d = float(np.hypot(*b["center"][:2]))
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        if lo <= d < hi:
            return f"{lo:.0f}-{hi:.0f}m"
    return f">{DIST_BINS[-1]:.0f}m"


def slice_stats(lb, boxes, pr, edges, by_distance=False):
    """Pentru fiecare clasă (și opțional interval de distanță): în ce fracție din obiecte e aprinsă
    fiecare felie în interiorul cutiei. Întoarce {cheie: (nr. obiecte, fracții pe felii, puncte medii în cutie)}."""
    S = len(edges) - 1
    H, W = lb.shape[1:]
    per = {}
    for b in boxes:
        x, y = b["center"][:2]
        # obiectele fără puncte LiDAR sau cu centrul în afara grilei (±51.2 m) nu au ce celule să aprindă
        if b["n_lidar"] == 0 or not (pr[0] <= x < pr[3] and pr[1] <= y < pr[4]):
            continue
        rr, cc = cells_in_box(b, pr, H, W)
        act = [(lb[4 + k, rr, cc] > 0).any() for k in range(S)]
        key = (b["cls"], dist_bin(b)) if by_distance else b["cls"]
        per.setdefault(key, []).append(act)
    return {k: (len(v), np.mean(np.array(v, float), axis=0)) for k, v in per.items()}


def print_table(title, stats, S, indent="    "):
    print(f"{indent}{title}")
    print(f"{indent}{'clasa':24s}   n   " + "  ".join(f"f{i}" for i in range(S)))
    for key, (n, fr) in sorted(stats.items(), key=lambda kv: (str(kv[0]))):
        name = key if isinstance(key, str) else f"{key[0]} {key[1]}"
        print(f"{indent}{name:24s} {n:4d}  " + " ".join(f"{100 * v:3.0f}" for v in fr))


def _thicken(m):
    """Doar pentru desen: o celulă aprinsă se desenează 3x3, ca liniile subțiri să se vadă."""
    out = m.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out |= np.roll(np.roll(m, dr, 0), dc, 1)
    return out


def make_figure(pts, lb, boxes, pr, edges, title, out_png, view=25.0, corridor=10.0,
                zoom_class="pedestrian", n_zoom=4, thick=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    edges = np.asarray(edges, float)
    S = len(edges) - 1
    cols_s = (SLICE_COLORS * 2)[:S]
    names = ["sol", "jos", "mijloc", "sus"] if S == 4 else [f"felia {i}" for i in range(S)]
    sl = np.searchsorted(edges, pts[:, 2], side="right") - 1
    inside = (sl >= 0) & (sl < S)
    pcol = np.array(cols_s + ["#D3D1C7"])[np.where(inside, sl, S)]
    near = (np.abs(pts[:, 0]) < view) & (np.abs(pts[:, 1]) < view)
    vis_boxes = [b for b in boxes if abs(b["center"][0]) < view and abs(b["center"][1]) < view]

    fig = plt.figure(figsize=(22, 17))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.8], hspace=0.3, wspace=0.12)

    # --- 1. vedere laterală pe culoar ---
    ax = fig.add_subplot(gs[0, :3])
    for i in range(S):
        ax.axhspan(edges[i], edges[i + 1], color=cols_s[i], alpha=0.10)
        ax.text(1.01, (edges[i] + edges[i + 1]) / 2, f"felia {i}: {names[i]}\n{edges[i]:+.2f}…{edges[i + 1]:+.2f} m",
                transform=ax.get_yaxis_transform(), fontsize=9, color=cols_s[i], va="center", fontweight="bold")
    band = near & (np.abs(pts[:, 1]) < corridor)
    ax.scatter(pts[band, 0], pts[band, 2], s=2.0, c=pcol[band])
    for b in vis_boxes:
        if abs(b["center"][1]) >= corridor:
            continue
        xs = box_corners_xy(b)[:, 0]
        z0, h = b["center"][2] - b["wlh"][2] / 2, b["wlh"][2]
        col = CLASS_COLORS.get(b["cls"], "black")
        ax.add_patch(Rectangle((xs.min(), z0), xs.max() - xs.min(), h, fill=False, ec=col, lw=1.2))
        ax.text(b["center"][0], z0 + h + 0.08, b["cls"], ha="center", va="bottom", fontsize=7.5, color=col,
                rotation=90 if b["cls"] in ("pedestrian", "traffic_cone", "barrier") else 0)
    ax.set_xlim(-view, view); ax.set_ylim(edges[0] - 0.4, edges[-1] + 1.2)
    ax.set_xlabel("x [m] (înainte →)"); ax.set_ylabel("z [m]")
    ax.set_title(f"1. Vedere laterală: punctele cu |y| < {corridor:g} m, colorate după felie "
                 f"(gri deschis = în afara feliilor); dreptunghiuri = cutii GT", loc="left", fontsize=11)

    # --- 2. vedere de sus ---
    ax = fig.add_subplot(gs[0, 3:])
    order = np.argsort(np.where(inside, sl, -1))
    order = order[near[order]]
    ax.scatter(pts[order, 1], pts[order, 0], s=0.8, c=pcol[order])
    for b in vis_boxes:
        c = box_corners_xy(b)
        ax.plot(c[:, 1], c[:, 0], color=CLASS_COLORS.get(b["cls"], "black"), lw=0.9)
    ax.add_patch(Rectangle((-0.95, -2.4), 1.9, 4.8, fc="white", ec="black", lw=1))
    ax.set_xlim(view, -view); ax.set_ylim(-view, view); ax.set_aspect("equal")
    ax.set_xlabel("y [m] (← stânga)"); ax.set_ylabel("x [m] (înainte ↑)")
    ax.set_title("2. Vedere de sus: toate punctele (felia cea mai înaltă e desenată ultima)", loc="left", fontsize=11)

    # --- 3. ieșirea pipeline-ului: feliile din lidar_bev ---
    ext = [pr[1], pr[4], pr[0], pr[3]]  # coloana = y, rândul = x
    panels = [(4 + i, f"felia {i}: {names[i]}\n{edges[i]:+.2f}…{edges[i + 1]:+.2f} m", cols_s[i]) for i in range(min(S, 4))]
    panels.append((0, "canal 0: densitate\n(fără felii)", None))
    for j, (ch, ttl, col) in enumerate(panels):
        ax = fig.add_subplot(gs[1, j])
        if col is None:
            ax.imshow(lb[ch], origin="lower", extent=ext, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        else:
            img = np.ones(lb.shape[1:] + (3,))
            on = lb[ch] > 0
            img[_thicken(on) if thick else on] = matplotlib.colors.to_rgb(col)
            ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
        for b in vis_boxes:
            c = box_corners_xy(b)
            ax.plot(c[:, 1], c[:, 0], color="black" if col else "white", lw=0.6)
        ax.set_xlim(view, -view); ax.set_ylim(-view, view)
        ax.set_title(ttl, fontsize=10.5, color=col or "black", fontweight="bold" if col else "normal")
        ax.set_xticks([]); ax.set_yticks([])

    # --- 4. zoom pe obiecte: profilul în înălțime ---
    cand = [b for b in boxes if b["cls"] == zoom_class and b["n_lidar"] > 0]
    cand.sort(key=lambda b: np.hypot(*b["center"][:2]))
    for j in range(n_zoom):
        ax = fig.add_subplot(gs[2, j])
        if j >= len(cand):
            ax.axis("off")
            if j == 0:
                ax.text(0.5, 0.5, f"niciun '{zoom_class}' cu puncte LiDAR\nîn acest sample", ha="center", va="center")
            continue
        b = cand[j]
        m, lx = points_in_box(pts[:, :2], b, margin=0.25)
        for i in range(S):
            ax.axhspan(edges[i], edges[i + 1], color=cols_s[i], alpha=0.10)
        ax.scatter(lx[m], pts[m, 2], s=10, c=pcol[m])
        z0 = b["center"][2] - b["wlh"][2] / 2
        ax.add_patch(Rectangle((-b["wlh"][1] / 2, z0), b["wlh"][1], b["wlh"][2], fill=False, ec="black", lw=1))
        lit = sorted(set(sl[m & inside]))
        ax.set_title(f"{zoom_class} la {np.hypot(*b['center'][:2]):.1f} m, {int(m.sum())} puncte\n"
                     f"felii aprinse: {', '.join(map(str, lit)) or '-'}", fontsize=10)
        half = max(b["wlh"][1] / 2 + 0.6, 1.0)
        ax.set_xlim(-half, half); ax.set_ylim(edges[0] - 0.2, edges[-1] + 0.3)
        ax.set_xlabel("de-a lungul cutiei [m]")
        if j == 0:
            ax.set_ylabel("z [m]")

    # --- 5. tabelul din consolă, pus și pe figură ---
    ax = fig.add_subplot(gs[2, 4]); ax.axis("off")
    stats = slice_stats(lb, boxes, pr, edges)
    lines = ["% obiecte cu felia aprinsă în cutie", "clasa          n   " + "  ".join(f"f{i}" for i in range(S))]
    for cls, (n, fr) in sorted(stats.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"{cls[:12]:12s} {n:4d}  " + " ".join(f"{100 * v:3.0f}" for v in fr))
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9.5)

    fig.suptitle(f"Felii LiDAR reale prin pipeline-ul nostru - {title}"
                 + (" (feliile sunt îngroșate 3x3 doar la desen)" if thick else ""), fontsize=14, y=0.995)
    fig.savefig(out_png, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return stats


def main():
    from _setup import base_parser, CARMA_DIR, OUT_DIR, check_index, sample_title

    p = base_parser("Feliile de înălțime LiDAR pe un sample real")
    p.add_argument("--range", type=float, default=25.0, help="cât arătăm în jurul mașinii [m]")
    p.add_argument("--corridor", type=float, default=10.0, help="lățimea culoarului din vederea laterală: |y| < corridor")
    p.add_argument("--zoom-class", default="pedestrian")
    p.add_argument("--sweeps", type=int, default=1,
                   help="câte sweep-uri LiDAR se adună (setează LIDAR_NUM_SWEEPS; nuScenes are ~10 sweep-uri între două cadre cheie)")
    p.add_argument("--thin", action="store_true", help="desenează feliile fără îngroșare (pixel = celulă)")
    args = p.parse_args()

    os.environ["CARMA_TRAINVAL_ROOT"] = str(args.data_root)
    os.environ["CARMA_TRAINVAL_VERSION"] = str(args.version)
    sys.path.insert(0, str(CARMA_DIR))
    import run_train_module as rtm
    with contextlib.redirect_stdout(io.StringIO()):
        rtm.apply_profile("teacher_clr")  # USE_LIDAR_INPUT=1 + aceleași felii ca la antrenare
    # după profil și ÎNAINTE de importul lidar_input: modulul citește LIDAR_NUM_SWEEPS la import
    os.environ["LIDAR_NUM_SWEEPS"] = str(max(1, args.sweeps))

    from config import cfg
    from processing import NuScenesDataset
    from lidar_input import LIDAR_SLICE_EDGES, load_lidar_points_ref, rasterize_lidar_bev

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = NuScenesDataset(args.split)
    idx = check_index(ds, args.index)
    try:
        item = ds[idx]
    except FileNotFoundError as e:
        raise SystemExit(f"lipsește un fișier sweep LiDAR ({e}). Pentru --sweeps > 1 trebuie folderul "
                         f"sweeps/LIDAR_TOP în dataset; rulează cu --sweeps 1 sau copiază sweep-urile.")
    assert "lidar_bev" in item, "lipsește 'lidar_bev': verifică processing.py și profilul teacher_clr"
    lb = item["lidar_bev"].numpy()
    sample = ds.samples[idx]
    ref = ds._reference_sensor_name(sample)
    pts = load_lidar_points_ref(ds.nusc, sample, ref)
    pr = np.asarray(cfg.data.point_cloud_range, float)
    print(f"[1] {sample_title(ds, idx)} | {args.sweeps} sweep(-uri) | {len(pts)} puncte LiDAR | "
          f"lidar_bev {lb.shape} | ref {ref}")

    again = rasterize_lidar_bev(pts).numpy()
    diff = np.abs(again - lb).max()
    print(f"[2] lidar_bev din dataset vs rasterizare directă: diferență max {diff:.2e} "
          + ("(OK, pipeline consecvent)" if diff < 1e-6 else "(ATENȚIE: ar trebui să fie 0)"))

    boxes = boxes_in_ref(ds.nusc, sample, ref)
    out_png = OUT_DIR / f"08_lidar_slices_{args.split}{idx:04d}_sw{args.sweeps}.png"
    title = f"{sample_title(ds, idx)} | {args.sweeps} sweep(-uri), {len(pts)} puncte"
    make_figure(pts, lb, boxes, pr, LIDAR_SLICE_EDGES, title, out_png, view=args.range,
                corridor=args.corridor, zoom_class=args.zoom_class, thick=not args.thin)
    S = len(LIDAR_SLICE_EDGES) - 1
    print(f"[3] {len(boxes)} cutii GT; % obiecte (cu puncte LiDAR, în grilă) la care felia e aprinsă în cutie:")
    print_table(f"cu {args.sweeps} sweep(-uri):", slice_stats(lb, boxes, pr, LIDAR_SLICE_EDGES), S)
    print_table("pe distanță:", slice_stats(lb, boxes, pr, LIDAR_SLICE_EDGES, by_distance=True), S)

    if args.sweeps > 1:
        # comparație directă cu un singur cadru, pe același sample
        pts1 = load_lidar_points_ref(ds.nusc, sample, ref, num_sweeps=1)
        lb1 = rasterize_lidar_bev(pts1).numpy()
        print(f"[3b] comparație: 1 sweep = {len(pts1)} puncte, {args.sweeps} sweep-uri = {len(pts)} puncte "
              f"(x{len(pts) / max(len(pts1), 1):.1f}); celule ocupate {np.mean(lb1[0] > 0) * 100:.1f}% -> "
              f"{np.mean(lb[0] > 0) * 100:.1f}%")
        print_table("cu 1 sweep:", slice_stats(lb1, boxes, pr, LIDAR_SLICE_EDGES), S)
        print_table("cu 1 sweep, pe distanță:", slice_stats(lb1, boxes, pr, LIDAR_SLICE_EDGES, by_distance=True), S)
        print("     atenție: sweep-urile sunt aliniate doar după mișcarea mașinii noastre; obiectele care se mișcă\n"
              "     lasă o „dâră” (până la ~0.5 s în urmă), vizibilă în vederea de sus și în zoom.")
    print(f"[4] figura: {out_png}")


if __name__ == "__main__":
    main()
