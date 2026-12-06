"""
LiDAR ca INTRARE pentru profesor (nu doar ca țintă auxiliară, cum îl folosește CARMA).

Două funcții:
    load_lidar_points_ref(nusc, sample, ref_sensor)  -> (N, 4): x, y, z, intensitate
        în același sistem de referință ca radarul și țintele CARMA (poza RADAR_FRONT).
    rasterize_lidar_bev(points)                      -> (C, H·s, W·s) imagine BEV

Imaginea BEV (o celulă = 0.533 m / LIDAR_BEV_SCALE):
    canal 0      densitate      log(1 + nr. puncte) / log(1 + 32), tăiat la 1
    canal 1      z_max          înălțimea maximă, normalizată pe [prima, ultima] limită de felie
    canal 2      z_min          înălțimea minimă, normalizată la fel
    canal 3      intensitate    intensitatea maximă, pe scală logaritmică: log(1 + i) / log(1 + LIDAR_INTENSITY_MAX)
    canal 4..    felii          1 dacă celula are puncte în felia de înălțime respectivă

Setări (variabile de mediu):
    USE_LIDAR_INPUT       1 = datasetul adaugă 'lidar_bev' în fiecare sample
    LIDAR_BEV_SCALE       2 = grilă de 2× mai fină (384×384, celule de ~0.27 m); 1 = 192×192
    LIDAR_NUM_SWEEPS      câte sweep-uri LiDAR se adună (1 = doar cadrul cheie)
    LIDAR_SLICE_EDGES     limitele feliilor de înălțime, în metri, în sistemul mașinii
                          (implicit "-0.4,0.15,0.6,1.3,3.0" -> 4 felii: sol / jos / mijloc / sus; alese din histograma 07 pe nuScenes, sol la z ≈ 0)
    LIDAR_INTENSITY_MAX   intensitatea care devine 1 după normalizare (implicit 255)
"""
import os
from pathlib import Path

import numpy as np
import torch

from config import cfg


def _env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return int(default)


def use_lidar_input() -> bool:
    return os.environ.get("USE_LIDAR_INPUT", "0").strip().lower() in ("1", "true", "yes")


LIDAR_BEV_SCALE = max(1, _env_int("LIDAR_BEV_SCALE", 2))
LIDAR_NUM_SWEEPS = max(1, _env_int("LIDAR_NUM_SWEEPS", 1))


def _env_floats(name, default):
    raw = os.environ.get(name, default)
    try:
        vals = [float(v) for v in raw.replace(";", ",").split(",") if v.strip()]
    except ValueError:
        vals = [float(v) for v in default.split(",")]
    vals = sorted(vals)
    if len(vals) < 2:
        vals = [float(v) for v in default.split(",")]
    return vals


LIDAR_SLICE_EDGES = _env_floats("LIDAR_SLICE_EDGES", "-0.4,0.15,0.6,1.3,3.0")
LIDAR_HEIGHT_SLICES = len(LIDAR_SLICE_EDGES) - 1
LIDAR_BEV_CHANNELS = 4 + LIDAR_HEIGHT_SLICES
try:
    LIDAR_INTENSITY_MAX = float(os.environ.get("LIDAR_INTENSITY_MAX", "255"))
except ValueError:
    LIDAR_INTENSITY_MAX = 255.0


def _make_transform(rotation, translation, inverse=False):
    from pyquaternion import Quaternion
    T = np.eye(4, dtype=np.float64)
    R = Quaternion(rotation).rotation_matrix
    t = np.asarray(translation, dtype=np.float64)
    if inverse:
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ t
    else:
        T[:3, :3] = R
        T[:3, 3] = t
    return T


def load_lidar_points_ref(nusc, sample, ref_sensor="RADAR_FRONT", num_sweeps=None):
    """Punctele LiDAR (x, y, z, intensitate) în sistemul de referință CARMA, decupate la grilă."""
    from nuscenes.utils.data_classes import LidarPointCloud

    num_sweeps = LIDAR_NUM_SWEEPS if num_sweeps is None else int(num_sweeps)
    if "LIDAR_TOP" not in sample.get("data", {}):
        return np.zeros((0, 4), dtype=np.float32)
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    if not (Path(nusc.dataroot) / lidar_sd["filename"]).exists():
        return np.zeros((0, 4), dtype=np.float32)

    # sweep-urile sunt aduse de devkit în sistemul senzorului LIDAR_TOP de la cadrul cheie
    pc, _times = LidarPointCloud.from_file_multisweep(
        nusc, sample, "LIDAR_TOP", "LIDAR_TOP", nsweeps=num_sweeps, min_distance=1.0)
    pts = pc.points.T.astype(np.float64)  # (N, 4)
    if pts.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    ref_sd = nusc.get("sample_data", sample["data"][ref_sensor]) if ref_sensor in sample["data"] else lidar_sd
    ref_pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
    T = (_make_transform(ref_pose["rotation"], ref_pose["translation"], inverse=True)
         @ _make_transform(pose["rotation"], pose["translation"])
         @ _make_transform(cs["rotation"], cs["translation"]))

    xyz1 = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1))], axis=1)
    xyz = (T @ xyz1.T).T[:, :3]
    out = np.concatenate([xyz, pts[:, 3:4]], axis=1).astype(np.float32)

    pr = np.asarray(cfg.data.point_cloud_range, dtype=np.float32)
    m = ((out[:, 0] >= pr[0]) & (out[:, 0] < pr[3]) & (out[:, 1] >= pr[1]) & (out[:, 1] < pr[4])
         & (out[:, 2] >= pr[2]) & (out[:, 2] < pr[5]))
    return out[m]


def rasterize_lidar_bev(points, scale=None, slice_edges=None):
    """(N, 4) puncte -> tensor (4 + felii, H·scale, W·scale) pe aceeași grilă ca CARMA."""
    scale = LIDAR_BEV_SCALE if scale is None else int(scale)
    edges = np.asarray(LIDAR_SLICE_EDGES if slice_edges is None else sorted(slice_edges), dtype=np.float32)
    S = len(edges) - 1
    pr = np.asarray(cfg.data.point_cloud_range, dtype=np.float32)
    H, W = int(cfg.data.bev_h) * scale, int(cfg.data.bev_w) * scale
    cell_x = (pr[3] - pr[0]) / H
    cell_y = (pr[4] - pr[1]) / W
    z_lo, z_hi = float(edges[0]), float(edges[-1])

    out = np.zeros((4 + S, H * W), dtype=np.float32)
    if points is None or len(points) == 0:
        return torch.from_numpy(out.reshape(4 + S, H, W))

    p = np.asarray(points, dtype=np.float32)
    # aceeași convenție ca restul CARMA: rând = x (înainte), coloană = y (stânga)
    r = np.clip(((p[:, 0] - pr[0]) / cell_x).astype(np.int64), 0, H - 1)
    c = np.clip(((p[:, 1] - pr[1]) / cell_y).astype(np.int64), 0, W - 1)
    flat = r * W + c
    zn = np.clip((p[:, 2] - z_lo) / max(z_hi - z_lo, 1e-6), 0.0, 1.0)
    if p.shape[1] > 3:
        inten = np.clip(np.log1p(np.maximum(p[:, 3], 0.0)) / np.log1p(LIDAR_INTENSITY_MAX), 0.0, 1.0)
    else:
        inten = np.zeros(len(p), np.float32)

    count = np.bincount(flat, minlength=H * W).astype(np.float32)
    occupied = count > 0
    out[0] = np.minimum(np.log1p(count) / np.log1p(32.0), 1.0)

    zmax = np.full(H * W, -1.0, np.float32); np.maximum.at(zmax, flat, zn)
    zmin = np.full(H * W, 2.0, np.float32);  np.minimum.at(zmin, flat, zn)
    imax = np.zeros(H * W, np.float32);      np.maximum.at(imax, flat, inten)
    out[1] = np.where(occupied, zmax, 0.0)
    out[2] = np.where(occupied, zmin, 0.0)
    out[3] = imax

    if S > 0:
        # punctele sub prima limită sau peste ultima nu intră în nicio felie (dar contează la densitate)
        sl = np.searchsorted(edges, p[:, 2], side="right") - 1
        inside = (sl >= 0) & (sl < S)
        out[4 + sl[inside], flat[inside]] = 1.0

    return torch.from_numpy(out.reshape(4 + S, H, W))


def lidar_kwargs(batch, device):
    """Argumentul în plus pentru profesor: {'lidar_bev': ...} sau {} dacă LiDAR-ul e oprit."""
    if use_lidar_input() and isinstance(batch, dict) and "lidar_bev" in batch:
        return {"lidar_bev": batch["lidar_bev"].to(device, non_blocking=True)}
    return {}
