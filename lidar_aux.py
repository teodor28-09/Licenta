

from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import LidarPointCloud

from config import cfg

import threading


_lidar_tls = threading.local()
_LIDAR_POINTS_CACHE_MAX = 512


# -----------------------------------------------------------------------------
# Name: _lidar_cache
# Type: Function
# Description: Returns the worker-local LiDAR cache used to avoid repeatedly loading the same point cloud.
# -----------------------------------------------------------------------------
def _lidar_cache() -> dict:

    if not hasattr(_lidar_tls, 'cache'):
        _lidar_tls.cache = {}
    return _lidar_tls.cache


# -----------------------------------------------------------------------------
# Name: _cache_lidar_points_get
# Type: Function
# Description: Reads cached LiDAR points and returns a copy so later processing cannot mutate the cache entry.
# -----------------------------------------------------------------------------
def _cache_lidar_points_get(key):
    arr = _lidar_cache().get(key)
    return None if arr is None else arr.copy()


# -----------------------------------------------------------------------------
# Name: _cache_lidar_points_put
# Type: Function
# Description: Stores filtered LiDAR points in the worker-local cache with a fixed maximum size.
# -----------------------------------------------------------------------------
def _cache_lidar_points_put(key, arr):
    cache = _lidar_cache()
    if len(cache) >= _LIDAR_POINTS_CACHE_MAX:
        cache.clear()
    arr = np.asarray(arr, dtype=np.float32)
    cache[key] = arr.copy()
    return arr


# -----------------------------------------------------------------------------
# Name: has_lidar_aux_enabled
# Type: Function
# Description: Checks whether LiDAR BEV occupancy supervision should be added to the training losses.
# -----------------------------------------------------------------------------
def has_lidar_aux_enabled() -> bool:

    return bool(getattr(cfg.train, "use_lidar_aux", False))


# -----------------------------------------------------------------------------
# Name: has_camera_lidar_focus_enabled
# Type: Function
# Description: Checks whether camera-side LiDAR focus supervision should be computed for training.
# -----------------------------------------------------------------------------
def has_camera_lidar_focus_enabled() -> bool:

    return bool(getattr(cfg.train, "use_camera_lidar_focus_aux", False))


# -----------------------------------------------------------------------------
# Name: has_depth_aux_enabled
# Type: Function
# Description: Checks whether direct LiDAR depth targets should supervise the camera depth network.
# -----------------------------------------------------------------------------
def has_depth_aux_enabled() -> bool:

    return bool(getattr(cfg.train, "use_depth_aux", False))


# -----------------------------------------------------------------------------
# Name: _category_to_det_class
# Type: Function
# Description: Maps nuScenes category strings to the ten detector classes used by the CARMA heads.
# -----------------------------------------------------------------------------
def _category_to_det_class(category_name: str) -> Optional[str]:

    mapping = {
        "vehicle.car": "car",
        "vehicle.truck": "truck",
        "vehicle.construction": "construction_vehicle",
        "vehicle.bus": "bus",
        "vehicle.trailer": "trailer",
        "movable_object.barrier": "barrier",
        "vehicle.motorcycle": "motorcycle",
        "vehicle.bicycle": "bicycle",
        "human.pedestrian": "pedestrian",
        "movable_object.trafficcone": "traffic_cone",
    }
    for prefix, cls_name in mapping.items():
        if category_name.startswith(prefix):
            return cls_name
    return None


# -----------------------------------------------------------------------------
# Name: empty_lidar_bev_occ
# Type: Function
# Description: Creates a zero LiDAR BEV occupancy target used when LiDAR data is missing or disabled.
# -----------------------------------------------------------------------------
def empty_lidar_bev_occ(bev_h: Optional[int] = None, bev_w: Optional[int] = None) -> torch.Tensor:

    h = int(bev_h if bev_h is not None else cfg.data.bev_h)
    w = int(bev_w if bev_w is not None else cfg.data.bev_w)
    return torch.zeros((1, h, w), dtype=torch.float32)


# -----------------------------------------------------------------------------
# Name: _make_transform
# Type: Function
# Description: Builds a homogeneous sensor/ego/global transform from nuScenes rotation and translation fields.
# -----------------------------------------------------------------------------
def _make_transform(rotation, translation, inverse: bool = False) -> np.ndarray:

    R = Quaternion(rotation).rotation_matrix.astype(np.float32)
    t = np.asarray(translation, dtype=np.float32)

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = t

    if inverse:
        T_inv = np.eye(4, dtype=np.float32)
        T_inv[:3, :3] = R.T
        T_inv[:3, 3] = -(R.T @ t)
        return T_inv

    return T


# -----------------------------------------------------------------------------
# Name: load_lidar_points_ego
# Type: Function
# Description: Loads LIDAR_TOP and transforms it into the reference ego frame used by the BEV targets.
# -----------------------------------------------------------------------------
def load_lidar_points_ego(
    nusc,
    sample: dict,
    ref_sensor: str = "RADAR_FRONT",
    pc_range: Optional[List[float]] = None,
) -> np.ndarray:


    pr_key = tuple(float(v) for v in (pc_range if pc_range is not None else cfg.data.point_cloud_range))
    cache_key = (str(getattr(nusc, "dataroot", "")), sample.get("token", ""), str(ref_sensor), pr_key)
    cached = _cache_lidar_points_get(cache_key)
    if cached is not None:
        return cached

    if "LIDAR_TOP" not in sample.get("data", {}):
        return _cache_lidar_points_put(cache_key, np.zeros((0, 3), dtype=np.float32))

    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_path = Path(nusc.dataroot) / Path(lidar_sd["filename"].replace("\\", "/"))
    if not lidar_path.exists():
        return _cache_lidar_points_put(cache_key, np.zeros((0, 3), dtype=np.float32))

    try:
        pc = LidarPointCloud.from_file(str(lidar_path))
    except Exception:
        return _cache_lidar_points_put(cache_key, np.zeros((0, 3), dtype=np.float32))

    pts = pc.points[:3].T.astype(np.float32)
    if pts.shape[0] == 0:
        return _cache_lidar_points_put(cache_key, np.zeros((0, 3), dtype=np.float32))


    lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    T_lidar_to_ego = _make_transform(lidar_cs["rotation"], lidar_cs["translation"], inverse=False)


    lidar_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    T_ego_lidar_to_global = _make_transform(lidar_pose["rotation"], lidar_pose["translation"], inverse=False)


    if ref_sensor in sample.get("data", {}):
        ref_sd = nusc.get("sample_data", sample["data"][ref_sensor])
    else:
        ref_sd = lidar_sd
    ref_pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
    T_global_to_ego_ref = _make_transform(ref_pose["rotation"], ref_pose["translation"], inverse=True)

    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
    pts_ref = (T_global_to_ego_ref @ T_ego_lidar_to_global @ T_lidar_to_ego @ pts_h.T).T[:, :3]

    if pc_range is None:
        pc_range = cfg.data.point_cloud_range

    pr = np.asarray(pc_range, dtype=np.float32)
    mask = (
        (pts_ref[:, 0] >= pr[0]) & (pts_ref[:, 0] < pr[3]) &
        (pts_ref[:, 1] >= pr[1]) & (pts_ref[:, 1] < pr[4]) &
        (pts_ref[:, 2] >= pr[2]) & (pts_ref[:, 2] < pr[5])
    )
    return _cache_lidar_points_put(cache_key, pts_ref[mask].astype(np.float32))


# -----------------------------------------------------------------------------
# Name: _reference_sample_data
# Type: Function
# Description: Selects the sample_data record that defines the reference ego frame for BEV alignment.
# -----------------------------------------------------------------------------
def _reference_sample_data(nusc, sample: dict, ref_sensor: str):

    data = sample.get("data", {})
    if ref_sensor in data:
        return nusc.get("sample_data", data[ref_sensor])
    if "RADAR_FRONT" in data:
        return nusc.get("sample_data", data["RADAR_FRONT"])
    if "LIDAR_TOP" in data:
        return nusc.get("sample_data", data["LIDAR_TOP"])
    if "CAM_FRONT" in data:
        return nusc.get("sample_data", data["CAM_FRONT"])
    first_token = next(iter(data.values()))
    return nusc.get("sample_data", first_token)


# -----------------------------------------------------------------------------
# Name: _points_refego_to_global
# Type: Function
# Description: Transforms reference-ego points back to the global nuScenes frame for projection and filtering.
# -----------------------------------------------------------------------------
def _points_refego_to_global(nusc, sample: dict, points_refego: np.ndarray, ref_sensor: str) -> np.ndarray:

    ref_sd = _reference_sample_data(nusc, sample, ref_sensor)
    ref_pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
    R = Quaternion(ref_pose["rotation"]).rotation_matrix.astype(np.float32)
    t = np.asarray(ref_pose["translation"], dtype=np.float32).reshape(1, 3)
    pts = np.asarray(points_refego, dtype=np.float32)
    return (pts @ R.T + t).astype(np.float32)


# -----------------------------------------------------------------------------
# Name: lidar_points_to_bev_occ
# Type: Function
# Description: Rasterizes LiDAR points into a BEV occupancy map used as an auxiliary target.
# -----------------------------------------------------------------------------
def lidar_points_to_bev_occ(
    points_ego: np.ndarray,
    pc_range: Optional[List[float]] = None,
    bev_h: Optional[int] = None,
    bev_w: Optional[int] = None,
    dilate_kernel: int = 3,
) -> torch.Tensor:


    h = int(bev_h if bev_h is not None else cfg.data.bev_h)
    w = int(bev_w if bev_w is not None else cfg.data.bev_w)
    pr = pc_range if pc_range is not None else cfg.data.point_cloud_range

    occ = np.zeros((h, w), dtype=np.float32)
    if points_ego is None or len(points_ego) == 0:
        return torch.from_numpy(occ[None])

    pts = np.asarray(points_ego, dtype=np.float32)
    gx = (pts[:, 0] - pr[0]) / (pr[3] - pr[0]) * h
    gy = (pts[:, 1] - pr[1]) / (pr[4] - pr[1]) * w
    row_x = gx.astype(np.int64)
    col_y = gy.astype(np.int64)

    valid = (row_x >= 0) & (row_x < h) & (col_y >= 0) & (col_y < w)
    if valid.any():
        occ[row_x[valid], col_y[valid]] = 1.0

    target = torch.from_numpy(occ[None])


    k = int(dilate_kernel)
    if k > 1:
        if k % 2 == 0:
            k += 1
        target = F.max_pool2d(target.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)

    return target.float()


# -----------------------------------------------------------------------------
# Name: load_lidar_bev_occ
# Type: Function
# Description: Builds the LiDAR BEV occupancy target for a sample, optionally focusing only on annotated objects.
# -----------------------------------------------------------------------------
def load_lidar_bev_occ(
    nusc,
    sample: dict,
    pc_range: Optional[List[float]] = None,
    bev_h: Optional[int] = None,
    bev_w: Optional[int] = None,
    dilate_kernel: Optional[int] = None,
    ref_sensor: str = "RADAR_FRONT",
) -> torch.Tensor:


    h = int(bev_h if bev_h is not None else cfg.data.bev_h)
    w = int(bev_w if bev_w is not None else cfg.data.bev_w)
    k = int(dilate_kernel if dilate_kernel is not None else getattr(cfg.train, "lidar_aux_dilate_kernel", 3))
    pr = pc_range if pc_range is not None else cfg.data.point_cloud_range

    points = load_lidar_points_ego(nusc, sample, ref_sensor=ref_sensor, pc_range=pr)

    if bool(getattr(cfg.train, "lidar_aux_object_mask_only", False)):
        points = filter_lidar_points_to_gt_objects(
            points,
            nusc=nusc,
            sample=sample,
            ref_sensor=ref_sensor,
            object_classes=getattr(cfg.train, "lidar_aux_object_classes", None),
            margin_m=float(getattr(cfg.train, "lidar_aux_object_margin_m", 0.60)),
            z_margin_m=float(getattr(cfg.train, "lidar_aux_object_z_margin_m", 0.40)),
        )

    return lidar_points_to_bev_occ(points, pc_range=pr, bev_h=h, bev_w=w, dilate_kernel=k)


# -----------------------------------------------------------------------------
# Name: _annotation_center_in_ref_ego
# Type: Function
# Description: Transforms an annotation center from global coordinates into the reference ego frame.
# -----------------------------------------------------------------------------
def _annotation_center_in_ref_ego(nusc, sample: dict, ann: dict, ref_sensor: str) -> Optional[np.ndarray]:

    if ref_sensor in sample.get("data", {}):
        ref_sd = nusc.get("sample_data", sample["data"][ref_sensor])
    elif "LIDAR_TOP" in sample.get("data", {}):
        ref_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    else:
        return None

    ref_pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
    R = Quaternion(ref_pose["rotation"]).rotation_matrix.astype(np.float32)
    t = np.asarray(ref_pose["translation"], dtype=np.float32)
    center_global = np.asarray(ann["translation"], dtype=np.float32)
    return (R.T @ (center_global - t)).astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _annotation_rotation_in_ref_ego
# Type: Function
# Description: Transforms an annotation rotation into the reference ego frame for box filtering.
# -----------------------------------------------------------------------------
def _annotation_rotation_in_ref_ego(nusc, sample: dict, ann: dict, ref_sensor: str) -> Optional[np.ndarray]:

    if ref_sensor in sample.get("data", {}):
        ref_sd = nusc.get("sample_data", sample["data"][ref_sensor])
    elif "LIDAR_TOP" in sample.get("data", {}):
        ref_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    else:
        return None

    ref_pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
    R_ref_global = Quaternion(ref_pose["rotation"]).rotation_matrix.astype(np.float32)
    R_ann_global = Quaternion(ann["rotation"]).rotation_matrix.astype(np.float32)
    return (R_ref_global.T @ R_ann_global).astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _points_inside_annotation_box
# Type: Function
# Description: Keeps LiDAR points inside an enlarged 3D annotation box for object-focused supervision.
# -----------------------------------------------------------------------------
def _points_inside_annotation_box(
    points_ego: np.ndarray,
    center_ego: np.ndarray,
    rot_obj_to_ego: np.ndarray,
    size_wlh,
    margin_m: float = 0.0,
    z_margin_m: float = 0.0,
) -> np.ndarray:


    pts = np.asarray(points_ego, dtype=np.float32)
    if pts.size == 0:
        return pts.reshape(0, 3)

    center = np.asarray(center_ego, dtype=np.float32).reshape(1, 3)
    R = np.asarray(rot_obj_to_ego, dtype=np.float32)
    if R.shape != (3, 3):
        return pts.reshape(0, 3)

    w_box, l_box, h_box = [float(v) for v in size_wlh]
    margin = float(max(0.0, margin_m))
    z_margin = float(max(0.0, z_margin_m))


    local = (pts - center) @ R
    mask = (
        (np.abs(local[:, 0]) <= (l_box * 0.5 + margin)) &
        (np.abs(local[:, 1]) <= (w_box * 0.5 + margin)) &
        (np.abs(local[:, 2]) <= (h_box * 0.5 + z_margin))
    )
    return pts[mask].astype(np.float32)


# -----------------------------------------------------------------------------
# Name: filter_lidar_points_to_gt_objects
# Type: Function
# Description: Filters LiDAR points to regions around GT objects so the auxiliary target emphasizes detections.
# -----------------------------------------------------------------------------
def filter_lidar_points_to_gt_objects(
    points_ego: np.ndarray,
    nusc,
    sample: dict,
    ref_sensor: str = "RADAR_FRONT",
    object_classes: Optional[List[str]] = None,
    margin_m: float = 0.60,
    z_margin_m: float = 0.40,
) -> np.ndarray:


    pts = np.asarray(points_ego, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if object_classes is None:
        object_classes = list(getattr(cfg.train, "lidar_aux_object_classes", cfg.head.class_names))
    object_classes = set(str(c) for c in object_classes)

    keep_parts = []
    for ann_token in sample.get("anns", []):
        ann = nusc.get("sample_annotation", ann_token)
        cls_name = _category_to_det_class(ann.get("category_name", ""))
        if cls_name not in object_classes:
            continue

        center_ego = _annotation_center_in_ref_ego(nusc, sample, ann, ref_sensor=ref_sensor)
        R_obj = _annotation_rotation_in_ref_ego(nusc, sample, ann, ref_sensor=ref_sensor)
        if center_ego is None or R_obj is None:
            continue

        inside = _points_inside_annotation_box(
            pts,
            center_ego=center_ego,
            rot_obj_to_ego=R_obj,
            size_wlh=ann["size"],
            margin_m=margin_m,
            z_margin_m=z_margin_m,
        )
        if inside.shape[0] > 0:
            keep_parts.append(inside)

    if not keep_parts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.concatenate(keep_parts, axis=0).astype(np.float32)

# -----------------------------------------------------------------------------
# Name: _draw_soft_disk_np
# Type: Function
# Description: Paints a soft circular BEV target around an object or projected LiDAR point.
# -----------------------------------------------------------------------------
def _draw_soft_disk_np(target: np.ndarray, row: int, col: int, radius: int, value: float = 1.0) -> None:

    h, w = target.shape
    radius = max(1, int(radius))
    r1, r2 = max(0, row - radius), min(h, row + radius + 1)
    c1, c2 = max(0, col - radius), min(w, col + radius + 1)
    if r1 >= r2 or c1 >= c2:
        return

    yy, xx = np.ogrid[r1:r2, c1:c2]
    dist2 = (yy - row) ** 2 + (xx - col) ** 2
    sigma = max(float(radius) / 2.0, 1.0)
    disk = np.exp(-dist2 / (2.0 * sigma * sigma)).astype(np.float32) * float(value)
    np.maximum(target[r1:r2, c1:c2], disk, out=target[r1:r2, c1:c2])


# -----------------------------------------------------------------------------
# Name: load_lidar_focus_occ
# Type: Function
# Description: Creates a focus map from LiDAR and GT boxes for radar-weak or small object classes.
# -----------------------------------------------------------------------------
def load_lidar_focus_occ(
    nusc,
    sample: dict,
    pc_range: Optional[List[float]] = None,
    bev_h: Optional[int] = None,
    bev_w: Optional[int] = None,
    dilate_kernel: Optional[int] = None,
    ref_sensor: str = "RADAR_FRONT",
    focus_classes: Optional[List[str]] = None,
) -> torch.Tensor:


    h = int(bev_h if bev_h is not None else cfg.data.bev_h)
    w = int(bev_w if bev_w is not None else cfg.data.bev_w)
    pr = pc_range if pc_range is not None else cfg.data.point_cloud_range
    pr_np = np.asarray(pr, dtype=np.float32)

    if focus_classes is None:
        focus_classes = list(getattr(
            cfg.train,
            "camera_lidar_focus_classes",
            ["pedestrian", "bicycle", "motorcycle", "barrier", "traffic_cone"],
        ))
    focus_classes = set(str(c) for c in focus_classes)

    points = load_lidar_points_ego(nusc, sample, ref_sensor=ref_sensor, pc_range=pr)
    target = np.zeros((h, w), dtype=np.float32)

    min_radius = int(getattr(cfg.train, "camera_lidar_focus_min_radius", 1))
    box_margin_m = float(getattr(cfg.train, "camera_lidar_focus_box_margin_m", 0.30))
    z_margin_m = float(getattr(cfg.train, "lidar_aux_object_z_margin_m", 0.40))
    k = int(dilate_kernel if dilate_kernel is not None else getattr(cfg.train, "camera_lidar_focus_dilate_kernel", 3))

    for ann_token in sample.get("anns", []):
        ann = nusc.get("sample_annotation", ann_token)
        cls_name = _category_to_det_class(ann.get("category_name", ""))
        if cls_name not in focus_classes:
            continue

        center_ego = _annotation_center_in_ref_ego(nusc, sample, ann, ref_sensor=ref_sensor)
        R_obj = _annotation_rotation_in_ref_ego(nusc, sample, ann, ref_sensor=ref_sensor)
        if center_ego is None or R_obj is None:
            continue

        gx = (center_ego[0] - pr_np[0]) / (pr_np[3] - pr_np[0]) * h
        gy = (center_ego[1] - pr_np[1]) / (pr_np[4] - pr_np[1]) * w
        if not (0 <= gx < h and 0 <= gy < w):
            continue

        row = int(gx)
        col = int(gy)
        obj_w, obj_l, _ = ann["size"]
        rad_x = int(np.ceil((float(obj_l) / max(1e-6, pr_np[3] - pr_np[0])) * h * 0.35)) + min_radius
        rad_y = int(np.ceil((float(obj_w) / max(1e-6, pr_np[4] - pr_np[1])) * w * 0.35)) + min_radius
        radius = max(min_radius, rad_x, rad_y)

        obj_points = _points_inside_annotation_box(
            points,
            center_ego=center_ego,
            rot_obj_to_ego=R_obj,
            size_wlh=ann["size"],
            margin_m=box_margin_m,
            z_margin_m=z_margin_m,
        )

        if obj_points.shape[0] > 0:
            occ_obj = lidar_points_to_bev_occ(obj_points, pc_range=pr, bev_h=h, bev_w=w, dilate_kernel=1).numpy()[0]
            np.maximum(target, occ_obj.astype(np.float32), out=target)
            _draw_soft_disk_np(target, row, col, radius=radius, value=0.85)
        else:
            _draw_soft_disk_np(target, row, col, radius=radius, value=0.70)

    target_t = torch.from_numpy(target[None]).float()
    if k > 1:
        if k % 2 == 0:
            k += 1
        target_t = F.max_pool2d(target_t.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
    return target_t.float().clamp(0.0, 1.0)


# -----------------------------------------------------------------------------
# Name: _draw_soft_ray_np
# Type: Function
# Description: Draws a soft camera-ray target in BEV to guide object-focused camera features.
# -----------------------------------------------------------------------------
def _draw_soft_ray_np(
    target: np.ndarray,
    center_ego: np.ndarray,
    pc_range: List[float],
    start_m: float,
    extend_m: float,
    step_m: float,
    width_m: float,
    center_radius_m: float,
    min_value: float,
) -> None:


    h, w = target.shape
    pr = np.asarray(pc_range, dtype=np.float32)
    x = float(center_ego[0])
    y = float(center_ego[1])
    dist = float(np.sqrt(x * x + y * y))
    if not np.isfinite(dist) or dist < 1e-3:
        return

    ux = x / dist
    uy = y / dist
    start = max(0.0, min(float(start_m), max(0.0, dist - 0.5)))
    end = min(dist + float(extend_m), float(np.sqrt(max(abs(pr[0]), abs(pr[3])) ** 2 + max(abs(pr[1]), abs(pr[4])) ** 2)))
    if end <= start:
        end = dist

    step = max(0.2, float(step_m))
    n = max(2, int(np.ceil((end - start) / step)) + 1)

    cell_x_m = float(pr[3] - pr[0]) / max(1, h)
    cell_y_m = float(pr[4] - pr[1]) / max(1, w)
    cell_m = max(1e-6, min(cell_x_m, cell_y_m))
    max_width_px = int(getattr(cfg.train, "camera_ray_max_width_px", 2))
    ray_radius_px = max(1, int(round(float(width_m) / cell_m)))
    ray_radius_px = min(max(1, max_width_px), ray_radius_px)
    center_radius_px = max(ray_radius_px + 1, int(round(float(center_radius_m) / cell_m)))

    peak_value = float(getattr(cfg.train, "camera_ray_peak_value", 0.75))
    sigma_factor = float(getattr(cfg.train, "camera_ray_sigma_factor", 0.10))
    sigma_m = max(0.8, dist * max(0.03, sigma_factor))
    min_value = max(0.0, min(float(min_value), peak_value))

    for d in np.linspace(start, end, n, dtype=np.float32):
        d_float = float(d)
        px = ux * d_float
        py = uy * d_float
        if not (pr[0] <= px < pr[3] and pr[1] <= py < pr[4]):
            continue
        row = int((px - pr[0]) / (pr[3] - pr[0]) * h)
        col = int((py - pr[1]) / (pr[4] - pr[1]) * w)
        row = max(0, min(h - 1, row))
        col = max(0, min(w - 1, col))

        near_center = np.exp(-((d_float - dist) ** 2) / (2.0 * sigma_m * sigma_m))


        ego_gate = min(1.0, max(0.0, d_float / max(1.0, 0.75 * dist)))
        value = (min_value + (peak_value - min_value) * float(near_center)) * float(ego_gate)
        if value < 0.015:
            continue
        _draw_soft_disk_np(target, row, col, radius=ray_radius_px, value=value)

    row_c = int((x - pr[0]) / (pr[3] - pr[0]) * h)
    col_c = int((y - pr[1]) / (pr[4] - pr[1]) * w)
    if 0 <= row_c < h and 0 <= col_c < w:
        _draw_soft_disk_np(target, row_c, col_c, radius=center_radius_px, value=1.0)


# -----------------------------------------------------------------------------
# Name: empty_lidar_depth_targets
# Type: Function
# Description: Creates empty per-camera depth targets when depth supervision has no usable LiDAR points.
# -----------------------------------------------------------------------------
def empty_lidar_depth_targets(
    num_cameras: Optional[int] = None,
    out_h: Optional[int] = None,
    out_w: Optional[int] = None,
) -> torch.Tensor:

    n = int(num_cameras if num_cameras is not None else len(cfg.data.camera_names))
    img_h, img_w = cfg.data.img_size
    ds = max(1, int(getattr(cfg.train, "depth_aux_downsample", 8)))
    h = int(out_h if out_h is not None else max(1, img_h // ds))
    w = int(out_w if out_w is not None else max(1, img_w // ds))
    ignore_index = int(getattr(cfg.train, "depth_aux_ignore_index", -1))
    return torch.full((n, h, w), ignore_index, dtype=torch.long)


# -----------------------------------------------------------------------------
# Name: load_lidar_depth_targets
# Type: Function
# Description: Projects LiDAR into camera views to produce depth-bin targets for the DepthNet auxiliary loss.
# -----------------------------------------------------------------------------
def load_lidar_depth_targets(
    nusc,
    sample: dict,
    img_h: Optional[int] = None,
    img_w: Optional[int] = None,
    camera_names: Optional[List[str]] = None,
    downsample: Optional[int] = None,
    ref_sensor: str = "RADAR_FRONT",
) -> torch.Tensor:


    if img_h is None or img_w is None:
        img_h, img_w = cfg.data.img_size
    img_h, img_w = int(img_h), int(img_w)

    if camera_names is None:
        camera_names = list(cfg.data.camera_names)

    ds = max(1, int(downsample if downsample is not None else getattr(cfg.train, "depth_aux_downsample", 8)))
    out_h = max(1, img_h // ds)
    out_w = max(1, img_w // ds)
    ignore_index = int(getattr(cfg.train, "depth_aux_ignore_index", -1))

    target = np.full((len(camera_names), out_h, out_w), ignore_index, dtype=np.int64)

    pc_range = getattr(cfg.data, "point_cloud_range", None)
    points = load_lidar_points_ego(nusc, sample, ref_sensor=ref_sensor, pc_range=pc_range)

    if bool(getattr(cfg.train, "depth_aux_lidar_object_mask_only", False)):
        points = filter_lidar_points_to_gt_objects(
            points,
            nusc=nusc,
            sample=sample,
            ref_sensor=ref_sensor,
            object_classes=getattr(cfg.train, "lidar_aux_object_classes", None),
            margin_m=float(getattr(cfg.train, "depth_aux_object_margin_m", 0.60)),
            z_margin_m=float(getattr(cfg.train, "depth_aux_object_z_margin_m", 0.40)),
        )

    if points is None or len(points) == 0:
        return torch.from_numpy(target).long()

    points = np.asarray(points, dtype=np.float32)
    d_min, d_max, d_step = [float(v) for v in cfg.camera.d_bound]
    num_bins = int((d_max - d_min) / max(1e-6, d_step))
    min_points = max(1, int(getattr(cfg.train, "depth_aux_min_points", 1)))

    for cam_i, cam_name in enumerate(camera_names):
        if cam_name not in sample.get("data", {}):
            continue

        cam_sd = nusc.get("sample_data", sample["data"][cam_name])


        points_global = _points_refego_to_global(nusc, sample, points, ref_sensor=ref_sensor)
        pts_cam = _global_points_to_camera(nusc, points_global, cam_sd)

        z = pts_cam[:, 2]
        valid_z = (z >= d_min) & (z < d_max)
        if not np.any(valid_z):
            continue

        pts_cam_v = pts_cam[valid_z]
        z_v = z[valid_z]

        K = _scaled_camera_intrinsic(nusc, cam_sd, img_h=img_h, img_w=img_w)
        uvw = (K @ pts_cam_v.T).T
        u = uvw[:, 0] / np.maximum(uvw[:, 2], 1e-6)
        v = uvw[:, 1] / np.maximum(uvw[:, 2], 1e-6)

        valid_uv = (u >= 0) & (u < float(img_w)) & (v >= 0) & (v < float(img_h))
        if not np.any(valid_uv):
            continue

        u = u[valid_uv]
        v = v[valid_uv]
        z_v = z_v[valid_uv]

        xi = np.clip((u / float(img_w) * float(out_w)).astype(np.int64), 0, out_w - 1)
        yi = np.clip((v / float(img_h) * float(out_h)).astype(np.int64), 0, out_h - 1)
        flat = yi * out_w + xi
        bins = np.floor((z_v - d_min) / max(1e-6, d_step)).astype(np.int64)
        bins = np.clip(bins, 0, num_bins - 1)


        order = np.argsort(z_v)
        flat_sorted = flat[order]
        _, first_idx_in_sorted = np.unique(flat_sorted, return_index=True)
        chosen = order[first_idx_in_sorted]

        if min_points > 1:
            counts = np.bincount(flat, minlength=out_h * out_w)
            chosen = chosen[counts[flat[chosen]] >= min_points]

        target_flat = target[cam_i].reshape(-1)
        target_flat[flat[chosen]] = bins[chosen]

    return torch.from_numpy(target).long()

# -----------------------------------------------------------------------------
# Name: empty_camera_2d_heatmaps
# Type: Function
# Description: Creates zero 2D camera heatmaps for samples without usable image-space targets.
# -----------------------------------------------------------------------------
def empty_camera_2d_heatmaps(
    num_cameras: Optional[int] = None,
    num_classes: Optional[int] = None,
    out_h: Optional[int] = None,
    out_w: Optional[int] = None,
) -> torch.Tensor:

    n = int(num_cameras if num_cameras is not None else len(cfg.data.camera_names))
    classes = list(getattr(cfg.train, "camera_2d_aux_classes", ["pedestrian", "bicycle", "motorcycle", "barrier", "traffic_cone"]))
    c = int(num_classes if num_classes is not None else len(classes))
    img_h, img_w = cfg.data.img_size
    ds = max(1, int(getattr(cfg.train, "camera_2d_aux_downsample", 8)))
    h = int(out_h if out_h is not None else max(1, img_h // ds))
    w = int(out_w if out_w is not None else max(1, img_w // ds))
    return torch.zeros((n, c, h, w), dtype=torch.float32)


# -----------------------------------------------------------------------------
# Name: empty_camera_2d_instance_masks
# Type: Function
# Description: Creates empty camera instance masks used by the optional 2D mask auxiliary loss.
# -----------------------------------------------------------------------------
def empty_camera_2d_instance_masks(
    num_cameras: Optional[int] = None,
    img_h: Optional[int] = None,
    img_w: Optional[int] = None,
    downsample: Optional[int] = None,
    out_h: Optional[int] = None,
    out_w: Optional[int] = None,
) -> torch.Tensor:

    n = int(num_cameras if num_cameras is not None else len(cfg.data.camera_names))
    h_img = int(img_h if img_h is not None else cfg.data.img_size[0])
    w_img = int(img_w if img_w is not None else cfg.data.img_size[1])
    ds = max(1, int(downsample if downsample is not None else getattr(cfg.train, "camera_2d_aux_downsample", 8)))
    h = int(out_h if out_h is not None else max(1, h_img // ds))
    w = int(out_w if out_w is not None else max(1, w_img // ds))
    return torch.zeros((n, 1, h, w), dtype=torch.float32)


# -----------------------------------------------------------------------------
# Name: empty_camera_2d_box_targets
# Type: Function
# Description: Creates empty camera 2D box regression targets for the semantic head.
# -----------------------------------------------------------------------------
def empty_camera_2d_box_targets(
    num_cameras: Optional[int] = None,
    img_h: Optional[int] = None,
    img_w: Optional[int] = None,
    downsample: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:

    n = int(num_cameras if num_cameras is not None else len(cfg.data.camera_names))
    h_img = int(img_h if img_h is not None else cfg.data.img_size[0])
    w_img = int(img_w if img_w is not None else cfg.data.img_size[1])
    ds = max(1, int(downsample if downsample is not None else getattr(cfg.train, "camera_2d_aux_downsample", 8)))
    out_h = max(1, h_img // ds)
    out_w = max(1, w_img // ds)
    boxes = torch.zeros((n, 4, out_h, out_w), dtype=torch.float32)
    masks = torch.zeros((n, 1, out_h, out_w), dtype=torch.float32)
    return boxes, masks


# -----------------------------------------------------------------------------
# Name: load_camera_2d_box_targets
# Type: Function
# Description: Projects GT boxes into camera images and builds CenterNet-style 2D box targets.
# -----------------------------------------------------------------------------
def load_camera_2d_box_targets(
    nusc,
    sample: dict,
    img_h: int,
    img_w: int,
    camera_names: Optional[List[str]] = None,
    focus_classes: Optional[List[str]] = None,
    downsample: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:


    if camera_names is None:
        camera_names = list(getattr(cfg.data, "camera_names", []))
    if focus_classes is None:
        focus_classes = list(getattr(cfg.train, "camera_2d_aux_classes", cfg.head.class_names))
    focus_classes = set(str(c) for c in focus_classes)
    ds = max(1, int(downsample if downsample is not None else getattr(cfg.train, "camera_2d_aux_downsample", 8)))
    out_h = max(1, int(img_h) // ds)
    out_w = max(1, int(img_w) // ds)
    boxes = np.zeros((len(camera_names), 4, out_h, out_w), dtype=np.float32)
    masks = np.zeros((len(camera_names), 1, out_h, out_w), dtype=np.float32)
    area_map = np.zeros((len(camera_names), out_h, out_w), dtype=np.float32)

    min_box_px = float(getattr(cfg.train, "camera_2d_aux_min_box_px", 2.0))
    margin = float(getattr(cfg.train, "camera_2d_aux_projection_margin", 0.10))

    for ann_token in sample.get("anns", []):
        ann = nusc.get("sample_annotation", ann_token)
        cls_name = _category_to_det_class(ann.get("category_name", ""))
        if cls_name not in focus_classes:
            continue
        corners_global = _annotation_box_corners_global(ann)

        for cam_i, cam_name in enumerate(camera_names):
            if cam_name not in sample.get("data", {}):
                continue
            cam_sd = nusc.get("sample_data", sample["data"][cam_name])
            pts_cam = _global_points_to_camera(nusc, corners_global, cam_sd)
            z = pts_cam[:, 2]
            valid_z = z > 0.5
            if int(valid_z.sum()) < 4:
                continue
            K = _scaled_camera_intrinsic(nusc, cam_sd, img_h=img_h, img_w=img_w)
            uvw = (K @ pts_cam.T).T
            u = uvw[:, 0] / np.maximum(uvw[:, 2], 1e-6)
            v = uvw[:, 1] / np.maximum(uvw[:, 2], 1e-6)
            uv = np.stack([u, v], axis=1)[valid_z]
            if uv.size == 0 or not np.isfinite(uv).all():
                continue
            x1, y1 = float(np.min(uv[:, 0])), float(np.min(uv[:, 1]))
            x2, y2 = float(np.max(uv[:, 0])), float(np.max(uv[:, 1]))
            if x2 < -img_w * margin or x1 > img_w * (1.0 + margin):
                continue
            if y2 < -img_h * margin or y1 > img_h * (1.0 + margin):
                continue
            x1c, x2c = max(0.0, x1), min(float(img_w - 1), x2)
            y1c, y2c = max(0.0, y1), min(float(img_h - 1), y2)
            bw = x2c - x1c
            bh = y2c - y1c
            if bw < min_box_px or bh < min_box_px:
                continue
            cx_grid = ((x1c + x2c) * 0.5) / float(img_w) * out_w
            cy_grid = ((y1c + y2c) * 0.5) / float(img_h) * out_h
            ix = int(np.floor(cx_grid)); iy = int(np.floor(cy_grid))
            ix = max(0, min(out_w - 1, ix)); iy = max(0, min(out_h - 1, iy))
            area = float(bw * bh)
            if area < area_map[cam_i, iy, ix]:
                continue
            area_map[cam_i, iy, ix] = area
            boxes[cam_i, 0, iy, ix] = np.clip(cx_grid - ix, 0.0, 1.0)
            boxes[cam_i, 1, iy, ix] = np.clip(cy_grid - iy, 0.0, 1.0)
            boxes[cam_i, 2, iy, ix] = np.log(np.clip(bw / float(img_w), 1e-4, 1.0))
            boxes[cam_i, 3, iy, ix] = np.log(np.clip(bh / float(img_h), 1e-4, 1.0))
            masks[cam_i, 0, iy, ix] = 1.0
    return torch.from_numpy(boxes).float(), torch.from_numpy(masks).float()

# -----------------------------------------------------------------------------
# Name: _annotation_box_corners_global
# Type: Function
# Description: Computes global 3D corners for a nuScenes annotation box.
# -----------------------------------------------------------------------------
def _annotation_box_corners_global(ann: dict) -> np.ndarray:

    w, l, h = [float(v) for v in ann["size"]]
    local = []
    for dx in [l / 2.0, -l / 2.0]:
        for dy in [w / 2.0, -w / 2.0]:
            for dz in [h / 2.0, -h / 2.0]:
                local.append([dx, dy, dz])
    local = np.asarray(local, dtype=np.float32)
    R = Quaternion(ann["rotation"]).rotation_matrix.astype(np.float32)
    t = np.asarray(ann["translation"], dtype=np.float32)
    return (local @ R.T + t).astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _global_points_to_camera
# Type: Function
# Description: Transforms global 3D points into a camera coordinate frame for image projection.
# -----------------------------------------------------------------------------
def _global_points_to_camera(nusc, points_global: np.ndarray, cam_sd: dict) -> np.ndarray:

    cam_pose = nusc.get("ego_pose", cam_sd["ego_pose_token"])
    cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])

    pts = np.asarray(points_global, dtype=np.float32).copy()


    pts -= np.asarray(cam_pose["translation"], dtype=np.float32).reshape(1, 3)
    pts = pts @ Quaternion(cam_pose["rotation"]).rotation_matrix.astype(np.float32)


    pts -= np.asarray(cam_cs["translation"], dtype=np.float32).reshape(1, 3)
    pts = pts @ Quaternion(cam_cs["rotation"]).rotation_matrix.astype(np.float32)
    return pts.astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _scaled_camera_intrinsic
# Type: Function
# Description: Scales camera intrinsics to match the resized training image resolution.
# -----------------------------------------------------------------------------
def _scaled_camera_intrinsic(nusc, cam_sd: dict, img_h: int, img_w: int) -> np.ndarray:
    cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    K = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float32).copy()
    K[0] *= float(img_w) / float(cam_sd["width"])
    K[1] *= float(img_h) / float(cam_sd["height"])
    return K


# -----------------------------------------------------------------------------
# Name: _draw_gaussian_2d_np
# Type: Function
# Description: Draws a Gaussian peak on a camera-space heatmap target.
# -----------------------------------------------------------------------------
def _draw_gaussian_2d_np(target: np.ndarray, cx: int, cy: int, radius: int, value: float = 1.0) -> None:

    h, w = target.shape
    radius = max(1, int(radius))
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    if x1 >= x2 or y1 >= y2:
        return
    xs = np.arange(x1, x2, dtype=np.float32)
    ys = np.arange(y1, y2, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    sigma = max(float(radius) / 2.0, 1.0)
    g = np.exp(-(((xx - float(cx)) ** 2 + (yy - float(cy)) ** 2) / (2.0 * sigma * sigma))).astype(np.float32)
    np.maximum(target[y1:y2, x1:x2], g * float(value), out=target[y1:y2, x1:x2])


# -----------------------------------------------------------------------------
# Name: load_camera_2d_heatmaps
# Type: Function
# Description: Builds 2D class heatmaps by projecting nuScenes annotations into each camera image.
# -----------------------------------------------------------------------------
def load_camera_2d_heatmaps(
    nusc,
    sample: dict,
    img_h: Optional[int] = None,
    img_w: Optional[int] = None,
    camera_names: Optional[List[str]] = None,
    focus_classes: Optional[List[str]] = None,
    downsample: Optional[int] = None,
) -> torch.Tensor:


    if img_h is None or img_w is None:
        img_h, img_w = cfg.data.img_size
    img_h, img_w = int(img_h), int(img_w)

    if camera_names is None:
        camera_names = list(cfg.data.camera_names)
    if focus_classes is None:
        focus_classes = list(getattr(
            cfg.train,
            "camera_2d_aux_classes",
            ["pedestrian", "bicycle", "motorcycle", "barrier", "traffic_cone"],
        ))
    focus_classes = [str(c) for c in focus_classes]
    cls_to_ch = {name: i for i, name in enumerate(focus_classes)}

    ds = max(1, int(downsample if downsample is not None else getattr(cfg.train, "camera_2d_aux_downsample", 8)))
    out_h = max(1, img_h // ds)
    out_w = max(1, img_w // ds)
    target = np.zeros((len(camera_names), len(focus_classes), out_h, out_w), dtype=np.float32)

    min_radius = int(getattr(cfg.train, "camera_2d_aux_min_radius", 1))
    max_radius = int(getattr(cfg.train, "camera_2d_aux_max_radius", 8))
    min_box_px = float(getattr(cfg.train, "camera_2d_aux_min_box_px", 2.0))
    margin = float(getattr(cfg.train, "camera_2d_aux_projection_margin", 0.10))

    for ann_token in sample.get("anns", []):
        ann = nusc.get("sample_annotation", ann_token)
        cls_name = _category_to_det_class(ann.get("category_name", ""))
        if cls_name not in cls_to_ch:
            continue

        corners_global = _annotation_box_corners_global(ann)
        ch = cls_to_ch[cls_name]

        for cam_i, cam_name in enumerate(camera_names):
            if cam_name not in sample.get("data", {}):
                continue
            cam_sd = nusc.get("sample_data", sample["data"][cam_name])
            pts_cam = _global_points_to_camera(nusc, corners_global, cam_sd)
            z = pts_cam[:, 2]
            valid_z = z > 0.5
            if int(valid_z.sum()) < 4:
                continue

            K = _scaled_camera_intrinsic(nusc, cam_sd, img_h=img_h, img_w=img_w)
            uvw = (K @ pts_cam.T).T
            u = uvw[:, 0] / np.maximum(uvw[:, 2], 1e-6)
            v = uvw[:, 1] / np.maximum(uvw[:, 2], 1e-6)
            uv = np.stack([u, v], axis=1)
            uv = uv[valid_z]
            if uv.size == 0 or not np.isfinite(uv).all():
                continue

            x1, y1 = float(np.min(uv[:, 0])), float(np.min(uv[:, 1]))
            x2, y2 = float(np.max(uv[:, 0])), float(np.max(uv[:, 1]))


            if x2 < -img_w * margin or x1 > img_w * (1.0 + margin):
                continue
            if y2 < -img_h * margin or y1 > img_h * (1.0 + margin):
                continue


            x1c, x2c = max(0.0, x1), min(float(img_w - 1), x2)
            y1c, y2c = max(0.0, y1), min(float(img_h - 1), y2)
            bw = x2c - x1c
            bh = y2c - y1c
            if bw < min_box_px or bh < min_box_px:
                continue

            cx = int(round(((x1c + x2c) * 0.5) / float(img_w) * out_w))
            cy = int(round(((y1c + y2c) * 0.5) / float(img_h) * out_h))
            cx = max(0, min(out_w - 1, cx))
            cy = max(0, min(out_h - 1, cy))

            radius_scale = float(getattr(cfg.train, "camera_2d_aux_radius_scale", 0.25))
            box_radius = int(round(max(bw / float(img_w) * out_w, bh / float(img_h) * out_h) * radius_scale))
            radius = max(min_radius, min(max_radius, box_radius))
            _draw_gaussian_2d_np(target[cam_i, ch], cx=cx, cy=cy, radius=radius, value=1.0)

    return torch.from_numpy(target).float().clamp(0.0, 1.0)

# -----------------------------------------------------------------------------
# Name: load_camera_2d_instance_masks_from_gt
# Type: Function
# Description: Builds class-agnostic image masks from projected GT boxes for the 2D mask head.
# -----------------------------------------------------------------------------
def load_camera_2d_instance_masks_from_gt(
    nusc,
    sample: dict,
    img_h: Optional[int] = None,
    img_w: Optional[int] = None,
    camera_names: Optional[List[str]] = None,
    focus_classes: Optional[List[str]] = None,
    downsample: Optional[int] = None,
) -> torch.Tensor:


    if img_h is None or img_w is None:
        img_h, img_w = cfg.data.img_size
    img_h, img_w = int(img_h), int(img_w)

    if camera_names is None:
        camera_names = list(cfg.data.camera_names)
    if focus_classes is None:
        focus_classes = list(getattr(
            cfg.train,
            "camera_2d_mask_classes",
            getattr(cfg.train, "camera_2d_aux_classes", cfg.head.class_names),
        ))
    focus_classes = set(str(c) for c in focus_classes)

    ds = max(1, int(downsample if downsample is not None else getattr(cfg.train, "camera_2d_aux_downsample", 8)))
    out_h = max(1, img_h // ds)
    out_w = max(1, img_w // ds)
    target = np.zeros((len(camera_names), 1, out_h, out_w), dtype=np.float32)

    min_box_px = float(getattr(cfg.train, "camera_2d_aux_min_box_px", 2.0))
    margin = float(getattr(cfg.train, "camera_2d_aux_projection_margin", 0.10))
    shrink = float(getattr(cfg.train, "camera_2d_mask_box_shrink", 0.10))
    shrink = float(np.clip(shrink, 0.0, 0.45))
    soft_edge = float(getattr(cfg.train, "camera_2d_mask_soft_edge", 0.25))
    soft_edge = float(np.clip(soft_edge, 0.0, 0.75))
    min_cells = int(getattr(cfg.train, "camera_2d_mask_min_cells", 1))
    min_cells = max(1, min_cells)

    for ann_token in sample.get("anns", []):
        ann = nusc.get("sample_annotation", ann_token)
        cls_name = _category_to_det_class(ann.get("category_name", ""))
        if cls_name not in focus_classes:
            continue

        corners_global = _annotation_box_corners_global(ann)

        for cam_i, cam_name in enumerate(camera_names):
            if cam_name not in sample.get("data", {}):
                continue
            cam_sd = nusc.get("sample_data", sample["data"][cam_name])
            pts_cam = _global_points_to_camera(nusc, corners_global, cam_sd)
            z = pts_cam[:, 2]
            valid_z = z > 0.5
            if int(valid_z.sum()) < 4:
                continue

            K = _scaled_camera_intrinsic(nusc, cam_sd, img_h=img_h, img_w=img_w)
            uvw = (K @ pts_cam.T).T
            u = uvw[:, 0] / np.maximum(uvw[:, 2], 1e-6)
            v = uvw[:, 1] / np.maximum(uvw[:, 2], 1e-6)
            uv = np.stack([u, v], axis=1)[valid_z]
            if uv.size == 0 or not np.isfinite(uv).all():
                continue

            x1, y1 = float(np.min(uv[:, 0])), float(np.min(uv[:, 1]))
            x2, y2 = float(np.max(uv[:, 0])), float(np.max(uv[:, 1]))

            if x2 < -img_w * margin or x1 > img_w * (1.0 + margin):
                continue
            if y2 < -img_h * margin or y1 > img_h * (1.0 + margin):
                continue

            x1c, x2c = max(0.0, x1), min(float(img_w - 1), x2)
            y1c, y2c = max(0.0, y1), min(float(img_h - 1), y2)
            bw = x2c - x1c
            bh = y2c - y1c
            if bw < min_box_px or bh < min_box_px:
                continue


            if shrink > 0.0:
                cx = 0.5 * (x1c + x2c)
                cy = 0.5 * (y1c + y2c)
                bw_s = max(min_box_px, bw * (1.0 - 2.0 * shrink))
                bh_s = max(min_box_px, bh * (1.0 - 2.0 * shrink))
                x1c, x2c = cx - 0.5 * bw_s, cx + 0.5 * bw_s
                y1c, y2c = cy - 0.5 * bh_s, cy + 0.5 * bh_s
                x1c, x2c = max(0.0, x1c), min(float(img_w - 1), x2c)
                y1c, y2c = max(0.0, y1c), min(float(img_h - 1), y2c)

            gx1 = int(np.floor(x1c / float(img_w) * out_w))
            gx2 = int(np.ceil (x2c / float(img_w) * out_w))
            gy1 = int(np.floor(y1c / float(img_h) * out_h))
            gy2 = int(np.ceil (y2c / float(img_h) * out_h))

            gx1 = max(0, min(out_w - 1, gx1))
            gy1 = max(0, min(out_h - 1, gy1))
            gx2 = max(gx1 + min_cells, min(out_w, gx2))
            gy2 = max(gy1 + min_cells, min(out_h, gy2))
            if gx1 >= gx2 or gy1 >= gy2:
                continue

            if soft_edge > 0.0:
                ex1, ex2 = max(0, gx1 - 1), min(out_w, gx2 + 1)
                ey1, ey2 = max(0, gy1 - 1), min(out_h, gy2 + 1)
                np.maximum(target[cam_i, 0, ey1:ey2, ex1:ex2], soft_edge, out=target[cam_i, 0, ey1:ey2, ex1:ex2])
            np.maximum(target[cam_i, 0, gy1:gy2, gx1:gx2], 1.0, out=target[cam_i, 0, gy1:gy2, gx1:gx2])

    return torch.from_numpy(target).float().clamp(0.0, 1.0)


# -----------------------------------------------------------------------------
# Name: LidarAuxHead
# Type: Class
# Description: Predicts LiDAR-derived BEV occupancy from fused features as an auxiliary training signal.
# -----------------------------------------------------------------------------
class LidarAuxHead(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: LidarAuxHead.__init__
    # Type: Method
    # Description: Initializes LidarAuxHead with the layers, buffers, or state needed by LiDAR auxiliary-supervision pipeline that teaches the camera and fused BEV features during training.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels: int):
        super().__init__()
        hidden = max(32, in_channels // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        nn.init.constant_(self.net[-1].bias, float(getattr(cfg.train, "aux_head_init_bias", -3.0)))

    # -----------------------------------------------------------------------------
    # Name: LidarAuxHead.forward
    # Type: Method
    # Description: Runs LidarAuxHead on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, fused_bev: torch.Tensor) -> torch.Tensor:
        return self.net(fused_bev)


# -----------------------------------------------------------------------------
# Name: CameraLidarFocusHead
# Type: Class
# Description: Predicts LiDAR/GT focus targets from camera BEV features to improve camera attention on objects.
# -----------------------------------------------------------------------------
class CameraLidarFocusHead(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: CameraLidarFocusHead.__init__
    # Type: Method
    # Description: Initializes CameraLidarFocusHead with the layers, buffers, or state needed by LiDAR auxiliary-supervision pipeline that teaches the camera and fused BEV features during training.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels: int):
        super().__init__()
        hidden = max(32, in_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        nn.init.constant_(self.net[-1].bias, float(getattr(cfg.train, "aux_head_init_bias", -3.0)))

    # -----------------------------------------------------------------------------
    # Name: CameraLidarFocusHead.forward
    # Type: Method
    # Description: Runs CameraLidarFocusHead on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, cam_bev: torch.Tensor) -> torch.Tensor:
        return self.net(cam_bev)


# -----------------------------------------------------------------------------
# Name: _bce_dice_loss
# Type: Function
# Description: Combines BCE and Dice terms for sparse occupancy-style auxiliary targets.
# -----------------------------------------------------------------------------
def _bce_dice_loss(pred_logits: torch.Tensor, target_occ: torch.Tensor, pos_weight_value: float, dice_weight: float) -> torch.Tensor:
    if target_occ.dim() == 3:
        target_occ = target_occ.unsqueeze(1)

    target_occ = target_occ.to(device=pred_logits.device, dtype=pred_logits.dtype)

    if target_occ.shape[-2:] != pred_logits.shape[-2:]:
        target_occ = F.interpolate(target_occ, size=pred_logits.shape[-2:], mode="nearest")

    pos_weight = torch.tensor([float(pos_weight_value)], device=pred_logits.device, dtype=pred_logits.dtype)
    bce = F.binary_cross_entropy_with_logits(pred_logits, target_occ, pos_weight=pos_weight)

    prob = torch.sigmoid(pred_logits)
    smooth = 1.0
    inter = (prob * target_occ).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target_occ.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + smooth) / (union + smooth))
    return bce + float(dice_weight) * dice.mean()


# -----------------------------------------------------------------------------
# Name: compute_lidar_aux_loss
# Type: Function
# Description: Computes the fused-BEV LiDAR occupancy loss that regularizes the detector during training.
# -----------------------------------------------------------------------------
def compute_lidar_aux_loss(pred_logits: torch.Tensor, target_occ: torch.Tensor) -> torch.Tensor:


    return _bce_dice_loss(
        pred_logits,
        target_occ,
        pos_weight_value=float(getattr(cfg.train, "lidar_aux_pos_weight", 4.0)),
        dice_weight=float(getattr(cfg.train, "lidar_aux_dice_weight", 0.5)),
    )


# -----------------------------------------------------------------------------
# Name: compute_lidar_focus_loss
# Type: Function
# Description: Computes the camera-BEV focus loss that encourages camera features around object evidence.
# -----------------------------------------------------------------------------
def compute_lidar_focus_loss(pred_logits: torch.Tensor, target_occ: torch.Tensor) -> torch.Tensor:

    return _bce_dice_loss(
        pred_logits,
        target_occ,
        pos_weight_value=float(getattr(cfg.train, "camera_lidar_focus_pos_weight", 8.0)),
        dice_weight=float(getattr(cfg.train, "camera_lidar_focus_dice_weight", 0.75)),
    )


# -----------------------------------------------------------------------------
# Name: _depth_bin_centers_m
# Type: Function
# Description: Returns metric depth-bin centers used to compare predicted and target depth distributions.
# -----------------------------------------------------------------------------
def _depth_bin_centers_m(device, dtype=torch.float32, num_bins: Optional[int] = None) -> torch.Tensor:

    d_min, d_max, d_step = [float(v) for v in cfg.camera.d_bound]


    bins = torch.arange(d_min, d_max, d_step, device=device, dtype=dtype) + float(d_step) * 0.5
    if num_bins is not None and bins.numel() != int(num_bins):
        bins = torch.linspace(
            d_min + float(d_step) * 0.5,
            d_max - float(d_step) * 0.5,
            int(num_bins),
            device=device,
            dtype=dtype,
        )
    return bins


# -----------------------------------------------------------------------------
# Name: _prepare_depth_target_like_logits
# Type: Function
# Description: Resizes depth targets to the same spatial shape as DepthNet logits.
# -----------------------------------------------------------------------------
def _prepare_depth_target_like_logits(pred_depth_logits: torch.Tensor, target_depth: torch.Tensor) -> torch.Tensor:

    if target_depth.dim() == 3:
        target_depth = target_depth.unsqueeze(0)
    target = target_depth.to(device=pred_depth_logits.device, dtype=torch.long)

    if target.shape[-2:] != pred_depth_logits.shape[-2:]:
        B, N = target.shape[:2]
        target_f = target.reshape(B * N, 1, target.shape[-2], target.shape[-1]).float()
        target_f = F.interpolate(target_f, size=pred_depth_logits.shape[-2:], mode="nearest")
        target = target_f.reshape(B, N, pred_depth_logits.shape[-2], pred_depth_logits.shape[-1]).long()
    return target


# -----------------------------------------------------------------------------
# Name: _soft_depth_target
# Type: Function
# Description: Builds a soft depth-bin distribution around LiDAR depth for smoother supervision.
# -----------------------------------------------------------------------------
def _soft_depth_target(target_bins: torch.Tensor, num_bins: int, sigma_bins: float) -> torch.Tensor:

    sigma = max(0.25, float(sigma_bins))
    idx = torch.arange(num_bins, device=target_bins.device, dtype=torch.float32).view(1, num_bins)
    t = target_bins.to(dtype=torch.float32).view(-1, 1)
    dist = idx - t
    soft = torch.exp(-0.5 * (dist / sigma) ** 2)
    soft = soft / soft.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return soft


# -----------------------------------------------------------------------------
# Name: compute_depth_aux_loss
# Type: Function
# Description: Computes LiDAR depth supervision for the camera depth network.
# -----------------------------------------------------------------------------
def compute_depth_aux_loss(pred_depth_logits: torch.Tensor, target_depth: torch.Tensor) -> torch.Tensor:


    if pred_depth_logits is None:
        return torch.zeros((), device=target_depth.device if isinstance(target_depth, torch.Tensor) else 'cpu')

    ignore_index = int(getattr(cfg.train, "depth_aux_ignore_index", -1))
    target = _prepare_depth_target_like_logits(pred_depth_logits, target_depth)
    valid = target != ignore_index
    if int(valid.sum().item()) == 0:
        return pred_depth_logits.sum() * 0.0

    B, N, D, H, W = pred_depth_logits.shape
    logits = pred_depth_logits.float()
    logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)

    logits_flat = logits.permute(0, 1, 3, 4, 2).reshape(-1, D)
    target_flat = target.reshape(-1)
    valid_flat = target_flat != ignore_index
    logits_v = logits_flat[valid_flat]
    target_v = target_flat[valid_flat].clamp(0, D - 1)

    hard_w = float(getattr(cfg.train, "depth_aux_hard_ce_weight", 0.25))
    soft_w = float(getattr(cfg.train, "depth_aux_soft_ce_weight", 1.0))
    sigma_bins = float(getattr(cfg.train, "depth_aux_soft_sigma_bins", 2.0))

    loss_parts = []
    if soft_w > 0.0:
        soft_t = _soft_depth_target(target_v, D, sigma_bins=sigma_bins).to(dtype=logits_v.dtype)
        log_prob = F.log_softmax(logits_v, dim=1)
        soft_ce = -(soft_t * log_prob).sum(dim=1).mean()
        loss_parts.append(soft_w * soft_ce)

    if hard_w > 0.0:
        hard_ce = F.cross_entropy(
            logits_v,
            target_v,
            label_smoothing=float(getattr(cfg.train, "depth_aux_label_smoothing", 0.02)),
        )
        loss_parts.append(hard_w * hard_ce)

    l1_weight = float(getattr(cfg.train, "depth_aux_l1_weight", 0.25))
    if l1_weight > 0.0:
        bins_m = _depth_bin_centers_m(logits.device, dtype=torch.float32, num_bins=D)
        temp = max(0.10, float(getattr(cfg.train, "depth_aux_expected_temp", 0.50)))
        prob = torch.softmax(logits / temp, dim=2)
        pred_depth_m = (prob * bins_m.view(1, 1, D, 1, 1)).sum(dim=2)
        target_depth_m = bins_m[target.clamp(0, D - 1)]

        beta_m = float(getattr(cfg.train, "depth_aux_l1_beta_m", 2.0))
        l1 = F.smooth_l1_loss(
            pred_depth_m[valid],
            target_depth_m[valid].to(device=pred_depth_m.device, dtype=torch.float32),
            beta=max(1e-3, beta_m),
            reduction="mean",
        )
        loss_parts.append(l1_weight * l1)

    if not loss_parts:
        return pred_depth_logits.sum() * 0.0

    loss = torch.stack([x if x.dim() == 0 else x.mean() for x in loss_parts]).sum()
    return torch.nan_to_num(loss, nan=0.0, posinf=20.0, neginf=0.0).clamp(0.0, 20.0)


# -----------------------------------------------------------------------------
# Name: compute_depth_aux_metrics
# Type: Function
# Description: Reports depth auxiliary accuracy and error metrics for debugging training quality.
# -----------------------------------------------------------------------------
def compute_depth_aux_metrics(pred_depth_logits: torch.Tensor, target_depth: torch.Tensor) -> dict:


    out = {"mae_m": 0.0, "exp_mae_m": 0.0, "acc_thr": 0.0, "valid": 0}
    if pred_depth_logits is None or target_depth is None:
        return out
    try:
        ignore_index = int(getattr(cfg.train, "depth_aux_ignore_index", -1))
        target = _prepare_depth_target_like_logits(pred_depth_logits, target_depth)
        valid = target != ignore_index
        valid_count = int(valid.sum().item())
        out["valid"] = valid_count
        if valid_count <= 0:
            return out

        _, _, D, _, _ = pred_depth_logits.shape
        logits = torch.nan_to_num(pred_depth_logits.float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        bins_m = _depth_bin_centers_m(logits.device, dtype=torch.float32, num_bins=D)
        target_depth_m = bins_m[target.clamp(0, D - 1)]

        pred_bin = logits.argmax(dim=2)
        pred_arg_m = bins_m[pred_bin]
        err_arg = (pred_arg_m[valid] - target_depth_m[valid].float()).abs()
        out["mae_m"] = float(err_arg.mean().detach().cpu().item())

        temp = max(0.10, float(getattr(cfg.train, "depth_aux_expected_temp", 0.50)))
        prob = torch.softmax(logits / temp, dim=2)
        pred_exp_m = (prob * bins_m.view(1, 1, D, 1, 1)).sum(dim=2)
        err_exp = (pred_exp_m[valid] - target_depth_m[valid].float()).abs()
        out["exp_mae_m"] = float(err_exp.mean().detach().cpu().item())

        thr = float(getattr(cfg.train, "depth_aux_metric_acc_thr_m", 2.0))
        out["acc_thr"] = float((err_arg <= thr).float().mean().detach().cpu().item())
    except Exception:
        return out
    return out

# -----------------------------------------------------------------------------
# Name: compute_camera_2d_aux_loss
# Type: Function
# Description: Computes the camera semantic heatmap loss that trains image-space object cues.
# -----------------------------------------------------------------------------
def compute_camera_2d_aux_loss(pred_logits: torch.Tensor, target_heatmaps: torch.Tensor) -> torch.Tensor:

    if target_heatmaps.dim() == 4:
        target_heatmaps = target_heatmaps.unsqueeze(0)

    logits = pred_logits.float()
    logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)

    target = target_heatmaps.to(device=logits.device, dtype=torch.float32)
    target = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    if target.shape[-2:] != logits.shape[-2:]:
        B, N, C = target.shape[:3]
        target = target.reshape(B * N, C, target.shape[-2], target.shape[-1])
        target = F.interpolate(target, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        target = target.reshape(B, N, C, logits.shape[-2], logits.shape[-1]).clamp(0.0, 1.0)

    eps = 1e-4
    prob = torch.sigmoid(logits).clamp(eps, 1.0 - eps)
    alpha = float(getattr(cfg.train, "camera_2d_aux_focal_alpha", 2.0))
    beta  = float(getattr(cfg.train, "camera_2d_aux_focal_beta",  4.0))

    pos_loss = -(target * torch.log(prob) * ((1.0 - prob) ** alpha))
    neg_loss = -(((1.0 - target) ** beta) * torch.log(1.0 - prob) * (prob ** alpha))

    weights = getattr(cfg.train, "camera_2d_aux_class_weights", None)
    if weights is not None:
        weights = torch.tensor(weights, device=logits.device, dtype=torch.float32)
        if weights.numel() == logits.shape[2]:
            weights = weights.view(1, 1, -1, 1, 1)
            neg_factor = float(getattr(cfg.train, "camera_2d_aux_neg_weight_factor", 0.10))
            pos_loss = pos_loss * weights
            neg_loss = neg_loss * (1.0 + (weights - 1.0) * neg_factor)

    pos_mass = target.sum().clamp(min=1.0)
    neg_mask = (target <= 1e-4).float()
    neg_mass = neg_mask.sum().clamp(min=1.0)

    pos_term = pos_loss.sum() / pos_mass

    norm_mode = str(getattr(cfg.train, "camera_2d_aux_neg_normalizer", "neg")).strip().lower()
    neg_denom = pos_mass if norm_mode in {"pos", "positive", "pos_mass"} else neg_mass
    neg_term = (neg_loss * neg_mask).sum() / neg_denom

    hard_term = torch.zeros((), device=logits.device, dtype=torch.float32)
    hard_frac = float(getattr(cfg.train, "camera_2d_aux_hard_negative_fraction", 0.0))
    hard_min  = int(getattr(cfg.train, "camera_2d_aux_hard_negative_min", 128))
    hard_w    = float(getattr(cfg.train, "camera_2d_aux_hard_negative_weight", 0.0))
    if hard_frac > 0.0 and hard_w > 0.0:
        hard_vals = (neg_loss * neg_mask).reshape(-1)
        valid_vals = hard_vals[hard_vals > 0]
        if valid_vals.numel() > 0:
            k = min(int(max(hard_min, round(float(valid_vals.numel()) * hard_frac))), int(valid_vals.numel()))
            hard_term = torch.topk(valid_vals, k=k, largest=True).values.mean()

    pos_w = float(getattr(cfg.train, "camera_2d_aux_positive_loss_weight", 1.0))
    neg_w = float(getattr(cfg.train, "camera_2d_aux_negative_loss_weight", 0.10))

    loss = pos_w * pos_term + neg_w * neg_term + hard_w * hard_term

    bg_w = float(getattr(cfg.train, "camera_2d_aux_bg_suppress_weight", 0.0))
    if bg_w > 0.0:
        bg_thr = float(getattr(cfg.train, "camera_2d_aux_bg_suppress_threshold", 0.06))
        bg_excess = F.relu(prob - bg_thr) * neg_mask
        bg_loss = (bg_excess ** 2).sum() / neg_mass
        loss = loss + bg_w * bg_loss

    mean_w = float(getattr(cfg.train, "camera_2d_aux_mean_prob_weight", 0.0))
    if mean_w > 0.0:
        loss = loss + mean_w * (prob * neg_mask).sum() / neg_mass

    return torch.nan_to_num(loss, nan=0.0, posinf=20.0, neginf=0.0).clamp(0.0, 20.0)


# -----------------------------------------------------------------------------
# Name: _resize_camera_mask_target
# Type: Function
# Description: Resizes camera mask targets to match the semantic head output resolution.
# -----------------------------------------------------------------------------
def _resize_camera_mask_target(target_masks: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:

    if target_masks.dim() == 4:
        target_masks = target_masks.unsqueeze(0)

    target = target_masks.to(device=logits.device, dtype=torch.float32)
    target = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    if target.shape[-2:] != logits.shape[-2:]:
        B, N, C = target.shape[:3]
        target = target.reshape(B * N, C, target.shape[-2], target.shape[-1])
        target = F.interpolate(target, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        target = target.reshape(B, N, C, logits.shape[-2], logits.shape[-1]).clamp(0.0, 1.0)
    return target


# -----------------------------------------------------------------------------
# Name: compute_camera_2d_mask_loss
# Type: Function
# Description: Computes the auxiliary 2D object-mask loss for camera semantic features.
# -----------------------------------------------------------------------------
def compute_camera_2d_mask_loss(pred_mask_logits: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:


    logits = pred_mask_logits.float()
    logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
    target = _resize_camera_mask_target(target_masks, logits)


    if float(target.sum().detach().cpu().item()) <= 1e-6:
        return logits.sum() * 0.0

    prob = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos_thr = float(getattr(cfg.train, "camera_2d_mask_pos_thr", 0.10))
    neg_thr = float(getattr(cfg.train, "camera_2d_mask_neg_thr", 0.01))
    pos_mask = (target >= pos_thr).float()
    neg_mask = (target <= neg_thr).float()
    pos_count = pos_mask.sum().clamp(min=1.0)
    neg_count = neg_mask.sum().clamp(min=1.0)

    pos_weight_value = float(getattr(cfg.train, "camera_2d_mask_pos_weight", 3.0))
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pos_bce = (bce_map * pos_mask).sum() / pos_count
    neg_bce_all = bce_map * neg_mask
    neg_bce = neg_bce_all.sum() / neg_count


    hard_w = float(getattr(cfg.train, "camera_2d_mask_hard_neg_weight", 0.25))
    hard_loss = logits.sum() * 0.0
    if hard_w > 0.0:
        hard_ratio = float(getattr(cfg.train, "camera_2d_mask_hard_neg_ratio", 3.0))
        hard_min = int(getattr(cfg.train, "camera_2d_mask_hard_neg_min", 256))
        flat = neg_bce_all.reshape(-1)
        n_neg = int((neg_mask.reshape(-1) > 0).sum().detach().cpu().item())
        if n_neg > 0:
            k = min(n_neg, max(hard_min, int(float(pos_count.detach().cpu().item()) * hard_ratio)))
            if k > 0:
                hard_loss = torch.topk(flat, k=k, largest=True).values.mean()

    bce_weight = float(getattr(cfg.train, "camera_2d_mask_bce_weight", 1.0))

    bce_balanced = bce_weight * (pos_weight_value * pos_bce + 0.25 * neg_bce)


    focal_w = float(getattr(cfg.train, "camera_2d_mask_focal_weight", 0.35))
    focal_loss = logits.sum() * 0.0
    if focal_w > 0.0:
        pt = prob * target + (1.0 - prob) * (1.0 - target)
        focal_map = ((1.0 - pt).clamp(0.0, 1.0) ** 2.0) * bce_map

        focal_loss = (focal_map * (pos_mask + 0.25 * neg_mask)).sum() / (pos_count + 0.25 * neg_count)

    dice_weight = float(getattr(cfg.train, "camera_2d_mask_dice_weight", 0.75))
    inter = (prob * target).sum(dim=(-2, -1))
    union = prob.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    dice = 1.0 - ((2.0 * inter + 1.0) / (union + 1.0))

    loss = bce_balanced + hard_w * hard_loss + focal_w * focal_loss + dice_weight * dice.mean()
    return torch.nan_to_num(loss, nan=0.0, posinf=20.0, neginf=0.0).clamp(0.0, 20.0)


# -----------------------------------------------------------------------------
# Name: compute_camera_2d_mask_metrics
# Type: Function
# Description: Measures camera mask quality so training logs show whether the mask head is learning.
# -----------------------------------------------------------------------------
@torch.no_grad()
def compute_camera_2d_mask_metrics(pred_mask_logits: torch.Tensor, target_masks: torch.Tensor) -> dict:

    logits = pred_mask_logits.float()
    logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
    target = _resize_camera_mask_target(target_masks, logits)
    if float(target.sum().detach().cpu().item()) <= 1e-6:
        return {"dice": 0.0, "iou": 0.0, "max": 0.0, "mean": 0.0}

    prob = torch.sigmoid(logits).clamp(0.0, 1.0)
    thr = float(getattr(cfg.train, "camera_2d_mask_metric_thr", 0.35))
    pred_bin = (prob >= thr).float()
    tgt_bin = (target >= 0.10).float()
    inter = (pred_bin * tgt_bin).sum()
    pred_sum = pred_bin.sum()
    tgt_sum = tgt_bin.sum()
    union = (pred_bin + tgt_bin - pred_bin * tgt_bin).sum()
    dice = (2.0 * inter + 1.0) / (pred_sum + tgt_sum + 1.0)
    iou = (inter + 1.0) / (union + 1.0)
    return {
        "dice": float(dice.detach().cpu().item()),
        "iou": float(iou.detach().cpu().item()),
        "max": float(prob.max().detach().cpu().item()),
        "mean": float(prob.mean().detach().cpu().item()),
    }

# -----------------------------------------------------------------------------
# Name: compute_camera_2d_box_loss
# Type: Function
# Description: Computes camera-space 2D box regression loss for the semantic head.
# -----------------------------------------------------------------------------
def compute_camera_2d_box_loss(
    pred_box_raw: torch.Tensor,
    target_boxes: torch.Tensor,
    target_masks: torch.Tensor,
) -> torch.Tensor:
    if target_boxes.dim() == 4:
        target_boxes = target_boxes.unsqueeze(0)
    if target_masks.dim() == 4:
        target_masks = target_masks.unsqueeze(0)
    pred_xy = torch.sigmoid(pred_box_raw[:, :, :2].float().clamp(-20.0, 20.0))
    pred_wh = pred_box_raw[:, :, 2:].float().clamp(-6.0, 2.0)
    pred = torch.cat([pred_xy, pred_wh], dim=2)

    target = target_boxes.to(device=pred.device, dtype=torch.float32)
    target = torch.cat([
        target[:, :, :2].clamp(0.0, 1.0),
        target[:, :, 2:].clamp(-6.0, 0.0)
    ], dim=2)
    mask = target_masks.to(device=pred.device, dtype=torch.float32).clamp(0.0, 1.0)
    if target.shape[-2:] != pred.shape[-2:]:
        B, N, C = target.shape[:3]
        target = target.reshape(B * N, C, target.shape[-2], target.shape[-1])
        target = F.interpolate(target, size=pred.shape[-2:], mode="nearest")
        target = target.reshape(B, N, C, pred.shape[-2], pred.shape[-1])
        mask = mask.reshape(B * N, 1, mask.shape[-2], mask.shape[-1])
        mask = F.interpolate(mask, size=pred.shape[-2:], mode="nearest")
        mask = mask.reshape(B, N, 1, pred.shape[-2], pred.shape[-1])
    pos = mask.sum()
    if float(pos.detach().cpu()) <= 0.0:
        return pred.sum() * 0.0
    beta = float(getattr(cfg.train, "camera_2d_box_beta", 0.05))
    loss_map = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    weights = torch.tensor([1.0, 1.0, 1.5, 1.5], device=pred.device, dtype=torch.float32).view(1, 1, 4, 1, 1)
    loss = (loss_map * weights * mask).sum() / (pos.clamp(min=1.0) * weights.sum())
    return torch.nan_to_num(loss, nan=0.0, posinf=10.0, neginf=0.0).clamp(0.0, 10.0)
