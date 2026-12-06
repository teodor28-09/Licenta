import os
import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pyquaternion import Quaternion

from config import cfg
from lidar_visualization import save_lidar_debug_views


try:
    from lidar_aux import (
        load_lidar_bev_occ,
        load_lidar_focus_occ,
        load_camera_2d_heatmaps,
        load_lidar_depth_targets,
    )
    try:
        from lidar_aux import load_camera_2d_instance_masks_from_gt
    except Exception:
        load_camera_2d_instance_masks_from_gt = None
except Exception:
    load_lidar_bev_occ = None
    load_lidar_focus_occ = None
    load_camera_2d_heatmaps = None
    load_lidar_depth_targets = None
    load_camera_2d_instance_masks_from_gt = None

IMG_MEAN = np.array(cfg.data.img_mean, dtype=np.float32)
IMG_STD  = np.array(cfg.data.img_std,  dtype=np.float32)
CAM_LABELS = [name.replace("CAM_", "") for name in cfg.data.camera_names]
CLASS_COLORS = plt.cm.tab10(np.linspace(0, 1, len(cfg.head.class_names)))
CLASS_COLOR_MAP = {n: CLASS_COLORS[i] for i, n in enumerate(cfg.head.class_names)}


# -----------------------------------------------------------------------------
# Name: _is_bottom_z_mode
# Type: Function
# Description: Checks whether visualization should interpret box z as bottom height.
# -----------------------------------------------------------------------------
def _is_bottom_z_mode() -> bool:
    mode = str(getattr(cfg.head, 'box_z_mode', 'bottom')).strip().lower()
    return mode in {'bottom', 'bottom_z', 'base', 'ground'}


# -----------------------------------------------------------------------------
# Name: _decode_center_z_from_reg
# Type: Function
# Description: Converts a regression z channel into the 3D box center used for drawing.
# -----------------------------------------------------------------------------
def _decode_center_z_from_reg(z_reg: float, height: float) -> float:


    z_val = float(z_reg)
    if _is_bottom_z_mode():
        return z_val + 0.5 * float(height)
    return z_val


# -----------------------------------------------------------------------------
# Name: _decode_size_from_reg
# Type: Function
# Description: Decodes regression size channels into metric box dimensions for drawing and validation.
# -----------------------------------------------------------------------------
def _decode_size_from_reg(size_reg, cls_idx: int, clip_min: float = -3.0, clip_max: float = 4.0):


    vals = np.asarray(size_reg, dtype=np.float32).reshape(3)
    vals = np.clip(vals, float(clip_min), float(clip_max))
    size = np.exp(vals)
    if bool(getattr(cfg.head, 'use_class_size_prior', True)):
        priors = getattr(cfg.head, 'class_size_priors', None)
        if priors is not None and int(cls_idx) < len(priors):
            prior = np.asarray(priors[int(cls_idx)], dtype=np.float32).reshape(3)
            size = size * np.maximum(prior, 1e-4)
    return [float(x) for x in size]


VIZ_MAX_SIZE_BY_CLASS = {
    'car': (5.0, 9.0, 4.0),
    'truck': (6.0, 18.0, 5.0),
    'construction_vehicle': (7.0, 20.0, 6.0),
    'bus': (6.0, 18.0, 5.0),
    'trailer': (6.0, 22.0, 5.0),
    'barrier': (3.0, 12.0, 2.0),
    'motorcycle': (2.5, 5.0, 3.0),
    'bicycle': (2.5, 5.0, 3.0),
    'pedestrian': (2.0, 3.5, 3.0),
    'traffic_cone': (1.5, 1.5, 2.0),
}


# -----------------------------------------------------------------------------
# Name: _is_plausible_for_visualization
# Type: Function
# Description: Filters obviously invalid decoded boxes so visualizations stay readable.
# -----------------------------------------------------------------------------
def _is_plausible_for_visualization(cls_name: str, w: float, l: float, h: float) -> bool:

    vals = np.asarray([w, l, h], dtype=np.float32)
    if not np.isfinite(vals).all():
        return False
    if w < 0.05 or l < 0.05 or h < 0.05:
        return False
    max_w, max_l, max_h = VIZ_MAX_SIZE_BY_CLASS.get(cls_name, (8.0, 22.0, 6.0))
    return (w <= max_w) and (l <= max_l) and (h <= max_h)


# -----------------------------------------------------------------------------
# Name: _select_viz_sample_indices
# Type: Function
# Description: Chooses which validation samples should be visualized at the end of an epoch.
# -----------------------------------------------------------------------------
def _select_viz_sample_indices(viz_dataset, epoch: int, sample_idx: Optional[int] = None) -> List[int]:

    n = len(viz_dataset)
    if n <= 0:
        return []


    if sample_idx is not None:
        return [int(sample_idx) % n]

    num_samples = max(1, int(getattr(cfg.train, 'viz_num_samples', 1)))
    num_samples = min(num_samples, n)
    mode = str(getattr(cfg.train, 'viz_sample_mode', 'fixed')).lower()

    if mode == 'random':
        rng = np.random.default_rng(int(getattr(cfg.train, 'viz_random_seed', 42)) + int(epoch))
        return rng.choice(n, size=num_samples, replace=False).astype(int).tolist()

    if mode == 'sequential':
        start = ((int(epoch) - 1) * num_samples) % n
        return [int((start + k) % n) for k in range(num_samples)]


    base = int(getattr(cfg.train, 'viz_sample_idx', 0)) % n
    return [int((base + k) % n) for k in range(num_samples)]


# -----------------------------------------------------------------------------
# Name: _to_numpy
# Type: Function
# Description: Converts PyTorch tensors or array-like values to NumPy arrays for plotting.
# -----------------------------------------------------------------------------
def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# -----------------------------------------------------------------------------
# Name: _denorm_img
# Type: Function
# Description: Restores normalized image tensors to displayable RGB values.
# -----------------------------------------------------------------------------
def _denorm_img(img_tensor):
    img = _to_numpy(img_tensor).transpose(1, 2, 0)
    return np.clip(img * IMG_STD + IMG_MEAN, 0, 1)


# -----------------------------------------------------------------------------
# Name: _box_corners_ego
# Type: Function
# Description: Computes 3D box corners in the ego frame for camera projection.
# -----------------------------------------------------------------------------
def _box_corners_ego(box: Dict) -> np.ndarray:

    cx, cy, cz = box['center']
    w, l, h = box['size']
    yaw = box.get('yaw', 0.0)


    corners = []
    for dx in [l / 2, -l / 2]:
        for dy in [w / 2, -w / 2]:
            for dz in [h / 2, -h / 2]:
                corners.append([dx, dy, dz])
    corners = np.asarray(corners, dtype=np.float32)

    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    corners = corners @ R.T
    corners += np.array([cx, cy, cz], dtype=np.float32)
    return corners


# -----------------------------------------------------------------------------
# Name: _project_ego_points_to_cam
# Type: Function
# Description: Projects ego-frame 3D points into a resized camera image.
# -----------------------------------------------------------------------------
def _project_ego_points_to_cam(points_ego: np.ndarray, K: np.ndarray, cam2ego: np.ndarray):

    if points_ego.size == 0:
        return np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,), dtype=bool)

    ego2cam = np.linalg.inv(cam2ego.astype(np.float32))
    pts_h = np.concatenate([points_ego[:, :3], np.ones((len(points_ego), 1), dtype=np.float32)], axis=1)
    pts_cam = (ego2cam @ pts_h.T).T[:, :3]

    z = pts_cam[:, 2]
    valid_z = z > 1e-3
    uvw = (K.astype(np.float32) @ pts_cam.T).T
    u = uvw[:, 0] / np.maximum(uvw[:, 2], 1e-6)
    v = uvw[:, 1] / np.maximum(uvw[:, 2], 1e-6)
    uv = np.stack([u, v], axis=1)
    return uv, z, valid_z


# -----------------------------------------------------------------------------
# Name: _project_box_to_cam
# Type: Function
# Description: Projects a 3D box into a camera view while rejecting unstable projections.
# -----------------------------------------------------------------------------
def _project_box_to_cam(box: Dict, K: np.ndarray, cam2ego: np.ndarray, img_h: int, img_w: int) -> Optional[np.ndarray]:


    corners_ego = _box_corners_ego(box)
    uv, depth, valid_z = _project_ego_points_to_cam(corners_ego, K, cam2ego)

    if uv.shape[0] != 8 or depth.shape[0] != 8:
        return None


    if valid_z.sum() < 8:
        return None

    if not np.isfinite(uv).all() or not np.isfinite(depth).all():
        return None


    if float(np.min(depth)) < 0.5:
        return None


    margin = 0.35
    in_img = (
        (uv[:, 0] > -img_w * margin) & (uv[:, 0] < img_w * (1.0 + margin)) &
        (uv[:, 1] > -img_h * margin) & (uv[:, 1] < img_h * (1.0 + margin))
    )
    if in_img.sum() < 4:
        return None


    span_x = float(np.max(uv[:, 0]) - np.min(uv[:, 0]))
    span_y = float(np.max(uv[:, 1]) - np.min(uv[:, 1]))
    if span_x > img_w * 1.8 or span_y > img_h * 1.8:
        return None

    return uv


# -----------------------------------------------------------------------------
# Name: _draw_box_2d
# Type: Function
# Description: Draws projected 3D box edges on a camera image axis.
# -----------------------------------------------------------------------------
def _draw_box_2d(ax, corners_2d: np.ndarray, color, linewidth=1.5, linestyle='-', alpha=0.9):

    if corners_2d is None:
        return
    corners_2d = np.asarray(corners_2d, dtype=np.float32)
    if corners_2d.shape[0] < 8 or corners_2d.shape[1] < 2:
        return
    if not np.isfinite(corners_2d[:, :2]).all():
        return

    edges = [
        (0, 2), (2, 6), (6, 4), (4, 0),
        (1, 3), (3, 7), (7, 5), (5, 1),
        (0, 1), (2, 3), (4, 5), (6, 7),
    ]
    for i, j in edges:
        ax.plot(
            [corners_2d[i, 0], corners_2d[j, 0]],
            [corners_2d[i, 1], corners_2d[j, 1]],
            color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha,
            clip_on=True,
        )


# -----------------------------------------------------------------------------
# Name: _draw_box_bev
# Type: Function
# Description: Draws a 3D box footprint and heading arrow in a BEV plot.
# -----------------------------------------------------------------------------
def _draw_box_bev(ax, det, color, linestyle='-', linewidth=1.5, alpha=0.95, label=None):
    cx, cy, _ = det['center']
    w, l, _   = det['size']
    yaw       = det.get('yaw', 0.0)

    corners = np.array([[-l/2, -w/2], [l/2, -w/2], [l/2, w/2], [-l/2, w/2]], dtype=np.float32)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]], dtype=np.float32)
    corners = corners @ R.T + [cx, cy]

    poly = plt.Polygon(
        corners, fill=False, edgecolor=color, linestyle=linestyle,
        linewidth=linewidth, alpha=alpha, label=label,
    )
    ax.add_patch(poly)

    head = R @ np.array([l / 2, 0.0], dtype=np.float32) + [cx, cy]
    ax.annotate('', xy=head, xytext=[cx, cy],
                arrowprops=dict(arrowstyle='->', color=color, lw=max(0.8, linewidth - 0.3), alpha=alpha))


_POST_NMS_VEHICLE_CLASSES = {
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer'
}
_POST_NMS_VRU_CLASSES = {'pedestrian', 'bicycle', 'motorcycle'}


# -----------------------------------------------------------------------------
# Name: _det_class_name
# Type: Function
# Description: Returns the detector class name stored in a detection dictionary.
# -----------------------------------------------------------------------------
def _det_class_name(det) -> str:
    cls = det.get('class', None)
    if cls is not None:
        return str(cls)
    try:
        return str(cfg.head.class_names[int(det.get('class_idx', -1))])
    except Exception:
        return ''


# -----------------------------------------------------------------------------
# Name: _det_center_distance_xy
# Type: Function
# Description: Computes BEV center distance between two detections.
# -----------------------------------------------------------------------------
def _det_center_distance_xy(a, b) -> float:
    dx = float(a['center'][0]) - float(b['center'][0])
    dy = float(a['center'][1]) - float(b['center'][1])
    return (dx * dx + dy * dy) ** 0.5


# -----------------------------------------------------------------------------
# Name: _same_class_nms_radius
# Type: Function
# Description: Returns the class-specific center-NMS radius used after decoding.
# -----------------------------------------------------------------------------
def _same_class_nms_radius(cls_name: str) -> float:

    cls_name = str(cls_name)
    if cls_name in _POST_NMS_VEHICLE_CLASSES:
        return float(getattr(cfg.train, 'post_nms_vehicle_same_radius', 1.2))
    if cls_name in _POST_NMS_VRU_CLASSES:
        return float(getattr(cfg.train, 'post_nms_vru_same_radius', 0.75))
    if cls_name == 'barrier':
        return float(getattr(cfg.train, 'post_nms_barrier_radius', 0.80))
    if cls_name == 'traffic_cone':
        return float(getattr(cfg.train, 'post_nms_traffic_cone_radius', 0.50))
    return float(getattr(cfg.train, 'post_nms_same_class_radius', 1.0))


# -----------------------------------------------------------------------------
# Name: _post_center_nms
# Type: Function
# Description: Suppresses duplicate decoded detections based on BEV center distance.
# -----------------------------------------------------------------------------
def _post_center_nms(detections, max_dets=None):


    if not bool(getattr(cfg.train, 'post_center_nms_enabled', True)):
        return detections[:max_dets] if max_dets is not None else detections
    if not detections:
        return detections

    vehicle_cross_radius = float(getattr(cfg.train, 'post_nms_vehicle_cross_radius', 1.8))
    dets = sorted(detections, key=lambda d: -float(d.get('score', 0.0)))
    kept = []

    for det in dets:
        cls = _det_class_name(det)
        suppress = False
        for old in kept:
            old_cls = _det_class_name(old)
            dist = _det_center_distance_xy(det, old)

            if cls == old_cls:
                if dist < _same_class_nms_radius(cls):
                    suppress = True
                    break

            elif cls in _POST_NMS_VEHICLE_CLASSES and old_cls in _POST_NMS_VEHICLE_CLASSES:
                if dist < vehicle_cross_radius:
                    suppress = True
                    break

        if not suppress:
            kept.append(det)
            if max_dets is not None and len(kept) >= int(max_dets):
                break

    return kept

# -----------------------------------------------------------------------------
# Name: decode_predictions
# Type: Function
# Description: Decodes model heatmap and regression outputs into BEV detection dictionaries.
# -----------------------------------------------------------------------------
def decode_predictions(pred_heat, pred_reg, score_thr=None, max_dets=None) -> List[Dict]:

    if score_thr is None:
        score_thr = getattr(cfg.train, 'viz_score_threshold', cfg.head.score_threshold)
    if max_dets is None:
        max_dets = getattr(cfg.train, 'viz_max_detections', min(cfg.head.max_detections, 100))

    heatmap = pred_heat.detach().float().cpu()
    reg = pred_reg.detach().float().cpu()
    scores = heatmap.sigmoid()

    pad = cfg.head.nms_pool_size // 2
    maxp = F.max_pool2d(scores.unsqueeze(0), cfg.head.nms_pool_size, stride=1, padding=pad).squeeze(0)
    scores = scores * (scores == maxp).float()

    pr = cfg.data.point_cloud_range
    bev_h, bev_w = cfg.data.bev_h, cfg.data.bev_w
    detections = []

    for c in range(scores.shape[0]):
        mask = scores[c] > score_thr
        ys, xs = mask.nonzero(as_tuple=True)
        s_vals = scores[c][ys, xs]
        if s_vals.numel() == 0:
            continue

        if s_vals.numel() > max_dets:
            topk = s_vals.topk(max_dets)
            ys, xs, s_vals = ys[topk.indices], xs[topk.indices], topk.values

        r = reg[:, ys, xs].numpy().T
        xs_np = xs.numpy()
        ys_np = ys.numpy()

        for j in range(len(xs_np)):
            row_x = ys_np[j]
            col_y = xs_np[j]
            cx = (row_x + r[j, 0]) / bev_h * (pr[3] - pr[0]) + pr[0]
            cy = (col_y + r[j, 1]) / bev_w * (pr[4] - pr[1]) + pr[1]

            w, l, h = _decode_size_from_reg(r[j, 3:6], c, clip_min=-3.0, clip_max=4.0)
            w = float(np.clip(w, 0.05, 30.0))
            l = float(np.clip(l, 0.05, 30.0))
            h = float(np.clip(h, 0.05, 10.0))
            cz = _decode_center_z_from_reg(r[j, 2], h)
            cz = float(np.clip(cz, pr[2], pr[5]))
            yaw = float(np.arctan2(r[j, 6], r[j, 7]))
            vx, vy = float(r[j, 8]), float(r[j, 9])

            cls_name = cfg.head.class_names[c]

            if bool(getattr(cfg.train, 'viz_filter_unrealistic_boxes', True)):
                if not _is_plausible_for_visualization(cls_name, w, l, h):
                    continue

            detections.append({
                'class': cls_name,
                'score': float(s_vals[j].item()),
                'center': [float(cx), float(cy), cz],
                'size': [w, l, h],
                'yaw': yaw,
                'velocity': [vx, vy],
            })

    detections.sort(key=lambda d: -d['score'])
    detections = _post_center_nms(detections, max_dets=max_dets)
    return detections[:max_dets]


# -----------------------------------------------------------------------------
# Name: gt_boxes_from_targets
# Type: Function
# Description: Reconstructs GT box dictionaries from generated heatmap and regression targets.
# -----------------------------------------------------------------------------
def gt_boxes_from_targets(heatmaps, reg_targets, reg_masks) -> List[Dict]:

    heatmaps_np = _to_numpy(heatmaps)
    reg_np = _to_numpy(reg_targets)
    mask_np = _to_numpy(reg_masks)[0]

    pr = cfg.data.point_cloud_range
    rows_x, cols_y = np.where(mask_np > 0.5)
    boxes = []
    for row_x, col_y in zip(rows_x, cols_y):
        cls_idx = int(np.argmax(heatmaps_np[:, row_x, col_y]))
        r = reg_np[:, row_x, col_y]
        cx = (row_x + r[0]) / cfg.data.bev_h * (pr[3] - pr[0]) + pr[0]
        cy = (col_y + r[1]) / cfg.data.bev_w * (pr[4] - pr[1]) + pr[1]
        w, l, h = _decode_size_from_reg(r[3:6], cls_idx, clip_min=-5.0, clip_max=5.0)
        cz = _decode_center_z_from_reg(r[2], h)
        yaw = float(np.arctan2(r[6], r[7]))
        boxes.append({
            'class': cfg.head.class_names[cls_idx],
            'score': 1.0,
            'center': [float(cx), float(cy), float(cz)],
            'size': [float(w), float(l), float(h)],
            'yaw': yaw,
            'velocity': [float(r[8]), float(r[9])],
        })
    return boxes


# -----------------------------------------------------------------------------
# Name: _category_to_det_class_viz
# Type: Function
# Description: Maps nuScenes category names to detector classes for visualization overlays.
# -----------------------------------------------------------------------------
def _category_to_det_class_viz(category_name: str) -> Optional[str]:

    mapping = {
        'vehicle.car': 'car',
        'vehicle.truck': 'truck',
        'vehicle.construction': 'construction_vehicle',
        'vehicle.bus': 'bus',
        'vehicle.trailer': 'trailer',
        'movable_object.barrier': 'barrier',
        'vehicle.motorcycle': 'motorcycle',
        'vehicle.bicycle': 'bicycle',
        'human.pedestrian': 'pedestrian',
        'movable_object.trafficcone': 'traffic_cone',
    }
    for prefix, cls_name in mapping.items():
        if str(category_name).startswith(prefix):
            return cls_name
    return None


# -----------------------------------------------------------------------------
# Name: _annotation_box_corners_global_viz
# Type: Function
# Description: Computes global 3D corners for a nuScenes annotation during visualization.
# -----------------------------------------------------------------------------
def _annotation_box_corners_global_viz(ann: Dict) -> np.ndarray:

    w, l, h = [float(v) for v in ann['size']]
    local = []


    for dx in [l / 2.0, -l / 2.0]:
        for dy in [w / 2.0, -w / 2.0]:
            for dz in [h / 2.0, -h / 2.0]:
                local.append([dx, dy, dz])
    local = np.asarray(local, dtype=np.float32)
    R = Quaternion(ann['rotation']).rotation_matrix.astype(np.float32)
    t = np.asarray(ann['translation'], dtype=np.float32)
    return (local @ R.T + t).astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _global_points_to_camera_viz
# Type: Function
# Description: Transforms global annotation points into a camera frame for GT projection.
# -----------------------------------------------------------------------------
def _global_points_to_camera_viz(nusc, points_global: np.ndarray, cam_sd: Dict) -> np.ndarray:


    cam_pose = nusc.get('ego_pose', cam_sd['ego_pose_token'])
    cam_cs = nusc.get('calibrated_sensor', cam_sd['calibrated_sensor_token'])

    pts = np.asarray(points_global, dtype=np.float32).copy()


    pts -= np.asarray(cam_pose['translation'], dtype=np.float32).reshape(1, 3)
    pts = pts @ Quaternion(cam_pose['rotation']).rotation_matrix.astype(np.float32)


    pts -= np.asarray(cam_cs['translation'], dtype=np.float32).reshape(1, 3)
    pts = pts @ Quaternion(cam_cs['rotation']).rotation_matrix.astype(np.float32)
    return pts.astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _scaled_camera_intrinsic_viz
# Type: Function
# Description: Scales camera intrinsics for the resized visualization image.
# -----------------------------------------------------------------------------
def _scaled_camera_intrinsic_viz(nusc, cam_sd: Dict, img_h: int, img_w: int) -> np.ndarray:
    cam_cs = nusc.get('calibrated_sensor', cam_sd['calibrated_sensor_token'])
    K = np.asarray(cam_cs['camera_intrinsic'], dtype=np.float32).copy()
    K[0] *= float(img_w) / float(cam_sd['width'])
    K[1] *= float(img_h) / float(cam_sd['height'])
    return K


# -----------------------------------------------------------------------------
# Name: _project_annotation_to_camera_viz
# Type: Function
# Description: Projects one nuScenes annotation into a camera image for GT visualization.
# -----------------------------------------------------------------------------
def _project_annotation_to_camera_viz(nusc, ann: Dict, cam_sd: Dict, img_h: int, img_w: int) -> Optional[np.ndarray]:

    corners_global = _annotation_box_corners_global_viz(ann)
    corners_cam = _global_points_to_camera_viz(nusc, corners_global, cam_sd)
    depth = corners_cam[:, 2]

    if corners_cam.shape != (8, 3):
        return None
    if not np.isfinite(corners_cam).all():
        return None
    if float(np.min(depth)) < 0.5:
        return None

    K = _scaled_camera_intrinsic_viz(nusc, cam_sd, img_h, img_w)
    uvw = (K @ corners_cam.T).T
    uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-6)

    if not np.isfinite(uv).all():
        return None

    margin = float(getattr(cfg.train, 'viz_gt_image_margin', 0.35))
    in_img = (
        (uv[:, 0] > -img_w * margin) & (uv[:, 0] < img_w * (1.0 + margin)) &
        (uv[:, 1] > -img_h * margin) & (uv[:, 1] < img_h * (1.0 + margin))
    )
    if int(in_img.sum()) < 4:
        return None

    span_x = float(np.max(uv[:, 0]) - np.min(uv[:, 0]))
    span_y = float(np.max(uv[:, 1]) - np.min(uv[:, 1]))
    if span_x > img_w * 1.8 or span_y > img_h * 1.8:
        return None

    return uv.astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _gt_camera_items_from_nuscenes
# Type: Function
# Description: Collects projected GT camera boxes directly from nuScenes annotations.
# -----------------------------------------------------------------------------
def _gt_camera_items_from_nuscenes(nusc, nusc_sample: Optional[Dict], cam_idx: int, img_h: int, img_w: int):


    if nusc is None or nusc_sample is None:
        return None

    cam_names = list(getattr(cfg.data, 'camera_names', []))
    if cam_idx >= len(cam_names):
        return []
    cam_name = cam_names[cam_idx]
    if cam_name not in nusc_sample.get('data', {}):
        return []

    cam_sd = nusc.get('sample_data', nusc_sample['data'][cam_name])
    min_pts = int(getattr(cfg.train, 'viz_gt_min_sensor_points', 0))

    items = []
    for ann_token in nusc_sample.get('anns', []):
        ann = nusc.get('sample_annotation', ann_token)
        cls_name = _category_to_det_class_viz(ann.get('category_name', ''))
        if cls_name is None:
            continue

        if min_pts > 0:
            n_pts = int(ann.get('num_lidar_pts', 0)) + int(ann.get('num_radar_pts', 0))
            if n_pts < min_pts:
                continue

        corners = _project_annotation_to_camera_viz(nusc, ann, cam_sd, img_h, img_w)
        if corners is not None:
            items.append((corners, cls_name))
    return items


# -----------------------------------------------------------------------------
# Name: _valid_radar_points
# Type: Function
# Description: Extracts finite radar points that fall inside the configured BEV range.
# -----------------------------------------------------------------------------
def _valid_radar_points(sample):
    radar = _to_numpy(sample['radar'])
    pts = radar[radar[:, 0] != 0]
    return pts


# -----------------------------------------------------------------------------
# Name: _safe_max_map
# Type: Function
# Description: Normalizes a map only when it contains a useful non-zero maximum.
# -----------------------------------------------------------------------------
def _safe_max_map(x):

    if x is None:
        return None
    arr = _to_numpy(x).astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 3:

        arr = arr.max(axis=0)
    elif arr.ndim == 4:

        arr = arr.max(axis=(0, 1))
    elif arr.ndim != 2:
        return None
    return arr


# -----------------------------------------------------------------------------
# Name: _normalize_for_overlay
# Type: Function
# Description: Normalizes an auxiliary map into a displayable overlay range.
# -----------------------------------------------------------------------------
def _normalize_for_overlay(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    m = float(np.nanmax(x)) if np.isfinite(x).any() else 0.0
    if m <= 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip(x / m, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Name: _prob_overlay
# Type: Function
# Description: Converts probability maps into colored overlays for image or BEV plots.
# -----------------------------------------------------------------------------
def _prob_overlay(x):


    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(x, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Name: _get_ref_sensor_name
# Type: Function
# Description: Chooses the reference sensor name used for auxiliary target visualization.
# -----------------------------------------------------------------------------
def _get_ref_sensor_name(nusc_sample: Optional[dict]) -> str:
    if nusc_sample is None:
        return 'LIDAR_TOP'
    if 'RADAR_FRONT' in nusc_sample.get('data', {}):
        return 'RADAR_FRONT'
    if 'LIDAR_TOP' in nusc_sample.get('data', {}):
        return 'LIDAR_TOP'
    return next(iter(nusc_sample.get('data', {'LIDAR_TOP': None}).keys()))


# -----------------------------------------------------------------------------
# Name: _compute_aux_bev_targets_for_viz
# Type: Function
# Description: Computes LiDAR and focus BEV targets for diagnostic epoch plots.
# -----------------------------------------------------------------------------
def _compute_aux_bev_targets_for_viz(sample: Dict, nusc=None, nusc_sample: Optional[dict] = None) -> Dict[str, Optional[np.ndarray]]:


    maps = {}
    ref_sensor = _get_ref_sensor_name(nusc_sample)


    maps['LiDAR occ target'] = _safe_max_map(sample.get('lidar_bev_occ', None))
    maps['Camera LiDAR focus target'] = _safe_max_map(sample.get('lidar_focus_occ', None))

    if nusc is not None and nusc_sample is not None:
        try:
            if load_lidar_bev_occ is not None:
                maps['LiDAR occ target'] = _safe_max_map(load_lidar_bev_occ(
                    nusc, nusc_sample,
                    pc_range=cfg.data.point_cloud_range,
                    bev_h=cfg.data.bev_h,
                    bev_w=cfg.data.bev_w,
                    dilate_kernel=getattr(cfg.train, 'lidar_aux_dilate_kernel', 3),
                    ref_sensor=ref_sensor,
                ))
        except Exception as e:
            print(f"[WARN] Cannot compute LiDAR occupancy target for visualization: {e}")

        try:
            if load_lidar_focus_occ is not None:
                maps['Camera LiDAR focus target'] = _safe_max_map(load_lidar_focus_occ(
                    nusc, nusc_sample,
                    pc_range=cfg.data.point_cloud_range,
                    bev_h=cfg.data.bev_h,
                    bev_w=cfg.data.bev_w,
                    dilate_kernel=getattr(cfg.train, 'camera_lidar_focus_dilate_kernel', 5),
                    ref_sensor=ref_sensor,
                    focus_classes=getattr(cfg.train, 'camera_lidar_focus_classes', None),
                ))
        except Exception as e:
            print(f"[WARN] Cannot compute camera LiDAR focus target for visualization: {e}")


    return maps


# -----------------------------------------------------------------------------
# Name: _extract_aux_prediction_maps
# Type: Function
# Description: Extracts auxiliary prediction tensors from model outputs for visualization.
# -----------------------------------------------------------------------------
def _extract_aux_prediction_maps(aux_preds: Optional[Dict]) -> Dict[str, Optional[np.ndarray]]:
    maps = {}
    if not isinstance(aux_preds, dict):
        return maps

    if 'lidar_occ' in aux_preds:
        maps['LiDAR occ pred'] = _safe_max_map(torch.sigmoid(aux_preds['lidar_occ'][0]))
    if 'camera_lidar_focus' in aux_preds:
        maps['Camera LiDAR focus pred'] = _safe_max_map(torch.sigmoid(aux_preds['camera_lidar_focus'][0]))
    return maps


# -----------------------------------------------------------------------------
# Name: draw_aux_bev_epoch_results
# Type: Function
# Description: Draws fused-BEV auxiliary predictions against LiDAR targets at epoch end.
# -----------------------------------------------------------------------------
def draw_aux_bev_epoch_results(
    sample: Dict,
    out_dir: str,
    epoch: int,
    nusc=None,
    nusc_sample: Optional[dict] = None,
    aux_preds: Optional[Dict] = None,
) -> List[str]:


    os.makedirs(out_dir, exist_ok=True)
    saved = []

    target_maps = _compute_aux_bev_targets_for_viz(sample, nusc=nusc, nusc_sample=nusc_sample)
    pred_maps = _extract_aux_prediction_maps(aux_preds)

    panels = []
    for title, m in target_maps.items():
        if m is not None:
            panels.append((title, m))
    for title, m in pred_maps.items():
        if m is not None:
            panels.append((title, m))

    if not panels:
        return []

    pr = cfg.data.point_cloud_range
    n = len(panels)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 5.1 * rows), facecolor='#080812')
    axes = np.asarray(axes).reshape(-1)

    for ax, (title, m) in zip(axes, panels):
        ax.set_facecolor('#101020')
        mm = _prob_overlay(m)
        im = ax.imshow(
            mm.T,
            extent=[pr[0], pr[3], pr[1], pr[4]],
            origin='lower',
            cmap='magma',
            alpha=0.92,
            vmin=0.0,
            vmax=1.0,
        )
        ax.plot(0, 0, 'c*', markersize=10, label='ego')
        ax.set_xlim(pr[0], pr[3])
        ax.set_ylim(pr[1], pr[4])
        ax.set_aspect('equal')
        ax.grid(color='white', alpha=0.13, linewidth=0.5)
        ax.set_xlabel('x ego [m]', color='white')
        ax.set_ylabel('y ego [m]', color='white')
        ax.tick_params(colors='white')
        ax.set_title(title, color='white', fontsize=10)
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
        cbar.ax.tick_params(colors='white')

    for ax in axes[len(panels):]:
        ax.axis('off')

    fig.suptitle(
        f"Epoch {epoch:03d} | Auxiliary BEV debug: LiDAR occ, camera focus, ray/frustum",
        color='white', fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    path = os.path.join(out_dir, f"epoch_{epoch:03d}_aux_bev_targets_preds.png")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(path)
    return saved


# -----------------------------------------------------------------------------
# Name: _compute_camera_2d_target_for_viz
# Type: Function
# Description: Builds camera 2D heatmap targets for visualization on selected samples.
# -----------------------------------------------------------------------------
def _compute_camera_2d_target_for_viz(sample: Dict, nusc=None, nusc_sample: Optional[dict] = None):
    target = sample.get('camera_2d_heatmaps', None)
    if nusc is not None and nusc_sample is not None and load_camera_2d_heatmaps is not None:
        try:
            target = load_camera_2d_heatmaps(
                nusc,
                nusc_sample,
                img_h=cfg.data.img_size[0],
                img_w=cfg.data.img_size[1],
                camera_names=cfg.data.camera_names,
                focus_classes=getattr(cfg.train, 'camera_2d_aux_classes', None),
                downsample=getattr(cfg.train, 'camera_2d_aux_downsample', 8),
            )
        except Exception as e:
            print(f"[WARN] Cannot compute camera 2D auxiliary target for visualization: {e}")
    return target


# -----------------------------------------------------------------------------
# Name: _upsample_aux_map_to_image
# Type: Function
# Description: Resizes auxiliary maps to the original camera image display size.
# -----------------------------------------------------------------------------
def _upsample_aux_map_to_image(map_2d: np.ndarray, h_img: int, w_img: int) -> np.ndarray:
    t = torch.from_numpy(np.asarray(map_2d, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(h_img, w_img), mode='bilinear', align_corners=False)
    return t[0, 0].numpy()


# -----------------------------------------------------------------------------
# Name: _draw_rect_2d
# Type: Function
# Description: Draws a 2D rectangle on a camera visualization axis.
# -----------------------------------------------------------------------------
def _draw_rect_2d(ax, xyxy, color='white', linewidth=1.2, linestyle='-', alpha=0.9, label: Optional[str] = None):

    if xyxy is None:
        return
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    vals = np.asarray([x1, y1, x2, y2], dtype=np.float32)
    if not np.isfinite(vals).all():
        return
    if x2 <= x1 or y2 <= y1:
        return
    rect = mpatches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1,
        fill=False,
        edgecolor=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        label=label,
    )
    ax.add_patch(rect)


# -----------------------------------------------------------------------------
# Name: _decode_camera2d_box_predictions_for_cam
# Type: Function
# Description: Decodes camera 2D box predictions for one camera view.
# -----------------------------------------------------------------------------
def _decode_camera2d_box_predictions_for_cam(
    heat_prob: np.ndarray,
    box_raw: np.ndarray,
    img_h: int,
    img_w: int,
    score_thr: Optional[float] = None,
    topk: Optional[int] = None,
) -> List[Dict]:


    if heat_prob is None or box_raw is None:
        return []
    heat = np.asarray(heat_prob, dtype=np.float32)
    box = np.asarray(box_raw, dtype=np.float32)
    if heat.ndim != 3 or box.ndim != 3 or box.shape[0] < 4:
        return []
    C, H, W = heat.shape
    if box.shape[-2:] != (H, W):
        return []

    if score_thr is None:
        score_thr = float(getattr(cfg.train, 'camera_2d_box_viz_score_thr', 0.25))
    if topk is None:
        topk = int(getattr(cfg.train, 'camera_2d_box_viz_topk_per_cam', 60))
    min_size = float(getattr(cfg.train, 'camera_2d_box_viz_min_size_px', 2.0))

    detections: List[Dict] = []
    for c in range(C):
        scores = np.nan_to_num(heat[c], nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
        if float(scores.max()) < float(score_thr):
            continue
        for y in range(H):
            y1w = max(0, y - 1)
            y2w = min(H, y + 2)
            for x in range(W):
                sc = float(scores[y, x])
                if sc < score_thr:
                    continue
                x1w = max(0, x - 1)
                x2w = min(W, x + 2)
                if sc < float(scores[y1w:y2w, x1w:x2w].max()) - 1e-7:
                    continue

                ox = 1.0 / (1.0 + np.exp(-float(np.clip(box[0, y, x], -20.0, 20.0))))
                oy = 1.0 / (1.0 + np.exp(-float(np.clip(box[1, y, x], -20.0, 20.0))))
                bw = float(np.exp(np.clip(box[2, y, x], -6.0, 0.0)) * float(img_w))
                bh = float(np.exp(np.clip(box[3, y, x], -6.0, 0.0)) * float(img_h))
                if not np.isfinite([ox, oy, bw, bh]).all():
                    continue
                if bw < min_size or bh < min_size:
                    continue

                cx = (float(x) + ox) / max(1.0, float(W)) * float(img_w)
                cy = (float(y) + oy) / max(1.0, float(H)) * float(img_h)
                x1 = max(0.0, cx - 0.5 * bw)
                y1 = max(0.0, cy - 0.5 * bh)
                x2 = min(float(img_w - 1), cx + 0.5 * bw)
                y2 = min(float(img_h - 1), cy + 0.5 * bh)
                if x2 <= x1 or y2 <= y1:
                    continue

                cls_name = cfg.head.class_names[c] if c < len(cfg.head.class_names) else f'class_{c}'
                detections.append({'class': cls_name, 'score': sc, 'xyxy': [x1, y1, x2, y2]})

    detections.sort(key=lambda d: -float(d.get('score', 0.0)))
    return detections[:max(1, int(topk))]

# -----------------------------------------------------------------------------
# Name: _corners_to_clipped_xyxy
# Type: Function
# Description: Converts projected 2D corners into a clipped XYXY bounding rectangle.
# -----------------------------------------------------------------------------
def _corners_to_clipped_xyxy(corners_2d: np.ndarray, img_h: int, img_w: int, min_size: float = 2.0):

    if corners_2d is None:
        return None
    pts = np.asarray(corners_2d, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 2 or not np.isfinite(pts[:, :2]).all():
        return None
    x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    x1 = max(0.0, min(float(img_w - 1), x1))
    x2 = max(0.0, min(float(img_w - 1), x2))
    y1 = max(0.0, min(float(img_h - 1), y1))
    y2 = max(0.0, min(float(img_h - 1), y2))
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return [x1, y1, x2, y2]


# -----------------------------------------------------------------------------
# Name: _gt_camera_rect_items_for_viz
# Type: Function
# Description: Builds projected GT 2D rectangles for camera-space diagnostics.
# -----------------------------------------------------------------------------
def _gt_camera_rect_items_for_viz(sample: Dict, cam_idx: int, img_h: int, img_w: int, nusc=None, nusc_sample: Optional[dict] = None):


    rects = []


    gt_cam_items = _gt_camera_items_from_nuscenes(nusc, nusc_sample, cam_idx, img_h, img_w)
    if gt_cam_items is not None:
        for corners, cls_name in gt_cam_items:
            xyxy = _corners_to_clipped_xyxy(corners, img_h, img_w)
            if xyxy is not None:
                rects.append((xyxy, cls_name))
        return rects


    boxes = sample.get('camera_2d_box_targets', None)
    masks = sample.get('camera_2d_box_masks', None)
    if boxes is None or masks is None:
        return rects

    boxes_np = _to_numpy(boxes).astype(np.float32)
    masks_np = _to_numpy(masks).astype(np.float32)
    if boxes_np.ndim != 4 or masks_np.ndim != 4 or cam_idx >= boxes_np.shape[0]:
        return rects

    box_cam = boxes_np[cam_idx]
    mask_cam = masks_np[cam_idx, 0]
    if box_cam.shape[0] < 4 or mask_cam.ndim != 2:
        return rects

    Hf, Wf = mask_cam.shape
    ys, xs = np.where(mask_cam > 0.5)
    for y, x in zip(ys, xs):
        ox = float(np.clip(box_cam[0, y, x], 0.0, 1.0))
        oy = float(np.clip(box_cam[1, y, x], 0.0, 1.0))
        bw = float(np.exp(np.clip(box_cam[2, y, x], -8.0, 0.0)) * float(img_w))
        bh = float(np.exp(np.clip(box_cam[3, y, x], -8.0, 0.0)) * float(img_h))
        if not np.isfinite([ox, oy, bw, bh]).all() or bw <= 1.0 or bh <= 1.0:
            continue
        cx = (float(x) + ox) / max(1.0, float(Wf)) * float(img_w)
        cy = (float(y) + oy) / max(1.0, float(Hf)) * float(img_h)
        xyxy = [
            max(0.0, cx - 0.5 * bw),
            max(0.0, cy - 0.5 * bh),
            min(float(img_w - 1), cx + 0.5 * bw),
            min(float(img_h - 1), cy + 0.5 * bh),
        ]
        if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
            rects.append((xyxy, 'GT'))
    return rects


# -----------------------------------------------------------------------------
# Name: _xyxy_iou_2d
# Type: Function
# Description: Computes IoU between two 2D XYXY boxes.
# -----------------------------------------------------------------------------
def _xyxy_iou_2d(a, b) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    return inter / max(1e-6, area_a + area_b - inter)


_CAMERA2D_VEHICLE_CLASSES = {'car', 'truck', 'construction_vehicle', 'bus', 'trailer'}


# -----------------------------------------------------------------------------
# Name: _camera2d_box_nms
# Type: Function
# Description: Applies NMS to decoded camera-space 2D box predictions.
# -----------------------------------------------------------------------------
def _camera2d_box_nms(dets, max_boxes=None):

    if not dets:
        return dets

    same_iou_thr = float(os.environ.get(
        'CAMERA_2D_BOX_NMS_IOU', '0.55'
    ))
    vehicle_cross_iou_thr = float(os.environ.get(
        'CAMERA_2D_BOX_VEHICLE_CROSS_NMS_IOU', '0.70'
    ))

    kept = []

    for det in sorted(dets, key=lambda d: -float(d.get('score', 0.0))):
        cls = str(det.get('class', ''))
        box = det.get('xyxy', None)

        if box is None:
            continue

        suppress = False

        for old in kept:
            old_cls = str(old.get('class', ''))
            old_box = old.get('xyxy', None)

            if old_box is None:
                continue

            iou = _xyxy_iou_2d(box, old_box)


            if cls == old_cls and iou > same_iou_thr:
                suppress = True
                break


            if cls in _CAMERA2D_VEHICLE_CLASSES and old_cls in _CAMERA2D_VEHICLE_CLASSES:
                if iou > vehicle_cross_iou_thr:
                    suppress = True
                    break

        if not suppress:
            kept.append(det)

            if max_boxes is not None and len(kept) >= int(max_boxes):
                break

    return kept


# -----------------------------------------------------------------------------
# Name: _build_camera_2d_instance_mask_from_gt_rects_for_viz
# Type: Function
# Description: Creates a visualization mask from projected GT 2D rectangles.
# -----------------------------------------------------------------------------
def _build_camera_2d_instance_mask_from_gt_rects_for_viz(
    sample: Dict,
    nusc=None,
    nusc_sample: Optional[dict] = None,
    downsample: Optional[int] = None,
):


    imgs = sample.get('imgs', None)
    if imgs is None:
        return None
    try:
        num_cams = min(6, int(len(imgs)))
        img_h = int(imgs.shape[-2])
        img_w = int(imgs.shape[-1])
    except Exception:
        return None

    ds = max(1, int(downsample if downsample is not None else getattr(cfg.train, 'camera_2d_aux_downsample', 8)))
    out_h = max(1, img_h // ds)
    out_w = max(1, img_w // ds)
    masks = np.zeros((num_cams, 1, out_h, out_w), dtype=np.float32)

    shrink = float(getattr(cfg.train, 'camera_2d_mask_box_shrink', 0.05))
    shrink = float(np.clip(shrink, 0.0, 0.45))

    for cam_idx in range(num_cams):
        rects = _gt_camera_rect_items_for_viz(
            sample, cam_idx, img_h, img_w, nusc=nusc, nusc_sample=nusc_sample
        )
        for xyxy, _cls_name in rects:
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            if x2 <= x1 or y2 <= y1:
                continue
            bw, bh = x2 - x1, y2 - y1
            x1 += bw * shrink
            x2 -= bw * shrink
            y1 += bh * shrink
            y2 -= bh * shrink
            if x2 <= x1 or y2 <= y1:
                continue

            ix1 = int(np.floor(x1 / max(1.0, float(img_w)) * out_w))
            ix2 = int(np.ceil (x2 / max(1.0, float(img_w)) * out_w))
            iy1 = int(np.floor(y1 / max(1.0, float(img_h)) * out_h))
            iy2 = int(np.ceil (y2 / max(1.0, float(img_h)) * out_h))
            ix1 = max(0, min(out_w - 1, ix1)); ix2 = max(0, min(out_w, ix2))
            iy1 = max(0, min(out_h - 1, iy1)); iy2 = max(0, min(out_h, iy2))
            if ix2 > ix1 and iy2 > iy1:
                masks[cam_idx, 0, iy1:iy2, ix1:ix2] = 1.0

    return torch.from_numpy(masks).float()


# -----------------------------------------------------------------------------
# Name: _compute_camera_2d_instance_mask_for_viz
# Type: Function
# Description: Computes the camera 2D instance-mask target used in diagnostic plots.
# -----------------------------------------------------------------------------
def _compute_camera_2d_instance_mask_for_viz(sample: Dict, nusc=None, nusc_sample: Optional[dict] = None):


    target = sample.get('camera_2d_instance_masks', None)


    if target is not None:
        try:
            arr = _to_numpy(target).astype(np.float32)
            if arr.size > 0 and float(np.nanmax(arr)) > 1e-6:
                return target
        except Exception:
            pass

    img_h = int(sample['imgs'].shape[-2]) if 'imgs' in sample else int(cfg.data.img_size[0])
    img_w = int(sample['imgs'].shape[-1]) if 'imgs' in sample else int(cfg.data.img_size[1])
    ds = max(1, int(getattr(cfg.train, 'camera_2d_aux_downsample', 8)))


    if nusc is not None and nusc_sample is not None and load_camera_2d_instance_masks_from_gt is not None:
        try:
            return load_camera_2d_instance_masks_from_gt(
                nusc,
                nusc_sample,
                img_h=img_h,
                img_w=img_w,
                camera_names=list(cfg.data.camera_names),
                downsample=ds,
            )
        except Exception as e:
            print(f"[WARN] Cannot compute camera 2D instance-mask target for visualization from lidar_aux: {e}")


    if nusc is not None and nusc_sample is not None:
        try:
            return _build_camera_2d_instance_mask_from_gt_rects_for_viz(
                sample, nusc=nusc, nusc_sample=nusc_sample, downsample=ds
            )
        except Exception as e:
            print(f"[WARN] Cannot rebuild camera 2D instance mask for visualization: {e}")

    return target


# -----------------------------------------------------------------------------
# Name: draw_camera_2d_instance_mask_epoch_results
# Type: Function
# Description: Draws predicted and target camera instance masks for epoch diagnostics.
# -----------------------------------------------------------------------------
def draw_camera_2d_instance_mask_epoch_results(
    sample: Dict,
    out_dir: str,
    epoch: int,
    aux_preds: Optional[Dict] = None,
    nusc=None,
    nusc_sample: Optional[dict] = None,
) -> List[str]:


    os.makedirs(out_dir, exist_ok=True)
    saved = []
    target = _compute_camera_2d_instance_mask_for_viz(sample, nusc=nusc, nusc_sample=nusc_sample)
    target_np = _to_numpy(target).astype(np.float32) if target is not None else None

    pred_np = None
    if isinstance(aux_preds, dict) and 'camera_2d_mask' in aux_preds:
        pred_np = torch.sigmoid(aux_preds['camera_2d_mask'][0]).detach().float().cpu().numpy()

    if target_np is None and pred_np is None:
        return []

    imgs = sample['imgs']
    num_cams = min(6, len(imgs))
    fig, axes = plt.subplots(2, num_cams, figsize=(3.8 * num_cams, 7.2), facecolor='#080812')
    if num_cams == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for cam_idx in range(num_cams):
        img = _denorm_img(imgs[cam_idx])
        h_img, w_img = img.shape[:2]

        ax_t = axes[0, cam_idx]
        ax_t.imshow(img)
        tmax = 0.0
        if target_np is not None and target_np.ndim == 4 and cam_idx < target_np.shape[0]:
            m = np.squeeze(target_np[cam_idx])
            if m.ndim == 2 and float(m.max()) > 1e-6:
                tmax = float(m.max())
                up = _upsample_aux_map_to_image(_prob_overlay(m), h_img, w_img)
                ax_t.imshow(up, cmap='viridis', alpha=0.55, vmin=0, vmax=1)
        ax_t.set_title(f"{CAM_LABELS[cam_idx]} mask target | max={tmax:.2f}", color='white', fontsize=8)
        ax_t.set_xlim(0, w_img); ax_t.set_ylim(h_img, 0); ax_t.axis('off')

        ax_p = axes[1, cam_idx]
        ax_p.imshow(img)
        pmax = 0.0; pmean = 0.0
        if pred_np is not None and pred_np.ndim == 4 and cam_idx < pred_np.shape[0]:
            m = np.squeeze(pred_np[cam_idx])
            if m.ndim == 2:
                pmax = float(np.nanmax(m)); pmean = float(np.nanmean(m))
                if pmax > 1e-6:
                    up = _upsample_aux_map_to_image(_prob_overlay(m), h_img, w_img)
                    ax_p.imshow(up, cmap='viridis', alpha=0.55, vmin=0, vmax=1)
        ax_p.set_title(f"{CAM_LABELS[cam_idx]} pred mask | max={pmax:.2f} mean={pmean:.3f}", color='white', fontsize=8)
        ax_p.set_xlim(0, w_img); ax_p.set_ylim(h_img, 0); ax_p.axis('off')

    fig.suptitle(f"Epoch {epoch:03d} | Camera 2D mask target vs prediction", color='white', fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    path = os.path.join(out_dir, f"epoch_{epoch:03d}_camera2d_instance_masks.png")
    fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(path)
    return saved

# -----------------------------------------------------------------------------
# Name: draw_camera_2d_aux_epoch_results
# Type: Function
# Description: Draws camera 2D semantic predictions and targets for selected samples.
# -----------------------------------------------------------------------------
def draw_camera_2d_aux_epoch_results(
    sample: Dict,
    out_dir: str,
    epoch: int,
    nusc=None,
    nusc_sample: Optional[dict] = None,
    aux_preds: Optional[Dict] = None,
) -> List[str]:


    os.makedirs(out_dir, exist_ok=True)
    saved = []

    target = _compute_camera_2d_target_for_viz(sample, nusc=nusc, nusc_sample=nusc_sample)
    target_np = _to_numpy(target).astype(np.float32) if target is not None else None

    pred_np = None
    if isinstance(aux_preds, dict) and 'camera_2d' in aux_preds:

        pred_np = torch.sigmoid(aux_preds['camera_2d'][0]).detach().float().cpu().numpy()


    target_box_np = None
    target_box_mask_np = None

    pred_box_np = None
    if isinstance(aux_preds, dict) and 'camera_2d_box' in aux_preds:

        pred_box_np = aux_preds['camera_2d_box'][0].detach().float().cpu().numpy()

    if target_np is None and pred_np is None and target_box_np is None and pred_box_np is None:
        return []

    imgs = sample['imgs']
    num_cams = min(6, len(imgs))

    fig, axes = plt.subplots(2, num_cams, figsize=(3.8 * num_cams, 7.2), facecolor='#080812')
    if num_cams == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for cam_idx in range(num_cams):
        img = _denorm_img(imgs[cam_idx])
        h_img, w_img = img.shape[:2]


        ax_t = axes[0, cam_idx]
        ax_t.imshow(img)
        if target_np is not None and target_np.ndim == 4 and cam_idx < target_np.shape[0]:
            m = target_np[cam_idx].max(axis=0)
            if float(m.max()) > 1e-6:
                up = _upsample_aux_map_to_image(_prob_overlay(m), h_img, w_img)
                ax_t.imshow(up, cmap='magma', alpha=0.55, vmin=0, vmax=1)


        gt_rects = []
        if not gt_rects:
            gt_rects = _gt_camera_rect_items_for_viz(sample, cam_idx, h_img, w_img, nusc=nusc, nusc_sample=nusc_sample)
        for xyxy, cls_name in gt_rects[:80]:
            _draw_rect_2d(ax_t, xyxy, color='white', linewidth=1.1, linestyle='--', alpha=0.85)

        ax_t.set_title(f"{CAM_LABELS[cam_idx]} target 2D | GT boxes={len(gt_rects)}", color='white', fontsize=8)
        ax_t.set_xlim(0, w_img)
        ax_t.set_ylim(h_img, 0)
        ax_t.axis('off')


        ax_p = axes[1, cam_idx]
        ax_p.imshow(img)
        if pred_np is not None and pred_np.ndim == 4 and cam_idx < pred_np.shape[0]:
            m_raw = pred_np[cam_idx].max(axis=0)


            if float(m_raw.max()) > 1e-6:
                up = _upsample_aux_map_to_image(_normalize_for_overlay(m_raw), h_img, w_img)
                ax_p.imshow(up, cmap='magma', alpha=0.55, vmin=0, vmax=1)
            pred_boxes = []
            if pred_box_np is not None and pred_box_np.ndim == 4 and cam_idx < pred_box_np.shape[0]:
                pred_boxes = _decode_camera2d_box_predictions_for_cam(
                    pred_np[cam_idx], pred_box_np[cam_idx], h_img, w_img
                )
                for det in pred_boxes:
                    color = CLASS_COLOR_MAP.get(det.get('class', ''), 'lime')
                    _draw_rect_2d(ax_p, det['xyxy'], color=color, linewidth=1.2, linestyle='-', alpha=0.90)
                    x1, y1, x2, y2 = det['xyxy']
                    ax_p.text(
                        x1, max(0.0, y1 - 2.0),
                        f"{str(det.get('class', 'obj'))[:3]} {float(det.get('score', 0.0)):.2f}",
                        color='white', fontsize=5,
                        bbox=dict(facecolor='black', alpha=0.45, edgecolor='none', pad=1),
                        clip_on=True,
                    )


            for xyxy, _cls_name in gt_rects[:80]:
                _draw_rect_2d(ax_p, xyxy, color='white', linewidth=0.7, linestyle='--', alpha=0.55)

            ax_p.set_title(
                f"{CAM_LABELS[cam_idx]} pred 2D | max={float(m_raw.max()):.2f} mean={float(m_raw.mean()):.3f} boxes={len(pred_boxes)}",
                color='white', fontsize=8,
            )
        else:
            ax_p.set_title(f"{CAM_LABELS[cam_idx]} pred 2D", color='white', fontsize=8)
        ax_p.set_xlim(0, w_img)
        ax_p.set_ylim(h_img, 0)
        ax_p.axis('off')

    cls_names = ', '.join(getattr(cfg.train, 'camera_2d_aux_classes', []))
    fig.suptitle(
        f"Epoch {epoch:03d} | Camera 2D auxiliary heatmaps: {cls_names}",
        color='white', fontsize=11,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    path = os.path.join(out_dir, f"epoch_{epoch:03d}_camera2d_aux_targets_preds.png")
    fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(path)
    return saved


# -----------------------------------------------------------------------------
# Name: draw_camera_epoch_results
# Type: Function
# Description: Draws camera images with projected predictions and GT boxes.
# -----------------------------------------------------------------------------
def draw_camera_epoch_results(
    sample: Dict,
    detections: List[Dict],
    gt_boxes: List[Dict],
    out_dir: str,
    epoch: int,
    nusc=None,
    nusc_sample: Optional[Dict] = None,
) -> List[str]:

    os.makedirs(out_dir, exist_ok=True)
    saved = []

    imgs = sample['imgs']
    intrinsics = _to_numpy(sample['intrinsics'])
    cam2ego = _to_numpy(sample['cam2ego'])
    radar_pts = _valid_radar_points(sample)
    max_radar = int(getattr(cfg.train, 'viz_radar_max_points', 1000))
    if len(radar_pts) > max_radar:

        idx = np.linspace(0, len(radar_pts) - 1, max_radar).astype(np.int64)
        radar_pts = radar_pts[idx]
    radar_dist = np.linalg.norm(radar_pts[:, :3], axis=1) if len(radar_pts) else np.zeros((0,))

    fig_grid, axes = plt.subplots(2, 3, figsize=(18, 7), facecolor='#080812')
    axes = axes.flatten()

    for cam_idx in range(min(6, len(imgs))):
        img = _denorm_img(imgs[cam_idx])
        h_img, w_img = img.shape[:2]
        K = intrinsics[cam_idx]
        E = cam2ego[cam_idx]
        gt_cam_items = _gt_camera_items_from_nuscenes(nusc, nusc_sample, cam_idx, h_img, w_img)


        fig, ax = plt.subplots(1, 1, figsize=(10, 4), facecolor='#080812')
        ax.imshow(img)


        if len(radar_pts):
            uv, depth, valid_z = _project_ego_points_to_cam(radar_pts[:, :3], K, E)
            in_img = (
                valid_z &
                (uv[:, 0] >= 0) & (uv[:, 0] < w_img) &
                (uv[:, 1] >= 0) & (uv[:, 1] < h_img)
            )
            if in_img.any():
                sc = ax.scatter(
                    uv[in_img, 0], uv[in_img, 1],
                    c=radar_dist[in_img], s=8, cmap='turbo', alpha=0.85,
                    vmin=0, vmax=max(1.0, min(80.0, radar_dist.max() if len(radar_dist) else 1.0)),
                    label='radar distance',
                )
                cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
                cbar.set_label('radar distance from ego [m]', color='white')
                cbar.ax.tick_params(colors='white')


        if gt_cam_items is not None:
            for corners, _cls_name in gt_cam_items:
                _draw_box_2d(ax, corners, color='white', linewidth=1.2, linestyle='--', alpha=0.75)
        else:
            for gt in gt_boxes:
                corners = _project_box_to_cam(gt, K, E, h_img, w_img)
                if corners is not None:
                    _draw_box_2d(ax, corners, color='white', linewidth=1.2, linestyle='--', alpha=0.75)


        for det in detections:
            corners = _project_box_to_cam(det, K, E, h_img, w_img)
            if corners is not None:
                color = CLASS_COLOR_MAP.get(det['class'], 'yellow')
                _draw_box_2d(ax, corners, color=color, linewidth=1.6, linestyle='-', alpha=0.95)
                center = np.nanmean(corners, axis=0)
                if 0 <= center[0] < w_img and 0 <= center[1] < h_img:
                    ax.text(center[0], center[1], f"{det['class'][:3]} {det['score']:.2f}",
                            color='white', fontsize=6,
                            bbox=dict(facecolor='black', alpha=0.45, edgecolor='none', pad=1))

        ax.set_title(f"Epoch {epoch:03d} | {CAM_LABELS[cam_idx]} | pred=color, GT=white, radar=distance", color='white', fontsize=9)

        ax.set_xlim(0, w_img)
        ax.set_ylim(h_img, 0)
        ax.axis('off')
        fig.tight_layout()
        cam_path = os.path.join(out_dir, f"epoch_{epoch:03d}_cam_{cam_idx}_{CAM_LABELS[cam_idx]}.png")
        fig.savefig(cam_path, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(cam_path)


        axg = axes[cam_idx]
        axg.imshow(img)
        if len(radar_pts):
            uv, depth, valid_z = _project_ego_points_to_cam(radar_pts[:, :3], K, E)
            in_img = valid_z & (uv[:, 0] >= 0) & (uv[:, 0] < w_img) & (uv[:, 1] >= 0) & (uv[:, 1] < h_img)
            if in_img.any():
                axg.scatter(uv[in_img, 0], uv[in_img, 1], c=radar_dist[in_img], s=4, cmap='turbo', alpha=0.75)
        if gt_cam_items is not None:
            for corners, _cls_name in gt_cam_items:
                _draw_box_2d(axg, corners, color='white', linewidth=0.8, linestyle='--', alpha=0.7)
        else:
            for gt in gt_boxes:
                corners = _project_box_to_cam(gt, K, E, h_img, w_img)
                if corners is not None:
                    _draw_box_2d(axg, corners, color='white', linewidth=0.8, linestyle='--', alpha=0.7)
        for det in detections[:80]:
            corners = _project_box_to_cam(det, K, E, h_img, w_img)
            if corners is not None:
                color = CLASS_COLOR_MAP.get(det['class'], 'yellow')
                _draw_box_2d(axg, corners, color=color, linewidth=1.0, linestyle='-', alpha=0.9)
        axg.set_title(CAM_LABELS[cam_idx], color='white', fontsize=9)

        axg.set_xlim(0, w_img)
        axg.set_ylim(h_img, 0)
        axg.axis('off')

    fig_grid.suptitle(
        f"Epoch {epoch:03d} | 6 cameras: pred=color, GT=white dashed, radar=color by distance",
        color='white', fontsize=12,
    )
    fig_grid.tight_layout(rect=[0, 0.02, 1, 0.96])
    grid_path = os.path.join(out_dir, f"epoch_{epoch:03d}_cameras_grid.png")
    fig_grid.savefig(grid_path, dpi=140, facecolor=fig_grid.get_facecolor())
    plt.close(fig_grid)
    saved.append(grid_path)
    return saved


# -----------------------------------------------------------------------------
# Name: draw_bev_epoch_results
# Type: Function
# Description: Draws BEV prediction and GT comparisons for epoch diagnostics.
# -----------------------------------------------------------------------------
def draw_bev_epoch_results(sample: Dict, detections: List[Dict], gt_boxes: List[Dict], pred_heat, out_dir: str, epoch: int) -> List[str]:

    os.makedirs(out_dir, exist_ok=True)
    saved = []

    pr = cfg.data.point_cloud_range
    radar_pts = _valid_radar_points(sample)
    radar_dist = np.linalg.norm(radar_pts[:, :3], axis=1) if len(radar_pts) else np.zeros((0,))

    pred_conf = pred_heat.detach().float().sigmoid().max(dim=0).values.cpu().numpy()
    gt_conf = _to_numpy(sample['heatmaps']).max(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor='#080812')
    panels = [
        (axes[0], pred_conf, 'Prediction: BEV heatmap/segmentation + radar + boxes'),
        (axes[1], gt_conf,   'Ground Truth: GT heatmap + radar + GT boxes'),
    ]

    for ax, overlay, title in panels:
        ax.set_facecolor('#101020')
        overlay_plot = overlay.T
        ax.imshow(
            overlay_plot,
            extent=[pr[0], pr[3], pr[1], pr[4]],
            origin='lower', cmap='magma', alpha=0.55, vmin=0, vmax=1.0,
        )

        if len(radar_pts):
            sc = ax.scatter(
                radar_pts[:, 0], radar_pts[:, 1],
                c=radar_dist, s=6, cmap='turbo', alpha=0.80,
                vmin=0, vmax=max(1.0, min(80.0, radar_dist.max())),
                label='radar distance',
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
            cbar.set_label('radar distance from ego [m]', color='white')
            cbar.ax.tick_params(colors='white')


        for gt in gt_boxes:
            _draw_box_bev(ax, gt, color='white', linestyle='--', linewidth=1.2, alpha=0.75)

        if ax is axes[0]:
            drawn = set()
            for det in detections:
                color = CLASS_COLOR_MAP.get(det['class'], 'yellow')
                label = det['class'] if det['class'] not in drawn else None
                _draw_box_bev(ax, det, color=color, linestyle='-', linewidth=1.5, alpha=0.95, label=label)
                drawn.add(det['class'])
                ax.text(det['center'][0], det['center'][1], f"{det['score']:.2f}",
                        color='white', fontsize=5, ha='center', va='center',
                        bbox=dict(facecolor='black', alpha=0.45, edgecolor='none', pad=1))

        ax.plot(0, 0, 'r*', markersize=12, label='ego')
        ax.set_xlim(pr[0], pr[3])
        ax.set_ylim(pr[1], pr[4])
        ax.set_aspect('equal')
        ax.grid(color='white', alpha=0.12, linewidth=0.5)
        ax.set_xlabel('x ego [m]', color='white')
        ax.set_ylabel('y ego [m]', color='white')
        ax.tick_params(colors='white')
        ax.set_title(title, color='white', fontsize=10)


    handles = [mpatches.Patch(color=CLASS_COLOR_MAP[n], label=n) for n in cfg.head.class_names]
    handles.append(mpatches.Patch(color='white', label='GT boxes'))
    fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=7,
               facecolor='#101020', edgecolor='gray', labelcolor='white')
    fig.suptitle(f"Epoch {epoch:03d} | BEV: heatmap/segmentation, radar points colored by distance, pred + GT", color='white')
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])

    bev_path = os.path.join(out_dir, f"epoch_{epoch:03d}_bev.png")
    fig.savefig(bev_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(bev_path)
    return saved

# -----------------------------------------------------------------------------
# Name: _candidate_verifier_viz_indices
# Type: Function
# Description: Selects verifier classes to show in diagnostic maps.
# -----------------------------------------------------------------------------
def _candidate_verifier_viz_indices() -> List[int]:

    class_names = list(getattr(cfg.head, 'class_names', []))
    if not class_names:
        return []

    raw = os.environ.get('CANDIDATE_VERIFIER_VIZ_CLASSES', '').strip()
    if raw:
        names = [s.strip() for s in raw.split(',') if s.strip()]
    else:
        names = list(getattr(cfg.train, 'candidate_verifier_classes', []))
        if not names:
            names = [s.strip() for s in os.environ.get(
                'CANDIDATE_VERIFIER_CLASSES',
                'pedestrian,bicycle,traffic_cone,barrier,motorcycle'
            ).split(',') if s.strip()]


    ordered = []
    for n in ['pedestrian'] + names:
        if n in class_names and n not in ordered:
            ordered.append(n)

    max_classes = int(os.environ.get('CANDIDATE_VERIFIER_VIZ_MAX_CLASSES', '5'))
    ordered = ordered[:max(1, max_classes)]
    return [class_names.index(n) for n in ordered]


# -----------------------------------------------------------------------------
# Name: _candidate_verifier_map_from_tensor
# Type: Function
# Description: Extracts a verifier probability map from a tensor for visualization.
# -----------------------------------------------------------------------------
def _candidate_verifier_map_from_tensor(t, class_idx: int) -> Optional[np.ndarray]:
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        try:
            t = torch.as_tensor(t)
        except Exception:
            return None
    x = t.detach().float()
    if x.dim() == 4:
        x = x[0]
    if x.dim() == 2:
        arr = x.sigmoid().cpu().numpy()
    elif x.dim() == 3:
        if class_idx >= x.shape[0]:
            return None
        arr = x[class_idx].sigmoid().cpu().numpy()
    else:
        return None
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Name: draw_candidate_verifier_epoch_results
# Type: Function
# Description: Draws candidate-verifier maps to inspect false-positive suppression behavior.
# -----------------------------------------------------------------------------
def draw_candidate_verifier_epoch_results(
    sample: Dict,
    aux_preds: Optional[Dict],
    pred_heat_after,
    out_dir: str,
    epoch: int,
) -> List[str]:


    os.makedirs(out_dir, exist_ok=True)
    saved = []
    if not isinstance(aux_preds, dict):
        return saved
    if 'candidate_verifier' not in aux_preds or 'pred_heat_raw' not in aux_preds:
        return saved

    class_indices = _candidate_verifier_viz_indices()
    if not class_indices:
        return saved

    before_t = aux_preds.get('pred_heat_raw', None)
    ver_t = aux_preds.get('candidate_verifier', None)
    after_t = pred_heat_after

    pr = cfg.data.point_cloud_range
    gt_boxes_all = gt_boxes_from_targets(sample['heatmaps'], sample['reg_targets'], sample['reg_masks'])
    power = float(getattr(cfg.train, 'candidate_verifier_score_power', 0.75))

    ncols = len(class_indices)
    nrows = 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 13.5), facecolor='#080812')
    axes = np.asarray(axes).reshape(nrows, ncols)

    row_names = [
        'BEFORE heatmap',
        'VERIFIER keep prob',
        f'AFTER verifier-only | power={power:.2f}',
        'FINAL heatmap | quality+verifier',
    ]

    for col, cls_idx in enumerate(class_indices):
        cls_name = cfg.head.class_names[int(cls_idx)]
        before = _candidate_verifier_map_from_tensor(before_t, cls_idx)
        keep = _candidate_verifier_map_from_tensor(ver_t, cls_idx)
        final = _candidate_verifier_map_from_tensor(after_t, cls_idx)
        if before is None or keep is None:
            continue
        after_verifier = np.clip(before * np.power(np.clip(keep, 1e-6, 1.0), power), 0.0, 1.0)
        panels = [before, keep, after_verifier, final if final is not None else after_verifier]

        for row, panel in enumerate(panels):
            ax = axes[row, col]
            ax.set_facecolor('#101020')
            im = ax.imshow(
                np.asarray(panel, dtype=np.float32).T,
                extent=[pr[0], pr[3], pr[1], pr[4]],
                origin='lower', cmap='magma', alpha=0.82, vmin=0.0, vmax=1.0,
            )


            for gt in gt_boxes_all:
                if str(gt.get('class', '')) == str(cls_name):
                    _draw_box_bev(ax, gt, color='white', linestyle='--', linewidth=1.1, alpha=0.85)


            ax.plot(0, 0, 'c*', markersize=9)
            ax.set_xlim(pr[0], pr[3])
            ax.set_ylim(pr[1], pr[4])
            ax.set_aspect('equal')
            ax.grid(color='white', alpha=0.10, linewidth=0.4)
            ax.tick_params(colors='white', labelsize=6)
            ax.set_xlabel('x ego [m]', color='white', fontsize=7)
            if col == 0:
                ax.set_ylabel(row_names[row], color='white', fontsize=8)
            else:
                ax.set_ylabel('')

            if row == 0:
                ax.set_title(f"{cls_name}\nbefore max={float(np.max(before)):.2f}", color='white', fontsize=8)
            elif row == 1:
                ax.set_title(f"keep max={float(np.max(keep)):.2f} mean={float(np.mean(keep)):.2f}", color='white', fontsize=8)
            elif row == 2:
                sup = float(np.mean(np.clip(before - after_verifier, 0.0, 1.0)))
                ax.set_title(f"verifier-only max={float(np.max(after_verifier)):.2f} suppress_mean={sup:.3f}", color='white', fontsize=8)
            else:
                ax.set_title(f"final max={float(np.max(panels[row])):.2f}", color='white', fontsize=8)


    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.01)
    cbar.set_label('probability / score [0..1]', color='white')
    cbar.ax.tick_params(colors='white')

    fig.suptitle(
        f"Epoch {epoch:03d} | Candidate Verifier before/after | GT boxes white dashed",
        color='white', fontsize=12,
    )
    fig.subplots_adjust(
    left=0.04,
    right=0.92,
    bottom=0.06,
    top=0.90,
    wspace=0.25,
    hspace=0.35,
    )

    out_path = os.path.join(out_dir, f"epoch_{epoch:03d}_candidate_verifier_before_after.png")
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(out_path)
    return saved

# -----------------------------------------------------------------------------
# Name: draw_camera_bev_aux_epoch_results
# Type: Function
# Description: Draws camera-BEV auxiliary heatmaps against BEV GT targets.
# -----------------------------------------------------------------------------
def draw_camera_bev_aux_epoch_results(
    sample: Dict,
    aux_preds: Optional[Dict],
    out_dir: str,
    epoch: int,
) -> List[str]:


    os.makedirs(out_dir, exist_ok=True)
    saved = []

    if not isinstance(aux_preds, dict):
        return saved
    if 'camera_bev_heat' not in aux_preds or 'camera_bev_reg' not in aux_preds:
        return saved

    pr = cfg.data.point_cloud_range
    radar_pts = _valid_radar_points(sample)
    radar_dist = np.linalg.norm(radar_pts[:, :3], axis=1) if len(radar_pts) else np.zeros((0,))


    cam_bev_heat = aux_preds['camera_bev_heat'][0]
    cam_bev_reg = aux_preds['camera_bev_reg'][0]

    pred_conf = cam_bev_heat.detach().float().sigmoid().max(dim=0).values.cpu().numpy()
    gt_conf = _to_numpy(sample['heatmaps']).max(axis=0)
    gt_boxes = gt_boxes_from_targets(sample['heatmaps'], sample['reg_targets'], sample['reg_masks'])

    score_thr = float(getattr(
        cfg.train,
        'camera_bev_viz_score_threshold',
        getattr(cfg.train, 'viz_score_threshold', cfg.head.score_threshold),
    ))
    max_dets = int(getattr(
        cfg.train,
        'camera_bev_viz_max_detections',
        getattr(cfg.train, 'viz_max_detections', min(cfg.head.max_detections, 100)),
    ))

    cam_bev_detections = decode_predictions(
        cam_bev_heat,
        cam_bev_reg,
        score_thr=score_thr,
        max_dets=max_dets,
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor='#080812')
    panels = [
        (axes[0], pred_conf, f'Camera BEV aux pred | thr={score_thr:.2f} | det={len(cam_bev_detections)}'),
        (axes[1], gt_conf, 'Ground Truth: heatmap GT + radar + boxuri GT'),
    ]

    for ax, overlay, title in panels:
        ax.set_facecolor('#101020')
        ax.imshow(
            overlay.T,
            extent=[pr[0], pr[3], pr[1], pr[4]],
            origin='lower',
            cmap='magma',
            alpha=0.55,
            vmin=0,
            vmax=1.0,
        )

        if len(radar_pts):
            sc = ax.scatter(
                radar_pts[:, 0],
                radar_pts[:, 1],
                c=radar_dist,
                s=6,
                cmap='turbo',
                alpha=0.80,
                vmin=0,
                vmax=max(1.0, min(80.0, float(radar_dist.max()))),
                label='radar distance',
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
            cbar.set_label('radar distance from ego [m]', color='white')
            cbar.ax.tick_params(colors='white')


        for gt in gt_boxes:
            _draw_box_bev(ax, gt, color='white', linestyle='--', linewidth=1.2, alpha=0.75)


        if ax is axes[0]:
            drawn = set()
            for det in cam_bev_detections:
                color = CLASS_COLOR_MAP.get(det['class'], 'yellow')
                label = det['class'] if det['class'] not in drawn else None
                _draw_box_bev(ax, det, color=color, linestyle='-', linewidth=1.5, alpha=0.95, label=label)
                drawn.add(det['class'])
                ax.text(
                    det['center'][0],
                    det['center'][1],
                    f"{det['score']:.2f}",
                    color='white',
                    fontsize=5,
                    ha='center',
                    va='center',
                    bbox=dict(facecolor='black', alpha=0.45, edgecolor='none', pad=1),
                )

        ax.plot(0, 0, 'r*', markersize=12, label='ego')
        ax.set_xlim(pr[0], pr[3])
        ax.set_ylim(pr[1], pr[4])
        ax.set_aspect('equal')
        ax.grid(color='white', alpha=0.12, linewidth=0.5)
        ax.set_xlabel('x ego [m]', color='white')
        ax.set_ylabel('y ego [m]', color='white')
        ax.tick_params(colors='white')
        ax.set_title(title, color='white', fontsize=10)

    handles = [mpatches.Patch(color=CLASS_COLOR_MAP[n], label=n) for n in cfg.head.class_names]
    handles.append(mpatches.Patch(color='white', label='GT boxes'))
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=6,
        fontsize=7,
        facecolor='#101020',
        edgecolor='gray',
        labelcolor='white',
    )

    fig.suptitle(
        f"Epoch {epoch:03d} | Camera BEV auxiliary head: heatmap pred vs GT",
        color='white',
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])

    out_path = os.path.join(out_dir, f"epoch_{epoch:03d}_camera_bev_aux_bev.png")
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    saved.append(out_path)
    return saved


# -----------------------------------------------------------------------------
# Name: draw_camera_bev_aux_compare3_epoch_results
# Type: Function
# Description: Draws raw, pre-calibrated, and final camera-BEV maps side by side.
# -----------------------------------------------------------------------------
def draw_camera_bev_aux_compare3_epoch_results(
    sample: Dict,
    aux_preds: Optional[Dict],
    pred_heat,
    out_dir: str,
    epoch: int,
) -> List[str]:

    os.makedirs(out_dir, exist_ok=True)
    saved = []

    if not isinstance(aux_preds, dict):
        return saved
    if 'camera_bev_heat' not in aux_preds:
        return saved

    pr = cfg.data.point_cloud_range
    radar_pts = _valid_radar_points(sample)
    radar_dist = np.linalg.norm(radar_pts[:, :3], axis=1) if len(radar_pts) else np.zeros((0,))

    main_conf = pred_heat.detach().float().sigmoid().max(dim=0).values.cpu().numpy()
    cam_conf = aux_preds['camera_bev_heat'][0].detach().float().sigmoid().max(dim=0).values.cpu().numpy()
    gt_conf = _to_numpy(sample['heatmaps']).max(axis=0)
    gt_boxes = gt_boxes_from_targets(sample['heatmaps'], sample['reg_targets'], sample['reg_masks'])

    fig, axes = plt.subplots(1, 3, figsize=(22, 7.5), facecolor='#080812')
    panels = [
        (axes[0], main_conf, 'Main/Fusion head heatmap'),
        (axes[1], cam_conf, 'Camera BEV aux heatmap'),
        (axes[2], gt_conf, 'GT heatmap'),
    ]

    for ax, overlay, title in panels:
        ax.set_facecolor('#101020')
        ax.imshow(
            overlay.T,
            extent=[pr[0], pr[3], pr[1], pr[4]],
            origin='lower',
            cmap='magma',
            alpha=0.55,
            vmin=0,
            vmax=1.0,
        )

        if len(radar_pts):
            sc = ax.scatter(
                radar_pts[:, 0],
                radar_pts[:, 1],
                c=radar_dist,
                s=5,
                cmap='turbo',
                alpha=0.75,
                vmin=0,
                vmax=max(1.0, min(80.0, float(radar_dist.max()))),
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
            cbar.ax.tick_params(colors='white')

        for gt in gt_boxes:
            _draw_box_bev(ax, gt, color='white', linestyle='--', linewidth=1.0, alpha=0.70)

        ax.plot(0, 0, 'r*', markersize=11)
        ax.set_xlim(pr[0], pr[3])
        ax.set_ylim(pr[1], pr[4])
        ax.set_aspect('equal')
        ax.grid(color='white', alpha=0.12, linewidth=0.5)
        ax.set_xlabel('x ego [m]', color='white')
        ax.set_ylabel('y ego [m]', color='white')
        ax.tick_params(colors='white')
        ax.set_title(title, color='white', fontsize=10)

    fig.suptitle(
        f"Epoch {epoch:03d} | Main head vs Camera BEV auxiliary vs GT",
        color='white',
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])

    out_path = os.path.join(out_dir, f"epoch_{epoch:03d}_camera_bev_aux_compare3.png")
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    saved.append(out_path)
    return saved


# -----------------------------------------------------------------------------
# Name: _depth_bins_m_np
# Type: Function
# Description: Returns depth-bin centers as a NumPy array for depth diagnostics.
# -----------------------------------------------------------------------------
def _depth_bins_m_np() -> np.ndarray:
    d_min, d_max, d_step = [float(v) for v in cfg.camera.d_bound]
    return np.arange(d_min, d_max, d_step, dtype=np.float32)


# -----------------------------------------------------------------------------
# Name: _depth_target_for_viz
# Type: Function
# Description: Builds depth targets for one sample and camera for visualization.
# -----------------------------------------------------------------------------
def _depth_target_for_viz(sample: Dict, nusc=None, nusc_sample: Optional[dict] = None) -> Optional[np.ndarray]:


    if nusc is not None and nusc_sample is not None and load_lidar_depth_targets is not None:
        try:
            t = load_lidar_depth_targets(
                nusc, nusc_sample,
                img_h=int(cfg.data.img_size[0]),
                img_w=int(cfg.data.img_size[1]),
                camera_names=list(cfg.data.camera_names),
                downsample=getattr(cfg.train, 'depth_aux_downsample', 8),
                ref_sensor=_get_ref_sensor_name(nusc_sample),
            )
            return _to_numpy(t).astype(np.int64)
        except Exception as e:
            print(f"[WARN] Cannot rebuild depth target for visualization: {e}")

    if 'lidar_depth_targets' in sample:
        return _to_numpy(sample['lidar_depth_targets']).astype(np.int64)
    return None


# -----------------------------------------------------------------------------
# Name: _resize_depth_target_nearest
# Type: Function
# Description: Resizes sparse depth targets without smoothing class/bin assignments.
# -----------------------------------------------------------------------------
def _resize_depth_target_nearest(target: np.ndarray, out_hw) -> np.ndarray:
    target = np.asarray(target, dtype=np.int64)
    if target.ndim != 3:
        return target
    if tuple(target.shape[-2:]) == tuple(out_hw):
        return target
    t = torch.from_numpy(target).float().unsqueeze(1)
    t = F.interpolate(t, size=tuple(out_hw), mode='nearest').squeeze(1)
    return t.long().numpy().astype(np.int64)


# -----------------------------------------------------------------------------
# Name: _depth_prediction_arrays
# Type: Function
# Description: Converts depth logits into probability and expected-depth arrays.
# -----------------------------------------------------------------------------
def _depth_prediction_arrays(depth_logits: torch.Tensor):

    dl = depth_logits.detach().float().cpu()
    if dl.dim() == 5:
        dl = dl[0]
    if dl.dim() != 4:
        return None
    N, D, H, W = dl.shape
    bins = _depth_bins_m_np()
    if bins.shape[0] != D:
        d_min, d_max, _d_step = [float(v) for v in cfg.camera.d_bound]
        bins = np.linspace(d_min, d_max, D, endpoint=False, dtype=np.float32)
    bins_t = torch.as_tensor(bins, dtype=torch.float32).view(1, D, 1, 1)
    prob = torch.softmax(dl, dim=1)
    exp_depth = (prob * bins_t).sum(dim=1).numpy().astype(np.float32)
    conf = prob.max(dim=1).values.numpy().astype(np.float32)
    argmax_bin = prob.argmax(dim=1).numpy().astype(np.int64)
    entropy = -(prob * prob.clamp_min(1e-8).log()).sum(dim=1)
    entropy = (entropy / max(1e-6, math.log(float(D)))).numpy().astype(np.float32)
    certainty = np.clip(1.0 - entropy, 0.0, 1.0)
    return exp_depth, argmax_bin, conf, certainty, bins


# -----------------------------------------------------------------------------
# Name: _depth_target_meters
# Type: Function
# Description: Converts depth target bins into metric depth values.
# -----------------------------------------------------------------------------
def _depth_target_meters(target_bins: np.ndarray, bins: np.ndarray) -> np.ndarray:
    ignore_index = int(getattr(cfg.train, 'depth_aux_ignore_index', -1))
    tgt = np.asarray(target_bins, dtype=np.int64)
    out = np.full(tgt.shape, np.nan, dtype=np.float32)
    valid = tgt != ignore_index
    if valid.any() and bins.size > 0:
        idx = np.clip(tgt[valid], 0, bins.size - 1)
        d_step = float(getattr(cfg.camera, 'd_bound', [0.5, 58.0, 0.5])[2])
        out[valid] = bins[idx] + 0.5 * d_step
    return out


# -----------------------------------------------------------------------------
# Name: _depth_logits_to_bev_confidence
# Type: Function
# Description: Projects depth confidence into BEV for camera-depth diagnostics.
# -----------------------------------------------------------------------------
def _depth_logits_to_bev_confidence(depth_logits: torch.Tensor, sample: Dict) -> np.ndarray:


    pred = _depth_prediction_arrays(depth_logits)
    bev_h, bev_w = int(cfg.data.bev_h), int(cfg.data.bev_w)
    bev = np.zeros((bev_h, bev_w), dtype=np.float32)
    if pred is None:
        return bev

    exp_depth, _argmax_bin, conf, certainty, _bins = pred
    N, Hf, Wf = exp_depth.shape
    img_h, img_w = int(sample['imgs'].shape[-2]), int(sample['imgs'].shape[-1])
    pr = np.asarray(cfg.data.point_cloud_range, dtype=np.float32)

    cam2ego = _to_numpy(sample['cam2ego']).astype(np.float32)
    intrinsics = _to_numpy(sample['intrinsics']).astype(np.float32)
    if cam2ego.ndim == 4:
        cam2ego = cam2ego[0]
    if intrinsics.ndim == 4:
        intrinsics = intrinsics[0]

    conf_thr = float(getattr(cfg.train, 'depth_viz_bev_conf_threshold', 0.20))
    use_certainty = bool(getattr(cfg.train, 'depth_viz_use_entropy_certainty', True))
    weight_map = certainty if use_certainty else conf

    us = (np.arange(Wf, dtype=np.float32) + 0.5) * (float(img_w) / float(Wf))
    vs = (np.arange(Hf, dtype=np.float32) + 0.5) * (float(img_h) / float(Hf))
    uu, vv = np.meshgrid(us, vs)

    for cam_i in range(min(N, cam2ego.shape[0], intrinsics.shape[0])):
        d = exp_depth[cam_i]
        wgt = weight_map[cam_i]
        mask = np.isfinite(d) & np.isfinite(wgt) & (wgt >= conf_thr) & (d > 0.5)
        if not np.any(mask):
            continue

        u = uu[mask]
        v = vv[mask]
        z = d[mask]
        pts_img = np.stack([u * z, v * z, z], axis=0).astype(np.float32)
        try:
            K_inv = np.linalg.inv(intrinsics[cam_i].astype(np.float32))
        except Exception:
            continue
        pts_cam = (K_inv @ pts_img).T
        pts_h = np.concatenate([pts_cam, np.ones((pts_cam.shape[0], 1), dtype=np.float32)], axis=1)
        pts_ego = (cam2ego[cam_i].astype(np.float32) @ pts_h.T).T[:, :3]

        x = pts_ego[:, 0]
        y = pts_ego[:, 1]
        z_ego = pts_ego[:, 2]
        valid = (
            np.isfinite(x) & np.isfinite(y) & np.isfinite(z_ego) &
            (x >= pr[0]) & (x < pr[3]) &
            (y >= pr[1]) & (y < pr[4]) &
            (z_ego >= pr[2]) & (z_ego < pr[5])
        )
        if not np.any(valid):
            continue

        rows = ((x[valid] - pr[0]) / max(1e-6, pr[3] - pr[0]) * bev_h).astype(np.int64)
        cols = ((y[valid] - pr[1]) / max(1e-6, pr[4] - pr[1]) * bev_w).astype(np.int64)
        vals = np.clip(wgt[mask][valid], 0.0, 1.0).astype(np.float32)
        rows = np.clip(rows, 0, bev_h - 1)
        cols = np.clip(cols, 0, bev_w - 1)
        np.maximum.at(bev, (rows, cols), vals)

    return bev


# -----------------------------------------------------------------------------
# Name: draw_depth_aux_epoch_results
# Type: Function
# Description: Draws depth prediction, LiDAR target, and error maps for selected cameras.
# -----------------------------------------------------------------------------
def draw_depth_aux_epoch_results(
    sample: Dict,
    aux_preds: Optional[Dict],
    out_dir: str,
    epoch: int,
    nusc=None,
    nusc_sample: Optional[dict] = None,
) -> List[str]:


    os.makedirs(out_dir, exist_ok=True)
    saved = []
    if not isinstance(aux_preds, dict) or 'depth_logits' not in aux_preds:
        return saved

    pred = _depth_prediction_arrays(aux_preds['depth_logits'])
    if pred is None:
        return saved
    exp_depth, argmax_bin, conf, certainty, bins = pred
    N, Hf, Wf = exp_depth.shape

    target_bins = _depth_target_for_viz(sample, nusc=nusc, nusc_sample=nusc_sample)
    if target_bins is not None and target_bins.ndim == 3:
        target_bins = _resize_depth_target_nearest(target_bins, (Hf, Wf))
    target_m = _depth_target_meters(target_bins, bins) if target_bins is not None and target_bins.ndim == 3 else None

    img_h, img_w = int(sample['imgs'].shape[-2]), int(sample['imgs'].shape[-1])
    d_min = float(bins[0]) if bins.size else 0.5
    d_max = float(getattr(cfg.train, 'depth_viz_max_m', min(60.0, float(bins[-1]) if bins.size else 60.0)))
    conf_thr = float(getattr(cfg.train, 'depth_viz_overlay_conf_threshold', 0.15))


    valid_count = 0
    mae_m = None
    acc_2m = None
    if target_m is not None:
        valid = np.isfinite(target_m)
        valid_count = int(valid.sum())
        if valid_count > 0:
            err = np.abs(exp_depth[:target_m.shape[0]] - target_m)
            err_valid = err[valid]
            mae_m = float(np.nanmean(err_valid))
            acc_2m = float(np.mean(err_valid <= 2.0))

    cams = min(N, len(CAM_LABELS), int(getattr(cfg.data, 'num_cameras', N)))
    fig, axes = plt.subplots(3, cams, figsize=(4.0 * cams, 8.2), facecolor='#080812')
    if cams == 1:
        axes = np.asarray(axes).reshape(3, 1)

    for cam_i in range(cams):
        img = _denorm_img(sample['imgs'][cam_i])


        ax = axes[0, cam_i]
        ax.imshow(img)
        if target_m is not None and cam_i < target_m.shape[0]:
            tm = target_m[cam_i]
            alpha = np.where(np.isfinite(tm), 0.85, 0.0).astype(np.float32)
            tm_show = np.nan_to_num(tm, nan=0.0)
            ax.imshow(tm_show, extent=[0, img_w, img_h, 0], cmap='turbo', alpha=alpha, vmin=d_min, vmax=d_max)
            n_valid = int(np.isfinite(tm).sum())
        else:
            n_valid = 0
        ax.set_title(f"{CAM_LABELS[cam_i]} LiDAR depth target | pts={n_valid}", color='white', fontsize=8)
        ax.axis('off')


        ax = axes[1, cam_i]
        ax.imshow(img)
        em = np.clip(exp_depth[cam_i], d_min, d_max)
        alpha = np.clip(conf[cam_i], 0.0, 1.0)
        alpha = np.where(alpha >= conf_thr, np.minimum(0.80, alpha), 0.0)
        ax.imshow(em, extent=[0, img_w, img_h, 0], cmap='turbo', alpha=alpha, vmin=d_min, vmax=d_max)
        ax.set_title(
            f"pred expected depth | conf_mean={float(conf[cam_i].mean()):.2f}",
            color='white', fontsize=8,
        )
        ax.axis('off')


        ax = axes[2, cam_i]
        ax.imshow(img)
        cert = np.clip(certainty[cam_i], 0.0, 1.0)
        ax.imshow(cert, extent=[0, img_w, img_h, 0], cmap='magma', alpha=np.clip(cert, 0.0, 0.85), vmin=0.0, vmax=1.0)
        ax.set_title(f"depth certainty | max={float(cert.max()):.2f} mean={float(cert.mean()):.2f}", color='white', fontsize=8)
        ax.axis('off')

    title = f"Epoch {epoch:03d} | Depth aux: target LiDAR vs pred expected depth"
    if mae_m is not None:
        title += f" | valid={valid_count} MAE={mae_m:.2f}m Acc@2m={acc_2m:.2f}"
    fig.suptitle(title, color='white', fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_path = os.path.join(out_dir, f"epoch_{epoch:03d}_depth_aux_cameras.png")
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(out_path)


    pr = cfg.data.point_cloud_range
    pred_bev = _depth_logits_to_bev_confidence(aux_preds['depth_logits'], sample)
    gt_boxes = gt_boxes_from_targets(sample['heatmaps'], sample['reg_targets'], sample['reg_masks'])
    radar_pts = _valid_radar_points(sample)
    radar_dist = np.linalg.norm(radar_pts[:, :3], axis=1) if len(radar_pts) else np.zeros((0,))

    target_bev = None
    try:
        maps = _compute_aux_bev_targets_for_viz(sample, nusc=nusc, nusc_sample=nusc_sample)
        target_bev = maps.get('LiDAR occ target', None)
    except Exception:
        target_bev = _safe_max_map(sample.get('lidar_bev_occ', None))

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor='#080812')
    panels = [
        (axes[0], pred_bev, f"DepthNet projected BEV | conf_thr={float(getattr(cfg.train, 'depth_viz_bev_conf_threshold', 0.20)):.2f}"),
        (axes[1], target_bev if target_bev is not None else np.zeros_like(pred_bev), "LiDAR BEV target + GT boxes"),
    ]
    for ax, overlay, title in panels:
        ax.set_facecolor('#101020')
        ov = np.nan_to_num(np.asarray(overlay, dtype=np.float32), nan=0.0)
        ax.imshow(ov.T, extent=[pr[0], pr[3], pr[1], pr[4]], origin='lower', cmap='magma', alpha=0.60, vmin=0.0, vmax=1.0)
        if len(radar_pts):
            ax.scatter(radar_pts[:, 0], radar_pts[:, 1], c=radar_dist, cmap='turbo', s=4, alpha=0.65, linewidths=0)
        for gt in gt_boxes:
            _draw_box_bev(ax, gt, color='white', linestyle='--', linewidth=1.1, alpha=0.75)
        ax.plot(0, 0, 'r*', markersize=12)
        ax.set_xlim(pr[0], pr[3])
        ax.set_ylim(pr[1], pr[4])
        ax.set_aspect('equal')
        ax.grid(color='white', alpha=0.12, linewidth=0.5)
        ax.tick_params(colors='white')
        ax.set_xlabel('x ego [m]', color='white')
        ax.set_ylabel('y ego [m]', color='white')
        ax.set_title(title, color='white', fontsize=10)

    fig.suptitle(f"Epoch {epoch:03d} | Depth layer BEV projection: expected depth -> ego BEV", color='white', fontsize=12)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_path = os.path.join(out_dir, f"epoch_{epoch:03d}_depth_aux_bev.png")
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(out_path)
    return saved


# -----------------------------------------------------------------------------
# Name: save_epoch_visualizations
# Type: Function
# Description: Runs all enabled epoch visualization routines and saves their output images.
# -----------------------------------------------------------------------------
@torch.no_grad()
def save_epoch_visualizations(model, viz_dataset, device, epoch: int, amp_enabled: bool = False, sample_idx: Optional[int] = None) -> List[str]:

    sample_indices = _select_viz_sample_indices(viz_dataset, epoch, sample_idx=sample_idx)
    if not sample_indices:
        return []

    was_training = model.training
    model.eval()


    nusc         = getattr(viz_dataset, 'nusc', None)
    samples_list = getattr(viz_dataset, 'samples', None)

    saved_all = []
    for sample_idx_curr in sample_indices:
        sample = viz_dataset[sample_idx_curr]
        imgs        = sample['imgs'].unsqueeze(0).to(device, non_blocking=True)
        cam2ego     = sample['cam2ego'].unsqueeze(0).to(device, non_blocking=True)
        intrinsics  = sample['intrinsics'].unsqueeze(0).to(device, non_blocking=True)
        radar       = sample['radar'].unsqueeze(0).to(device, non_blocking=True)

        aux_preds = {}
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):


            try:
                out = model(imgs, cam2ego, intrinsics, radar, return_aux=True)
                if isinstance(out, (tuple, list)) and len(out) == 3:
                    pred_heat_b, pred_reg_b, aux_preds = out
                else:
                    pred_heat_b, pred_reg_b = out
                    aux_preds = {}
            except TypeError:
                pred_heat_b, pred_reg_b = model(imgs, cam2ego, intrinsics, radar)
                aux_preds = {}

        pred_heat  = pred_heat_b[0]
        pred_reg   = pred_reg_b[0]
        detections = decode_predictions(pred_heat, pred_reg)
        gt_boxes   = gt_boxes_from_targets(sample['heatmaps'], sample['reg_targets'], sample['reg_masks'])

        default_viz_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'epoch_results')
        base_dir = getattr(cfg.train, 'viz_dir', default_viz_dir)
        out_dir  = os.path.join(base_dir, f"epoch_{epoch:03d}_sample_{sample_idx_curr:04d}")
        os.makedirs(out_dir, exist_ok=True)

        nusc_sample_for_aux = samples_list[sample_idx_curr] if samples_list is not None else None

        saved  = []
        saved += draw_camera_epoch_results(
            sample, detections, gt_boxes, out_dir, epoch,
            nusc=nusc, nusc_sample=nusc_sample_for_aux,
        )
        saved += draw_bev_epoch_results(sample, detections, gt_boxes, pred_heat, out_dir, epoch)
        saved += draw_candidate_verifier_epoch_results(
        sample, aux_preds, pred_heat, out_dir, epoch,
        )
        saved += draw_camera_bev_aux_epoch_results(
            sample, aux_preds, out_dir, epoch,
        )
        saved += draw_camera_bev_aux_compare3_epoch_results(
            sample, aux_preds, pred_heat, out_dir, epoch,
        )

        saved += draw_aux_bev_epoch_results(
            sample, out_dir, epoch,
            nusc=nusc, nusc_sample=nusc_sample_for_aux, aux_preds=aux_preds,
        )
        saved += draw_camera_2d_aux_epoch_results(
            sample, out_dir, epoch,
            nusc=nusc, nusc_sample=nusc_sample_for_aux, aux_preds=aux_preds,
        )
        saved += draw_camera_2d_instance_mask_epoch_results(
            sample, out_dir, epoch, aux_preds=aux_preds,
            nusc=nusc, nusc_sample=nusc_sample_for_aux,
        )
        saved += draw_depth_aux_epoch_results(
            sample, aux_preds, out_dir, epoch,
            nusc=nusc, nusc_sample=nusc_sample_for_aux,
        )


        if nusc is not None and samples_list is not None:
            try:
                nusc_sample = samples_list[sample_idx_curr]
                save_lidar_debug_views(nusc, nusc_sample, out_dir, prefix='lidar')
                saved += [
                    os.path.join(out_dir, 'lidar_lidar_bev.png'),
                    os.path.join(out_dir, 'lidar_lidar_on_cameras.png'),
                ]
            except Exception as e:
                print(f"[WARN] LiDAR visualization failed for sample {sample_idx_curr}: {e}")


        saved_all.extend(saved)

    if was_training:
        model.train()
    return saved_all


# -----------------------------------------------------------------------------
# Name: draw_bev
# Type: Function
# Description: Draws a simple BEV plot for predictions and GT boxes.
# -----------------------------------------------------------------------------
def draw_bev(ax, detections=None, radar_pts=None, gt_boxes=None):
    pr = cfg.data.point_cloud_range
    ax.set_xlim(pr[0], pr[3])
    ax.set_ylim(pr[1], pr[4])
    ax.set_aspect('equal')
    ax.set_facecolor('#101020')
    ax.tick_params(colors='white')
    ax.set_xlabel('x (m)', color='white')
    ax.set_ylabel('y (m)', color='white')

    if radar_pts is not None:
        pts = radar_pts[radar_pts[:, 0] != 0]
        dist = np.linalg.norm(pts[:, :3], axis=1) if len(pts) else []
        ax.scatter(pts[:, 0], pts[:, 1], s=3, c=dist, cmap='turbo', alpha=0.65, label='Radar')

    if gt_boxes is not None:
        for box in gt_boxes:
            _draw_box_bev(ax, box, color='white', linestyle='--')

    if detections is not None:
        for det in detections:
            color = CLASS_COLOR_MAP.get(det['class'], 'white')
            _draw_box_bev(ax, det, color=color)
            ax.text(det['center'][0], det['center'][1], f"{det['score']:.2f}",
                    color='white', fontsize=5, ha='center', va='center')

    ax.plot(0, 0, 'r*', markersize=10)


# -----------------------------------------------------------------------------
# Name: visualize_sample
# Type: Function
# Description: Runs model inference on one dataset sample and saves visual diagnostics.
# -----------------------------------------------------------------------------
def visualize_sample(sample, detections=None, save_path='bev_result.png'):
    fig = plt.figure(figsize=(22, 8), facecolor='#0a0a18')
    cam_positions = [1, 2, 3, 7, 8, 9]
    for i, pos in enumerate(cam_positions):
        ax = fig.add_subplot(2, 5, pos)
        img_i = _denorm_img(sample['imgs'][i])
        ax.imshow(img_i)
        ax.set_xlim(0, img_i.shape[1])
        ax.set_ylim(img_i.shape[0], 0)
        ax.set_title(CAM_LABELS[i], color='white', fontsize=8)
        ax.axis('off')

    ax_bev = fig.add_subplot(1, 5, (2, 4))
    draw_bev(ax_bev, detections=detections, radar_pts=_to_numpy(sample['radar']))
    ax_bev.set_title('BEV Detections', color='white', fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {save_path}")


# -----------------------------------------------------------------------------
# Name: visualize_heatmap
# Type: Function
# Description: Saves heatmap visualizations for model output inspection.
# -----------------------------------------------------------------------------
def visualize_heatmap(heatmaps_tensor, save_path='heatmap.png'):
    heatmaps = _to_numpy(heatmaps_tensor)
    nc = heatmaps.shape[0]
    cols = 5
    rows = (nc + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3), facecolor='#0a0a18')
    axes = axes.flatten()
    for i in range(nc):
        axes[i].imshow(heatmaps[i], cmap='hot', vmin=0, vmax=1)
        axes[i].set_title(cfg.head.class_names[i], color='white', fontsize=8)
        axes[i].axis('off')
    for j in range(nc, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {save_path}")
