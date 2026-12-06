

import os
import glob
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from lidar_input import lidar_kwargs

from config import cfg


_WARNED_HEATMAP_WEIGHT_MISMATCH = set()


# -----------------------------------------------------------------------------
# Name: _heatmap_class_weights_like
# Type: Function
# Description: Builds heatmap class weights with a shape compatible with the current prediction tensor.
# -----------------------------------------------------------------------------
def _heatmap_class_weights_like(pred, weights=None, warn_key="main"):


    if weights is None:
        if not bool(getattr(cfg.train, 'use_class_balanced_heatmap_loss', False)):
            return None
        weights = getattr(cfg.train, 'heatmap_class_weights', None)

    if weights is None:
        return None

    weights = torch.tensor(weights, device=pred.device, dtype=pred.dtype)
    if weights.numel() != pred.shape[-3]:
        key = (str(warn_key), int(weights.numel()), int(pred.shape[-3]))
        if key not in _WARNED_HEATMAP_WEIGHT_MISMATCH:
            print(
                f"[WARN] heatmap_class_weights are {weights.numel()} values, "
                f"but heatmap has {pred.shape[-3]} classes. Ignoring class weights."
            )
            _WARNED_HEATMAP_WEIGHT_MISMATCH.add(key)
        return None

    if pred.dim() == 4:
        return weights.view(1, -1, 1, 1)
    return weights.view(-1, 1, 1)


# -----------------------------------------------------------------------------
# Name: _near_ego_loss_enabled
# Type: Function
# Description: Checks whether near-ego objects should receive additional loss weight.
# -----------------------------------------------------------------------------
def _near_ego_loss_enabled() -> bool:

    return bool(getattr(cfg.train, 'near_ego_loss_enabled', False))


# -----------------------------------------------------------------------------
# Name: _near_ego_weight_from_distance
# Type: Function
# Description: Converts object distance to a smooth near-ego training weight.
# -----------------------------------------------------------------------------
def _near_ego_weight_from_distance(dist: torch.Tensor, boost: float) -> torch.Tensor:

    if not _near_ego_loss_enabled() or float(boost) <= 0.0:
        return torch.ones_like(dist, dtype=torch.float32)

    d_min = float(getattr(cfg.train, 'near_ego_loss_min_dist', 0.0))
    d_max = float(getattr(cfg.train, 'near_ego_loss_max_dist', 8.0))
    if d_max <= d_min + 1e-6:
        d_max = d_min + 1.0


    alpha = ((d_max - dist.float()) / (d_max - d_min)).clamp(0.0, 1.0)
    return 1.0 + float(boost) * alpha


# -----------------------------------------------------------------------------
# Name: _near_ego_spatial_weight_like
# Type: Function
# Description: Builds a BEV spatial weighting map that emphasizes cells near the ego vehicle.
# -----------------------------------------------------------------------------
def _near_ego_spatial_weight_like(pred: torch.Tensor, boost: float) -> torch.Tensor:

    H, W = int(pred.shape[-2]), int(pred.shape[-1])
    device = pred.device
    pr = cfg.data.point_cloud_range

    rows = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    cols = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)


    x = (rows + 0.5) / float(H) * float(pr[3] - pr[0]) + float(pr[0])
    y = (cols + 0.5) / float(W) * float(pr[4] - pr[1]) + float(pr[1])
    dist = torch.sqrt(x * x + y * y)
    return _near_ego_weight_from_distance(dist, boost).to(device=device, dtype=torch.float32)


# -----------------------------------------------------------------------------
# Name: _near_ego_reg_weight_from_target
# Type: Function
# Description: Builds regression weights from GT centers so close objects can be emphasized.
# -----------------------------------------------------------------------------
def _near_ego_reg_weight_from_target(target: torch.Tensor, mask: torch.Tensor, boost: float) -> torch.Tensor:

    if not _near_ego_loss_enabled() or float(boost) <= 0.0 or target.shape[1] < 2:
        return torch.ones_like(mask, dtype=torch.float32)

    B, _, H, W = target.shape
    device = target.device
    pr = cfg.data.point_cloud_range

    rows = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    cols = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)


    x = (rows + target[:, 0:1].float()) / float(H) * float(pr[3] - pr[0]) + float(pr[0])
    y = (cols + target[:, 1:2].float()) / float(W) * float(pr[4] - pr[1]) + float(pr[1])
    dist = torch.sqrt(x * x + y * y)
    return _near_ego_weight_from_distance(dist, boost).to(device=device, dtype=torch.float32)


# -----------------------------------------------------------------------------
# Name: focal_loss
# Type: Function
# Description: Computes stable CenterNet-style focal loss for heatmap logits.
# -----------------------------------------------------------------------------
def focal_loss(pred, target, class_weights=None, warn_key="main"):


    alpha = float(cfg.train.focal_alpha)
    beta  = float(cfg.train.focal_beta)

    logits = pred.float().clamp(-50.0, 50.0)
    target_f = target.to(device=logits.device, dtype=torch.float32).clamp(0.0, 1.0)
    prob = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)

    pos_mask = (target_f >= 1.0).float()
    neg_mask = 1.0 - pos_mask

    pos_loss = -(torch.log(prob) * ((1.0 - prob) ** alpha) * pos_mask)
    neg_loss = -(torch.log(1.0 - prob) * (prob ** alpha) * ((1.0 - target_f) ** beta) * neg_mask)

    class_weights = _heatmap_class_weights_like(prob, weights=class_weights, warn_key=warn_key)
    if class_weights is not None:
        class_weights = class_weights.to(device=prob.device, dtype=torch.float32)


        neg_factor = float(getattr(cfg.train, 'heatmap_class_neg_weight_factor', 0.10))
        pos_loss = pos_loss * class_weights
        neg_loss = neg_loss * (1.0 + (class_weights - 1.0) * neg_factor)

    if _near_ego_loss_enabled():
        near_boost = float(getattr(cfg.train, 'near_ego_heatmap_boost', 2.0))
        near_w = _near_ego_spatial_weight_like(prob, boost=near_boost)

        pos_loss = pos_loss * near_w


        near_neg_factor = float(getattr(cfg.train, 'near_ego_negative_weight_factor', 0.0))
        if near_neg_factor > 0.0:
            neg_loss = neg_loss * (1.0 + (near_w - 1.0) * near_neg_factor)

    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss + neg_loss) / num_pos


# -----------------------------------------------------------------------------
# Name: reg_loss
# Type: Function
# Description: Computes weighted box regression loss with a separate angular yaw term.
# -----------------------------------------------------------------------------
def reg_loss(pred, target, mask):


    mask = mask.to(device=pred.device, dtype=pred.dtype)
    reg_near_w = _near_ego_reg_weight_from_target(
        target.to(device=pred.device),
        mask,
        boost=float(getattr(cfg.train, 'near_ego_reg_boost', 2.0)),
    ).to(device=pred.device, dtype=pred.dtype)
    weighted_mask = mask * reg_near_w

    if pred.shape[1] >= 10:
        non_yaw_idx = [0, 1, 2, 3, 4, 5, 8, 9]
        pred_main = pred[:, non_yaw_idx]
        target_main = target[:, non_yaw_idx]

        base_weights = getattr(cfg.train, 'reg_loss_code_weights', None)
        if base_weights is not None and len(base_weights) >= pred.shape[1]:
            main_weights = [float(base_weights[i]) for i in non_yaw_idx]
        else:
            main_weights = [2.0, 2.0, 0.7, 1.0, 1.0, 0.7, 0.25, 0.25]
        w = torch.as_tensor(main_weights, device=pred.device, dtype=pred.dtype).view(1, -1, 1, 1)

        main = F.smooth_l1_loss(pred_main, target_main, reduction='none', beta=0.15)
        main = main * w
        main_loss = (main * weighted_mask).sum() / (weighted_mask.sum().clamp(min=1.0) * w.sum().clamp(min=1.0))

        pred_yaw = F.normalize(pred[:, 6:8].float(), dim=1, eps=1e-6)
        target_yaw = F.normalize(target[:, 6:8].float(), dim=1, eps=1e-6)
        dot = (pred_yaw * target_yaw).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
        yaw_map = 1.0 - dot
        yaw_loss = (yaw_map * weighted_mask.float()).sum() / weighted_mask.float().sum().clamp(min=1.0)
        yaw_w = float(getattr(cfg.train, 'yaw_loss_weight', 2.0))
        return main_loss + yaw_w * yaw_loss.to(dtype=pred.dtype)


    loss = F.l1_loss(pred, target, reduction='none')
    return (loss * weighted_mask).sum() / (weighted_mask.sum().clamp(min=1) * float(pred.shape[1]))


# -----------------------------------------------------------------------------
# Name: quality_loss
# Type: Function
# Description: Computes the objectness quality loss used to calibrate final detection confidence.
# -----------------------------------------------------------------------------
def quality_loss(pred_quality, heatmaps):


    if pred_quality is None:
        return torch.zeros((), device=heatmaps.device, dtype=heatmaps.dtype)
    if pred_quality.dim() == 3:
        pred_quality = pred_quality.unsqueeze(1)
    target = heatmaps.detach().amax(dim=1, keepdim=True).to(device=pred_quality.device, dtype=pred_quality.dtype)
    if target.shape[-2:] != pred_quality.shape[-2:]:
        target = F.interpolate(target, size=pred_quality.shape[-2:], mode='nearest')
    pos_weight = torch.tensor(
        [float(getattr(cfg.train, 'quality_pos_weight', 2.0))],
        device=pred_quality.device, dtype=pred_quality.dtype,
    )
    bce = F.binary_cross_entropy_with_logits(pred_quality, target, pos_weight=pos_weight)
    prob = torch.sigmoid(pred_quality)
    smooth = 1.0
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + smooth) / (union + smooth))
    return bce + 0.25 * dice.mean()


# -----------------------------------------------------------------------------
# Name: candidate_verifier_loss
# Type: Function
# Description: Trains the verifier head to reject hard false positives for selected small or static classes.
# -----------------------------------------------------------------------------
def candidate_verifier_loss(pred_verifier, pred_heat_logits, heatmaps):


    if pred_verifier is None:
        return torch.zeros((), device=heatmaps.device, dtype=heatmaps.dtype)

    if pred_verifier.dim() == 3:
        pred_verifier = pred_verifier.unsqueeze(1)

    idx = _class_indices_from_names(getattr(cfg.train, 'candidate_verifier_classes', []))
    if not idx:
        return torch.zeros((), device=pred_verifier.device, dtype=pred_verifier.dtype)

    if pred_heat_logits is None:
        pred_heat_logits = pred_verifier.detach()

    device = pred_verifier.device
    dtype = pred_verifier.dtype
    index = torch.as_tensor(idx, device=device, dtype=torch.long)

    pred = pred_verifier.index_select(1, index).float()
    target_full = heatmaps.to(device=device, dtype=torch.float32)
    if target_full.shape[-2:] != pred.shape[-2:]:
        target_full = F.interpolate(target_full, size=pred.shape[-2:], mode='nearest')
    target = target_full.index_select(1, index).clamp(0.0, 1.0)

    heat_logits = pred_heat_logits.detach().to(device=device, dtype=torch.float32)
    if heat_logits.shape[-2:] != pred.shape[-2:]:
        heat_logits = F.interpolate(heat_logits, size=pred.shape[-2:], mode='bilinear', align_corners=False)
    if heat_logits.shape[1] == len(cfg.head.class_names):
        heat_logits = heat_logits.index_select(1, index)
    elif heat_logits.shape[1] != pred.shape[1]:
        heat_logits = pred.detach()
    heat_score = torch.sigmoid(heat_logits).clamp(0.0, 1.0)

    pos_thr = float(getattr(cfg.train, 'candidate_verifier_pos_thr', 0.30))
    neg_thr = float(getattr(cfg.train, 'candidate_verifier_neg_thr', 0.05))
    hard_thr = float(getattr(cfg.train, 'candidate_verifier_hard_neg_score_thr', 0.12))
    topk = int(getattr(cfg.train, 'candidate_verifier_hard_neg_topk', 192))
    min_neg = int(getattr(cfg.train, 'candidate_verifier_hard_neg_min', 32))
    pos_w = float(getattr(cfg.train, 'candidate_verifier_pos_weight', 2.0))
    neg_w = float(getattr(cfg.train, 'candidate_verifier_neg_weight', 1.0))

    pos_mask = target >= pos_thr
    neg_available = target <= neg_thr
    hard_neg_mask = torch.zeros_like(pos_mask, dtype=torch.bool)

    B, C, H, W = pred.shape
    flat_scores = heat_score.reshape(B, C, -1)
    flat_neg_avail = neg_available.reshape(B, C, -1)
    flat_hard = hard_neg_mask.reshape(B, C, -1)


    for b in range(B):
        for c in range(C):
            avail = flat_neg_avail[b, c]
            n_avail = int(avail.sum().item())
            if n_avail <= 0:
                continue
            scores = flat_scores[b, c].masked_fill(~avail, -1.0)
            k = min(max(topk, min_neg), n_avail)
            vals, inds = torch.topk(scores, k=k, largest=True)
            keep = vals >= hard_thr
            if int(keep.sum().item()) < min(min_neg, k):
                keep[:min(min_neg, k)] = True
            sel = inds[keep]
            if sel.numel() > 0:
                flat_hard[b, c, sel] = True


    target_bin = torch.where(pos_mask, torch.ones_like(target), torch.zeros_like(target))
    weight = torch.zeros_like(target, dtype=torch.float32)
    weight = weight + pos_mask.float() * pos_w
    weight = weight + hard_neg_mask.float() * neg_w

    denom = weight.sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(pred, target_bin, reduction='none')
    loss = (bce * weight).sum() / denom
    return loss.to(dtype=dtype)


# -----------------------------------------------------------------------------
# Name: _class_indices_from_names
# Type: Function
# Description: Converts class-name configuration into detector class indices.
# -----------------------------------------------------------------------------
def _class_indices_from_names(class_names):
    if class_names is None:
        return []
    name_to_idx = {name: i for i, name in enumerate(cfg.head.class_names)}
    idx = []
    for name in class_names:
        if name in name_to_idx:
            idx.append(name_to_idx[name])
    return idx


# -----------------------------------------------------------------------------
# Name: focal_loss_for_classes
# Type: Function
# Description: Computes focal loss restricted to selected classes for auxiliary or verifier training.
# -----------------------------------------------------------------------------
def focal_loss_for_classes(pred, target, class_names):


    idx = _class_indices_from_names(class_names)
    if not idx:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)

    index = torch.as_tensor(idx, device=pred.device, dtype=torch.long)

    class_weights = None
    full_weights = getattr(cfg.train, 'heatmap_class_weights', None)
    if full_weights is not None and len(full_weights) == len(cfg.head.class_names):
        class_weights = [float(full_weights[i]) for i in idx]

    return focal_loss(
        pred.index_select(1, index),
        target.index_select(1, index),
        class_weights=class_weights,
        warn_key="small_object_rescue",
    )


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
# Name: _is_bottom_z_mode_for_validation
# Type: Function
# Description: Checks whether validation should decode the z channel as bottom-z.
# -----------------------------------------------------------------------------
def _is_bottom_z_mode_for_validation() -> bool:
    mode = str(getattr(cfg.head, 'box_z_mode', 'bottom')).strip().lower()
    return mode in {'bottom', 'bottom_z', 'base', 'ground'}


# -----------------------------------------------------------------------------
# Name: _decode_size_for_validation
# Type: Function
# Description: Decodes predicted size residuals into metric width, length, and height for validation.
# -----------------------------------------------------------------------------
def _decode_size_for_validation(size_reg, cls_idx: int):
    vals = np.asarray(size_reg, dtype=np.float32).reshape(3)
    vals = np.clip(vals, -3.0, 4.0)
    size = np.exp(vals)
    if bool(getattr(cfg.head, 'use_class_size_prior', True)):
        priors = getattr(cfg.head, 'class_size_priors', None)
        if priors is not None and int(cls_idx) < len(priors):
            prior = np.asarray(priors[int(cls_idx)], dtype=np.float32).reshape(3)
            size = size * np.maximum(prior, 1e-4)
    return size.astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _decode_center_z_for_validation
# Type: Function
# Description: Decodes the predicted vertical coordinate into a 3D box center z value.
# -----------------------------------------------------------------------------
def _decode_center_z_for_validation(z_reg: float, height: float) -> float:
    if _is_bottom_z_mode_for_validation():
        return float(z_reg) + 0.5 * float(height)
    return float(z_reg)


# -----------------------------------------------------------------------------
# Name: _nuscenes_detection_range_m
# Type: Function
# Description: Returns the official nuScenes detection evaluation radius for a detector class.
# -----------------------------------------------------------------------------
def _nuscenes_detection_range_m(cls_name: str) -> float:
    ranges = {
        'car': 50.0,
        'truck': 50.0,
        'construction_vehicle': 50.0,
        'bus': 50.0,
        'trailer': 50.0,
        'bicycle': 40.0,
        'motorcycle': 40.0,
        'pedestrian': 40.0,
        'barrier': 30.0,
        'traffic_cone': 30.0,
    }
    return float(ranges.get(str(cls_name), float('inf')))


# -----------------------------------------------------------------------------
# Name: _ego_distance_xy
# Type: Function
# Description: Computes radial ground-plane distance from the ego origin to one validation box center.
# -----------------------------------------------------------------------------
def _ego_distance_xy(box) -> float:
    center = box.get('center', [0.0, 0.0, 0.0])
    x = float(center[0])
    y = float(center[1])
    return (x * x + y * y) ** 0.5


# -----------------------------------------------------------------------------
# Name: _filter_nuscenes_detection_range
# Type: Function
# Description: Removes GT or predictions outside the official class-specific nuScenes detection radius.
# -----------------------------------------------------------------------------
def _filter_nuscenes_detection_range(boxes):
    if not bool(getattr(cfg.train, 'val_use_nuscenes_class_range', True)):
        return list(boxes)

    filtered = []
    for box in boxes:
        cls_name = _det_class_name(box)
        max_range = _nuscenes_detection_range_m(cls_name)
        if _ego_distance_xy(box) <= max_range + 1e-6:
            filtered.append(box)
    return filtered


# -----------------------------------------------------------------------------
# Name: _decode_for_validation
# Type: Function
# Description: Decodes heatmap and regression tensors into validation detections.
# -----------------------------------------------------------------------------
def _decode_for_validation(pred_heat, pred_reg, score_thr=None, max_dets=None):


    if score_thr is None:
        score_thr = getattr(cfg.train, 'val_score_threshold', cfg.head.score_threshold)
    if max_dets is None:
        max_dets = getattr(cfg.train, 'val_max_detections', cfg.head.max_detections)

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
        mask = scores[c] > float(score_thr)
        ys, xs = mask.nonzero(as_tuple=True)
        s_vals = scores[c][ys, xs]
        if s_vals.numel() == 0:
            continue

        if s_vals.numel() > int(max_dets):
            topk = s_vals.topk(int(max_dets))
            ys, xs, s_vals = ys[topk.indices], xs[topk.indices], topk.values

        r = reg[:, ys, xs].numpy().T
        xs_np = xs.numpy()
        ys_np = ys.numpy()

        for j in range(len(xs_np)):
            row_x = ys_np[j]
            col_y = xs_np[j]
            cx = (row_x + r[j, 0]) / bev_h * (pr[3] - pr[0]) + pr[0]
            cy = (col_y + r[j, 1]) / bev_w * (pr[4] - pr[1]) + pr[1]
            size = _decode_size_for_validation(r[j, 3:6], c) if r.shape[1] >= 6 else np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
            cz = _decode_center_z_for_validation(r[j, 2], float(size[2]))
            detections.append({
                'class_idx': int(c),
                'class': cfg.head.class_names[c],
                'score': float(s_vals[j].item()),
                'center': [float(cx), float(cy), float(cz)],
            })

    detections.sort(key=lambda d: -d['score'])
    detections = _post_center_nms(detections, max_dets=int(max_dets))
    detections = _filter_nuscenes_detection_range(detections)
    return detections[:int(max_dets)]


# -----------------------------------------------------------------------------
# Name: _gt_boxes_from_real
# Type: Function
# Description: Converts real GT metadata into validation box dictionaries.
# -----------------------------------------------------------------------------
def _gt_boxes_from_real(gt_class_idx, gt_center):


    if isinstance(gt_class_idx, torch.Tensor):
        gt_class_idx = gt_class_idx.detach().cpu().numpy()
    if isinstance(gt_center, torch.Tensor):
        gt_center = gt_center.detach().cpu().numpy()

    boxes = []
    for i in range(int(gt_class_idx.shape[0])):
        cls_idx = int(gt_class_idx[i])
        if cls_idx < 0 or cls_idx >= len(cfg.head.class_names):
            continue
        c = gt_center[i]
        boxes.append({
            'class_idx': cls_idx,
            'class': cfg.head.class_names[cls_idx],
            'center': [float(c[0]), float(c[1]), float(c[2])],
        })
    return _filter_nuscenes_detection_range(boxes)


# -----------------------------------------------------------------------------
# Name: _gt_boxes_for_validation
# Type: Function
# Description: Selects the best available GT box source for validation matching.
# -----------------------------------------------------------------------------
def _gt_boxes_for_validation(heatmaps, reg_targets, reg_masks):

    heatmaps_np = heatmaps.detach().cpu().numpy() if isinstance(heatmaps, torch.Tensor) else heatmaps
    reg_np = reg_targets.detach().cpu().numpy() if isinstance(reg_targets, torch.Tensor) else reg_targets
    mask_np = reg_masks.detach().cpu().numpy() if isinstance(reg_masks, torch.Tensor) else reg_masks
    mask_np = mask_np[0]

    pr = cfg.data.point_cloud_range
    rows_x, cols_y = (mask_np > 0.5).nonzero()
    boxes = []

    for row_x, col_y in zip(rows_x, cols_y):
        cls_idx = int(heatmaps_np[:, row_x, col_y].argmax())
        r = reg_np[:, row_x, col_y]
        cx = (row_x + r[0]) / cfg.data.bev_h * (pr[3] - pr[0]) + pr[0]
        cy = (col_y + r[1]) / cfg.data.bev_w * (pr[4] - pr[1]) + pr[1]
        size = _decode_size_for_validation(r[3:6], cls_idx) if len(r) >= 6 else np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
        cz = _decode_center_z_for_validation(r[2], float(size[2]))
        boxes.append({
            'class_idx': cls_idx,
            'class': cfg.head.class_names[cls_idx],
            'center': [float(cx), float(cy), float(cz)],
        })
    return _filter_nuscenes_detection_range(boxes)


# -----------------------------------------------------------------------------
# Name: _center_distance_xy
# Type: Function
# Description: Computes distance between predicted and GT centers in the BEV plane.
# -----------------------------------------------------------------------------
def _center_distance_xy(a, b):
    dx = float(a['center'][0]) - float(b['center'][0])
    dy = float(a['center'][1]) - float(b['center'][1])
    return (dx * dx + dy * dy) ** 0.5


# -----------------------------------------------------------------------------
# Name: _safe_prf
# Type: Function
# Description: Computes precision, recall, and F1 while avoiding divide-by-zero cases.
# -----------------------------------------------------------------------------
def _safe_prf(tp, fp, fn):
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


# -----------------------------------------------------------------------------
# Name: _match_for_pr
# Type: Function
# Description: Matches predictions to GT boxes at a distance threshold for precision and recall.
# -----------------------------------------------------------------------------
def _match_for_pr(detections, gt_boxes, dist_thr):

    num_classes = len(cfg.head.class_names)
    stats = {
        c: {'tp': 0, 'fp': 0, 'fn': 0, 'gt': 0, 'pred': 0, 'dist_errors': []}
        for c in range(num_classes)
    }

    gt_by_class = {c: [] for c in range(num_classes)}
    det_by_class = {c: [] for c in range(num_classes)}

    for gt in gt_boxes:
        cls = int(gt['class_idx'])
        gt_by_class[cls].append(gt)
        stats[cls]['gt'] += 1

    for det in detections:
        cls = int(det['class_idx'])
        det_by_class[cls].append(det)
        stats[cls]['pred'] += 1

    for cls in range(num_classes):
        gts = gt_by_class[cls]
        dets = sorted(det_by_class[cls], key=lambda d: -d['score'])
        used_gt = set()

        for det in dets:
            best_i = -1
            best_d = 1e9
            for i, gt in enumerate(gts):
                if i in used_gt:
                    continue
                d = _center_distance_xy(det, gt)
                if d < best_d:
                    best_d = d
                    best_i = i

            if best_i >= 0 and best_d <= dist_thr:
                stats[cls]['tp'] += 1
                stats[cls]['dist_errors'].append(best_d)
                used_gt.add(best_i)
            else:
                stats[cls]['fp'] += 1

        stats[cls]['fn'] += max(0, len(gts) - len(used_gt))

    return stats


# -----------------------------------------------------------------------------
# Name: _records_for_ap
# Type: Function
# Description: Builds sorted prediction records used to compute average precision.
# -----------------------------------------------------------------------------
def _records_for_ap(detections, gt_boxes, dist_thr):

    num_classes = len(cfg.head.class_names)
    records = {c: [] for c in range(num_classes)}
    gt_counts = {c: 0 for c in range(num_classes)}

    gt_by_class = {c: [] for c in range(num_classes)}
    det_by_class = {c: [] for c in range(num_classes)}

    for gt in gt_boxes:
        cls = int(gt['class_idx'])
        gt_by_class[cls].append(gt)
        gt_counts[cls] += 1
    for det in detections:
        det_by_class[int(det['class_idx'])].append(det)

    for cls in range(num_classes):
        gts = gt_by_class[cls]
        dets = sorted(det_by_class[cls], key=lambda d: -d['score'])
        used_gt = set()
        for det in dets:
            best_i = -1
            best_d = 1e9
            for i, gt in enumerate(gts):
                if i in used_gt:
                    continue
                d = _center_distance_xy(det, gt)
                if d < best_d:
                    best_d = d
                    best_i = i

            is_tp = False
            if best_i >= 0 and best_d <= dist_thr:
                is_tp = True
                used_gt.add(best_i)
            records[cls].append((float(det['score']), bool(is_tp)))

    return records, gt_counts


# -----------------------------------------------------------------------------
# Name: _compute_ap
# Type: Function
# Description: Computes average precision from cumulative true-positive and false-positive records.
# -----------------------------------------------------------------------------
def _compute_ap(records, n_gt):

    if n_gt <= 0:
        return None
    if len(records) == 0:
        return 0.0

    records = sorted(records, key=lambda x: -x[0])
    tp = torch.tensor([1.0 if r[1] else 0.0 for r in records], dtype=torch.float32)
    fp = 1.0 - tp
    tp_cum = torch.cumsum(tp, dim=0)
    fp_cum = torch.cumsum(fp, dim=0)
    recalls = tp_cum / max(1, n_gt)
    precisions = tp_cum / torch.clamp(tp_cum + fp_cum, min=1e-6)

    ap = 0.0
    for t in torch.linspace(0, 1, 101):
        mask = recalls >= t
        if mask.any():
            ap += float(precisions[mask].max())
    return ap / 101.0


# -----------------------------------------------------------------------------
# Name: _merge_class_stats
# Type: Function
# Description: Aggregates per-class validation counts and AP values into summary metrics.
# -----------------------------------------------------------------------------
def _merge_class_stats(total, new):
    for cls, s in new.items():
        total[cls]['tp'] += s['tp']
        total[cls]['fp'] += s['fp']
        total[cls]['fn'] += s['fn']
        total[cls]['gt'] += s['gt']
        total[cls]['pred'] += s['pred']
        total[cls]['dist_errors'].extend(s['dist_errors'])


# -----------------------------------------------------------------------------
# Name: validate
# Type: Function
# Description: Runs validation over a dataloader and returns loss, mAP, threshold sweep, and class metrics.
# -----------------------------------------------------------------------------
@torch.no_grad()
def validate(model, val_loader, device, amp_enabled=False, label: str = "Val", max_batches_override=None):


    was_training = model.training
    model.eval()

    label = str(label or "Val")
    num_classes = len(cfg.head.class_names)
    total_loss = 0.0
    total_hm = 0.0
    total_reg = 0.0
    total_hm_raw = 0.0
    total_hm_precalib = 0.0
    total_hm_final = 0.0
    n_batches = 0

    dist_thr = float(getattr(cfg.train, 'val_match_distance', 2.0))
    map_distances = list(getattr(cfg.train, 'val_map_distances', [1.0, 2.0, 4.0]))
    if max_batches_override is None:
        max_batches = int(getattr(cfg.train, 'val_max_batches', 0))
    else:
        max_batches = int(max_batches_override)

    loss_source = str(getattr(cfg.train, 'val_loss_on_raw_head', True)).lower()
    if loss_source in {'1', 'true', 'yes', 'raw', 'head', 'head_raw'}:
        loss_source = 'raw'
    elif loss_source in {'final', 'calibrated'}:
        loss_source = 'final'
    else:
        loss_source = 'precalib'

    decode_source = str(getattr(cfg.train, 'val_decode_heat_source', 'final')).strip().lower()
    if decode_source not in {'final', 'precalib', 'raw', 'head', 'head_raw'}:
        decode_source = 'final'
    if decode_source in {'head', 'head_raw'}:
        decode_source = 'raw'

    default_thr = float(getattr(cfg.train, 'val_score_threshold', cfg.head.score_threshold))
    sweep_thresholds = list(getattr(cfg.train, 'val_score_thresholds', []))
    try:
        sweep_thresholds = [float(x) for x in sweep_thresholds]
    except Exception:
        sweep_thresholds = []
    if not sweep_thresholds:
        sweep_thresholds = [default_thr]
    if all(abs(t - default_thr) > 1e-9 for t in sweep_thresholds):
        sweep_thresholds.append(default_thr)
    sweep_thresholds = sorted(set(round(float(t), 6) for t in sweep_thresholds if float(t) >= 0.0))

    class_stats = {
        c: {'tp': 0, 'fp': 0, 'fn': 0, 'gt': 0, 'pred': 0, 'dist_errors': []}
        for c in range(num_classes)
    }
    sweep_stats = {
        float(t): {
            c: {'tp': 0, 'fp': 0, 'fn': 0, 'gt': 0, 'pred': 0, 'dist_errors': []}
            for c in range(num_classes)
        }
        for t in sweep_thresholds
    }

    ap_records = {float(d): {c: [] for c in range(num_classes)} for d in map_distances}
    ap_gt_counts = {float(d): {c: 0 for c in range(num_classes)} for d in map_distances}

    _val_n_total = min(max_batches, len(val_loader)) if max_batches > 0 else len(val_loader)
    _val_start = time.time()

    # -----------------------------------------------------------------------------
    # Name: validate._select_heat
    # Type: Function
    # Description: Chooses raw, pre-calibrated, or final heatmap logits for decoding predictions.
    # -----------------------------------------------------------------------------
    def _select_heat(aux_preds, pred_heat, source: str):
        if not isinstance(aux_preds, dict):
            return pred_heat
        if source == 'raw':
            return aux_preds.get('pred_heat_head_raw', aux_preds.get('pred_heat_raw', pred_heat))
        if source == 'precalib':
            return aux_preds.get('pred_heat_before_calib', aux_preds.get('pred_heat_raw', pred_heat))
        return aux_preds.get('pred_heat_final', pred_heat)

    for batch_idx, batch in enumerate(val_loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        imgs = batch['imgs'].to(device, non_blocking=True)
        cam2ego = batch['cam2ego'].to(device, non_blocking=True)
        intrinsics = batch['intrinsics'].to(device, non_blocking=True)
        radar = batch['radar'].to(device, non_blocking=True)
        heatmaps = batch['heatmaps'].to(device, non_blocking=True)
        reg_targets = batch['reg_targets'].to(device, non_blocking=True)
        reg_masks = batch['reg_masks'].to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=amp_enabled):
            try:
                out = model(imgs, cam2ego, intrinsics, radar, return_aux=True, **lidar_kwargs(batch, device))
                pred_heat, pred_reg, aux_preds = out
            except TypeError:
                pred_heat, pred_reg = model(imgs, cam2ego, intrinsics, radar, **lidar_kwargs(batch, device))
                aux_preds = {}

            heat_raw = _select_heat(aux_preds, pred_heat, 'raw')
            heat_precalib = _select_heat(aux_preds, pred_heat, 'precalib')
            heat_final = _select_heat(aux_preds, pred_heat, 'final')
            heat_for_loss = {'raw': heat_raw, 'precalib': heat_precalib, 'final': heat_final}.get(loss_source, heat_raw)
            heat_for_decode = {'raw': heat_raw, 'precalib': heat_precalib, 'final': heat_final}.get(decode_source, heat_final)

            loss_h = focal_loss(heat_for_loss, heatmaps)
            loss_r = reg_loss(pred_reg, reg_targets, reg_masks)
            loss = loss_h + loss_r


            loss_h_raw = focal_loss(heat_raw, heatmaps)
            loss_h_precalib = focal_loss(heat_precalib, heatmaps)
            loss_h_final = focal_loss(heat_final, heatmaps)

        finite_pack = {
            'val_loss': loss, 'val_hm': loss_h, 'val_reg': loss_r,
            'val_hm_raw': loss_h_raw, 'val_hm_precalib': loss_h_precalib, 'val_hm_final': loss_h_final,
        }
        if not _losses_are_finite(finite_pack):
            if _model_has_nonfinite(model):
                raise RuntimeError("Model is corrupted with NaN/Inf during validation. Resume from a previous checkpoint.")
            print(f"[WARN] Skipping validation batch {batch_idx}: loss NaN/Inf.")
            continue

        total_loss += float(loss.item())
        total_hm += float(loss_h.item())
        total_reg += float(loss_r.item())
        total_hm_raw += float(loss_h_raw.item())
        total_hm_precalib += float(loss_h_precalib.item())
        total_hm_final += float(loss_h_final.item())
        n_batches += 1

        if n_batches % 10 == 0 or n_batches == _val_n_total:
            _ve = time.time() - _val_start
            _veta = _ve / n_batches * max(0, _val_n_total - n_batches)
            print(f"  {label} {n_batches}/{_val_n_total} | elapsed: {_fmt_eta(_ve)} | ETA: {_fmt_eta(_veta)}")


        gt_class_idx_batch = batch.get('gt_class_idx', None)
        gt_center_batch = batch.get('gt_center', None)
        has_real_gt = (
            isinstance(gt_class_idx_batch, (list, tuple))
            and isinstance(gt_center_batch, (list, tuple))
            and len(gt_center_batch) == imgs.shape[0]
            and any(
                (isinstance(c, torch.Tensor) and c.numel() > 0)
                for c in gt_center_batch
            )
        )

        B = imgs.shape[0]
        for b in range(B):
            if has_real_gt:
                gts = _gt_boxes_from_real(gt_class_idx_batch[b], gt_center_batch[b])
            else:
                gts = _gt_boxes_for_validation(heatmaps[b], reg_targets[b], reg_masks[b])


            dets = _decode_for_validation(
                heat_for_decode[b], pred_reg[b],
                score_thr=default_thr,
                max_dets=getattr(cfg.train, 'val_max_detections', cfg.head.max_detections),
            )
            stats_b = _match_for_pr(dets, gts, dist_thr=dist_thr)
            _merge_class_stats(class_stats, stats_b)

            for d in map_distances:
                d = float(d)
                rec_b, gt_cnt_b = _records_for_ap(dets, gts, dist_thr=d)
                for cls in range(num_classes):
                    ap_records[d][cls].extend(rec_b[cls])
                    ap_gt_counts[d][cls] += gt_cnt_b[cls]


            for thr in sweep_thresholds:
                dets_thr = _decode_for_validation(
                    heat_for_decode[b], pred_reg[b],
                    score_thr=float(thr),
                    max_dets=getattr(cfg.train, 'val_max_detections', cfg.head.max_detections),
                )
                stats_thr = _match_for_pr(dets_thr, gts, dist_thr=dist_thr)
                _merge_class_stats(sweep_stats[float(thr)], stats_thr)

    n = max(1, n_batches)
    total_tp = sum(class_stats[c]['tp'] for c in range(num_classes))
    total_fp = sum(class_stats[c]['fp'] for c in range(num_classes))
    total_fn = sum(class_stats[c]['fn'] for c in range(num_classes))
    precision, recall, f1 = _safe_prf(total_tp, total_fp, total_fn)

    all_dist_errors = []
    for c in range(num_classes):
        all_dist_errors.extend(class_stats[c]['dist_errors'])
    mean_dist_error = float(sum(all_dist_errors) / len(all_dist_errors)) if all_dist_errors else 0.0

    map_by_distance = {}
    ap_per_class_by_distance = {}
    for d in map_distances:
        d = float(d)
        ap_per_class = {}
        valid_aps = []
        for cls in range(num_classes):
            ap = _compute_ap(ap_records[d][cls], ap_gt_counts[d][cls])
            cls_name = cfg.head.class_names[cls]
            ap_per_class[cls_name] = 0.0 if ap is None else float(ap)
            if ap is not None:
                valid_aps.append(float(ap))
        map_by_distance[d] = float(sum(valid_aps) / len(valid_aps)) if valid_aps else 0.0
        ap_per_class_by_distance[d] = ap_per_class

    main_map_dist = float(getattr(cfg.train, 'val_map_main_distance', 2.0))
    if main_map_dist not in map_by_distance:
        main_map_dist = float(map_distances[0]) if map_distances else 2.0
    mAP = map_by_distance.get(main_map_dist, 0.0)

    per_class = {}
    ap_main = ap_per_class_by_distance.get(main_map_dist, {})
    for cls in range(num_classes):
        s = class_stats[cls]
        p_c, r_c, f1_c = _safe_prf(s['tp'], s['fp'], s['fn'])
        mean_err_c = float(sum(s['dist_errors']) / len(s['dist_errors'])) if s['dist_errors'] else 0.0
        name = cfg.head.class_names[cls]
        per_class[name] = {
            'precision': p_c,
            'recall': r_c,
            'f1': f1_c,
            'ap': float(ap_main.get(name, 0.0)),
            'tp': s['tp'], 'fp': s['fp'], 'fn': s['fn'],
            'gt': s['gt'], 'pred': s['pred'],
            'mean_dist_error': mean_err_c,
        }

    threshold_sweep = {}
    best_thr = None
    best_f1 = -1.0
    for thr, stats_by_class in sweep_stats.items():
        tp = sum(stats_by_class[c]['tp'] for c in range(num_classes))
        fp = sum(stats_by_class[c]['fp'] for c in range(num_classes))
        fn = sum(stats_by_class[c]['fn'] for c in range(num_classes))
        p_thr, r_thr, f1_thr = _safe_prf(tp, fp, fn)
        threshold_sweep[float(thr)] = {
            'precision': p_thr, 'recall': r_thr, 'f1': f1_thr,
            'tp': tp, 'fp': fp, 'fn': fn,
        }
        if f1_thr > best_f1:
            best_f1 = f1_thr
            best_thr = float(thr)

    if was_training:
        model.train()

    return {
        'label': label,
        'loss_source': loss_source,
        'decode_source': decode_source,
        'score_threshold': default_thr,
        'val_loss': total_loss / n,
        'val_hm': total_hm / n,
        'val_reg': total_reg / n,
        'val_hm_raw': total_hm_raw / n,
        'val_hm_precalib': total_hm_precalib / n,
        'val_hm_final': total_hm_final / n,
        'val_loss_raw': (total_hm_raw + total_reg) / n,
        'val_loss_precalib': (total_hm_precalib + total_reg) / n,
        'val_loss_final': (total_hm_final + total_reg) / n,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mAP': mAP,
        'map_distance': main_map_dist,
        'mAP_by_distance': map_by_distance,
        'mean_dist_error': mean_dist_error,
        'tp': total_tp,
        'fp': total_fp,
        'fn': total_fn,
        'per_class': per_class,
        'n_val_batches': n_batches,
        'threshold_sweep': threshold_sweep,
        'best_threshold': best_thr,
        'best_threshold_f1': best_f1,
        'nuscenes_class_range_filter': bool(getattr(cfg.train, 'val_use_nuscenes_class_range', True)),
        'nuscenes_class_ranges_m': {name: _nuscenes_detection_range_m(name) for name in cfg.head.class_names},
    }


# -----------------------------------------------------------------------------
# Name: _print_validation_summary
# Type: Function
# Description: Prints compact validation results, including PR/F1 and mAP at multiple distances.
# -----------------------------------------------------------------------------
def _print_validation_summary(epoch, stats):
    label = str(stats.get('label', 'Val'))
    map_parts = ' '.join([f"mAP@{d:g}m={v:.4f}" for d, v in stats['mAP_by_distance'].items()])
    loss_src = stats.get('loss_source', 'raw')
    decode_src = stats.get('decode_source', 'final')
    score_thr = float(stats.get('score_threshold', getattr(cfg.train, 'val_score_threshold', cfg.head.score_threshold)))
    print(
        f"{label} Epoch {epoch:03d} | "
        f"loss({loss_src})={stats['val_loss']:.4f} hm={stats['val_hm']:.4f} reg={stats['val_reg']:.4f} | "
        f"hm_raw={stats.get('val_hm_raw', 0.0):.4f} "
        f"hm_pre={stats.get('val_hm_precalib', 0.0):.4f} "
        f"hm_final={stats.get('val_hm_final', 0.0):.4f} | "
        f"decode={decode_src}@{score_thr:g} | "
        f"P@{getattr(cfg.train, 'val_match_distance', 2.0):g}m={stats['precision']:.4f} "
        f"R={stats['recall']:.4f} F1={stats['f1']:.4f} | "
        f"{map_parts} | "
        f"mean_dist={stats['mean_dist_error']:.3f}m | "
        f"TP={stats['tp']} FP={stats['fp']} FN={stats['fn']}"
    )

    sweep = stats.get('threshold_sweep', None)
    if isinstance(sweep, dict) and sweep:
        best_thr = stats.get('best_threshold', None)
        best_f1 = stats.get('best_threshold_f1', None)
        if best_thr is not None and best_f1 is not None:
            print(f"{label} threshold sweep: best F1={float(best_f1):.4f} at score_thr={float(best_thr):g}")

        parts = []
        for thr in sorted(sweep.keys())[:7]:
            s_thr = sweep[thr]
            parts.append(
                f"{float(thr):g}:P{s_thr['precision']:.2f}/R{s_thr['recall']:.2f}/F1{s_thr['f1']:.2f}/FP{s_thr['fp']}"
            )
        if parts:
            print(f"{label} sweep detail | " + "  ".join(parts))

    if bool(getattr(cfg.train, 'val_print_per_class', True)):
        print(f"{label} per class:")
        for name, s in stats['per_class'].items():
            if s['gt'] == 0 and s['pred'] == 0:
                continue
            print(
                f"  {name:<22} "
                f"AP={s['ap']:.3f} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                f"err={s['mean_dist_error']:.2f}m "
                f"GT={s['gt']} Pred={s['pred']} TP={s['tp']} FP={s['fp']} FN={s['fn']}"
            )


# -----------------------------------------------------------------------------
# Name: _tensor_is_finite
# Type: Function
# Description: Checks whether a tensor contains only finite values.
# -----------------------------------------------------------------------------
def _tensor_is_finite(x) -> bool:

    if isinstance(x, torch.Tensor):
        if not torch.is_floating_point(x) and not torch.is_complex(x):
            return True
        return bool(torch.isfinite(x.detach()).all().item())
    try:
        return bool(torch.isfinite(torch.tensor(float(x))).item())
    except Exception:
        return True


# -----------------------------------------------------------------------------
# Name: _first_nonfinite_in_state_dict
# Type: Function
# Description: Finds the first checkpoint tensor that contains NaN or Inf values.
# -----------------------------------------------------------------------------
def _first_nonfinite_in_state_dict(state_dict, max_report: int = 8):
    bad = []
    for name, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        if not torch.is_floating_point(value) and not torch.is_complex(value):
            continue
        finite = torch.isfinite(value.detach())
        if not bool(finite.all().item()):
            n_bad = int((~finite).sum().item())
            bad.append(f"{name}: {n_bad} NaN/Inf values out of {value.numel()}")
            if len(bad) >= max_report:
                break
    return bad


# -----------------------------------------------------------------------------
# Name: _unwrap_model_for_state
# Type: Function
# Description: Returns the base model used for checkpoint state extraction.
# -----------------------------------------------------------------------------
def _unwrap_model_for_state(model):
    return model.module if hasattr(model, "module") else model


# -----------------------------------------------------------------------------
# Name: _model_has_nonfinite
# Type: Function
# Description: Checks whether model parameters or buffers contain NaN or Inf values.
# -----------------------------------------------------------------------------
def _model_has_nonfinite(model, max_report: int = 8) -> bool:
    raw_model = _unwrap_model_for_state(model)
    bad = _first_nonfinite_in_state_dict(raw_model.state_dict(), max_report=max_report)
    if bad:
        print("[FATAL] Model contains NaN/Inf weights:")
        for item in bad:
            print(f"  - {item}")
        return True
    return False


# -----------------------------------------------------------------------------
# Name: _batch_has_nonfinite
# Type: Function
# Description: Checks whether any tensor in a training batch contains non-finite values.
# -----------------------------------------------------------------------------
def _batch_has_nonfinite(batch_tensors: dict, max_report: int = 8) -> bool:
    bad = []
    for name, value in batch_tensors.items():
        if isinstance(value, torch.Tensor) and (torch.is_floating_point(value) or torch.is_complex(value)):
            finite = torch.isfinite(value.detach())
            if not bool(finite.all().item()):
                n_bad = int((~finite).sum().item())
                bad.append(f"{name}: {n_bad} NaN/Inf values out of {value.numel()}")
                if len(bad) >= max_report:
                    break
    if bad:
        print("[WARN] Batch has NaN/Inf input/target values; skipping batch:")
        for item in bad:
            print(f"  - {item}")
        return True
    return False


# -----------------------------------------------------------------------------
# Name: _losses_are_finite
# Type: Function
# Description: Checks all loss components before allowing an optimizer step.
# -----------------------------------------------------------------------------
def _losses_are_finite(loss_dict: dict) -> bool:
    bad = []
    for name, value in loss_dict.items():
        if isinstance(value, torch.Tensor) and not _tensor_is_finite(value):
            bad.append(f"{name}={value.detach().float().item() if value.numel() == 1 else 'non-finite tensor'}")
    if bad:
        print("[WARN] NaN/Inf loss detected: " + ", ".join(bad))
        return False
    return True


# -----------------------------------------------------------------------------
# Name: _checkpoint_model_is_finite
# Type: Function
# Description: Verifies that a checkpoint file contains finite model weights before resuming.
# -----------------------------------------------------------------------------
def _checkpoint_model_is_finite(path: str, device='cpu') -> bool:
    try:
        ckpt = torch.load(path, map_location=device)
        state = ckpt.get('model', ckpt)
        bad = _first_nonfinite_in_state_dict(state, max_report=3)
        if bad:
            print(f"[WARN] Skipping corrupted NaN/Inf checkpoint: {path}")
            for item in bad:
                print(f"  - {item}")
            return False
        return True
    except Exception as e:
        print(f"[WARN] Cannot verify checkpoint {path}: {e}")
        return False


# -----------------------------------------------------------------------------
# Name: _latest_finite_checkpoint
# Type: Function
# Description: Finds the most recent checkpoint in a directory that passes finite-weight checks.
# -----------------------------------------------------------------------------
def _latest_finite_checkpoint(checkpoint_dir: str):


    preferred = [
        os.path.join(checkpoint_dir, os.environ.get("CHECKPOINT_LAST_FILENAME", "checkpoint_last.pth")),
        os.path.join(checkpoint_dir, os.environ.get("CHECKPOINT_PRELAST_FILENAME", "checkpoint_prelast.pth")),
    ]
    for path in preferred:
        if os.path.isfile(path) and _checkpoint_model_is_finite(path, device='cpu'):
            return path

    ckpts = sorted(glob.glob(os.path.join(checkpoint_dir, 'epoch_*.pth')))
    for path in reversed(ckpts):
        if _checkpoint_model_is_finite(path, device='cpu'):
            return path
    return None

# -----------------------------------------------------------------------------
# Name: _save_training_checkpoint
# Type: Function
# Description: Writes a training checkpoint with model, optimizer, scheduler, scaler, and best metrics.
# -----------------------------------------------------------------------------
def _save_training_checkpoint(path, epoch, model, optimizer, scheduler, scaler, best_map, best_val_stats=None):


    raw_model = _unwrap_model_for_state(model)
    if _model_has_nonfinite(raw_model):
        print(f"[WARN] Not saving corrupted checkpoint: {path}")
        return False

    torch.save({
        'epoch': epoch,
        'model': raw_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'best_map': best_map,
        'best_val_stats': best_val_stats,
    }, path)
    return True


# -----------------------------------------------------------------------------
# Name: _fmt_eta
# Type: Function
# Description: Formats seconds as a compact training ETA string.
# -----------------------------------------------------------------------------
def _fmt_eta(seconds: float) -> str:
    s = max(0, int(seconds))
    h, r = divmod(s, 3600)
    m, s2 = divmod(r, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    return f"{m}m{s2:02d}s"
