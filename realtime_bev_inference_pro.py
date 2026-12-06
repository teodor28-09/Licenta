

from __future__ import annotations

import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PROJECT_DIR = r""
DEFAULT_PROJECT_DIR = Path(PROJECT_DIR).expanduser().resolve() if str(PROJECT_DIR).strip() else Path(__file__).resolve().parent

PROFILE = "trainval"

CHECKPOINT = str(DEFAULT_PROJECT_DIR / "checkpoints" / "CARMA_map0.4922.pth")
DATA_ROOT  = str(DEFAULT_PROJECT_DIR / "data" / "nuscenes" / "v1.0-mini")
VERSION    = "v1.0-mini"
SPLIT      = "val"

MAX_SAMPLES     = 0
DATASET_PERCENT = 100.0
SUBSET_MODE     = "first"
SUBSET_SEED     = 42

DEVICE       = "cuda"
AMP          = True
STRICT_LOAD  = False

DECODE_HEAT       = "final"
START_THRESHOLD   = 0.30
MAX_DETECTIONS    = 120
FPS               = 24
WINDOW_W          = 1720
WINDOW_H          = 900

DRAW_RADAR        = True
DRAW_HEATMAP_BG   = True
DRAW_LABELS       = True
DRAW_GRID         = True

SAVE_FRAMES_DIR   = ""


# -----------------------------------------------------------------------------
# Name: _project_root
# Type: Function
# Description: Finds the project directory used before importing config, model, and dataset modules.
# -----------------------------------------------------------------------------
def _project_root() -> Path:
    if str(PROJECT_DIR).strip():
        return Path(PROJECT_DIR).expanduser().resolve()
    return Path(__file__).resolve().parent


# -----------------------------------------------------------------------------
# Name: _set_env
# Type: Function
# Description: Applies a non-empty environment override before configuration is imported.
# -----------------------------------------------------------------------------
def _set_env(name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str) and value.strip() == "":
        return
    os.environ[str(name)] = str(value)


# -----------------------------------------------------------------------------
# Name: _prepare_env
# Type: Function
# Description: Applies profile and inference settings before loading CARMA modules.
# -----------------------------------------------------------------------------
def _prepare_env() -> Path:
    root = _project_root()
    if not root.exists():
        raise FileNotFoundError(f"PROJECT_DIR does not exist: {root}")

    sys.path.insert(0, str(root))
    os.chdir(str(root))

    if str(PROFILE).strip():
        import run_train_module
        profiles = getattr(run_train_module, "PROFILES", {})
        if PROFILE not in profiles:
            raise ValueError(f"Unknown PROFILE: {PROFILE}. Options: {sorted(profiles.keys())}")
        for k, v in dict(profiles[PROFILE]).items():
            os.environ[str(k)] = str(v)
        print(f"[RT] Profile applied: {PROFILE}")

    _set_env("NUSCENES_DATAROOT", DATA_ROOT)
    _set_env("NUSCENES_VERSION", VERSION)
    _set_env("TRAIN_STAGE", "all")
    _set_env("BATCH_SIZE", 1)
    _set_env("NUM_WORKERS", 0)
    _set_env("USE_CBGS", 0)
    _set_env("USE_GRADIENT_CHECKPOINTING", 0)
    _set_env("AMP", int(bool(AMP)))
    _set_env("SCORE_THRESHOLD", START_THRESHOLD)
    _set_env("VIZ_SCORE_THRESHOLD", START_THRESHOLD)
    _set_env("VAL_DECODE_HEAT", DECODE_HEAT)

    if SPLIT.lower() == "val":
        _set_env("VAL_MAX_SAMPLES", MAX_SAMPLES)
        _set_env("VAL_DATASET_PERCENT", DATASET_PERCENT)
    else:
        _set_env("TRAIN_MAX_SAMPLES", MAX_SAMPLES)
        _set_env("TRAIN_DATASET_PERCENT", DATASET_PERCENT)

    _set_env("DATASET_SUBSET_MODE", SUBSET_MODE)
    _set_env("DATASET_SUBSET_SEED", SUBSET_SEED)
    return root


PROJECT_ROOT = _prepare_env()

import cv2
import numpy as np
import torch
from torch.amp import autocast

from config import cfg
from model_fusion import CARMADet
from processing import build_dataloader
from visualize import decode_predictions, gt_boxes_from_targets


# -----------------------------------------------------------------------------
# Name: P
# Type: Class
# Description: Groups BGR color constants used by the OpenCV HUD renderers.
# -----------------------------------------------------------------------------
class P:
    bg_deep      = ( 10,  12,  16)
    bg_panel     = ( 15,  18,  24)
    bg_elevated  = ( 22,  27,  36)
    bg_card      = ( 26,  32,  42)
    bg_header    = ( 13,  16,  21)

    border_subtle  = ( 28,  34,  44)
    border_visible = ( 45,  55,  72)
    border_accent  = ( 95, 130, 175)

    text_primary   = (228, 232, 240)
    text_secondary = (150, 162, 178)
    text_muted     = ( 90, 100, 115)
    text_dim       = ( 60,  68,  80)

    accent         = (255, 215, 130)
    accent_soft    = (190, 165, 100)
    accent_warm    = ( 90, 170, 255)
    accent_green   = (140, 220, 120)
    accent_red     = ( 80,  90, 230)

    grid_minor = ( 22,  26,  34)
    grid_major = ( 38,  44,  56)
    ring_color = ( 52,  62,  80)
    axis_color = ( 68,  82, 102)

    ego_core   = (255, 230, 160)
    ego_glow   = ( 90,  80,  55)


CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    'car':                  (255, 195, 120),
    'truck':                (245, 165,  85),
    'construction_vehicle': (220, 140,  70),
    'bus':                  (200, 220, 100),
    'trailer':              (170, 220, 145),
    'barrier':              (130, 200, 220),
    'motorcycle':           (220, 140, 245),
    'bicycle':              (170, 110, 245),
    'pedestrian':           (140, 180, 255),
    'traffic_cone':         (100, 180, 245),
}

GT_OUTLINE = (240, 245, 252)
GT_FILL    = (180, 190, 205)


HEADER_H  = 56
FOOTER_H  = 30
SIDEBAR_W = 340
GAP_PX    = 1


F_PRIM   = cv2.FONT_HERSHEY_DUPLEX
F_PLAIN  = cv2.FONT_HERSHEY_PLAIN
F_SIMPLE = cv2.FONT_HERSHEY_SIMPLEX


# -----------------------------------------------------------------------------
# Name: _blend_rect
# Type: Function
# Description: Alpha-blends a rectangle into the HUD without replacing the underlying frame completely.
# -----------------------------------------------------------------------------
def _blend_rect(img: np.ndarray, x: int, y: int, w: int, h: int, color, alpha: float) -> None:

    H, W = img.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


# -----------------------------------------------------------------------------
# Name: _blend_poly
# Type: Function
# Description: Alpha-blends a polygon into the HUD for translucent BEV box fills.
# -----------------------------------------------------------------------------
def _blend_poly(img: np.ndarray, poly: np.ndarray, color, alpha: float) -> None:

    if poly is None or len(poly) < 3:
        return
    H, W = img.shape[:2]
    xs, ys = poly[:, 0], poly[:, 1]
    x1, y1 = max(0, int(xs.min())), max(0, int(ys.min()))
    x2, y2 = min(W, int(xs.max()) + 1), min(H, int(ys.max()) + 1)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    shifted = (poly - np.array([[x1, y1]])).astype(np.int32)
    cv2.fillPoly(mask, [shifted], 255)
    overlay = np.full_like(roi, color, dtype=np.uint8)
    inv_alpha = 1.0 - alpha
    mask_f = (mask.astype(np.float32) / 255.0)[..., None]
    blended = roi.astype(np.float32) * (1.0 - mask_f * alpha) + overlay.astype(np.float32) * (mask_f * alpha)
    img[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    _ = inv_alpha


# -----------------------------------------------------------------------------
# Name: _put_text
# Type: Function
# Description: Writes anti-aliased HUD text with the selected OpenCV font and color.
# -----------------------------------------------------------------------------
def _put_text(img, text, org, font=F_PRIM, scale=0.5, color=P.text_primary, thick=1, line=cv2.LINE_AA):
    cv2.putText(img, text, org, font, scale, color, thick, line)


# -----------------------------------------------------------------------------
# Name: _hairline
# Type: Function
# Description: Draws a thin separator line used by panels and cards.
# -----------------------------------------------------------------------------
def _hairline(img, p1, p2, color=P.border_subtle):
    cv2.line(img, p1, p2, color, 1, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# Name: _rounded_panel
# Type: Function
# Description: Draws a panel-like rectangle with subtle border styling for the HUD layout.
# -----------------------------------------------------------------------------
def _rounded_panel(img, x, y, w, h, *, fill=P.bg_panel, border=P.border_subtle, radius=8):

    cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), border, 1, cv2.LINE_AA)

    nl = 12
    cv2.line(img, (x, y), (x + nl, y), P.border_visible, 1, cv2.LINE_AA)
    cv2.line(img, (x, y), (x, y + nl), P.border_visible, 1, cv2.LINE_AA)
    cv2.line(img, (x + w, y + h), (x + w - nl, y + h), P.border_visible, 1, cv2.LINE_AA)
    cv2.line(img, (x + w, y + h), (x + w, y + h - nl), P.border_visible, 1, cv2.LINE_AA)
    _ = radius


# -----------------------------------------------------------------------------
# Name: _dashed_line
# Type: Function
# Description: Draws dashed guide lines used for grid, axes, or box styling.
# -----------------------------------------------------------------------------
def _dashed_line(img, p1, p2, color, dash=6, gap=4, thick=1):
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    d = p2 - p1
    length = float(np.hypot(d[0], d[1]))
    if length < 1e-3:
        return
    u = d / length
    n = int(length // (dash + gap)) + 1
    for i in range(n):
        s = i * (dash + gap)
        e = min(s + dash, length)
        if e <= s:
            break
        a = p1 + u * s
        b = p1 + u * e
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thick, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# Name: _class_idx
# Type: Function
# Description: Resolves a detection class index from either stored index or class name.
# -----------------------------------------------------------------------------
def _class_idx(det: Dict[str, Any]) -> int:
    if "class_idx" in det:
        return int(det["class_idx"])
    try:
        return list(cfg.head.class_names).index(str(det.get("class", "")))
    except Exception:
        return 0


# -----------------------------------------------------------------------------
# Name: _class_color
# Type: Function
# Description: Returns the BGR color assigned to a detector class in the visualization HUD.
# -----------------------------------------------------------------------------
def _class_color(name: str, fallback=(180, 180, 180)) -> Tuple[int, int, int]:
    return CLASS_COLORS_BGR.get(str(name), fallback)


# -----------------------------------------------------------------------------
# Name: _bev_to_px
# Type: Function
# Description: Converts BEV ego coordinates in meters to pixels inside a viewer panel.
# -----------------------------------------------------------------------------
def _bev_to_px(x: float, y: float, panel_x: int, panel_y: int, panel_w: int, panel_h: int) -> Tuple[int, int]:

    pr = cfg.data.point_cloud_range
    x_min, y_min, x_max, y_max = float(pr[0]), float(pr[1]), float(pr[3]), float(pr[4])
    px = panel_x + int(round((float(y) - y_min) / max(1e-6, (y_max - y_min)) * (panel_w - 1)))
    py = panel_y + int(round((1.0 - (float(x) - x_min) / max(1e-6, (x_max - x_min))) * (panel_h - 1)))
    return px, py


# -----------------------------------------------------------------------------
# Name: _meters_per_px
# Type: Function
# Description: Computes metric scale per pixel for drawing range rings and scale bars.
# -----------------------------------------------------------------------------
def _meters_per_px(panel_w: int, panel_h: int) -> Tuple[float, float]:
    pr = cfg.data.point_cloud_range
    mx = (float(pr[3]) - float(pr[0])) / max(1, panel_h)
    my = (float(pr[4]) - float(pr[1])) / max(1, panel_w)
    return mx, my


# -----------------------------------------------------------------------------
# Name: _draw_grid_and_rings
# Type: Function
# Description: Draws grid lines and range rings for spatial scale in the HUD.
# -----------------------------------------------------------------------------
def _draw_grid_and_rings(canvas, panel_x, panel_y, panel_w, panel_h, *, show_grid=True):
    pr = cfg.data.point_cloud_range
    x_min, y_min, x_max, y_max = float(pr[0]), float(pr[1]), float(pr[3]), float(pr[4])

    if show_grid:

        for x in np.arange(np.ceil(x_min / 5) * 5, x_max + 1e-3, 5):
            p1 = _bev_to_px(x, y_min, panel_x, panel_y, panel_w, panel_h)
            p2 = _bev_to_px(x, y_max, panel_x, panel_y, panel_w, panel_h)
            c = P.grid_major if abs(x % 20) < 1e-3 else P.grid_minor
            cv2.line(canvas, p1, p2, c, 1, cv2.LINE_AA)
        for y in np.arange(np.ceil(y_min / 5) * 5, y_max + 1e-3, 5):
            p1 = _bev_to_px(x_min, y, panel_x, panel_y, panel_w, panel_h)
            p2 = _bev_to_px(x_max, y, panel_x, panel_y, panel_w, panel_h)
            c = P.grid_major if abs(y % 20) < 1e-3 else P.grid_minor
            cv2.line(canvas, p1, p2, c, 1, cv2.LINE_AA)


    ex, ey = _bev_to_px(0.0, 0.0, panel_x, panel_y, panel_w, panel_h)
    mx, my = _meters_per_px(panel_w, panel_h)

    m_per_px = 0.5 * (mx + my)
    for radius_m in (20, 40, 60, 80):
        r_px = int(round(radius_m / max(1e-6, m_per_px)))
        if r_px < 8:
            continue

        cv2.circle(canvas, (ex, ey), r_px, P.ring_color, 1, cv2.LINE_AA)

        lx = ex + int(r_px * 0.707)
        ly = ey - int(r_px * 0.707)
        _put_text(canvas, f"{radius_m}m", (lx + 4, ly - 2), font=F_PLAIN, scale=0.9,
                  color=P.text_muted, thick=1)


    p1 = _bev_to_px(x_min, 0, panel_x, panel_y, panel_w, panel_h)
    p2 = _bev_to_px(x_max, 0, panel_x, panel_y, panel_w, panel_h)
    cv2.line(canvas, p1, p2, P.axis_color, 1, cv2.LINE_AA)
    p1 = _bev_to_px(0, y_min, panel_x, panel_y, panel_w, panel_h)
    p2 = _bev_to_px(0, y_max, panel_x, panel_y, panel_w, panel_h)
    cv2.line(canvas, p1, p2, P.axis_color, 1, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# Name: _draw_ego
# Type: Function
# Description: Draws the ego vehicle marker in a BEV panel.
# -----------------------------------------------------------------------------
def _draw_ego(canvas, panel_x, panel_y, panel_w, panel_h, *, pulse: float = 0.0):
    cx, cy = _bev_to_px(0.0, 0.0, panel_x, panel_y, panel_w, panel_h)

    glow_r = int(22 + 6 * pulse)
    for i, alpha in ((glow_r + 6, 0.06), (glow_r + 3, 0.10), (glow_r, 0.18)):
        overlay = canvas.copy()
        cv2.circle(overlay, (cx, cy), i, P.ego_core, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)

    cv2.circle(canvas, (cx, cy), 14, P.ego_core, 1, cv2.LINE_AA)

    tri = np.asarray([[cx, cy - 11], [cx - 7, cy + 8], [cx + 7, cy + 8]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], P.ego_core, cv2.LINE_AA)

    cv2.line(canvas, (cx, cy), (cx, cy - 22), P.ego_core, 1, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# Name: _draw_radar
# Type: Function
# Description: Draws radar points on a BEV panel for sensor context.
# -----------------------------------------------------------------------------
def _draw_radar(canvas, radar_np, panel_x, panel_y, panel_w, panel_h):
    if radar_np is None or radar_np.size == 0:
        return
    pts = np.asarray(radar_np)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return
    if pts.shape[1] >= 3:
        valid = np.abs(pts[:, :3]).sum(axis=1) > 1e-5
    else:
        valid = np.abs(pts[:, :2]).sum(axis=1) > 1e-5
    pts = pts[valid]
    if len(pts) == 0:
        return
    max_draw = min(len(pts), int(getattr(cfg.train, "viz_radar_max_points", 1500)))
    pts = pts[:max_draw]


    for x, y in pts[:, :2]:
        px, py = _bev_to_px(float(x), float(y), panel_x, panel_y, panel_w, panel_h)
        if panel_x <= px < panel_x + panel_w and panel_y <= py < panel_y + panel_h:
            cv2.circle(canvas, (px, py), 2, (60, 75, 95), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 1, (180, 195, 215), -1, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# Name: _build_heat_layer
# Type: Function
# Description: Creates a colored heatmap overlay used behind BEV boxes.
# -----------------------------------------------------------------------------
def _build_heat_layer(heat_chw: Optional[np.ndarray], panel_w: int, panel_h: int) -> Optional[np.ndarray]:
    if heat_chw is None:
        return None
    h = np.asarray(heat_chw, dtype=np.float32)
    if h.ndim == 3:
        h = h.max(axis=0)
    h = np.nan_to_num(h, nan=0.0, posinf=1.0, neginf=0.0)
    h = np.clip(h, 0.0, 1.0)

    disp = np.flipud(h)
    disp = cv2.resize(disp, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
    disp_u8 = np.clip(disp * 255.0, 0, 255).astype(np.uint8)

    return cv2.applyColorMap(disp_u8, cv2.COLORMAP_INFERNO)


# -----------------------------------------------------------------------------
# Name: _box_corners_px
# Type: Function
# Description: Computes BEV pixel corners for a detection or GT box footprint.
# -----------------------------------------------------------------------------
def _box_corners_px(det, panel_x, panel_y, panel_w, panel_h) -> np.ndarray:
    cx, cy, _ = det.get("center", [0.0, 0.0, 0.0])
    w, l, _  = det.get("size",   [1.0, 1.0, 1.0])
    yaw = float(det.get("yaw", 0.0))

    corners = np.asarray([[-l / 2, -w / 2], [l / 2, -w / 2],
                          [ l / 2,  w / 2], [-l / 2,  w / 2]], dtype=np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.asarray([[c, -s], [s, c]], dtype=np.float32)
    pts = corners @ R.T + np.asarray([cx, cy], dtype=np.float32)
    return np.asarray([_bev_to_px(x, y, panel_x, panel_y, panel_w, panel_h) for x, y in pts],
                      dtype=np.int32)


# -----------------------------------------------------------------------------
# Name: _draw_pred_box
# Type: Function
# Description: Draws one predicted BEV box with class color, score, and orientation cue.
# -----------------------------------------------------------------------------
def _draw_pred_box(canvas, det, panel_x, panel_y, panel_w, panel_h, *, draw_label=True):
    name = str(det.get("class", ""))
    color = _class_color(name)
    score = float(det.get("score", 0.0))

    poly = _box_corners_px(det, panel_x, panel_y, panel_w, panel_h)


    fill_alpha = 0.10 + 0.25 * np.clip(score, 0.0, 1.0)
    _blend_poly(canvas, poly, color, fill_alpha)


    cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)


    for i in range(4):
        a = poly[i]
        b = poly[(i + 1) % 4]

        mid = a + ((b - a) * 0.22).astype(np.int32)
        cv2.line(canvas, tuple(a.tolist()), tuple(mid.tolist()), color, 3, cv2.LINE_AA)


    cx, cy, _ = det["center"]
    _, l, _ = det["size"]
    yaw = float(det["yaw"])
    p0 = _bev_to_px(cx, cy, panel_x, panel_y, panel_w, panel_h)
    p1 = _bev_to_px(cx + np.cos(yaw) * l * 0.55,
                    cy + np.sin(yaw) * l * 0.55,
                    panel_x, panel_y, panel_w, panel_h)
    cv2.arrowedLine(canvas, p0, p1, color, 1, tipLength=0.28, line_type=cv2.LINE_AA)

    if draw_label:

        top_idx = int(np.argmin(poly[:, 1]))
        anchor = (int(poly[top_idx, 0]) + 4, int(poly[top_idx, 1]) - 6)
        label = f"{name} · {score:.2f}"

        _put_text(canvas, label, (anchor[0] + 1, anchor[1] + 1), font=F_PLAIN, scale=0.85,
                  color=(0, 0, 0), thick=1)
        _put_text(canvas, label, anchor, font=F_PLAIN, scale=0.85, color=color, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_gt_box
# Type: Function
# Description: Draws one ground-truth BEV box using the GT styling.
# -----------------------------------------------------------------------------
def _draw_gt_box(canvas, det, panel_x, panel_y, panel_w, panel_h, *, draw_label=True):
    name = str(det.get("class", ""))
    poly = _box_corners_px(det, panel_x, panel_y, panel_w, panel_h)


    _blend_poly(canvas, poly, GT_FILL, 0.06)


    for i in range(4):
        a = poly[i]
        b = poly[(i + 1) % 4]
        _dashed_line(canvas, tuple(a.tolist()), tuple(b.tolist()), GT_OUTLINE, dash=5, gap=3, thick=1)


    for p in poly:
        cv2.circle(canvas, tuple(p.tolist()), 2, GT_OUTLINE, -1, cv2.LINE_AA)


    cx, cy, _ = det["center"]
    _, l, _ = det["size"]
    yaw = float(det["yaw"])
    p0 = _bev_to_px(cx, cy, panel_x, panel_y, panel_w, panel_h)
    p1 = _bev_to_px(cx + np.cos(yaw) * l * 0.5,
                    cy + np.sin(yaw) * l * 0.5,
                    panel_x, panel_y, panel_w, panel_h)
    cv2.line(canvas, p0, p1, GT_OUTLINE, 1, cv2.LINE_AA)

    if draw_label:
        top_idx = int(np.argmin(poly[:, 1]))
        anchor = (int(poly[top_idx, 0]) + 4, int(poly[top_idx, 1]) - 6)
        _put_text(canvas, name, (anchor[0] + 1, anchor[1] + 1), font=F_PLAIN, scale=0.8,
                  color=(0, 0, 0), thick=1)
        _put_text(canvas, name, anchor, font=F_PLAIN, scale=0.8, color=GT_OUTLINE, thick=1)


# -----------------------------------------------------------------------------
# Name: _render_bev_panel
# Type: Function
# Description: Renders a full BEV panel in the advanced HUD.
# -----------------------------------------------------------------------------
def _render_bev_panel(
    canvas, x, y, w, h,
    *,
    title: str,
    badge: str,
    heat_layer: Optional[np.ndarray],
    boxes: List[Dict[str, Any]],
    radar_np: Optional[np.ndarray],
    is_pred: bool,
    show_heatmap: bool,
    show_radar: bool,
    show_grid: bool,
    show_labels: bool,
    pulse: float,
    accent_color: Tuple[int, int, int],
):

    cv2.rectangle(canvas, (x, y), (x + w, y + h), P.bg_panel, -1)


    if show_heatmap and heat_layer is not None:
        roi = canvas[y:y + h, x:x + w]

        cv2.addWeighted(heat_layer, 0.42, roi, 0.58, 0.0, dst=roi)

    _draw_grid_and_rings(canvas, x, y, w, h, show_grid=show_grid)
    if show_radar:
        _draw_radar(canvas, radar_np, x, y, w, h)
    _draw_ego(canvas, x, y, w, h, pulse=pulse)


    for det in boxes:
        if is_pred:
            _draw_pred_box(canvas, det, x, y, w, h, draw_label=show_labels)
        else:
            _draw_gt_box(canvas, det, x, y, w, h, draw_label=show_labels)


    cv2.rectangle(canvas, (x, y), (x + w, y + h), P.border_visible, 1, cv2.LINE_AA)


    strip_h = 30
    _blend_rect(canvas, x, y, w, strip_h, (0, 0, 0), 0.55)

    cv2.rectangle(canvas, (x, y), (x + 3, y + strip_h), accent_color, -1)
    _put_text(canvas, title, (x + 14, y + 20), font=F_PRIM, scale=0.55,
              color=P.text_primary, thick=1)

    (tw, _), _ = cv2.getTextSize(badge, F_PLAIN, 1.0, 1)
    _put_text(canvas, badge, (x + w - tw - 12, y + 20), font=F_PLAIN, scale=1.0,
              color=P.text_secondary, thick=1)


    bot_h = 22
    _blend_rect(canvas, x, y + h - bot_h, w, bot_h, (0, 0, 0), 0.45)

    mx, my = _meters_per_px(w, h)
    scale_px = int(round(20.0 / max(1e-6, my)))
    sb_y = y + h - 10
    cv2.line(canvas, (x + 14, sb_y), (x + 14 + scale_px, sb_y), P.text_secondary, 2, cv2.LINE_AA)
    cv2.line(canvas, (x + 14, sb_y - 4), (x + 14, sb_y + 4), P.text_secondary, 2, cv2.LINE_AA)
    cv2.line(canvas, (x + 14 + scale_px, sb_y - 4), (x + 14 + scale_px, sb_y + 4),
             P.text_secondary, 2, cv2.LINE_AA)
    _put_text(canvas, "20 m", (x + 20 + scale_px, sb_y + 4), font=F_PLAIN, scale=0.9,
              color=P.text_secondary, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_header
# Type: Function
# Description: Draws the advanced HUD header with profile, checkpoint, and frame status.
# -----------------------------------------------------------------------------
def _draw_header(canvas, *, frame_idx: int, infer_ms: float, pulse: float):
    h = HEADER_H
    W = canvas.shape[1]
    cv2.rectangle(canvas, (0, 0), (W, h), P.bg_header, -1)
    _hairline(canvas, (0, h - 1), (W, h - 1), P.border_visible)


    ix, iy = 18, 14
    cv2.rectangle(canvas, (ix, iy), (ix + 26, iy + 26), P.accent_soft, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (ix + 5, iy + 5), (ix + 21, iy + 21), P.accent, -1, cv2.LINE_AA)
    cv2.line(canvas, (ix + 5, iy + 13), (ix + 21, iy + 13), P.bg_header, 1, cv2.LINE_AA)
    cv2.line(canvas, (ix + 13, iy + 5), (ix + 13, iy + 21), P.bg_header, 1, cv2.LINE_AA)

    _put_text(canvas, "CARMA", (ix + 38, 27), font=F_PRIM, scale=0.78,
              color=P.text_primary, thick=2)
    _put_text(canvas, "camera+radar fusion · nuScenes",
              (ix + 38, 46), font=F_PRIM, scale=0.42, color=P.text_secondary, thick=1)


    mid_x = 360
    _put_text(canvas, "PROFILE", (mid_x, 22), font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)
    _put_text(canvas, str(PROFILE or "—"), (mid_x, 42), font=F_PRIM, scale=0.5,
              color=P.text_primary, thick=1)

    mid_x2 = mid_x + 150
    _put_text(canvas, "CHECKPOINT", (mid_x2, 22), font=F_PLAIN, scale=0.85,
              color=P.text_muted, thick=1)
    _put_text(canvas, Path(CHECKPOINT).name, (mid_x2, 42), font=F_PRIM, scale=0.5,
              color=P.text_primary, thick=1)

    mid_x3 = mid_x2 + 280
    _put_text(canvas, "FRAME", (mid_x3, 22), font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)
    _put_text(canvas, f"#{frame_idx:06d}", (mid_x3, 42), font=F_PRIM, scale=0.5,
              color=P.text_primary, thick=1)


    clock = datetime.now().strftime("%H:%M:%S")
    (tw, _), _ = cv2.getTextSize(clock, F_PRIM, 0.55, 1)
    _put_text(canvas, clock, (W - tw - 80, 33), font=F_PRIM, scale=0.55,
              color=P.text_primary, thick=1)


    pulse_r = int(5 + 2 * pulse)
    cv2.circle(canvas, (W - 32, 28), pulse_r + 3, P.ego_glow, -1, cv2.LINE_AA)
    cv2.circle(canvas, (W - 32, 28), pulse_r, P.accent_green, -1, cv2.LINE_AA)
    _put_text(canvas, "LIVE", (W - 70, 33), font=F_PLAIN, scale=0.95,
              color=P.text_primary, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_footer
# Type: Function
# Description: Draws the advanced HUD footer with keyboard shortcuts and run settings.
# -----------------------------------------------------------------------------
def _draw_footer(canvas, *, split: str, threshold: float, heat_source: str,
                 show_heatmap: bool, show_radar: bool, show_labels: bool, show_grid: bool):
    H, W = canvas.shape[:2]
    y0 = H - FOOTER_H
    cv2.rectangle(canvas, (0, y0), (W, H), P.bg_header, -1)
    _hairline(canvas, (0, y0), (W, y0), P.border_visible)

    chips = [
        ("split", split),
        ("thr",   f"{threshold:.2f}"),
        ("heat",  heat_source),
        ("H",     "on" if show_heatmap else "off"),
        ("R",     "on" if show_radar   else "off"),
        ("L",     "on" if show_labels  else "off"),
        ("G",     "on" if show_grid    else "off"),
    ]
    x = 18
    for k, v in chips:
        label = f"{k} {v}"
        (tw, _), _ = cv2.getTextSize(label, F_PLAIN, 1.0, 1)
        cv2.rectangle(canvas, (x - 6, y0 + 6), (x + tw + 6, y0 + FOOTER_H - 6),
                      P.bg_card, -1)
        cv2.rectangle(canvas, (x - 6, y0 + 6), (x + tw + 6, y0 + FOOTER_H - 6),
                      P.border_visible, 1, cv2.LINE_AA)
        _put_text(canvas, k, (x, y0 + 21), font=F_PLAIN, scale=1.0,
                  color=P.text_muted, thick=1)
        kw, _ = cv2.getTextSize(k + " ", F_PLAIN, 1.0, 1)[0], None
        _put_text(canvas, v, (x + kw[0], y0 + 21), font=F_PLAIN, scale=1.0,
                  color=P.text_primary, thick=1)
        x += tw + 18


    hint = "SPACE pause   n next   +/- thr   h r l g toggles   q quit"
    (tw, _), _ = cv2.getTextSize(hint, F_PLAIN, 1.0, 1)
    _put_text(canvas, hint, (W - tw - 18, y0 + 21), font=F_PLAIN, scale=1.0,
              color=P.text_muted, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_sparkline
# Type: Function
# Description: Draws recent FPS or metric history as a compact telemetry chart.
# -----------------------------------------------------------------------------
def _draw_sparkline(canvas, x, y, w, h, values: List[float], *, color=P.accent, fill=True):
    if not values:
        return
    vals = np.asarray(values, dtype=np.float32)
    vmin = float(vals.min())
    vmax = float(vals.max())
    if vmax - vmin < 1e-3:
        vmax = vmin + 1.0

    cv2.rectangle(canvas, (x, y), (x + w, y + h), P.bg_card, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), P.border_subtle, 1, cv2.LINE_AA)

    n = len(vals)
    if n < 2:
        return
    step = w / float(n - 1)
    pts = []
    for i, v in enumerate(vals):
        nx = x + int(round(i * step))
        ny = y + h - 4 - int(round((v - vmin) / (vmax - vmin) * (h - 8)))
        pts.append((nx, ny))

    if fill:

        poly = np.array(pts + [(x + w, y + h - 2), (x, y + h - 2)], dtype=np.int32)
        _blend_poly(canvas, poly, color, 0.18)


    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)

    cv2.circle(canvas, pts[-1], 3, color, -1, cv2.LINE_AA)


    _put_text(canvas, f"{vmax:.1f}", (x + 4, y + 12), font=F_PLAIN, scale=0.85,
              color=P.text_muted, thick=1)
    _put_text(canvas, f"{vmin:.1f}", (x + 4, y + h - 4), font=F_PLAIN, scale=0.85,
              color=P.text_muted, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_sidebar
# Type: Function
# Description: Draws the telemetry sidebar with counts, settings, and class breakdowns.
# -----------------------------------------------------------------------------
def _draw_sidebar(
    canvas, x, y, w, h,
    *,
    infer_history: deque,
    infer_ms: float,
    pred_boxes: List[Dict[str, Any]],
    gt_boxes:   List[Dict[str, Any]],
    threshold:  float,
    heat_source: str,
    paused: bool,
):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), P.bg_panel, -1)
    _hairline(canvas, (x, y), (x, y + h), P.border_visible)

    pad = 16
    cur_y = y + pad


    card_h = 132
    _rounded_panel(canvas, x + pad, cur_y, w - 2 * pad, card_h,
                   fill=P.bg_card, border=P.border_visible)
    _put_text(canvas, "TELEMETRY", (x + pad + 12, cur_y + 18),
              font=F_PLAIN, scale=0.95, color=P.text_muted, thick=1)

    fps_model = 1000.0 / max(infer_ms, 1e-6)
    _put_text(canvas, f"{infer_ms:5.1f}", (x + pad + 12, cur_y + 62),
              font=F_PRIM, scale=1.4, color=P.text_primary, thick=2)
    _put_text(canvas, "ms / frame", (x + pad + 130, cur_y + 60),
              font=F_PRIM, scale=0.45, color=P.text_secondary, thick=1)
    _put_text(canvas, f"{fps_model:5.1f} fps", (x + pad + 130, cur_y + 80),
              font=F_PRIM, scale=0.45, color=P.accent, thick=1)


    _draw_sparkline(canvas, x + pad + 12, cur_y + 90, w - 2 * pad - 24, 32,
                    list(infer_history))
    cur_y += card_h + 14


    card_h = 80
    _rounded_panel(canvas, x + pad, cur_y, w - 2 * pad, card_h,
                   fill=P.bg_card, border=P.border_visible)
    _put_text(canvas, "DETECTIONS", (x + pad + 12, cur_y + 18),
              font=F_PLAIN, scale=0.95, color=P.text_muted, thick=1)
    _put_text(canvas, f"{len(pred_boxes)}", (x + pad + 12, cur_y + 56),
              font=F_PRIM, scale=1.2, color=P.text_primary, thick=2)
    _put_text(canvas, "pred", (x + pad + 12, cur_y + 70),
              font=F_PRIM, scale=0.40, color=P.text_secondary, thick=1)
    _put_text(canvas, f"{len(gt_boxes)}", (x + pad + 120, cur_y + 56),
              font=F_PRIM, scale=1.2, color=GT_OUTLINE, thick=2)
    _put_text(canvas, "gt", (x + pad + 120, cur_y + 70),
              font=F_PRIM, scale=0.40, color=P.text_secondary, thick=1)

    cv2.line(canvas, (x + pad + 110, cur_y + 30), (x + pad + 110, cur_y + 70),
             P.border_subtle, 1, cv2.LINE_AA)

    _put_text(canvas, "THR", (x + pad + 200, cur_y + 32),
              font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)
    _put_text(canvas, f"{threshold:.2f}", (x + pad + 200, cur_y + 58),
              font=F_PRIM, scale=0.85, color=P.accent, thick=2)
    cur_y += card_h + 14


    class_names: List[str] = list(cfg.head.class_names)
    pred_counts = {c: 0 for c in class_names}
    gt_counts   = {c: 0 for c in class_names}
    for d in pred_boxes:
        n = str(d.get("class", ""))
        if n in pred_counts:
            pred_counts[n] += 1
    for d in gt_boxes:
        n = str(d.get("class", ""))
        if n in gt_counts:
            gt_counts[n] += 1

    row_h = 22
    card_h = 18 + row_h * len(class_names) + 12
    _rounded_panel(canvas, x + pad, cur_y, w - 2 * pad, card_h,
                   fill=P.bg_card, border=P.border_visible)
    _put_text(canvas, "PER CLASS", (x + pad + 12, cur_y + 18),
              font=F_PLAIN, scale=0.95, color=P.text_muted, thick=1)
    _put_text(canvas, "pred / gt", (x + pad + w - 2 * pad - 90, cur_y + 18),
              font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)

    rx = x + pad + 12
    ry = cur_y + 30
    inner_w = w - 2 * pad - 24
    bar_x0 = rx + 130
    bar_w  = inner_w - 130 - 70

    max_count = max(1, max(list(pred_counts.values()) + list(gt_counts.values())))

    for cname in class_names:
        color = _class_color(cname)

        cv2.circle(canvas, (rx + 6, ry + 8), 5, color, -1, cv2.LINE_AA)

        display = cname if len(cname) <= 14 else cname[:13] + "…"
        _put_text(canvas, display, (rx + 18, ry + 12), font=F_PLAIN, scale=0.85,
                  color=P.text_primary, thick=1)


        p = pred_counts[cname]
        bw = int(round(bar_w * (p / max_count)))
        cv2.rectangle(canvas, (bar_x0, ry + 4), (bar_x0 + bar_w, ry + 8),
                      P.border_subtle, -1)
        if bw > 0:
            cv2.rectangle(canvas, (bar_x0, ry + 4), (bar_x0 + bw, ry + 8), color, -1)


        g = gt_counts[cname]
        gw = int(round(bar_w * (g / max_count)))
        cv2.rectangle(canvas, (bar_x0, ry + 10), (bar_x0 + bar_w, ry + 13),
                      P.border_subtle, -1)
        if gw > 0:
            cv2.rectangle(canvas, (bar_x0, ry + 10), (bar_x0 + gw, ry + 13),
                          GT_OUTLINE, -1)


        cnt = f"{p:>2} / {g:<2}"
        _put_text(canvas, cnt, (bar_x0 + bar_w + 8, ry + 12), font=F_PLAIN, scale=0.85,
                  color=P.text_secondary, thick=1)

        ry += row_h
    cur_y += card_h + 14


    card_h = 56
    _rounded_panel(canvas, x + pad, cur_y, w - 2 * pad, card_h,
                   fill=P.bg_card, border=P.border_visible)
    state = "PAUSED" if paused else "RUNNING"
    state_color = P.accent_warm if paused else P.accent_green
    cv2.circle(canvas, (x + pad + 18, cur_y + 28), 6, state_color, -1, cv2.LINE_AA)
    _put_text(canvas, state, (x + pad + 32, cur_y + 33), font=F_PRIM, scale=0.65,
              color=state_color, thick=2)
    _put_text(canvas, f"heat · {heat_source}", (x + pad + 32, cur_y + 49),
              font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)


# -----------------------------------------------------------------------------
# Name: _device_from_cfg
# Type: Function
# Description: Chooses CUDA or CPU for inference based on requested device and hardware availability.
# -----------------------------------------------------------------------------
def _device_from_cfg() -> torch.device:
    if str(DEVICE).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(DEVICE).lower() == "cuda" and not torch.cuda.is_available():
        print("[RT] CUDA is not available, using CPU.")
        return torch.device("cpu")
    return torch.device(DEVICE)


# -----------------------------------------------------------------------------
# Name: _load_checkpoint
# Type: Function
# Description: Loads model weights from a checkpoint and reports missing or unexpected keys.
# -----------------------------------------------------------------------------
def _load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    path = Path(str(checkpoint_path)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location=device)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        raise RuntimeError("Invalid checkpoint: cannot find state_dict/model.")
    if any(str(k).startswith("module.") for k in state.keys()):
        state = {(str(k)[7:] if str(k).startswith("module.") else str(k)): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=bool(STRICT_LOAD))
    print(f"[RT] Checkpoint loaded: {path}")
    if missing:
        print(f"[RT] missing keys: {len(missing)}; first: {missing[:8]}")
    if unexpected:
        print(f"[RT] unexpected keys: {len(unexpected)}; first: {unexpected[:8]}")
    if isinstance(ckpt, dict):
        print(f"[RT] epoch={ckpt.get('epoch', '?')} best_map={ckpt.get('best_map', '?')}")
    return ckpt if isinstance(ckpt, dict) else {}


# -----------------------------------------------------------------------------
# Name: _select_heat
# Type: Function
# Description: Chooses raw, pre-calibrated, or final heatmap logits for decoding predictions.
# -----------------------------------------------------------------------------
def _select_heat(aux_preds, pred_heat, source):
    if not isinstance(aux_preds, dict):
        return pred_heat
    source = str(source).strip().lower()
    if source == "raw":
        return aux_preds.get("pred_heat_head_raw", aux_preds.get("pred_heat_raw", pred_heat))
    if source == "precalib":
        return aux_preds.get("pred_heat_before_calib", aux_preds.get("pred_heat_raw", pred_heat))
    return aux_preds.get("pred_heat_final", pred_heat)


# -----------------------------------------------------------------------------
# Name: _move_batch_to_device
# Type: Function
# Description: Moves tensor fields from a dataset batch onto the selected device.
# -----------------------------------------------------------------------------
def _move_batch_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


# -----------------------------------------------------------------------------
# Name: _infer_one
# Type: Function
# Description: Runs one CARMA forward pass and returns the heatmap, regression output, and auxiliary predictions.
# -----------------------------------------------------------------------------
def _infer_one(model, batch, device):
    imgs       = batch["imgs"]
    cam2ego    = batch["cam2ego"]
    intrinsics = batch["intrinsics"]
    radar      = batch["radar"]
    amp_enabled = bool(AMP and device.type == "cuda")
    with torch.inference_mode(), autocast(device_type=device.type, enabled=amp_enabled):
        try:
            pred_heat, pred_reg, aux_preds = model(imgs, cam2ego, intrinsics, radar, return_aux=True)
        except TypeError:
            pred_heat, pred_reg = model(imgs, cam2ego, intrinsics, radar)
            aux_preds = {}
    heat_for_decode = _select_heat(aux_preds, pred_heat, DECODE_HEAT)
    return heat_for_decode.detach(), pred_reg.detach(), aux_preds


# -----------------------------------------------------------------------------
# Name: _compose_frame
# Type: Function
# Description: Composes the advanced HUD frame with BEV panels, telemetry, and controls.
# -----------------------------------------------------------------------------
def _compose_frame(
    *,
    pred_heat_cpu: torch.Tensor,
    pred_reg_cpu:  torch.Tensor,
    batch_cpu:     Dict[str, Any],
    radar_np:      Optional[np.ndarray],
    frame_idx:     int,
    infer_ms:      float,
    infer_history: deque,
    threshold:     float,
    heat_source:   str,
    show_heatmap:  bool,
    show_radar:    bool,
    show_labels:   bool,
    show_grid:     bool,
    paused:        bool,
    anim_t:        float,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
    out = np.full((WINDOW_H, WINDOW_W, 3), P.bg_deep, dtype=np.uint8)

    pulse = 0.5 + 0.5 * float(np.sin(anim_t * 3.14))


    _draw_header(out, frame_idx=frame_idx, infer_ms=infer_ms, pulse=pulse)


    main_y = HEADER_H
    main_h = WINDOW_H - HEADER_H - FOOTER_H
    sidebar_x = WINDOW_W - SIDEBAR_W
    bev_total_w = sidebar_x - 0
    half_w = (bev_total_w - GAP_PX) // 2


    pred_boxes = decode_predictions(
        pred_heat_cpu[0],
        pred_reg_cpu[0],
        score_thr=float(threshold),
        max_dets=int(MAX_DETECTIONS),
    )
    gt_boxes = gt_boxes_from_targets(
        batch_cpu["heatmaps"][0],
        batch_cpu["reg_targets"][0],
        batch_cpu["reg_masks"][0],
    )


    pred_conf = pred_heat_cpu[0].detach().float().sigmoid().cpu().numpy()
    gt_conf   = batch_cpu["heatmaps"][0].detach().float().cpu().numpy()
    pred_heat_layer = _build_heat_layer(pred_conf, half_w, main_h) if show_heatmap else None
    gt_heat_layer   = _build_heat_layer(gt_conf,   half_w, main_h) if show_heatmap else None


    _render_bev_panel(
        out, 0, main_y, half_w, main_h,
        title="PREDICTIONS",
        badge=f"{len(pred_boxes):>3} det",
        heat_layer=pred_heat_layer,
        boxes=pred_boxes,
        radar_np=radar_np,
        is_pred=True,
        show_heatmap=show_heatmap,
        show_radar=show_radar,
        show_grid=show_grid,
        show_labels=show_labels,
        pulse=pulse,
        accent_color=P.accent,
    )


    _render_bev_panel(
        out, half_w + GAP_PX, main_y, half_w, main_h,
        title="GROUND TRUTH",
        badge=f"{len(gt_boxes):>3} obj",
        heat_layer=gt_heat_layer,
        boxes=gt_boxes,
        radar_np=radar_np,
        is_pred=False,
        show_heatmap=show_heatmap,
        show_radar=show_radar,
        show_grid=show_grid,
        show_labels=show_labels,
        pulse=pulse,
        accent_color=GT_OUTLINE,
    )


    _draw_sidebar(
        out, sidebar_x, main_y, SIDEBAR_W, main_h,
        infer_history=infer_history,
        infer_ms=infer_ms,
        pred_boxes=pred_boxes,
        gt_boxes=gt_boxes,
        threshold=threshold,
        heat_source=heat_source,
        paused=paused,
    )


    _draw_footer(
        out,
        split=SPLIT,
        threshold=threshold,
        heat_source=heat_source,
        show_heatmap=show_heatmap,
        show_radar=show_radar,
        show_labels=show_labels,
        show_grid=show_grid,
    )

    return out, pred_boxes, gt_boxes


# -----------------------------------------------------------------------------
# Name: main
# Type: Function
# Description: Runs the script entry point for advanced OpenCV BEV inference HUD.
# -----------------------------------------------------------------------------
def main() -> None:
    device = _device_from_cfg()
    print("=" * 80)
    print("[RT] CONFIG")
    print(f"  project:    {PROJECT_ROOT}")
    print(f"  data_root:  {cfg.data.data_root}")
    print(f"  version:    {cfg.data.version}")
    print(f"  split:      {SPLIT}")
    print(f"  img_size:   {cfg.data.img_size}")
    print(f"  BEV:        {cfg.data.bev_h}x{cfg.data.bev_w}")
    print(f"  device:     {device}")
    print(f"  AMP:        {AMP and device.type == 'cuda'}")
    print("=" * 80)

    model = CARMADet().to(device)
    _load_checkpoint(model, CHECKPOINT, device)
    model.eval()

    loader = build_dataloader(SPLIT, eval_mode=True)
    if len(loader) == 0:
        raise RuntimeError("Empty dataloader. Check DATA_ROOT / VERSION / SPLIT / MAX_SAMPLES.")
    print(f"[RT] Dataloader: {len(loader)} batches")

    save_dir = Path(SAVE_FRAMES_DIR).expanduser() if str(SAVE_FRAMES_DIR).strip() else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[RT] Saving frames to: {save_dir}")

    window_name = "CARMA  ·  Real-time BEV HUD"
    use_imshow = save_dir is None
    if use_imshow:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, WINDOW_W, WINDOW_H)


    paused        = False
    threshold     = float(START_THRESHOLD)
    heat_source   = str(DECODE_HEAT).lower()
    show_heatmap  = bool(DRAW_HEATMAP_BG)
    show_radar    = bool(DRAW_RADAR)
    show_labels   = bool(DRAW_LABELS)
    show_grid     = bool(DRAW_GRID)

    delay_ms = max(1, int(1000 / max(1, FPS)))
    frame_idx = 0
    infer_history: deque = deque(maxlen=64)
    anim_t = 0.0

    last_frame_img: Optional[np.ndarray] = None

    for batch in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        batch_dev = _move_batch_to_device(batch, device)

        t0 = time.perf_counter()
        pred_heat, pred_reg, _aux = _infer_one(model, batch_dev, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        infer_history.append(float(infer_ms))

        pred_heat_cpu = pred_heat.detach().cpu()
        pred_reg_cpu  = pred_reg.detach().cpu()
        radar_cpu = batch_cpu.get("radar", None)
        radar_np = radar_cpu[0].numpy() if isinstance(radar_cpu, torch.Tensor) else None


        while True:
            anim_t += 0.08

            frame_img, _pred_boxes, _gt_boxes = _compose_frame(
                pred_heat_cpu=pred_heat_cpu,
                pred_reg_cpu=pred_reg_cpu,
                batch_cpu=batch_cpu,
                radar_np=radar_np,
                frame_idx=frame_idx,
                infer_ms=infer_ms,
                infer_history=infer_history,
                threshold=threshold,
                heat_source=heat_source,
                show_heatmap=show_heatmap,
                show_radar=show_radar,
                show_labels=show_labels,
                show_grid=show_grid,
                paused=paused,
                anim_t=anim_t,
            )
            last_frame_img = frame_img

            if save_dir is not None:
                cv2.imwrite(str(save_dir / f"frame_{frame_idx:06d}_thr_{threshold:.2f}.png"), frame_img)
                break

            cv2.imshow(window_name, frame_img)
            key = cv2.waitKey(50 if paused else delay_ms) & 0xFF

            if key in (27, ord("q")):
                cv2.destroyAllWindows()
                return

            if key == ord(" "):
                paused = not paused
            elif key in (ord("+"), ord("=")):
                threshold = float(min(0.99, round(threshold + 0.01, 2)))
            elif key in (ord("-"), ord("_")):
                threshold = float(max(0.00, round(threshold - 0.01, 2)))
            elif key == ord("]"):
                threshold = float(min(0.99, round(threshold + 0.05, 2)))
            elif key == ord("["):
                threshold = float(max(0.00, round(threshold - 0.05, 2)))
            elif key == ord("h"):
                show_heatmap = not show_heatmap
            elif key == ord("r"):
                show_radar = not show_radar
            elif key == ord("l"):
                show_labels = not show_labels
            elif key == ord("g"):
                show_grid = not show_grid
            elif key == ord("1"):
                heat_source = "final"
            elif key == ord("2"):
                heat_source = "precalib"
            elif key == ord("3"):
                heat_source = "raw"

            if paused:
                if key == ord("n"):
                    break
                continue
            break

        frame_idx += 1

    if last_frame_img is not None and use_imshow:
        cv2.imshow(window_name, last_frame_img)
        cv2.waitKey(800)
    if use_imshow:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
