

from __future__ import annotations

import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_DIR = r""
DEFAULT_PROJECT_DIR = Path(PROJECT_DIR).expanduser().resolve() if str(PROJECT_DIR).strip() else Path(__file__).resolve().parent

PROFILE = "trainval"

CHECKPOINT = str(DEFAULT_PROJECT_DIR / "checkpoints" / "CARMA_map0.4922.pth")
DATA_ROOT  = str(DEFAULT_PROJECT_DIR / "data" / "nuscenes"/ "v1.0-mini")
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
DRAW_MAP          = True


MAP_ALPHA         = 0.44
MAP_PATCH_MARGIN_M = 12.0
MAP_POLYGON_LAYERS = (
    "drivable_area", "road_segment", "lane", "ped_crossing", "walkway", "carpark_area",
)
MAP_LINE_LAYERS = ("road_divider", "lane_divider", "stop_line")


DRAW_CAMERAS      = True
CAM_CHANNELS      = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
                     "CAM_BACK_LEFT",  "CAM_BACK",  "CAM_BACK_RIGHT")
CAM_TILE_W        = 560
CAM_DRAW_GT       = True
CAM_MIN_DEPTH     = 0.5
BOX_Z_IS_BOTTOM   = False


HEAT_DOWNSCALE    = 0.5
RADAR_MAX_POINTS  = 1200
SHOW_PERF_OVERLAY = True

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
    bg_deep      = (252, 250, 248)
    bg_panel     = (255, 253, 250)
    bg_elevated  = (255, 255, 255)
    bg_card      = (255, 255, 255)
    bg_header    = (249, 247, 244)

    border_subtle  = (240, 232, 226)
    border_visible = (225, 213, 203)
    border_accent  = (235,  99,  37)

    text_primary   = ( 42,  23,  15)
    text_secondary = (105,  85,  71)
    text_muted     = (139, 116, 100)
    text_dim       = (184, 163, 148)

    accent         = (235,  99,  37)
    accent_soft    = (253, 197, 147)
    accent_warm    = ( 22, 115, 249)
    accent_green   = ( 74, 163,  22)
    accent_red     = ( 38,  38, 220)

    grid_minor = (240, 232, 226)
    grid_major = (225, 213, 203)
    ring_color = (238, 226, 219)
    axis_color = (184, 163, 148)

    ego_core   = ( 38,  38, 220)
    ego_glow   = (254, 219, 191)


CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    'car':                  (235,  99,  37),
    'truck':                (110, 118,  15),
    'construction_vehicle': (  9,  83, 180),
    'bus':                  (237,  58, 124),
    'trailer':              (161, 105,   3),
    'barrier':              ( 12,  88, 234),
    'motorcycle':           (211,  38, 192),
    'bicycle':              ( 74, 163,  22),
    'pedestrian':           ( 38,  38, 220),
    'traffic_cone':         ( 11, 158, 245),
}

GT_OUTLINE = (105, 150,   5)
GT_FILL    = (208, 247, 187)


HEADER_H  = 56
FOOTER_H  = 30
SIDEBAR_W = 340
GAP_PX    = 1


F_PRIM   = cv2.FONT_HERSHEY_DUPLEX
F_PLAIN  = cv2.FONT_HERSHEY_PLAIN
F_SIMPLE = cv2.FONT_HERSHEY_SIMPLEX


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
def _hairline(img, p1, p2, color=P.border_subtle, line=cv2.LINE_8):
    cv2.line(img, p1, p2, color, 1, line)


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
# Name: _bev_to_px_vec
# Type: Function
# Description: Vectorizes BEV-to-pixel conversion for faster map and radar rendering.
# -----------------------------------------------------------------------------
def _bev_to_px_vec(xs_m: np.ndarray, ys_m: np.ndarray,
                   panel_x: int, panel_y: int, panel_w: int, panel_h: int) -> Tuple[np.ndarray, np.ndarray]:

    pr = cfg.data.point_cloud_range
    x_min, y_min, x_max, y_max = float(pr[0]), float(pr[1]), float(pr[3]), float(pr[4])
    px = panel_x + np.round((ys_m - y_min) / max(1e-6, (y_max - y_min)) * (panel_w - 1)).astype(np.int32)
    py = panel_y + np.round((1.0 - (xs_m - x_min) / max(1e-6, (x_max - x_min))) * (panel_h - 1)).astype(np.int32)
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
# Name: _dashed_line
# Type: Function
# Description: Draws dashed guide lines used for grid, axes, or box styling.
# -----------------------------------------------------------------------------
def _dashed_line(img, p1, p2, color, dash=6, gap=4, thick=1, line=cv2.LINE_8):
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
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thick, line)


# -----------------------------------------------------------------------------
# Name: ChromeCache
# Type: Class
# Description: Pre-renders static HUD elements so the fast inference viewer spends less time redrawing each frame.
# -----------------------------------------------------------------------------
class ChromeCache:


    # -----------------------------------------------------------------------------
    # Name: ChromeCache.__init__
    # Type: Method
    # Description: Initializes ChromeCache with the layers, buffers, or state needed by optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def __init__(self, width: int, height: int):
        self.width = int(width)
        self.height = int(height)

        self.sidebar_x = self.width - SIDEBAR_W
        self.bev_total_w = self.sidebar_x
        self.half_w = (self.bev_total_w - GAP_PX) // 2
        self.main_y = HEADER_H
        self.main_h = self.height - HEADER_H - FOOTER_H
        self.canvas: Optional[np.ndarray] = None

        self.built_with = (None, None, None, None, None)

    # -----------------------------------------------------------------------------
    # Name: ChromeCache.build
    # Type: Method
    # Description: Rebuilds the cached static HUD background when layout or toggles change.
    # -----------------------------------------------------------------------------
    def build(self, *, show_grid: bool, split: str):
        canvas = np.full((self.height, self.width, 3), P.bg_deep, dtype=np.uint8)


        cv2.rectangle(canvas, (0, 0), (self.width, HEADER_H), P.bg_header, -1)
        cv2.line(canvas, (0, HEADER_H - 1), (self.width, HEADER_H - 1), P.border_visible, 1, cv2.LINE_8)


        ix, iy = 18, 14
        cv2.rectangle(canvas, (ix, iy), (ix + 26, iy + 26), P.accent_soft, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (ix + 5, iy + 5), (ix + 21, iy + 21), P.accent, -1)
        cv2.line(canvas, (ix + 5, iy + 13), (ix + 21, iy + 13), P.bg_header, 1, cv2.LINE_8)
        cv2.line(canvas, (ix + 13, iy + 5), (ix + 13, iy + 21), P.bg_header, 1, cv2.LINE_8)

        _put_text(canvas, "CARMA", (ix + 38, 27), font=F_PRIM, scale=0.78,
                  color=P.text_primary, thick=2)
        _put_text(canvas, "camera+radar fusion | nuScenes",
                  (ix + 38, 46), font=F_PRIM, scale=0.42, color=P.text_secondary, thick=1)


        _put_text(canvas, "PROFILE", (360, 22), font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)
        _put_text(canvas, str(PROFILE or "n/a"), (360, 42), font=F_PRIM, scale=0.5,
                  color=P.text_primary, thick=1)
        _put_text(canvas, "CHECKPOINT", (510, 22), font=F_PLAIN, scale=0.85,
                  color=P.text_muted, thick=1)
        _put_text(canvas, Path(CHECKPOINT).name, (510, 42), font=F_PRIM, scale=0.5,
                  color=P.text_primary, thick=1)
        _put_text(canvas, "FRAME", (790, 22), font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)


        _put_text(canvas, "LIVE", (self.width - 70, 33), font=F_PLAIN, scale=0.95,
                  color=P.text_primary, thick=1)


        self._build_bev_panel(canvas, 0, self.main_y, self.half_w, self.main_h,
                              title="PREDICTIONS", accent=P.accent,
                              show_grid=show_grid)
        self._build_bev_panel(canvas, self.half_w + GAP_PX, self.main_y,
                              self.half_w, self.main_h,
                              title="GROUND TRUTH", accent=GT_OUTLINE,
                              show_grid=show_grid)


        self._build_sidebar(canvas, self.sidebar_x, self.main_y, SIDEBAR_W, self.main_h)


        self._build_footer(canvas, split=split)

        self.canvas = canvas
        self.built_with = (show_grid, None, None, None, split)


    # -----------------------------------------------------------------------------
    # Name: ChromeCache._build_bev_panel
    # Type: Method
    # Description: Builds BEV panel for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _build_bev_panel(self, canvas, x, y, w, h, *, title, accent, show_grid: bool):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), P.bg_panel, -1)

        if show_grid:
            self._draw_grid_static(canvas, x, y, w, h)
            self._draw_rings_static(canvas, x, y, w, h)
            self._draw_axes_static(canvas, x, y, w, h)


        cv2.rectangle(canvas, (x, y), (x + w, y + h), P.border_visible, 1, cv2.LINE_8)


        strip_h = 30
        cv2.rectangle(canvas, (x, y), (x + w, y + strip_h), P.bg_elevated, -1)
        cv2.rectangle(canvas, (x, y), (x + 3, y + strip_h), accent, -1)
        _put_text(canvas, title, (x + 14, y + 20), font=F_PRIM, scale=0.55,
                  color=P.text_primary, thick=1)


        bot_h = 22
        cv2.rectangle(canvas, (x, y + h - bot_h), (x + w, y + h), P.bg_elevated, -1)

        _, my = _meters_per_px(w, h)
        scale_px = int(round(20.0 / max(1e-6, my)))
        sb_y = y + h - 10
        cv2.line(canvas, (x + 14, sb_y), (x + 14 + scale_px, sb_y), P.text_secondary, 2, cv2.LINE_8)
        cv2.line(canvas, (x + 14, sb_y - 4), (x + 14, sb_y + 4), P.text_secondary, 2, cv2.LINE_8)
        cv2.line(canvas, (x + 14 + scale_px, sb_y - 4), (x + 14 + scale_px, sb_y + 4),
                 P.text_secondary, 2, cv2.LINE_8)
        _put_text(canvas, "20 m", (x + 20 + scale_px, sb_y + 4), font=F_PLAIN, scale=0.9,
                  color=P.text_secondary, thick=1)

    # -----------------------------------------------------------------------------
    # Name: ChromeCache._draw_grid_static
    # Type: Method
    # Description: Draws grid static for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _draw_grid_static(self, canvas, x, y, w, h):
        pr = cfg.data.point_cloud_range
        x_min, y_min, x_max, y_max = float(pr[0]), float(pr[1]), float(pr[3]), float(pr[4])

        for xv in np.arange(np.ceil(x_min / 5) * 5, x_max + 1e-3, 5):
            p1 = _bev_to_px(xv, y_min, x, y, w, h)
            p2 = _bev_to_px(xv, y_max, x, y, w, h)
            c = P.grid_major if abs(xv % 20) < 1e-3 else P.grid_minor
            cv2.line(canvas, p1, p2, c, 1, cv2.LINE_8)
        for yv in np.arange(np.ceil(y_min / 5) * 5, y_max + 1e-3, 5):
            p1 = _bev_to_px(x_min, yv, x, y, w, h)
            p2 = _bev_to_px(x_max, yv, x, y, w, h)
            c = P.grid_major if abs(yv % 20) < 1e-3 else P.grid_minor
            cv2.line(canvas, p1, p2, c, 1, cv2.LINE_8)

    # -----------------------------------------------------------------------------
    # Name: ChromeCache._draw_rings_static
    # Type: Method
    # Description: Draws rings static for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _draw_rings_static(self, canvas, x, y, w, h):
        ex, ey = _bev_to_px(0.0, 0.0, x, y, w, h)
        mx, my = _meters_per_px(w, h)
        m_per_px = 0.5 * (mx + my)
        for r_m in (20, 40, 60, 80):
            r_px = int(round(r_m / max(1e-6, m_per_px)))
            if r_px < 8:
                continue
            cv2.circle(canvas, (ex, ey), r_px, P.ring_color, 1, cv2.LINE_8)
            lx = ex + int(r_px * 0.707)
            ly = ey - int(r_px * 0.707)
            _put_text(canvas, f"{r_m}m", (lx + 4, ly - 2), font=F_PLAIN, scale=0.9,
                      color=P.text_muted, thick=1)

    # -----------------------------------------------------------------------------
    # Name: ChromeCache._draw_axes_static
    # Type: Method
    # Description: Draws axes static for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _draw_axes_static(self, canvas, x, y, w, h):
        pr = cfg.data.point_cloud_range
        x_min, y_min, x_max, y_max = float(pr[0]), float(pr[1]), float(pr[3]), float(pr[4])
        p1 = _bev_to_px(x_min, 0, x, y, w, h)
        p2 = _bev_to_px(x_max, 0, x, y, w, h)
        cv2.line(canvas, p1, p2, P.axis_color, 1, cv2.LINE_8)
        p1 = _bev_to_px(0, y_min, x, y, w, h)
        p2 = _bev_to_px(0, y_max, x, y, w, h)
        cv2.line(canvas, p1, p2, P.axis_color, 1, cv2.LINE_8)


    # -----------------------------------------------------------------------------
    # Name: ChromeCache._build_sidebar
    # Type: Method
    # Description: Builds sidebar for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _build_sidebar(self, canvas, x, y, w, h):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), P.bg_panel, -1)
        cv2.line(canvas, (x, y), (x, y + h), P.border_visible, 1, cv2.LINE_8)

        pad = 16
        cur_y = y + pad


        card_h = 132
        self._card(canvas, x + pad, cur_y, w - 2 * pad, card_h, label="TELEMETRY")
        _put_text(canvas, "ms / frame", (x + pad + 130, cur_y + 60),
                  font=F_PRIM, scale=0.45, color=P.text_secondary, thick=1)
        cur_y += card_h + 14


        card_h = 80
        self._card(canvas, x + pad, cur_y, w - 2 * pad, card_h, label="DETECTIONS")
        _put_text(canvas, "pred", (x + pad + 12, cur_y + 70),
                  font=F_PRIM, scale=0.40, color=P.text_secondary, thick=1)
        _put_text(canvas, "gt", (x + pad + 120, cur_y + 70),
                  font=F_PRIM, scale=0.40, color=P.text_secondary, thick=1)
        cv2.line(canvas, (x + pad + 110, cur_y + 30), (x + pad + 110, cur_y + 70),
                 P.border_subtle, 1, cv2.LINE_8)
        _put_text(canvas, "THR", (x + pad + 200, cur_y + 32),
                  font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)
        cur_y += card_h + 14


        class_names: List[str] = list(cfg.head.class_names)
        row_h = 22
        card_h = 18 + row_h * len(class_names) + 12
        self._card(canvas, x + pad, cur_y, w - 2 * pad, card_h, label="PER CLASS")
        _put_text(canvas, "pred / gt", (x + pad + w - 2 * pad - 90, cur_y + 18),
                  font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)


        rx = x + pad + 12
        ry = cur_y + 30
        for cname in class_names:
            color = _class_color(cname)
            cv2.circle(canvas, (rx + 6, ry + 8), 5, color, -1, cv2.LINE_AA)
            display = cname if len(cname) <= 14 else cname[:13] + "..."
            _put_text(canvas, display, (rx + 18, ry + 12), font=F_PLAIN, scale=0.85,
                      color=P.text_primary, thick=1)
            ry += row_h
        cur_y += card_h + 14


        card_h = 56
        self._card(canvas, x + pad, cur_y, w - 2 * pad, card_h, label="")


        self.sb_pad = pad
        self.sb_x = x
        self.sb_y = y
        self.sb_w = w
        self.sb_h = h

    # -----------------------------------------------------------------------------
    # Name: ChromeCache._card
    # Type: Method
    # Description: Handles card as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _card(self, canvas, x, y, w, h, *, label: str):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), P.bg_card, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), P.border_visible, 1, cv2.LINE_8)

        nl = 12
        cv2.line(canvas, (x, y), (x + nl, y), P.border_visible, 1, cv2.LINE_8)
        cv2.line(canvas, (x, y), (x, y + nl), P.border_visible, 1, cv2.LINE_8)
        cv2.line(canvas, (x + w, y + h), (x + w - nl, y + h), P.border_visible, 1, cv2.LINE_8)
        cv2.line(canvas, (x + w, y + h), (x + w, y + h - nl), P.border_visible, 1, cv2.LINE_8)
        if label:
            _put_text(canvas, label, (x + 12, y + 18),
                      font=F_PLAIN, scale=0.95, color=P.text_muted, thick=1)


    # -----------------------------------------------------------------------------
    # Name: ChromeCache._build_footer
    # Type: Method
    # Description: Builds footer for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _build_footer(self, canvas, *, split: str):
        H, W = canvas.shape[:2]
        y0 = H - FOOTER_H
        cv2.rectangle(canvas, (0, y0), (W, H), P.bg_header, -1)
        cv2.line(canvas, (0, y0), (W, y0), P.border_visible, 1, cv2.LINE_8)

        chip_keys = ["split", "thr", "heat", "H", "R", "L", "G", "M", "C"]

        self.footer_chip_geom: Dict[str, Tuple[int, int, int, int]] = {}
        x = 18
        for k in chip_keys:

            label_full = f"{k} {'mmmmmmmm'}"
            (tw, _), _ = cv2.getTextSize(label_full, F_PLAIN, 1.0, 1)
            box_x0 = x - 6
            box_y0 = y0 + 6
            box_x1 = x + tw + 6
            box_y1 = y0 + FOOTER_H - 6
            cv2.rectangle(canvas, (box_x0, box_y0), (box_x1, box_y1), P.bg_card, -1)
            cv2.rectangle(canvas, (box_x0, box_y0), (box_x1, box_y1), P.border_visible, 1, cv2.LINE_8)
            _put_text(canvas, k, (x, y0 + 21), font=F_PLAIN, scale=1.0,
                      color=P.text_muted, thick=1)

            (kw, _), _ = cv2.getTextSize(k + " ", F_PLAIN, 1.0, 1)
            self.footer_chip_geom[k] = (x + kw, y0 + 21, box_x1, box_y0)
            x += tw + 18

        hint = "SPACE pause   n next   +/- thr   h r l g m c toggles   q quit"
        (tw, _), _ = cv2.getTextSize(hint, F_PLAIN, 1.0, 1)
        _put_text(canvas, hint, (W - tw - 18, y0 + 21), font=F_PLAIN, scale=1.0,
                  color=P.text_muted, thick=1)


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

    target_w = max(8, int(panel_w * HEAT_DOWNSCALE))
    target_h = max(8, int(panel_h * HEAT_DOWNSCALE))
    disp = cv2.resize(disp, (target_w, target_h), interpolation=cv2.INTER_AREA)
    color = np.empty((target_h, target_w, 3), dtype=np.uint8)
    color[..., 0] = np.clip(255.0 - 20.0 * disp, 0, 255).astype(np.uint8)
    color[..., 1] = np.clip(255.0 - 156.0 * disp, 0, 255).astype(np.uint8)
    color[..., 2] = np.clip(255.0 - 218.0 * disp, 0, 255).astype(np.uint8)
    return cv2.resize(color, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)


MAP_FILL_STYLE_BGR: Dict[str, Tuple[Tuple[int, int, int], int]] = {
    "drivable_area": ((245, 253, 236), 130),
    "road_segment": ((240, 232, 226), 115),
    "road_block":   ((240, 232, 226), 105),
    "lane":         ((254, 234, 219), 105),
    "ped_crossing": ((199, 243, 254), 145),
    "walkway":      ((231, 252, 220), 115),
    "carpark_area": ((249, 245, 241), 100),
}

MAP_LINE_STYLE_BGR: Dict[str, Tuple[Tuple[int, int, int], int, int]] = {
    "road_divider": ((139, 116, 100), 185, 1),
    "lane_divider": ((184, 163, 148), 170, 1),
    "stop_line":    (( 68,  68, 239), 205, 2),
}


# -----------------------------------------------------------------------------
# Name: NuScenesMapOverlay
# Type: Class
# Description: Renders nuScenes map polygons and dividers under the BEV detections for context.
# -----------------------------------------------------------------------------
class NuScenesMapOverlay:


    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay.__init__
    # Type: Method
    # Description: Initializes NuScenesMapOverlay with the layers, buffers, or state needed by optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def __init__(self, dataroot: str):
        self.dataroot = str(dataroot)
        self.enabled = bool(DRAW_MAP)
        self._maps: Dict[str, Any] = {}
        self._cache: Dict[Tuple[str, int, int, Tuple[float, ...]], Tuple[np.ndarray, np.ndarray, str]] = {}
        self._warned: set[str] = set()

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._warn_once
    # Type: Method
    # Description: Handles warn once as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            print(msg)
            self._warned.add(key)

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._map_for_location
    # Type: Method
    # Description: Processes map or heatmap data used by optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _map_for_location(self, location: str):
        location = str(location)
        if location in self._maps:
            return self._maps[location]
        try:
            from nuscenes.map_expansion.map_api import NuScenesMap
            self._maps[location] = NuScenesMap(dataroot=self.dataroot, map_name=location)
            print(f"[RT][MAP] Map loaded: {location}")
        except Exception as e:
            self._warn_once(
                f"load_{location}",
                f"[WARN][MAP] Cannot load map '{location}' from DATA_ROOT/maps: {e}",
            )
            self._maps[location] = None
        return self._maps[location]

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._reference_sensor_name
    # Type: Method
    # Description: Selects the radar or fallback sensor that defines the sample reference ego frame.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _reference_sensor_name(sample: dict) -> str:
        data = sample.get("data", {}) if isinstance(sample, dict) else {}
        if "RADAR_FRONT" in data:
            return "RADAR_FRONT"
        if "LIDAR_TOP" in data:
            return "LIDAR_TOP"
        if "CAM_FRONT" in data:
            return "CAM_FRONT"
        return next(iter(data.keys())) if data else ""

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._sample_location
    # Type: Method
    # Description: Processes dataset samples used by optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _sample_location(self, nusc, sample: dict) -> str:
        scene = nusc.get("scene", sample["scene_token"])
        log = nusc.get("log", scene["log_token"])
        return str(log.get("location", ""))

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._pose_refego_to_global
    # Type: Method
    # Description: Handles pose refego to global as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _pose_refego_to_global(self, nusc, sample: dict):
        from pyquaternion import Quaternion
        ref_sensor = self._reference_sensor_name(sample)
        ref_sd = nusc.get("sample_data", sample["data"][ref_sensor])
        pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
        R = Quaternion(pose["rotation"]).rotation_matrix.astype(np.float32)
        t = np.asarray(pose["translation"], dtype=np.float32).reshape(1, 3)
        return R, t

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._global_xy_to_refego_xy
    # Type: Method
    # Description: Handles global xy to refego xy as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _global_xy_to_refego_xy(xy_global: np.ndarray, R_ego_to_global: np.ndarray, t_global: np.ndarray) -> np.ndarray:
        xy_global = np.asarray(xy_global, dtype=np.float32)
        if xy_global.ndim != 2 or xy_global.shape[1] < 2:
            return np.zeros((0, 2), dtype=np.float32)
        z = np.zeros((xy_global.shape[0], 1), dtype=np.float32)
        pts_g = np.concatenate([xy_global[:, :2], z], axis=1)

        pts_e = (pts_g - t_global.astype(np.float32)) @ R_ego_to_global.astype(np.float32)
        return pts_e[:, :2].astype(np.float32)

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._refego_xy_to_global_xy
    # Type: Method
    # Description: Handles refego xy to global xy as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _refego_xy_to_global_xy(xy_ego: np.ndarray, R_ego_to_global: np.ndarray, t_global: np.ndarray) -> np.ndarray:
        xy_ego = np.asarray(xy_ego, dtype=np.float32)
        z = np.zeros((xy_ego.shape[0], 1), dtype=np.float32)
        pts_e = np.concatenate([xy_ego[:, :2], z], axis=1)
        pts_g = pts_e @ R_ego_to_global.astype(np.float32).T + t_global.astype(np.float32)
        return pts_g[:, :2].astype(np.float32)

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._global_patch_box_for_current_bev
    # Type: Method
    # Description: Processes bounding-box data needed by optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _global_patch_box_for_current_bev(self, R_ego_to_global: np.ndarray, t_global: np.ndarray):
        pr = cfg.data.point_cloud_range
        margin = float(MAP_PATCH_MARGIN_M)
        corners_ego = np.asarray([
            [float(pr[0]) - margin, float(pr[1]) - margin],
            [float(pr[0]) - margin, float(pr[4]) + margin],
            [float(pr[3]) + margin, float(pr[1]) - margin],
            [float(pr[3]) + margin, float(pr[4]) + margin],
        ], dtype=np.float32)
        corners_g = self._refego_xy_to_global_xy(corners_ego, R_ego_to_global, t_global)
        return (
            float(corners_g[:, 0].min()), float(corners_g[:, 1].min()),
            float(corners_g[:, 0].max()), float(corners_g[:, 1].max()),
        )

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._records_in_patch
    # Type: Method
    # Description: Handles records in patch as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _records_in_patch(self, nmap, patch_box, layer_names: List[str]) -> Dict[str, List[str]]:
        try:
            available = [l for l in layer_names if hasattr(nmap, l)]
            if not available:
                return {}
            recs = nmap.get_records_in_patch(patch_box, available, mode="intersect")
            return {str(k): list(v) for k, v in recs.items()}
        except Exception:

            out = {}
            for layer in layer_names:
                table = getattr(nmap, layer, None)
                if isinstance(table, list):
                    out[layer] = [str(r.get("token", "")) for r in table if r.get("token", "")]
            return out

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._record_by_token
    # Type: Method
    # Description: Handles record by token as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _record_by_token(nmap, layer: str, token: str) -> Optional[dict]:
        try:
            return nmap.get(layer, token)
        except Exception:
            table = getattr(nmap, layer, None)
            if isinstance(table, list):
                for r in table:
                    if str(r.get("token", "")) == str(token):
                        return r
        return None

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._polygon_tokens_from_record
    # Type: Method
    # Description: Handles polygon tokens from record as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _polygon_tokens_from_record(record: dict) -> List[str]:
        toks: List[str] = []
        if not isinstance(record, dict):
            return toks
        if record.get("polygon_token"):
            toks.append(str(record["polygon_token"]))
        for key in ("polygon_tokens", "exterior_node_tokens"):
            val = record.get(key)
            if isinstance(val, (list, tuple)):

                if key == "polygon_tokens":
                    toks.extend([str(x) for x in val])
        return toks

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._line_tokens_from_record
    # Type: Method
    # Description: Handles line tokens from record as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _line_tokens_from_record(record: dict) -> List[str]:
        toks: List[str] = []
        if not isinstance(record, dict):
            return toks
        if record.get("line_token"):
            toks.append(str(record["line_token"]))
        val = record.get("line_tokens")
        if isinstance(val, (list, tuple)):
            toks.extend([str(x) for x in val])
        return toks

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._poly_xy_arrays
    # Type: Method
    # Description: Handles poly xy arrays as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _poly_xy_arrays(self, poly) -> List[Tuple[np.ndarray, bool]]:

        parts: List[Tuple[np.ndarray, bool]] = []
        if poly is None:
            return parts
        geoms = []
        if hasattr(poly, "geoms"):
            geoms = list(poly.geoms)
        else:
            geoms = [poly]
        for g in geoms:
            if not hasattr(g, "exterior"):
                continue
            ext = np.asarray(g.exterior.coords, dtype=np.float32)
            if ext.shape[0] >= 3:
                parts.append((ext[:, :2], False))
            for interior in getattr(g, "interiors", []):
                hole = np.asarray(interior.coords, dtype=np.float32)
                if hole.shape[0] >= 3:
                    parts.append((hole[:, :2], True))
        return parts

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._draw_polygon_layer
    # Type: Method
    # Description: Draws polygon layer for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _draw_polygon_layer(self, nmap, layer: str, tokens: List[str], color_img: np.ndarray,
                            alpha_img: np.ndarray, R: np.ndarray, t: np.ndarray,
                            panel_w: int, panel_h: int) -> None:
        color, alpha = MAP_FILL_STYLE_BGR.get(layer, ((45, 52, 62), 90))
        for rec_token in tokens:
            rec = self._record_by_token(nmap, layer, rec_token)
            for poly_token in self._polygon_tokens_from_record(rec or {}):
                try:
                    poly = nmap.extract_polygon(poly_token)
                except Exception:
                    continue
                for xy_global, is_hole in self._poly_xy_arrays(poly):
                    xy_ego = self._global_xy_to_refego_xy(xy_global, R, t)
                    if xy_ego.shape[0] < 3:
                        continue
                    px, py = _bev_to_px_vec(xy_ego[:, 0], xy_ego[:, 1], 0, 0, panel_w, panel_h)
                    pts = np.stack([px, py], axis=1).astype(np.int32)
                    if (pts[:, 0].max() < 0 or pts[:, 0].min() >= panel_w or
                        pts[:, 1].max() < 0 or pts[:, 1].min() >= panel_h):
                        continue
                    pts[:, 0] = np.clip(pts[:, 0], -2 * panel_w, 3 * panel_w)
                    pts[:, 1] = np.clip(pts[:, 1], -2 * panel_h, 3 * panel_h)
                    if is_hole:
                        cv2.fillPoly(alpha_img, [pts], 0, lineType=cv2.LINE_8)
                    else:
                        cv2.fillPoly(color_img, [pts], color, lineType=cv2.LINE_8)
                        cv2.fillPoly(alpha_img, [pts], int(alpha), lineType=cv2.LINE_8)

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay._draw_line_layer
    # Type: Method
    # Description: Draws line layer for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _draw_line_layer(self, nmap, layer: str, tokens: List[str], color_img: np.ndarray,
                         alpha_img: np.ndarray, R: np.ndarray, t: np.ndarray,
                         panel_w: int, panel_h: int) -> None:
        color, alpha, thickness = MAP_LINE_STYLE_BGR.get(layer, ((78, 88, 104), 170, 1))
        for rec_token in tokens:
            rec = self._record_by_token(nmap, layer, rec_token)
            for line_token in self._line_tokens_from_record(rec or {}):
                try:
                    line = nmap.extract_line(line_token)
                except Exception:
                    continue
                geoms = list(line.geoms) if hasattr(line, "geoms") else [line]
                for g in geoms:
                    if not hasattr(g, "coords"):
                        continue
                    xy_global = np.asarray(g.coords, dtype=np.float32)
                    if xy_global.shape[0] < 2:
                        continue
                    xy_ego = self._global_xy_to_refego_xy(xy_global[:, :2], R, t)
                    px, py = _bev_to_px_vec(xy_ego[:, 0], xy_ego[:, 1], 0, 0, panel_w, panel_h)
                    pts = np.stack([px, py], axis=1).astype(np.int32)
                    if (pts[:, 0].max() < 0 or pts[:, 0].min() >= panel_w or
                        pts[:, 1].max() < 0 or pts[:, 1].min() >= panel_h):
                        continue
                    pts[:, 0] = np.clip(pts[:, 0], -2 * panel_w, 3 * panel_w)
                    pts[:, 1] = np.clip(pts[:, 1], -2 * panel_h, 3 * panel_h)
                    cv2.polylines(color_img, [pts], False, color, int(thickness), cv2.LINE_AA)
                    cv2.polylines(alpha_img, [pts], False, int(alpha), int(thickness), cv2.LINE_AA)

    # -----------------------------------------------------------------------------
    # Name: NuScenesMapOverlay.layer_for_sample
    # Type: Method
    # Description: Builds for sample for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def layer_for_sample(self, nusc, sample: Optional[dict], panel_w: int, panel_h: int):
        if not self.enabled or sample is None or nusc is None:
            return None
        try:
            sample_token = str(sample.get("token", ""))
            pr_key = tuple(float(x) for x in cfg.data.point_cloud_range)
            key = (sample_token, int(panel_w), int(panel_h), pr_key)
            if key in self._cache:
                return self._cache[key]

            location = self._sample_location(nusc, sample)
            nmap = self._map_for_location(location)
            if nmap is None:
                return None

            R, t = self._pose_refego_to_global(nusc, sample)
            patch_box = self._global_patch_box_for_current_bev(R, t)
            polygon_layers = [l for l in MAP_POLYGON_LAYERS if hasattr(nmap, l)]
            line_layers = [l for l in MAP_LINE_LAYERS if hasattr(nmap, l)]
            recs = self._records_in_patch(nmap, patch_box, polygon_layers + line_layers)

            color_img = np.zeros((int(panel_h), int(panel_w), 3), dtype=np.uint8)
            alpha_img = np.zeros((int(panel_h), int(panel_w)), dtype=np.uint8)

            for layer in polygon_layers:
                self._draw_polygon_layer(
                    nmap, layer, recs.get(layer, []), color_img, alpha_img, R, t, int(panel_w), int(panel_h)
                )
            for layer in line_layers:
                self._draw_line_layer(
                    nmap, layer, recs.get(layer, []), color_img, alpha_img, R, t, int(panel_w), int(panel_h)
                )


            if alpha_img.max() > 0:
                alpha_img = cv2.GaussianBlur(alpha_img, (3, 3), 0)

            value = (color_img, alpha_img, location)
            if len(self._cache) > 96:
                self._cache.clear()
            self._cache[key] = value
            return value
        except Exception as e:
            self._warn_once("render_failed", f"[WARN][MAP] Cannot render map for the current sample: {e}")
            return None


# -----------------------------------------------------------------------------
# Name: _blend_map_layer
# Type: Function
# Description: Processes map or heatmap data used by optimized real-time BEV inference HUD with map and camera overlays.
# -----------------------------------------------------------------------------
def _blend_map_layer(canvas: np.ndarray, map_layer, panel_x: int, panel_y: int, panel_w: int, panel_h: int) -> None:
    if map_layer is None:
        return
    color_img, alpha_img, _location = map_layer
    if color_img is None or alpha_img is None or alpha_img.size == 0 or int(alpha_img.max()) <= 0:
        return
    roi = canvas[panel_y:panel_y + panel_h, panel_x:panel_x + panel_w]
    if roi.shape[:2] != alpha_img.shape[:2]:
        color_img = cv2.resize(color_img, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
        alpha_img = cv2.resize(alpha_img, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
    a = (alpha_img.astype(np.float32) / 255.0) * float(MAP_ALPHA)
    if float(a.max()) <= 1e-6:
        return
    roi_f = roi.astype(np.float32)
    col_f = color_img.astype(np.float32)
    roi[:] = np.clip(roi_f * (1.0 - a[..., None]) + col_f * a[..., None], 0, 255).astype(np.uint8)


CAM_WINDOW_NAME = "CARMA | Cameras"


_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_BOX_FRONT_EDGES = {(0, 1), (4, 5), (0, 4), (1, 5)}


# -----------------------------------------------------------------------------
# Name: _box_corners_3d_ego
# Type: Function
# Description: Computes 8 corners (x,y,z) in the reference ego frame for optimized real-time BEV inference HUD with map and camera overlays.
# -----------------------------------------------------------------------------
def _box_corners_3d_ego(det) -> np.ndarray:

    cx, cy, cz = [float(v) for v in det.get("center", [0.0, 0.0, 0.0])]
    w, l, h = [float(v) for v in det.get("size", [1.0, 1.0, 1.0])]
    yaw = float(det.get("yaw", 0.0))
    if BOX_Z_IS_BOTTOM:
        cz = cz + h / 2.0
    xs = np.asarray([ l / 2,  l / 2, -l / 2, -l / 2], dtype=np.float64)
    ys = np.asarray([ w / 2, -w / 2, -w / 2,  w / 2], dtype=np.float64)
    bot = np.stack([xs, ys, np.full(4, -h / 2.0)], axis=1)
    top = np.stack([xs, ys, np.full(4,  h / 2.0)], axis=1)
    corners = np.concatenate([bot, top], axis=0)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return corners @ R.T + np.asarray([cx, cy, cz], dtype=np.float64)


# -----------------------------------------------------------------------------
# Name: CameraOverlay
# Type: Class
# Description: Renders the six camera tiles and projects predicted or GT 3D boxes onto them.
# -----------------------------------------------------------------------------
class CameraOverlay:


    # -----------------------------------------------------------------------------
    # Name: CameraOverlay.__init__
    # Type: Method
    # Description: Initializes CameraOverlay with the layers, buffers, or state needed by optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def __init__(self, channels=CAM_CHANNELS, tile_w=CAM_TILE_W):
        self.channels = list(channels)
        self.tile_w = int(tile_w)
        self.tile_h = int(round(self.tile_w * 9 / 16))
        self.cols = 3
        self.rows = int(np.ceil(len(self.channels) / self.cols))
        self.strip_h = 24
        self.win_w = self.cols * self.tile_w + (self.cols - 1) * GAP_PX
        self.win_h = self.rows * (self.tile_h + self.strip_h) + (self.rows - 1) * GAP_PX
        self._pose_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._calib_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._warned: set = set()


    # -----------------------------------------------------------------------------
    # Name: CameraOverlay._pose
    # Type: Method
    # Description: Handles pose as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _pose(self, nusc, token: str):
        if token not in self._pose_cache:
            from pyquaternion import Quaternion
            p = nusc.get("ego_pose", token)
            R = Quaternion(p["rotation"]).rotation_matrix.astype(np.float64)
            t = np.asarray(p["translation"], dtype=np.float64)
            self._pose_cache[token] = (R, t)
        return self._pose_cache[token]

    # -----------------------------------------------------------------------------
    # Name: CameraOverlay._calib
    # Type: Method
    # Description: Handles calib as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _calib(self, nusc, token: str):
        if token not in self._calib_cache:
            from pyquaternion import Quaternion
            cs = nusc.get("calibrated_sensor", token)
            R = Quaternion(cs["rotation"]).rotation_matrix.astype(np.float64)
            t = np.asarray(cs["translation"], dtype=np.float64)
            K = np.asarray(cs["camera_intrinsic"], dtype=np.float64)
            self._calib_cache[token] = (R, t, K)
        return self._calib_cache[token]

    # -----------------------------------------------------------------------------
    # Name: CameraOverlay._ref_sensor
    # Type: Method
    # Description: Handles ref sensor as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _ref_sensor(sample: dict) -> str:
        data = sample.get("data", {}) if isinstance(sample, dict) else {}
        for name in ("RADAR_FRONT", "LIDAR_TOP", "CAM_FRONT"):
            if name in data:
                return name
        return next(iter(data.keys())) if data else ""


    # -----------------------------------------------------------------------------
    # Name: CameraOverlay._draw_edge
    # Type: Method
    # Description: Draws edge for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _draw_edge(img, p_a: np.ndarray, p_b: np.ndarray, K: np.ndarray, color, thick: int):
        za, zb = float(p_a[2]), float(p_b[2])
        if za < CAM_MIN_DEPTH and zb < CAM_MIN_DEPTH:
            return
        a, b = p_a, p_b
        if za < CAM_MIN_DEPTH or zb < CAM_MIN_DEPTH:
            t = (CAM_MIN_DEPTH - za) / max(1e-9, (zb - za))
            pc = p_a + t * (p_b - p_a)
            if za < CAM_MIN_DEPTH:
                a = pc
            else:
                b = pc
        ua = K @ a
        ub = K @ b
        H, W = img.shape[:2]
        lim = 4 * max(W, H)
        pa = (int(np.clip(round(ua[0] / ua[2]), -lim, lim)),
              int(np.clip(round(ua[1] / ua[2]), -lim, lim)))
        pb = (int(np.clip(round(ub[0] / ub[2]), -lim, lim)),
              int(np.clip(round(ub[1] / ub[2]), -lim, lim)))
        cv2.line(img, pa, pb, color, thick, cv2.LINE_AA)

    # -----------------------------------------------------------------------------
    # Name: CameraOverlay._draw_box_on_tile
    # Type: Method
    # Description: Draws box on tile for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _draw_box_on_tile(self, tile, pts_cam: np.ndarray, K: np.ndarray, color,
                          *, label: Optional[str], thick: int, front_hint: bool):
        zs = pts_cam[:, 2]
        if float(zs.max()) < CAM_MIN_DEPTH:
            return False
        for (i, j) in _BOX_EDGES:
            tk = thick + 1 if (front_hint and (i, j) in _BOX_FRONT_EDGES) else thick
            self._draw_edge(tile, pts_cam[i], pts_cam[j], K, color, tk)
        if label:
            vis = pts_cam[zs >= CAM_MIN_DEPTH]
            uv = (K @ vis.T).T
            uv = uv[:, :2] / uv[:, 2:3]
            H, W = tile.shape[:2]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if bool(inside.any()):
                uv_in = uv[inside]
                k = int(np.argmin(uv_in[:, 1]))
                ax, ay = int(uv_in[k, 0]), max(12, int(uv_in[k, 1]) - 5)
                _put_text(tile, label, (ax + 1, ay + 1), font=F_PLAIN, scale=0.85,
                          color=(0, 0, 0), thick=1)
                _put_text(tile, label, (ax, ay), font=F_PLAIN, scale=0.85,
                          color=color, thick=1)
        return True

    # -----------------------------------------------------------------------------
    # Name: CameraOverlay._placeholder_tile
    # Type: Method
    # Description: Handles placeholder tile as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _placeholder_tile(self, msg: str) -> np.ndarray:
        tile = np.full((self.tile_h, self.tile_w, 3), P.bg_panel, dtype=np.uint8)
        _put_text(tile, msg, (16, self.tile_h // 2), font=F_PLAIN, scale=1.0,
                  color=P.text_muted, thick=1)
        return tile

    # -----------------------------------------------------------------------------
    # Name: CameraOverlay._warn_once
    # Type: Method
    # Description: Handles warn once as an internal helper for optimized real-time BEV inference HUD with map and camera overlays.
    # -----------------------------------------------------------------------------
    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            print(msg)
            self._warned.add(key)


    # -----------------------------------------------------------------------------
    # Name: CameraOverlay.render
    # Type: Method
    # Description: Renders six camera views with optional projected detections and GT boxes.
    # -----------------------------------------------------------------------------
    def render(self, nusc, sample: Optional[dict],
               pred_boxes: List[dict], gt_boxes: List[dict],
               *, show_labels: bool) -> Optional[np.ndarray]:
        if nusc is None or not isinstance(sample, dict):
            return None
        data = sample.get("data", {})
        ref_name = self._ref_sensor(sample)
        if not ref_name:
            return None
        ref_sd = nusc.get("sample_data", data[ref_name])
        R_ref, t_ref = self._pose(nusc, ref_sd["ego_pose_token"])


        pred_corners = [( _box_corners_3d_ego(d), d) for d in pred_boxes]
        gt_corners   = [( _box_corners_3d_ego(d), d) for d in gt_boxes] if CAM_DRAW_GT else []

        canvas = np.full((self.win_h, self.win_w, 3), P.bg_deep, dtype=np.uint8)

        for idx, ch in enumerate(self.channels):
            col = idx % self.cols
            row = idx // self.cols
            x0 = col * (self.tile_w + GAP_PX)
            y0 = row * (self.tile_h + self.strip_h + GAP_PX)

            n_drawn = 0
            if ch not in data:
                tile = self._placeholder_tile(f"{ch}: missing from sample")
            else:
                sd = nusc.get("sample_data", data[ch])
                img_path = Path(nusc.dataroot) / sd["filename"]

                img = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_COLOR_2)
                if img is None:
                    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    self._warn_once(f"img_{ch}", f"[WARN][CAM] Cannot read image: {img_path}")
                    tile = self._placeholder_tile(f"{ch}: image missing on disk")
                else:
                    tile = cv2.resize(img, (self.tile_w, self.tile_h), interpolation=cv2.INTER_AREA)


                    orig_w = float(sd.get("width", 1600) or 1600)
                    orig_h = float(sd.get("height", 900) or 900)
                    _, _, K0 = self._calib(nusc, sd["calibrated_sensor_token"])
                    S = np.diag([self.tile_w / orig_w, self.tile_h / orig_h, 1.0])
                    K = S @ K0


                    R_egoC, t_egoC = self._pose(nusc, sd["ego_pose_token"])
                    R_cam, t_cam, _ = self._calib(nusc, sd["calibrated_sensor_token"])

                    # -----------------------------------------------------------------------------
                    # Name: CameraOverlay.render._to_cam
                    # Type: Method
                    # Description: Converts data to camera for optimized real-time BEV inference HUD with map and camera overlays.
                    # -----------------------------------------------------------------------------
                    def _to_cam(pts_ego: np.ndarray) -> np.ndarray:
                        p_glob = pts_ego @ R_ref.T + t_ref
                        p_egoc = (p_glob - t_egoC) @ R_egoC
                        return (p_egoc - t_cam) @ R_cam

                    if gt_corners:
                        for corners, det in gt_corners:
                            self._draw_box_on_tile(
                                tile, _to_cam(corners), K, GT_OUTLINE,
                                label=str(det.get("class", "")) if show_labels else None,
                                thick=1, front_hint=False,
                            )
                    for corners, det in pred_corners:
                        name = str(det.get("class", ""))
                        score = float(det.get("score", 0.0))
                        ok = self._draw_box_on_tile(
                            tile, _to_cam(corners), K, _class_color(name),
                            label=f"{name} {score:.2f}" if show_labels else None,
                            thick=2, front_hint=True,
                        )
                        if ok:
                            n_drawn += 1


            strip = np.full((self.strip_h, self.tile_w, 3), P.bg_header, dtype=np.uint8)
            cv2.rectangle(strip, (0, 0), (3, self.strip_h), P.accent_soft, -1)
            _put_text(strip, ch.replace("CAM_", ""), (14, 17), font=F_PRIM, scale=0.5,
                      color=P.text_primary, thick=1)
            badge = f"{n_drawn:>3} det"
            (tw, _), _ = cv2.getTextSize(badge, F_PLAIN, 1.0, 1)
            _put_text(strip, badge, (self.tile_w - tw - 12, 17), font=F_PLAIN, scale=1.0,
                      color=P.text_secondary, thick=1)

            canvas[y0:y0 + self.strip_h, x0:x0 + self.tile_w] = strip
            canvas[y0 + self.strip_h:y0 + self.strip_h + self.tile_h, x0:x0 + self.tile_w] = tile
            cv2.rectangle(canvas, (x0, y0), (x0 + self.tile_w - 1, y0 + self.strip_h + self.tile_h - 1),
                          P.border_visible, 1, cv2.LINE_8)

        return canvas


# -----------------------------------------------------------------------------
# Name: _loader_sample_at
# Type: Function
# Description: Processes dataset samples used by optimized real-time BEV inference HUD with map and camera overlays.
# -----------------------------------------------------------------------------
def _loader_sample_at(loader, frame_idx: int):


    ds = getattr(loader, "dataset", None)
    if ds is None:
        return None, None
    idx = int(frame_idx)
    try:
        while hasattr(ds, "dataset") and hasattr(ds, "indices"):
            idx = int(ds.indices[idx])
            ds = ds.dataset
        samples = getattr(ds, "samples", None)
        nusc = getattr(ds, "nusc", None)
        if samples is None or nusc is None or idx < 0 or idx >= len(samples):
            return None, None
        return nusc, samples[idx]
    except Exception:
        return None, None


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
# Name: _blend_poly_fast
# Type: Function
# Description: Alpha-blends a polygon using a faster path for per-frame box rendering.
# -----------------------------------------------------------------------------
def _blend_poly_fast(img: np.ndarray, poly: np.ndarray, color, alpha: float) -> None:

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

    overlay = np.empty_like(roi)
    overlay[:] = color
    blended = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0)

    np.copyto(roi, blended, where=mask[..., None].astype(bool))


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

    fill_alpha = 0.10 + 0.25 * float(np.clip(score, 0.0, 1.0))
    _blend_poly_fast(canvas, poly, color, fill_alpha)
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
        label = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, F_PLAIN, 0.85, 1)
        cv2.rectangle(canvas, (anchor[0] - 3, anchor[1] - th - 3),
                      (anchor[0] + tw + 3, anchor[1] + 3), P.bg_card, -1)
        cv2.rectangle(canvas, (anchor[0] - 3, anchor[1] - th - 3),
                      (anchor[0] + tw + 3, anchor[1] + 3), P.border_subtle, 1, cv2.LINE_8)
        _put_text(canvas, label, anchor, font=F_PLAIN, scale=0.85, color=color, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_gt_box
# Type: Function
# Description: Draws one ground-truth BEV box using the GT styling.
# -----------------------------------------------------------------------------
def _draw_gt_box(canvas, det, panel_x, panel_y, panel_w, panel_h, *, draw_label=True):
    name = str(det.get("class", ""))
    poly = _box_corners_px(det, panel_x, panel_y, panel_w, panel_h)
    _blend_poly_fast(canvas, poly, GT_FILL, 0.06)
    for i in range(4):
        a = poly[i]
        b = poly[(i + 1) % 4]
        _dashed_line(canvas, tuple(a.tolist()), tuple(b.tolist()), GT_OUTLINE,
                     dash=5, gap=3, thick=1, line=cv2.LINE_AA)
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
        (tw, th), _ = cv2.getTextSize(name, F_PLAIN, 0.8, 1)
        cv2.rectangle(canvas, (anchor[0] - 3, anchor[1] - th - 3),
                      (anchor[0] + tw + 3, anchor[1] + 3), P.bg_card, -1)
        cv2.rectangle(canvas, (anchor[0] - 3, anchor[1] - th - 3),
                      (anchor[0] + tw + 3, anchor[1] + 3), P.border_subtle, 1, cv2.LINE_8)
        _put_text(canvas, name, anchor, font=F_PLAIN, scale=0.8, color=GT_OUTLINE, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_ego_fast
# Type: Function
# Description: Draws the ego marker with minimal per-frame overhead in the fast HUD.
# -----------------------------------------------------------------------------
def _draw_ego_fast(canvas, panel_x, panel_y, panel_w, panel_h, *, pulse: float):

    cx, cy = _bev_to_px(0.0, 0.0, panel_x, panel_y, panel_w, panel_h)
    r_outer = int(22 + 5 * pulse)
    H, W = canvas.shape[:2]
    x1, y1 = max(0, cx - r_outer - 2), max(0, cy - r_outer - 2)
    x2, y2 = min(W, cx + r_outer + 3), min(H, cy + r_outer + 3)
    if x2 > x1 and y2 > y1:
        roi = canvas[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.circle(overlay, (cx - x1, cy - y1), r_outer, P.ego_core, -1, cv2.LINE_8)
        cv2.addWeighted(overlay, 0.16, roi, 0.84, 0.0, dst=roi)

    cv2.circle(canvas, (cx, cy), 14, P.ego_core, 1, cv2.LINE_AA)
    tri = np.asarray([[cx, cy - 11], [cx - 7, cy + 8], [cx + 7, cy + 8]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], P.ego_core)
    cv2.polylines(canvas, [tri], True, P.ego_core, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy), (cx, cy - 22), P.ego_core, 1, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# Name: _draw_radar_fast
# Type: Function
# Description: Draws a capped set of radar points efficiently in the fast HUD.
# -----------------------------------------------------------------------------
def _draw_radar_fast(canvas, radar_np: Optional[np.ndarray],
                     panel_x, panel_y, panel_w, panel_h):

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
    if len(pts) > RADAR_MAX_POINTS:
        pts = pts[:RADAR_MAX_POINTS]

    xs = pts[:, 0].astype(np.float32)
    ys = pts[:, 1].astype(np.float32)
    px, py = _bev_to_px_vec(xs, ys, panel_x, panel_y, panel_w, panel_h)

    in_panel = (px >= panel_x) & (px < panel_x + panel_w) & (py >= panel_y) & (py < panel_y + panel_h)
    px, py = px[in_panel], py[in_panel]
    if px.size == 0:
        return


    H, W = canvas.shape[:2]
    halo = np.asarray((180, 205, 245), dtype=np.uint8)
    core = np.asarray(( 22, 115, 249), dtype=np.uint8)


    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ys_n = np.clip(py + dy, 0, H - 1)
            xs_n = np.clip(px + dx, 0, W - 1)
            canvas[ys_n, xs_n] = halo

    canvas[np.clip(py, 0, H - 1), np.clip(px, 0, W - 1)] = core


# -----------------------------------------------------------------------------
# Name: _draw_header_dynamic
# Type: Function
# Description: Draws only the header fields that change every frame in the fast HUD.
# -----------------------------------------------------------------------------
def _draw_header_dynamic(canvas, *, frame_idx: int, pulse: float, sidebar_x: int):

    _put_text(canvas, f"#{frame_idx:06d}", (790, 42), font=F_PRIM, scale=0.5,
              color=P.text_primary, thick=1)

    clock = datetime.now().strftime("%H:%M:%S")
    (tw, _), _ = cv2.getTextSize(clock, F_PRIM, 0.55, 1)
    _put_text(canvas, clock, (canvas.shape[1] - tw - 80, 33), font=F_PRIM, scale=0.55,
              color=P.text_primary, thick=1)

    W = canvas.shape[1]
    pulse_r = int(5 + 2 * pulse)
    cv2.circle(canvas, (W - 32, 28), pulse_r + 3, P.ego_glow, -1, cv2.LINE_8)
    cv2.circle(canvas, (W - 32, 28), pulse_r, P.accent_green, -1, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# Name: _draw_sidebar_dynamic
# Type: Function
# Description: Draws only the per-frame sidebar values in the fast HUD.
# -----------------------------------------------------------------------------
def _draw_sidebar_dynamic(
    canvas, chrome: ChromeCache,
    *,
    infer_history: deque,
    infer_ms: float,
    pred_count: int, gt_count: int,
    pred_counts: Dict[str, int], gt_counts: Dict[str, int],
    threshold: float, heat_source: str, paused: bool,
):
    pad = chrome.sb_pad
    x = chrome.sb_x
    y = chrome.sb_y
    w = chrome.sb_w
    cur_y = y + pad


    fps_model = 1000.0 / max(infer_ms, 1e-6)
    _put_text(canvas, f"{infer_ms:5.1f}", (x + pad + 12, cur_y + 62),
              font=F_PRIM, scale=1.4, color=P.text_primary, thick=2)
    _put_text(canvas, f"{fps_model:5.1f} fps", (x + pad + 130, cur_y + 80),
              font=F_PRIM, scale=0.45, color=P.accent, thick=1)

    _draw_sparkline(canvas, x + pad + 12, cur_y + 90, w - 2 * pad - 24, 32,
                    list(infer_history))
    cur_y += 132 + 14


    _put_text(canvas, f"{pred_count}", (x + pad + 12, cur_y + 56),
              font=F_PRIM, scale=1.2, color=P.text_primary, thick=2)
    _put_text(canvas, f"{gt_count}", (x + pad + 120, cur_y + 56),
              font=F_PRIM, scale=1.2, color=GT_OUTLINE, thick=2)
    _put_text(canvas, f"{threshold:.2f}", (x + pad + 200, cur_y + 58),
              font=F_PRIM, scale=0.85, color=P.accent, thick=2)
    cur_y += 80 + 14


    class_names: List[str] = list(cfg.head.class_names)
    rx = x + pad + 12
    ry = cur_y + 30
    inner_w = w - 2 * pad - 24
    bar_x0 = rx + 130
    bar_w = inner_w - 130 - 70
    max_count = max(1, max(list(pred_counts.values()) + list(gt_counts.values())))
    for cname in class_names:
        color = _class_color(cname)
        p = pred_counts.get(cname, 0)
        g = gt_counts.get(cname, 0)

        cv2.rectangle(canvas, (bar_x0, ry + 4), (bar_x0 + bar_w, ry + 8), P.border_subtle, -1)
        bw = int(round(bar_w * (p / max_count)))
        if bw > 0:
            cv2.rectangle(canvas, (bar_x0, ry + 4), (bar_x0 + bw, ry + 8), color, -1)
        cv2.rectangle(canvas, (bar_x0, ry + 10), (bar_x0 + bar_w, ry + 13), P.border_subtle, -1)
        gw = int(round(bar_w * (g / max_count)))
        if gw > 0:
            cv2.rectangle(canvas, (bar_x0, ry + 10), (bar_x0 + gw, ry + 13), GT_OUTLINE, -1)
        cnt = f"{p:>2} / {g:<2}"
        _put_text(canvas, cnt, (bar_x0 + bar_w + 8, ry + 12), font=F_PLAIN, scale=0.85,
                  color=P.text_secondary, thick=1)
        ry += 22
    cur_y += 18 + 22 * len(class_names) + 12 + 14


    state = "PAUSED" if paused else "RUNNING"
    state_color = P.accent_warm if paused else P.accent_green
    cv2.circle(canvas, (x + pad + 18, cur_y + 28), 6, state_color, -1, cv2.LINE_AA)
    _put_text(canvas, state, (x + pad + 32, cur_y + 33), font=F_PRIM, scale=0.65,
              color=state_color, thick=2)
    _put_text(canvas, f"heat {heat_source}", (x + pad + 32, cur_y + 49),
              font=F_PLAIN, scale=0.85, color=P.text_muted, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_sparkline
# Type: Function
# Description: Draws recent FPS or metric history as a compact telemetry chart.
# -----------------------------------------------------------------------------
def _draw_sparkline(canvas, x, y, w, h, values: List[float], *, color=P.accent):
    if not values:
        return
    vals = np.asarray(values, dtype=np.float32)
    vmin = float(vals.min())
    vmax = float(vals.max())
    if vmax - vmin < 1e-3:
        vmax = vmin + 1.0
    cv2.rectangle(canvas, (x, y), (x + w, y + h), P.bg_card, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), P.border_subtle, 1, cv2.LINE_8)
    n = len(vals)
    if n < 2:
        return
    step = w / float(n - 1)
    pts = np.empty((n, 2), dtype=np.int32)
    for i, v in enumerate(vals):
        pts[i, 0] = x + int(round(i * step))
        pts[i, 1] = y + h - 4 - int(round((v - vmin) / (vmax - vmin) * (h - 8)))
    cv2.polylines(canvas, [pts], False, color, 1, cv2.LINE_AA)
    cv2.circle(canvas, tuple(pts[-1].tolist()), 3, color, -1, cv2.LINE_AA)
    _put_text(canvas, f"{vmax:.1f}", (x + 4, y + 12), font=F_PLAIN, scale=0.85,
              color=P.text_muted, thick=1)
    _put_text(canvas, f"{vmin:.1f}", (x + 4, y + h - 4), font=F_PLAIN, scale=0.85,
              color=P.text_muted, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_footer_dynamic
# Type: Function
# Description: Draws the footer values that depend on current toggles and thresholds.
# -----------------------------------------------------------------------------
def _draw_footer_dynamic(canvas, chrome: ChromeCache, *,
                         split: str, threshold: float, heat_source: str,
                         show_heatmap: bool, show_radar: bool, show_labels: bool, show_grid: bool,
                         show_map: bool, show_cams: bool):
    values = {
        "split": split,
        "thr":   f"{threshold:.2f}",
        "heat":  heat_source,
        "H":     "on" if show_heatmap else "off",
        "R":     "on" if show_radar   else "off",
        "L":     "on" if show_labels  else "off",
        "G":     "on" if show_grid    else "off",
        "M":     "on" if show_map     else "off",
        "C":     "on" if show_cams    else "off",
    }
    for k, (tx, ty, x_end, y_top) in chrome.footer_chip_geom.items():
        v = values.get(k, "")

        cv2.rectangle(canvas, (tx - 1, y_top + 1), (x_end - 1, y_top + FOOTER_H - 13),
                      P.bg_card, -1)
        _put_text(canvas, v, (tx, ty), font=F_PLAIN, scale=1.0,
                  color=P.text_primary, thick=1)


# -----------------------------------------------------------------------------
# Name: _draw_top_strip_badge
# Type: Function
# Description: Updates the small panel badge with dynamic count or mode information.
# -----------------------------------------------------------------------------
def _draw_top_strip_badge(canvas, x, y, w, badge: str):

    (tw, _), _ = cv2.getTextSize(badge, F_PLAIN, 1.0, 1)

    cv2.rectangle(canvas, (x + w - tw - 18, y + 4), (x + w - 6, y + 26), P.bg_elevated, -1)
    cv2.rectangle(canvas, (x + w - tw - 18, y + 4), (x + w - 6, y + 26),
                  P.border_subtle, 1, cv2.LINE_8)
    _put_text(canvas, badge, (x + w - tw - 12, y + 20), font=F_PLAIN, scale=1.0,
              color=P.text_secondary, thick=1)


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
# Name: main
# Type: Function
# Description: Runs the script entry point for optimized real-time BEV inference HUD with map and camera overlays.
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
    map_renderer = NuScenesMapOverlay(DATA_ROOT)
    cam_overlay = CameraOverlay()
    if len(loader) == 0:
        raise RuntimeError("Empty dataloader.")
    print(f"[RT] Dataloader: {len(loader)} batches")

    save_dir = Path(SAVE_FRAMES_DIR).expanduser() if str(SAVE_FRAMES_DIR).strip() else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[RT] Saving frames to: {save_dir}")

    window_name = "CARMA | Real-time BEV HUD"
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
    show_map      = bool(DRAW_MAP)
    show_cams     = bool(DRAW_CAMERAS)
    cam_window_open = False


    chrome = ChromeCache(WINDOW_W, WINDOW_H)
    chrome.build(show_grid=show_grid, split=SPLIT)
    last_grid_state = show_grid

    delay_ms = max(1, int(1000 / max(1, FPS)))
    frame_idx = 0
    infer_history: deque = deque(maxlen=64)
    render_history: deque = deque(maxlen=20)
    anim_t = 0.0

    last_frame_img: Optional[np.ndarray] = None

    for batch in loader:

        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        batch_dev = _move_batch_to_device(batch, device)


        t_model0 = time.perf_counter()
        pred_heat, pred_reg, _aux = _infer_one(model, batch_dev, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        model_ms = (time.perf_counter() - t_model0) * 1000.0
        infer_history.append(float(model_ms))

        pred_heat_cpu = pred_heat.detach().cpu()
        pred_reg_cpu  = pred_reg.detach().cpu()
        radar_cpu = batch_cpu.get("radar", None)
        radar_np = radar_cpu[0].numpy() if isinstance(radar_cpu, torch.Tensor) else None


        pred_conf = pred_heat_cpu[0].detach().float().sigmoid().cpu().numpy() if show_heatmap else None
        gt_conf   = batch_cpu["heatmaps"][0].detach().float().cpu().numpy() if show_heatmap else None


        t_dec0 = time.perf_counter()
        pred_boxes = decode_predictions(
            pred_heat_cpu[0], pred_reg_cpu[0],
            score_thr=float(threshold), max_dets=int(MAX_DETECTIONS),
        )
        gt_boxes = gt_boxes_from_targets(
            batch_cpu["heatmaps"][0],
            batch_cpu["reg_targets"][0],
            batch_cpu["reg_masks"][0],
        )
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0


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


        nusc_cur, nusc_sample_cur = _loader_sample_at(loader, frame_idx)
        map_layer = map_renderer.layer_for_sample(nusc_cur, nusc_sample_cur, chrome.half_w, chrome.main_h) if show_map else None
        pred_heat_layer = _build_heat_layer(pred_conf, chrome.half_w, chrome.main_h) if show_heatmap else None
        gt_heat_layer   = _build_heat_layer(gt_conf,   chrome.half_w, chrome.main_h) if show_heatmap else None
        cam_img = cam_overlay.render(nusc_cur, nusc_sample_cur, pred_boxes, gt_boxes,
                                     show_labels=show_labels) if show_cams else None


        while True:
            anim_t += 0.08
            pulse = 0.5 + 0.5 * float(np.sin(anim_t * 3.14))


            if show_grid != last_grid_state:
                chrome.build(show_grid=show_grid, split=SPLIT)
                last_grid_state = show_grid

            t_ren0 = time.perf_counter()


            out = chrome.canvas.copy()


            if show_map and map_layer is not None:
                _blend_map_layer(out, map_layer, 0, chrome.main_y, chrome.half_w, chrome.main_h)
                _blend_map_layer(out, map_layer, chrome.half_w + GAP_PX, chrome.main_y,
                                 chrome.half_w, chrome.main_h)


            if show_heatmap and pred_heat_layer is not None:
                roi = out[chrome.main_y:chrome.main_y + chrome.main_h, 0:chrome.half_w]
                cv2.addWeighted(pred_heat_layer, 0.36, roi, 0.64, 0.0, dst=roi)
            if show_heatmap and gt_heat_layer is not None:
                rx0 = chrome.half_w + GAP_PX
                roi = out[chrome.main_y:chrome.main_y + chrome.main_h, rx0:rx0 + chrome.half_w]
                cv2.addWeighted(gt_heat_layer, 0.36, roi, 0.64, 0.0, dst=roi)


            if show_radar:
                _draw_radar_fast(out, radar_np, 0, chrome.main_y, chrome.half_w, chrome.main_h)
                _draw_radar_fast(out, radar_np, chrome.half_w + GAP_PX, chrome.main_y,
                                 chrome.half_w, chrome.main_h)


            _draw_ego_fast(out, 0, chrome.main_y, chrome.half_w, chrome.main_h, pulse=pulse)
            _draw_ego_fast(out, chrome.half_w + GAP_PX, chrome.main_y,
                           chrome.half_w, chrome.main_h, pulse=pulse)


            for det in pred_boxes:
                _draw_pred_box(out, det, 0, chrome.main_y, chrome.half_w, chrome.main_h,
                               draw_label=show_labels)
            for det in gt_boxes:
                _draw_gt_box(out, det, chrome.half_w + GAP_PX, chrome.main_y,
                             chrome.half_w, chrome.main_h, draw_label=show_labels)


            _draw_top_strip_badge(out, 0, chrome.main_y, chrome.half_w, f"{len(pred_boxes):>3} det")
            _draw_top_strip_badge(out, chrome.half_w + GAP_PX, chrome.main_y, chrome.half_w,
                                  f"{len(gt_boxes):>3} obj")


            _draw_header_dynamic(out, frame_idx=frame_idx, pulse=pulse,
                                 sidebar_x=chrome.sidebar_x)


            _draw_sidebar_dynamic(
                out, chrome,
                infer_history=infer_history,
                infer_ms=model_ms,
                pred_count=len(pred_boxes), gt_count=len(gt_boxes),
                pred_counts=pred_counts, gt_counts=gt_counts,
                threshold=threshold, heat_source=heat_source, paused=paused,
            )


            _draw_footer_dynamic(
                out, chrome,
                split=SPLIT, threshold=threshold, heat_source=heat_source,
                show_heatmap=show_heatmap, show_radar=show_radar,
                show_labels=show_labels, show_grid=show_grid, show_map=show_map,
                show_cams=show_cams,
            )

            render_ms = (time.perf_counter() - t_ren0) * 1000.0
            render_history.append(render_ms)


            if SHOW_PERF_OVERLAY:
                px = 14
                py = chrome.main_y + chrome.main_h - 60
                cv2.rectangle(out, (px - 4, py - 14), (px + 200, py + 28), P.bg_card, -1)
                cv2.rectangle(out, (px - 4, py - 14), (px + 200, py + 28),
                              P.border_visible, 1, cv2.LINE_8)
                avg_render = sum(render_history) / max(1, len(render_history))
                total = model_ms + decode_ms + avg_render
                _put_text(out, f"model  {model_ms:6.1f} ms", (px, py), font=F_PLAIN,
                          scale=0.9, color=P.accent, thick=1)
                _put_text(out, f"decode {decode_ms:6.1f} ms", (px, py + 13), font=F_PLAIN,
                          scale=0.9, color=P.accent_warm, thick=1)
                _put_text(out, f"render {avg_render:6.1f} ms  ({1000.0 / max(total, 1e-6):4.1f} fps)",
                          (px, py + 26), font=F_PLAIN, scale=0.9, color=P.text_secondary, thick=1)

            last_frame_img = out

            if save_dir is not None:
                cv2.imwrite(str(save_dir / f"frame_{frame_idx:06d}_thr_{threshold:.2f}.png"), out)
                if show_cams and cam_img is not None:
                    cv2.imwrite(str(save_dir / f"cams_{frame_idx:06d}_thr_{threshold:.2f}.png"), cam_img)
                break

            cv2.imshow(window_name, out)
            if show_cams and cam_img is not None:
                if not cam_window_open:
                    cv2.namedWindow(CAM_WINDOW_NAME, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(CAM_WINDOW_NAME, cam_overlay.win_w, cam_overlay.win_h)
                    cam_window_open = True
                cv2.imshow(CAM_WINDOW_NAME, cam_img)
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
                if show_cams:
                    cam_img = cam_overlay.render(nusc_cur, nusc_sample_cur, pred_boxes, gt_boxes,
                                                 show_labels=show_labels)
            elif key == ord("g"):
                show_grid = not show_grid
            elif key == ord("c"):
                show_cams = not show_cams
                if show_cams:
                    cam_img = cam_overlay.render(nusc_cur, nusc_sample_cur, pred_boxes, gt_boxes,
                                                 show_labels=show_labels)
                elif cam_window_open:
                    cv2.destroyWindow(CAM_WINDOW_NAME)
                    cam_window_open = False
            elif key == ord("m"):
                show_map = not show_map
                if show_map and map_layer is None:
                    map_layer = map_renderer.layer_for_sample(nusc_cur, nusc_sample_cur, chrome.half_w, chrome.main_h)
            elif key == ord("1"):
                heat_source = "final"
            elif key == ord("2"):
                heat_source = "precalib"
            elif key == ord("3"):
                heat_source = "raw"


            if paused:
                if key == ord("n"):
                    break


                if key in (ord("+"), ord("="), ord("-"), ord("_"), ord("]"), ord("[")):
                    pred_boxes = decode_predictions(
                        pred_heat_cpu[0], pred_reg_cpu[0],
                        score_thr=float(threshold), max_dets=int(MAX_DETECTIONS),
                    )
                    pred_counts = {c: 0 for c in class_names}
                    for d in pred_boxes:
                        n = str(d.get("class", ""))
                        if n in pred_counts:
                            pred_counts[n] += 1
                    if show_cams:
                        cam_img = cam_overlay.render(nusc_cur, nusc_sample_cur, pred_boxes, gt_boxes,
                                                     show_labels=show_labels)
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
