from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_CHECKPOINT = (
    PROJECT_DIR / "checkpoints" / "CARMA_map0.4922.pth"
)
DEFAULT_DATA_ROOT = PROJECT_DIR / "data" / "nuscenes" / "v1.0-trainval"
#DEFAULT_DATA_ROOT = PROJECT_DIR / "data" / "mini"
DEFAULT_VERSION = "v1.0-trainval"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "CARMA_2" / "figures" / "qualitative_exports"


def _set_env(name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str) and value.strip() == "":
        return
    os.environ[str(name)] = str(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run CARMA on one or more nuScenes samples and save qualitative "
            "visualizations for the dissertation."
        )
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument(
        "--sample",
        default="random",
        help="Use 'random', one index such as 343, or a comma list such as 12,343,801.",
    )
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--min-annotations", type=int, default=1)
    parser.add_argument(
        "--target-classes",
        default="",
        help="Comma-separated GT classes to search for, for example pedestrian,bicycle.",
    )
    parser.add_argument(
        "--min-class-objects",
        type=int,
        default=0,
        help="Minimum number of objects for each selected class condition. 0 disables class filtering.",
    )
    parser.add_argument(
        "--class-filter-mode",
        choices=("any", "all"),
        default="any",
        help="With 'any', one selected class must reach the minimum; with 'all', every selected class must.",
    )
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--profile", default="trainval")
    parser.add_argument("--model", choices=("full", "slim"), default="full")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--score-threshold", type=float, default=0.40)
    parser.add_argument(
        "--required-detection-accuracy",
        type=float,
        default=0.90,
        help="Save a sample only if matched GT objects / total GT objects reaches this value.",
    )
    parser.add_argument(
        "--min-ground-truth-objects",
        type=int,
        default=7,
        help="Save a sample only if it contains at least this many GT objects. Default 7 means more than six.",
    )
    parser.add_argument(
        "--match-distance",
        type=float,
        default=2.0,
        help="BEV center-distance threshold, in meters, used to count a GT object as found.",
    )
    parser.add_argument(
        "--max-search-samples",
        type=int,
        default=0,
        help="Maximum random candidate samples to inspect before giving up. 0 scans the available split.",
    )
    parser.add_argument(
        "--decode-heat",
        choices=("raw", "precalib", "final"),
        default="raw",
        help="Default 'raw' matches the final validation log: decode=raw@0.4.",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--dataset-percent", type=float, default=100.0)
    parser.add_argument("--subset-mode", choices=("first", "random"), default="first")
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epoch-label", type=int, default=105)
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument(
        "--style",
        choices=("thesis_light",),
        default="thesis_light",
        help="Only clean white-background dissertation figures are generated.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the dataset and choose samples, but do not load the model.",
    )
    return parser.parse_args()


def _prepare_import_environment(args: argparse.Namespace) -> None:
    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    os.chdir(str(PROJECT_DIR))

    if str(args.profile).strip():
        import run_train_module

        profiles = getattr(run_train_module, "PROFILES", {})
        if args.profile not in profiles:
            raise ValueError(f"Unknown profile: {args.profile}. Available: {sorted(profiles)}")
        for key, value in dict(profiles[args.profile]).items():
            os.environ[str(key)] = str(value)
        print(f"[QUAL-VIZ] Profile applied: {args.profile}")

    _set_env("NUSCENES_DATAROOT", args.data_root)
    _set_env("NUSCENES_VERSION", args.version)
    _set_env("TRAIN_STAGE", "all")
    _set_env("BATCH_SIZE", 1)
    _set_env("NUM_WORKERS", int(args.num_workers))
    _set_env("USE_CBGS", 0)
    _set_env("USE_GRADIENT_CHECKPOINTING", 0)
    _set_env("AMP", int(bool(args.amp)))
    _set_env("SCORE_THRESHOLD", float(args.score_threshold))
    _set_env("VIZ_SCORE_THRESHOLD", float(args.score_threshold))
    _set_env("VAL_SCORE_THRESHOLD", float(args.score_threshold))
    _set_env("VAL_DECODE_HEAT", args.decode_heat)
    _set_env("CARMA_MODEL", args.model)
    _set_env("DATASET_SUBSET_MODE", args.subset_mode)
    _set_env("DATASET_SUBSET_SEED", int(args.subset_seed))

    if args.split == "val":
        _set_env("VAL_MAX_SAMPLES", int(args.max_samples))
        _set_env("VAL_DATASET_PERCENT", float(args.dataset_percent))
    else:
        _set_env("TRAIN_MAX_SAMPLES", int(args.max_samples))
        _set_env("TRAIN_DATASET_PERCENT", float(args.dataset_percent))


def _choose_device(device_name: str, cfg, torch_module):
    name = str(device_name).strip().lower()
    if name == "auto":
        cfg_device = str(getattr(cfg.train, "device", "cuda")).strip().lower()
        if torch_module.cuda.is_available() and cfg_device == "cuda":
            return torch_module.device("cuda")
        return torch_module.device("cpu")
    if name == "cuda":
        if not torch_module.cuda.is_available():
            raise RuntimeError("DEVICE=cuda, but CUDA is not available.")
        return torch_module.device("cuda")
    return torch_module.device("cpu")


def _load_checkpoint_compatible(model, checkpoint_path: str, device, strict: bool = False) -> Dict[str, Any]:
    import torch

    path = Path(str(checkpoint_path)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location=device)

    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        raise RuntimeError("Invalid checkpoint: cannot find model/state_dict weights.")

    if any(str(key).startswith("module.") for key in state.keys()):
        state = {
            (str(key)[7:] if str(key).startswith("module.") else str(key)): value
            for key, value in state.items()
        }

    model_state = model.state_dict()
    compatible = {}
    skipped = []
    for key, value in state.items():
        if key in model_state and tuple(model_state[key].shape) == tuple(value.shape):
            compatible[key] = value
        else:
            skipped.append(str(key))

    if strict and skipped:
        raise RuntimeError(f"Strict loading failed. Incompatible tensors: {len(skipped)}")

    model_state.update(compatible)
    model.load_state_dict(model_state, strict=True)

    print(f"[QUAL-VIZ] Checkpoint loaded: {path}")
    print(f"[QUAL-VIZ] compatible tensors={len(compatible)} | skipped={len(skipped)}")
    if skipped:
        print("[QUAL-VIZ] First skipped tensors:")
        for key in skipped[:20]:
            print(f"  - {key}")
    if isinstance(ckpt, dict):
        print(f"[QUAL-VIZ] checkpoint epoch={ckpt.get('epoch', '?')} best_map={ckpt.get('best_map', '?')}")
        return ckpt
    return {"model": state}


def _select_heat(aux_preds: Any, pred_heat: Any, source: str) -> Any:
    if not isinstance(aux_preds, dict):
        return pred_heat
    source = str(source).strip().lower()
    if source == "raw":
        return aux_preds.get("pred_heat_head_raw", aux_preds.get("pred_heat_raw", pred_heat))
    if source == "precalib":
        return aux_preds.get("pred_heat_before_calib", aux_preds.get("pred_heat_raw", pred_heat))
    return aux_preds.get("pred_heat_final", pred_heat)


def _heat_selection_model(base_model, decode_heat: str):
    import torch

    class HeatSelectionModel(torch.nn.Module):
        def __init__(self, wrapped, source: str):
            super().__init__()
            self.wrapped = wrapped
            self.source = source

        def forward(self, imgs, cam2ego, intrinsics, radar, return_aux: bool = False):
            try:
                out = self.wrapped(imgs, cam2ego, intrinsics, radar, return_aux=True)
                if isinstance(out, (tuple, list)) and len(out) == 3:
                    pred_heat, pred_reg, aux_preds = out
                else:
                    pred_heat, pred_reg = out
                    aux_preds = {}
            except TypeError:
                pred_heat, pred_reg = self.wrapped(imgs, cam2ego, intrinsics, radar)
                aux_preds = {}

            heat_for_decode = _select_heat(aux_preds, pred_heat, self.source)
            if return_aux:
                return heat_for_decode, pred_reg, aux_preds
            return heat_for_decode, pred_reg

    return HeatSelectionModel(base_model, decode_heat)


def _parse_explicit_sample_indices(sample_arg: str) -> Optional[List[int]]:
    text = str(sample_arg).strip().lower()
    if text == "random":
        return None
    indices = []
    for chunk in text.replace(";", ",").split(","):
        chunk = chunk.strip()
        if chunk:
            indices.append(int(chunk))
    if not indices:
        raise ValueError("--sample must be 'random' or at least one integer index.")
    return indices


def _annotation_count(dataset, index: int) -> int:
    samples = getattr(dataset, "samples", None)
    if not samples:
        return 0
    sample = samples[int(index) % len(samples)]
    anns = sample.get("anns", [])
    return len(anns) if isinstance(anns, Iterable) else 0


_SEARCH_CLASS_PREFIXES = {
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


def _parse_target_classes(raw: str) -> List[str]:
    aliases = {
        "pedestrians": "pedestrian",
        "bicycles": "bicycle",
        "motorcycles": "motorcycle",
        "trafficcone": "traffic_cone",
        "trafficcones": "traffic_cone",
    }
    classes = []
    for chunk in str(raw).replace(";", ",").split(","):
        name = chunk.strip().lower().replace(" ", "_")
        if not name:
            continue
        name = aliases.get(name, name)
        if name not in classes:
            classes.append(name)
    return classes


def _annotation_class_counts(dataset, index: int) -> Dict[str, int]:
    samples = getattr(dataset, "samples", None)
    nusc = getattr(dataset, "nusc", None)
    if not samples or nusc is None:
        return {}

    sample = samples[int(index) % len(samples)]
    counts: Dict[str, int] = {}
    for ann_token in sample.get("anns", []):
        try:
            category_name = str(nusc.get("sample_annotation", ann_token).get("category_name", "")).lower()
        except Exception:
            continue
        for prefix, class_name in _SEARCH_CLASS_PREFIXES.items():
            if category_name.startswith(prefix):
                counts[class_name] = counts.get(class_name, 0) + 1
                break
    return counts


def _matches_class_filter(dataset, index: int, args: argparse.Namespace) -> bool:
    target_classes = _parse_target_classes(args.target_classes)
    minimum = max(0, int(args.min_class_objects))
    if not target_classes or minimum <= 0:
        return True

    counts = _annotation_class_counts(dataset, index)
    values = [counts.get(class_name, 0) for class_name in target_classes]
    if args.class_filter_mode == "all":
        return all(value >= minimum for value in values)
    return any(value >= minimum for value in values)


def _choose_sample_indices(dataset, args: argparse.Namespace) -> List[int]:
    n = len(dataset)
    if n <= 0:
        raise RuntimeError("Dataset is empty.")

    explicit = _parse_explicit_sample_indices(args.sample)
    if explicit is not None:
        return [int(idx) % n for idx in explicit]

    count = max(1, int(args.num_samples))
    seed = int(args.seed) if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    population = list(range(n))
    rng.shuffle(population)

    min_annotations = max(0, int(args.min_annotations))
    selected = []
    for idx in population:
        if min_annotations and _annotation_count(dataset, idx) < min_annotations:
            continue
        selected.append(int(idx))
        if len(selected) >= count:
            break

    if len(selected) < count:
        for idx in population:
            if int(idx) not in selected:
                selected.append(int(idx))
            if len(selected) >= count:
                break

    print(f"[QUAL-VIZ] Random seed used: {seed}")
    return selected[:count]


def _candidate_sample_indices(dataset, args: argparse.Namespace) -> List[int]:
    n = len(dataset)
    if n <= 0:
        raise RuntimeError("Dataset is empty.")

    seed = int(args.seed) if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    explicit = _parse_explicit_sample_indices(args.sample)
    if explicit is not None:
        population = [int(idx) % n for idx in explicit]
    else:
        population = list(range(n))
        rng.shuffle(population)

    min_annotations = max(0, int(args.min_annotations))
    candidates = []
    for idx in population:
        if min_annotations and _annotation_count(dataset, idx) < min_annotations:
            continue
        if not _matches_class_filter(dataset, idx, args):
            continue
        candidates.append(int(idx))

    if not candidates:
        if _parse_target_classes(args.target_classes) and int(args.min_class_objects) > 0:
            print(
                "[QUAL-VIZ] No samples match the requested class-count filter: "
                f"classes={_parse_target_classes(args.target_classes)} "
                f"minimum={int(args.min_class_objects)} "
                f"mode={args.class_filter_mode}"
            )
            return []
        candidates = population

    max_search = max(0, int(args.max_search_samples))
    if max_search:
        candidates = candidates[:max_search]

    print(f"[QUAL-VIZ] Random seed used: {seed}")
    return candidates


def _sample_metadata(dataset, sample_index: int) -> Dict[str, Any]:
    samples = getattr(dataset, "samples", None)
    if not samples:
        return {"sample_index": int(sample_index)}
    sample = samples[int(sample_index) % len(samples)]
    return {
        "sample_index": int(sample_index),
        "sample_token": sample.get("token", ""),
        "scene_token": sample.get("scene_token", ""),
        "timestamp": sample.get("timestamp", None),
        "annotation_count": len(sample.get("anns", [])),
        "class_counts": _annotation_class_counts(dataset, sample_index),
    }


def _pil_resample_filter(image_module):
    resampling = getattr(image_module, "Resampling", None)
    if resampling is not None:
        return resampling.LANCZOS
    return image_module.LANCZOS


def _make_overview_light(bev_path: Path, camera_path: Path, out_path: Path) -> Optional[str]:
    if not bev_path.is_file() or not camera_path.is_file():
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        print(f"[WARN] PIL unavailable, cannot build light overview: {exc}")
        return None

    bev_src = Image.open(bev_path).convert("RGB")
    camera_src = Image.open(camera_path).convert("RGB")
    target_w = 2400
    resample = _pil_resample_filter(Image)

    def resize_to_width(img):
        scale = target_w / max(1, img.width)
        new_h = max(1, int(round(img.height * scale)))
        return img.resize((target_w, new_h), resample)

    bev_img = resize_to_width(bev_src)
    camera_img = resize_to_width(camera_src)
    gap = 32
    margin = 42
    title_h = 76
    canvas_w = target_w + 2 * margin
    canvas_h = title_h + camera_img.height + gap + bev_img.height + margin * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except Exception:
        font = ImageFont.load_default()
    draw.text((margin, 24), "CARMA qualitative inference: camera projections and BEV result", fill=(15, 23, 42), font=font)
    y = margin + title_h
    canvas.paste(camera_img, (margin, y))
    y += camera_img.height + gap
    canvas.paste(bev_img, (margin, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=95)
    return str(out_path)


def _run_inference_for_thesis_light(viz_model, dataset, sample_idx: int, device, amp_enabled: bool):
    import torch

    from visualize import decode_predictions, gt_boxes_from_targets

    was_training = viz_model.training
    viz_model.eval()

    sample = dataset[int(sample_idx)]
    imgs = sample["imgs"].unsqueeze(0).to(device, non_blocking=True)
    cam2ego = sample["cam2ego"].unsqueeze(0).to(device, non_blocking=True)
    intrinsics = sample["intrinsics"].unsqueeze(0).to(device, non_blocking=True)
    radar = sample["radar"].unsqueeze(0).to(device, non_blocking=True)

    aux_preds = {}
    with torch.inference_mode():
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            try:
                out = viz_model(imgs, cam2ego, intrinsics, radar, return_aux=True)
                if isinstance(out, (tuple, list)) and len(out) == 3:
                    pred_heat_b, pred_reg_b, aux_preds = out
                else:
                    pred_heat_b, pred_reg_b = out
                    aux_preds = {}
            except TypeError:
                pred_heat_b, pred_reg_b = viz_model(imgs, cam2ego, intrinsics, radar)
                aux_preds = {}

    if was_training:
        viz_model.train()

    pred_heat = pred_heat_b[0]
    pred_reg = pred_reg_b[0]
    detections = decode_predictions(pred_heat, pred_reg)
    gt_boxes = gt_boxes_from_targets(sample["heatmaps"], sample["reg_targets"], sample["reg_masks"])
    return sample, detections, gt_boxes, pred_heat, aux_preds


def _box_class_key(box: Dict[str, Any]) -> str:
    if "class_idx" in box:
        return f"idx:{int(box['class_idx'])}"
    return str(box.get("class", box.get("class_name", box.get("name", "")))).strip().lower()


def _box_center_distance_xy(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    dx = float(a["center"][0]) - float(b["center"][0])
    dy = float(a["center"][1]) - float(b["center"][1])
    return (dx * dx + dy * dy) ** 0.5


def _sample_detection_accuracy(
    detections: List[Dict[str, Any]],
    gt_boxes: List[Dict[str, Any]],
    match_distance: float,
) -> Dict[str, Any]:
    gt_by_class: Dict[str, List[Dict[str, Any]]] = {}
    det_by_class: Dict[str, List[Dict[str, Any]]] = {}

    for gt in gt_boxes:
        gt_by_class.setdefault(_box_class_key(gt), []).append(gt)
    for det in detections:
        det_by_class.setdefault(_box_class_key(det), []).append(det)

    found = 0
    dist_errors: List[float] = []
    for cls_key, gts in gt_by_class.items():
        dets = sorted(det_by_class.get(cls_key, []), key=lambda d: -float(d.get("score", 0.0)))
        used_gt = set()
        for det in dets:
            best_i = -1
            best_d = 1e9
            for i, gt in enumerate(gts):
                if i in used_gt:
                    continue
                dist = _box_center_distance_xy(det, gt)
                if dist < best_d:
                    best_d = dist
                    best_i = i
            if best_i >= 0 and best_d <= float(match_distance):
                found += 1
                dist_errors.append(float(best_d))
                used_gt.add(best_i)

    total_gt = len(gt_boxes)
    accuracy = found / max(1, total_gt)
    return {
        "found": int(found),
        "total_gt": int(total_gt),
        "predicted": int(len(detections)),
        "missed": int(max(0, total_gt - found)),
        "accuracy": float(accuracy),
        "mean_center_error": float(sum(dist_errors) / len(dist_errors)) if dist_errors else None,
    }


def _draw_thesis_light_bev(
    sample,
    detections: List[Dict],
    gt_boxes: List[Dict],
    pred_heat,
    out_path: Path,
    epoch: int,
    sample_idx: int,
) -> str:
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    import numpy as np

    from config import cfg
    from visualize import _draw_box_bev, _to_numpy, _valid_radar_points

    pr = cfg.data.point_cloud_range
    pred_color = "#2563eb"
    gt_color = "#059669"
    ego_color = "#dc2626"
    text_color = "#0f172a"
    muted_color = "#475569"

    radar_pts = _valid_radar_points(sample)
    max_radar = int(getattr(cfg.train, "viz_radar_max_points", 1200))
    if len(radar_pts) > max_radar:
        idx = np.linspace(0, len(radar_pts) - 1, max_radar).astype(np.int64)
        radar_pts = radar_pts[idx]
    radar_dist = np.linalg.norm(radar_pts[:, :3], axis=1) if len(radar_pts) else np.zeros((0,))

    pred_conf = pred_heat.detach().float().sigmoid().max(dim=0).values.cpu().numpy()
    gt_conf = _to_numpy(sample["heatmaps"]).max(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.8), facecolor="white")
    panels = [
        (axes[0], pred_conf, "Prediction", True),
        (axes[1], gt_conf, "Ground truth", False),
    ]
    for ax, overlay, title, draw_predictions in panels:
        ax.set_facecolor("#fbfdff")
        ax.imshow(
            overlay.T,
            extent=[pr[0], pr[3], pr[1], pr[4]],
            origin="lower",
            cmap="Blues",
            alpha=0.52,
            vmin=0.0,
            vmax=1.0,
            interpolation="bilinear",
        )

        if len(radar_pts):
            ax.scatter(
                radar_pts[:, 0],
                radar_pts[:, 1],
                c=radar_dist,
                s=7,
                cmap="viridis",
                alpha=0.62,
                linewidths=0,
                vmin=0,
                vmax=max(1.0, min(80.0, float(radar_dist.max()))),
            )

        for gt in gt_boxes:
            _draw_box_bev(ax, gt, color=gt_color, linestyle="--", linewidth=1.15, alpha=0.82)

        if draw_predictions:
            for det_i, det in enumerate(detections[:100]):
                _draw_box_bev(ax, det, color=pred_color, linestyle="-", linewidth=1.35, alpha=0.95)
                if det_i < 24:
                    cx, cy, _ = det["center"]
                    ax.text(
                        cx,
                        cy,
                        f"{str(det.get('class', 'obj'))[:3]} {float(det.get('score', 0.0)):.2f}",
                        color="#1e3a8a",
                        fontsize=5.5,
                        ha="center",
                        va="center",
                        bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.2),
                    )

        ax.scatter([0], [0], marker=">", s=58, c=ego_color, edgecolors="white", linewidths=0.7, zorder=8)
        ax.annotate("ego", xy=(0, 0), xytext=(3.0, 1.2), fontsize=8, color=ego_color)
        ax.set_xlim(pr[0], pr[3])
        ax.set_ylim(pr[1], pr[4])
        ax.set_aspect("equal")
        ax.grid(color="#d8dee9", alpha=0.72, linewidth=0.48)
        ax.set_xlabel("x ego [m]", color=muted_color, fontsize=9)
        ax.set_ylabel("y ego [m]", color=muted_color, fontsize=9)
        ax.tick_params(colors=muted_color, labelsize=8)
        ax.set_title(title, color=text_color, fontsize=11, pad=8)
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")
            spine.set_linewidth(0.8)

    handles = [
        mlines.Line2D([], [], color=pred_color, linewidth=2.0, label="prediction"),
        mlines.Line2D([], [], color=gt_color, linewidth=2.0, linestyle="--", label="ground truth"),
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor="#64748b", markersize=5, label="radar"),
        mlines.Line2D([], [], marker=">", color="none", markerfacecolor=ego_color, markersize=7, label="ego"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        f"Epoch {epoch:03d} sample {sample_idx:04d}: BEV detection result",
        color=text_color,
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.07, 0.97, 0.94])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _draw_thesis_light_camera_grid(
    sample,
    detections: List[Dict],
    gt_boxes: List[Dict],
    out_path: Path,
    epoch: int,
    sample_idx: int,
    nusc=None,
    nusc_sample: Optional[Dict] = None,
) -> str:
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    import numpy as np

    from config import cfg
    from visualize import (
        CAM_LABELS,
        _denorm_img,
        _draw_box_2d,
        _gt_camera_items_from_nuscenes,
        _project_box_to_cam,
        _project_ego_points_to_cam,
        _to_numpy,
        _valid_radar_points,
    )

    pred_color = "#2563eb"
    gt_color = "#22c55e"
    radar_color = "#f97316"
    text_color = "#0f172a"

    imgs = sample["imgs"]
    intrinsics = _to_numpy(sample["intrinsics"])
    cam2ego = _to_numpy(sample["cam2ego"])
    radar_pts = _valid_radar_points(sample)
    max_radar = int(getattr(cfg.train, "viz_radar_max_points", 1200))
    if len(radar_pts) > max_radar:
        idx = np.linspace(0, len(radar_pts) - 1, max_radar).astype(np.int64)
        radar_pts = radar_pts[idx]

    fig, axes = plt.subplots(2, 3, figsize=(15.8, 4.9), facecolor="white")
    axes = axes.flatten()
    for ax in axes:
        ax.set_facecolor("white")
        ax.axis("off")

    cams = min(6, len(imgs), len(CAM_LABELS))
    for cam_idx in range(cams):
        ax = axes[cam_idx]
        img = _denorm_img(imgs[cam_idx])
        h_img, w_img = img.shape[:2]
        K = intrinsics[cam_idx]
        E = cam2ego[cam_idx]
        gt_cam_items = _gt_camera_items_from_nuscenes(nusc, nusc_sample, cam_idx, h_img, w_img)

        ax.imshow(img)

        if len(radar_pts):
            uv, _depth, valid_z = _project_ego_points_to_cam(radar_pts[:, :3], K, E)
            in_img = (
                valid_z
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < w_img)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < h_img)
            )
            if in_img.any():
                ax.scatter(
                    uv[in_img, 0],
                    uv[in_img, 1],
                    s=5,
                    color=radar_color,
                    alpha=0.62,
                    linewidths=0,
                )

        if gt_cam_items is not None:
            for corners, _cls_name in gt_cam_items:
                _draw_box_2d(ax, corners, color=gt_color, linewidth=1.05, linestyle="--", alpha=0.88)
        else:
            for gt in gt_boxes:
                corners = _project_box_to_cam(gt, K, E, h_img, w_img)
                if corners is not None:
                    _draw_box_2d(ax, corners, color=gt_color, linewidth=1.05, linestyle="--", alpha=0.88)

        for det in detections[:100]:
            corners = _project_box_to_cam(det, K, E, h_img, w_img)
            if corners is not None:
                _draw_box_2d(ax, corners, color=pred_color, linewidth=1.2, linestyle="-", alpha=0.94)

        ax.text(
            0.02,
            0.94,
            CAM_LABELS[cam_idx].replace("_", " "),
            transform=ax.transAxes,
            color=text_color,
            fontsize=8.5,
            weight="bold",
            ha="left",
            va="top",
            bbox=dict(facecolor="white", alpha=0.76, edgecolor="none", pad=2.0),
        )
        ax.set_xlim(0, w_img)
        ax.set_ylim(h_img, 0)
        ax.axis("off")

    handles = [
        mlines.Line2D([], [], color=pred_color, linewidth=2.0, label="prediction"),
        mlines.Line2D([], [], color=gt_color, linewidth=2.0, linestyle="--", label="ground truth"),
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor=radar_color, markersize=5, label="radar"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(
        f"Epoch {epoch:03d} sample {sample_idx:04d}: projected detections in camera views",
        color=text_color,
        fontsize=13,
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.10, 1.0, 0.94], h_pad=0.08, w_pad=0.22)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _make_thesis_light_pack(
    viz_model,
    dataset,
    device,
    amp_enabled: bool,
    output_dir: Path,
    sample_idx: int,
    epoch: int,
    required_detection_accuracy: float,
    min_ground_truth_objects: int,
    match_distance: float,
) -> Dict[str, Any]:
    sample, detections, gt_boxes, pred_heat, _aux_preds = _run_inference_for_thesis_light(
        viz_model=viz_model,
        dataset=dataset,
        sample_idx=int(sample_idx),
        device=device,
        amp_enabled=amp_enabled,
    )

    match_stats = _sample_detection_accuracy(
        detections=detections,
        gt_boxes=gt_boxes,
        match_distance=float(match_distance),
    )
    min_gt_objects = max(0, int(min_ground_truth_objects))
    required_accuracy = float(required_detection_accuracy)
    qualifies = (
        int(match_stats["total_gt"]) >= min_gt_objects
        and float(match_stats["accuracy"]) >= required_accuracy
    )
    result = {
        "saved": [],
        "sample_idx": int(sample_idx),
        "total_detections": len(detections),
        "match_stats": match_stats,
        "qualifies": qualifies,
    }

    if not qualifies:
        print(
            "[QUAL-VIZ] skip "
            f"sample={int(sample_idx):04d} "
            f"found={match_stats['found']}/{match_stats['total_gt']} "
            f"accuracy={float(match_stats['accuracy']):.3f} "
            f"predictions={len(detections)} "
            f"(need accuracy>={required_accuracy:.2f}, gt>={min_gt_objects}, dist<={float(match_distance):.1f}m)"
        )
        return result

    output_dir.mkdir(parents=True, exist_ok=True)
    samples_list = getattr(dataset, "samples", None)
    nusc_sample = samples_list[int(sample_idx)] if samples_list is not None else None
    nusc = getattr(dataset, "nusc", None)

    sample_prefix = f"sample_{int(sample_idx):04d}"
    saved = []
    bev_path = output_dir / f"{sample_prefix}_01_bev_clean_light.png"
    cameras_path = output_dir / f"{sample_prefix}_02_camera_grid_light.png"

    saved.append(_draw_thesis_light_bev(
        sample=sample,
        detections=detections,
        gt_boxes=gt_boxes,
        pred_heat=pred_heat,
        out_path=bev_path,
        epoch=int(epoch),
        sample_idx=int(sample_idx),
    ))
    saved.append(_draw_thesis_light_camera_grid(
        sample=sample,
        detections=detections,
        gt_boxes=gt_boxes,
        out_path=cameras_path,
        epoch=int(epoch),
        sample_idx=int(sample_idx),
        nusc=nusc,
        nusc_sample=nusc_sample,
    ))

    overview = _make_overview_light(
        bev_path,
        cameras_path,
        output_dir / f"{sample_prefix}_00_overview_light.png",
    )
    if overview:
        saved.insert(0, overview)

    result["saved"] = saved
    print(
        "[QUAL-VIZ] saved "
        f"sample={int(sample_idx):04d} "
        f"found={match_stats['found']}/{match_stats['total_gt']} "
        f"accuracy={float(match_stats['accuracy']):.3f} "
        f"predictions={len(detections)}"
    )
    return result


def _resolve_output_dir(raw_output_dir: str) -> Path:
    if str(raw_output_dir).strip():
        return Path(raw_output_dir).expanduser().resolve()
    return DEFAULT_OUTPUT_ROOT.resolve()


def main() -> int:
    args = _parse_args()
    _prepare_import_environment(args)

    import torch

    from config import cfg
    if args.model == "slim":
        from model_fusion_slim import CARMADetSlim as CARMADet
    else:
        from model_fusion import CARMADet
    from processing import NuScenesDataset
    cfg.data.data_root = str(Path(args.data_root).expanduser())
    cfg.data.version = str(args.version)
    cfg.data.num_workers = int(args.num_workers)
    cfg.train.batch_size = 1
    cfg.train.viz_num_samples = 1
    cfg.train.viz_sample_mode = "fixed"
    cfg.train.viz_score_threshold = float(args.score_threshold)
    cfg.train.val_decode_heat_source = str(args.decode_heat)
    cfg.head.score_threshold = float(args.score_threshold)

    if args.split == "val":
        cfg.train.val_max_samples = int(args.max_samples)
        cfg.train.val_dataset_percent = float(args.dataset_percent)
    else:
        cfg.train.train_max_samples = int(args.max_samples)
        cfg.train.train_dataset_percent = float(args.dataset_percent)

    output_dir = _resolve_output_dir(args.output_dir)
    cfg.train.viz_dir = str(output_dir)

    print("=" * 100)
    print("[QUAL-VIZ] CARMA random sample visualization")
    print(f"checkpoint      = {Path(args.checkpoint).expanduser()}")
    print(f"data_root       = {cfg.data.data_root}")
    print(f"version         = {cfg.data.version}")
    print(f"split           = {args.split}")
    print(f"model           = {args.model}")
    print(f"decode_heat     = {args.decode_heat}")
    print(f"score_threshold = {args.score_threshold}")
    print(f"required_acc    = {args.required_detection_accuracy}")
    print(f"min_gt_objects  = {args.min_ground_truth_objects}")
    print(f"target_classes  = {_parse_target_classes(args.target_classes) or 'disabled'}")
    print(f"min_class_objs  = {args.min_class_objects} ({args.class_filter_mode})")
    print(f"match_distance  = {args.match_distance} m")
    print(f"max_search      = {args.max_search_samples or 'all'}")
    print(f"output_dir      = {output_dir}")
    print("=" * 100)

    dataset = NuScenesDataset(args.split)
    selected_indices = _candidate_sample_indices(dataset, args)
    target_saves = len(selected_indices) if _parse_explicit_sample_indices(args.sample) is not None else max(1, int(args.num_samples))
    print(f"[QUAL-VIZ] Dataset samples: {len(dataset)}")
    print(f"[QUAL-VIZ] Candidate sample count: {len(selected_indices)}")
    print(f"[QUAL-VIZ] Target saved qualifying samples: {target_saves}")
    print(f"[QUAL-VIZ] First candidate indices: {selected_indices[:30]}")
    for idx in selected_indices[:30]:
        print(f"[QUAL-VIZ] Sample meta: {_sample_metadata(dataset, idx)}")

    if args.dry_run:
        print("[QUAL-VIZ] Dry run complete. No files were written.")
        return 0

    if not selected_indices:
        print("[QUAL-VIZ] Nothing to process because no sample matched the requested filter.")
        return 0

    device = _choose_device(args.device, cfg, torch)
    amp_enabled = bool(args.amp) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = CARMADet().to(device)
    _load_checkpoint_compatible(model, args.checkpoint, device, strict=bool(args.strict_load))
    model.eval()
    viz_model = _heat_selection_model(model, args.decode_heat).to(device)
    viz_model.eval()

    thesis_light_all: List[str] = []
    inspected = 0
    saved_samples = 0
    for sample_idx in selected_indices:
        inspected += 1
        pack_result = _make_thesis_light_pack(
            viz_model=viz_model,
            dataset=dataset,
            device=device,
            amp_enabled=amp_enabled,
            output_dir=output_dir,
            sample_idx=int(sample_idx),
            epoch=int(args.epoch_label),
            required_detection_accuracy=float(args.required_detection_accuracy),
            min_ground_truth_objects=int(args.min_ground_truth_objects),
            match_distance=float(args.match_distance),
        )
        saved_files = list(pack_result.get("saved", []))
        if saved_files:
            saved_samples += 1
            thesis_light_all.extend(saved_files)
        if saved_samples >= target_saves:
            break

    print(f"[QUAL-VIZ] Inspected samples: {inspected}")
    print(f"[QUAL-VIZ] Saved qualifying samples: {saved_samples}")
    print(f"[QUAL-VIZ] Saved images: {len(thesis_light_all)}")
    if thesis_light_all:
        print(f"[QUAL-VIZ] Thesis light files: {len(thesis_light_all)}")
        for path in thesis_light_all:
            print(f"  {path}")
    else:
        print(
            "[QUAL-VIZ] No qualifying inference found. "
            "Try increasing --max-search-samples, lowering --required-detection-accuracy, "
            "or lowering --min-ground-truth-objects."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
