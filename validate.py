

from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict

import torch


PROJECT_DIR = Path(__file__).resolve().parent

VAL_DECODE_HEAT = "raw"
VAL_SCORE_THRESHOLDS = "0.05,0.10,0.15,0.20,0.30,0.40,0.50"
SCORE_THRESHOLD = None
PROFILE = "trainval"

CHECKPOINT = str(PROJECT_DIR / "checkpoints" / "CARMA_map0.4922.pth")
CHECKPOINT_DIR = str(PROJECT_DIR / "checkpoints")

DATA_ROOT = str(PROJECT_DIR / "data" / "nuscenes" / "v1.0-trainval")
VERSION = "v1.0-trainval"
SPLIT = "val"

MAX_SAMPLES = 0
MAX_BATCHES = 0
DATASET_PERCENT = 100
SUBSET_MODE = "first"
SUBSET_SEED = 42

BATCH_SIZE = 1
NUM_WORKERS = 2
DEVICE = "auto"
AMP = True
USE_NUSCENES_CLASS_RANGE = True



OUTPUT_DIR = ""
RESULT_NAME = "validate"

PRINT_PER_CLASS = True
STRICT_LOAD = False


SAVE_VISUALIZATIONS = True
VIZ_SAMPLES = 1


# -----------------------------------------------------------------------------
# Name: _parse_cli_args
# Type: Function
# Description: Optional command-line overrides for the constants above. Without arguments the
#              script behaves exactly as before (it uses the constants).
# -----------------------------------------------------------------------------
def _parse_cli_args(argv=None) -> None:
    import argparse
    global CHECKPOINT, PROFILE, DATA_ROOT, VERSION, SPLIT, MAX_SAMPLES, DATASET_PERCENT
    global SUBSET_MODE, SUBSET_SEED, NUM_WORKERS, OUTPUT_DIR, RESULT_NAME, SAVE_VISUALIZATIONS, VAL_DECODE_HEAT

    p = argparse.ArgumentParser(description="Validare CARMA / profesor pe un checkpoint")
    p.add_argument("--checkpoint", default=CHECKPOINT, help="fișierul .pth evaluat")
    p.add_argument("--profile", default=PROFILE,
                   help="profilul din run_train_module.py: trainval (CARMA) sau teacher_clr (profesorul cu LiDAR)")
    p.add_argument("--data-root", default=os.environ.get("CARMA_TRAINVAL_ROOT", DATA_ROOT))
    p.add_argument("--version", default=os.environ.get("CARMA_TRAINVAL_VERSION", VERSION))
    p.add_argument("--split", default=SPLIT, choices=["val", "train"])
    p.add_argument("--max-samples", type=int, default=MAX_SAMPLES, help="0 = tot split-ul")
    p.add_argument("--dataset-percent", type=float, default=DATASET_PERCENT)
    p.add_argument("--subset-mode", default=SUBSET_MODE, choices=["first", "random"],
                   help="random + același seed și același --max-samples = aceleași sample-uri ca la antrenare")
    p.add_argument("--seed", type=int, default=SUBSET_SEED)
    p.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    p.add_argument("--decode-heat", default=VAL_DECODE_HEAT)
    p.add_argument("--out", default=OUTPUT_DIR, help="folderul cu rezultate (implicit: lângă checkpoint)")
    p.add_argument("--name", default=RESULT_NAME, help="prefixul fișierelor de rezultate")
    p.add_argument("--no-viz", action="store_true", help="fără imagini la final")
    a = p.parse_args(argv)

    CHECKPOINT, PROFILE, DATA_ROOT, VERSION, SPLIT = a.checkpoint, a.profile, a.data_root, a.version, a.split
    MAX_SAMPLES, DATASET_PERCENT, SUBSET_MODE, SUBSET_SEED = a.max_samples, a.dataset_percent, a.subset_mode, a.seed
    NUM_WORKERS, VAL_DECODE_HEAT, OUTPUT_DIR, RESULT_NAME = a.num_workers, a.decode_heat, a.out, a.name
    if a.no_viz:
        SAVE_VISUALIZATIONS = False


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
# Name: _apply_profile_to_env
# Type: Function
# Description: Applies a validation profile to the environment before importing config-dependent modules.
# -----------------------------------------------------------------------------
def _apply_profile_to_env() -> None:
    if not str(PROFILE).strip():
        return

    import run_train_module

    profiles = getattr(run_train_module, "PROFILES", {})
    if PROFILE not in profiles:
        raise ValueError(f"Unknown PROFILE: {PROFILE}. Available: {sorted(profiles.keys())}")

    for k, v in dict(profiles[PROFILE]).items():
        os.environ[str(k)] = str(v)

    print(f"[VALIDATE] PROFILE applied: {PROFILE}")


# -----------------------------------------------------------------------------
# Name: _apply_config_to_env_before_imports
# Type: Function
# Description: Pushes validation script settings into environment variables before model imports.
# -----------------------------------------------------------------------------
def _apply_config_to_env_before_imports() -> None:


    _apply_profile_to_env()

    _set_env("NUSCENES_DATAROOT", DATA_ROOT)
    _set_env("NUSCENES_VERSION", VERSION)
    _set_env("CHECKPOINT_DIR", CHECKPOINT_DIR)

    if str(SPLIT).lower() == "val":
        _set_env("VAL_MAX_SAMPLES", MAX_SAMPLES)
        _set_env("VAL_DATASET_PERCENT", DATASET_PERCENT)
    else:
        _set_env("TRAIN_MAX_SAMPLES", MAX_SAMPLES)
        _set_env("TRAIN_DATASET_PERCENT", DATASET_PERCENT)

    _set_env("VAL_MAX_BATCHES", MAX_BATCHES)
    _set_env("BATCH_SIZE", BATCH_SIZE)
    _set_env("NUM_WORKERS", NUM_WORKERS)
    _set_env("DATASET_SUBSET_MODE", SUBSET_MODE)
    _set_env("DATASET_SUBSET_SEED", SUBSET_SEED)
    _set_env("AMP", int(bool(AMP)))
    _set_env("VAL_USE_NUSCENES_CLASS_RANGE", int(bool(USE_NUSCENES_CLASS_RANGE)))

    if SCORE_THRESHOLD is not None:
        _set_env("SCORE_THRESHOLD", SCORE_THRESHOLD)
        _set_env("VIZ_SCORE_THRESHOLD", SCORE_THRESHOLD)

    if str(VAL_SCORE_THRESHOLDS).strip():
        _set_env("VAL_SCORE_THRESHOLDS", VAL_SCORE_THRESHOLDS)

    if str(VAL_DECODE_HEAT).strip():
        _set_env("VAL_DECODE_HEAT", VAL_DECODE_HEAT)


# -----------------------------------------------------------------------------
# Name: _parse_float_list
# Type: Function
# Description: Parses threshold lists used by validation sweeps.
# -----------------------------------------------------------------------------
def _parse_float_list(text: str) -> list[float]:
    out = []
    for x in str(text).replace(";", ",").replace("|", ",").split(","):
        x = x.strip()
        if x:
            out.append(float(x))
    return out


# -----------------------------------------------------------------------------
# Name: _json_safe
# Type: Function
# Description: Converts tensors and NumPy values into JSON-serializable Python objects.
# -----------------------------------------------------------------------------
def _json_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            return x.detach().cpu().item()
        return x.detach().cpu().tolist()

    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except Exception:
        pass

    return x


# -----------------------------------------------------------------------------
# Name: _find_checkpoint
# Type: Function
# Description: Selects the explicit checkpoint or falls back to the latest finite checkpoint.
# -----------------------------------------------------------------------------
def _find_checkpoint() -> str:
    if str(CHECKPOINT).strip():
        path = str(Path(CHECKPOINT))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CHECKPOINT does not exist: {path}")
        return path

    from utility import _latest_finite_checkpoint

    latest = _latest_finite_checkpoint(str(CHECKPOINT_DIR))
    if not latest:
        raise FileNotFoundError("CHECKPOINT is empty and no finite checkpoint was found in CHECKPOINT_DIR.")
    return latest


# -----------------------------------------------------------------------------
# Name: _load_model_weights
# Type: Function
# Description: Loads compatible checkpoint weights into the validation model and reports skipped tensors.
# -----------------------------------------------------------------------------
def _load_model_weights(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    from utility import _first_nonfinite_in_state_dict

    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)

    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        raise RuntimeError("Invalid checkpoint: cannot find the weight dictionary.")


    if any(str(k).startswith("module.") for k in state.keys()):
        state = {(str(k)[7:] if str(k).startswith("module.") else str(k)): v for k, v in state.items()}

    bad = _first_nonfinite_in_state_dict(state)
    if bad:
        print("[FATAL] Checkpoint cu NaN/Inf:")
        for item in bad:
            print("  -", item)
        raise RuntimeError("Checkpoint is corrupted with NaN/Inf values.")

    model_state = model.state_dict()
    compatible = {}
    skipped = []

    for k, v in state.items():
        if k in model_state and tuple(model_state[k].shape) == tuple(v.shape):
            compatible[k] = v
        else:
            skipped.append(k)

    if STRICT_LOAD and skipped:
        raise RuntimeError(f"STRICT_LOAD=True and {len(skipped)} tensors are incompatible.")

    model_state.update(compatible)
    model.load_state_dict(model_state, strict=True)

    print(f"[VALIDATE] Checkpoint loaded: {checkpoint_path}")
    print(f"[VALIDATE] compatible tensors={len(compatible)} | skipped={len(skipped)}")
    if skipped:
        print("[VALIDATE] First skipped tensors:")
        for name in skipped[:30]:
            print("  -", name)
        if len(skipped) > 30:
            print(f"  ... and {len(skipped) - 30} more")

    return ckpt if isinstance(ckpt, dict) else {"model": state}


# -----------------------------------------------------------------------------
# Name: _summary_to_text
# Type: Function
# Description: Formats validation summary dictionaries into readable text output.
# -----------------------------------------------------------------------------
def _summary_to_text(epoch_display: int, stats: Dict[str, Any]) -> str:
    from utility import _print_validation_summary

    buf = io.StringIO()
    with redirect_stdout(buf):
        _print_validation_summary(epoch_display, stats)
    return buf.getvalue()


# -----------------------------------------------------------------------------
# Name: _write_per_class_csv
# Type: Function
# Description: Writes per-class validation metrics to a CSV file for later analysis.
# -----------------------------------------------------------------------------
def _write_per_class_csv(path: Path, stats: Dict[str, Any]) -> None:
    per_class = stats.get("per_class", {}) or {}

    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "AP", "precision", "recall", "F1", "mean_dist_error", "GT", "Pred", "TP", "FP", "FN"])

        for cls_name, s in per_class.items():
            wr.writerow([
                cls_name,
                s.get("ap", 0.0),
                s.get("precision", 0.0),
                s.get("recall", 0.0),
                s.get("f1", 0.0),
                s.get("mean_dist_error", 0.0),
                s.get("gt", 0),
                s.get("pred", 0),
                s.get("tp", 0),
                s.get("fp", 0),
                s.get("fn", 0),
            ])


# -----------------------------------------------------------------------------
# Name: _save_outputs
# Type: Function
# Description: Saves validation summaries, JSON metrics, CSV metrics, and optional visualizations.
# -----------------------------------------------------------------------------
def _save_outputs(out_dir: Path, result_name: str, stats: Dict[str, Any], summary: str, meta: Dict[str, Any]) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    name = str(result_name or "validate").strip() or "validate"
    paths = {
        "summary": out_dir / f"{name}_summary.txt",
        "stats": out_dir / f"{name}_stats.json",
        "per_class": out_dir / f"{name}_per_class.csv",
        "meta": out_dir / f"{name}_meta.json",
    }

    paths["summary"].write_text(summary, encoding="utf-8")
    paths["stats"].write_text(json.dumps(_json_safe(stats), indent=2, ensure_ascii=False), encoding="utf-8")
    paths["meta"].write_text(json.dumps(_json_safe(meta), indent=2, ensure_ascii=False), encoding="utf-8")
    _write_per_class_csv(paths["per_class"], stats)

    return paths


# -----------------------------------------------------------------------------
# Name: main
# Type: Function
# Description: Runs the script entry point for standalone validation runner and result exporter.
# -----------------------------------------------------------------------------
def main() -> int:
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    _parse_cli_args()
    _apply_config_to_env_before_imports()

    from config import cfg
    if os.environ.get("CARMA_MODEL", "full").strip().lower() == "slim":
        from model_fusion_slim import CARMADetSlim as CARMADet
    elif os.environ.get("CARMA_MODEL", "full").strip().lower() == "teacher":
        from model_lidar import CARMATeacher as CARMADet
    else:
        from model_fusion import CARMADet
    from processing import build_dataloader, NuScenesDataset
    from utility import validate

    split = str(SPLIT).strip().lower()
    if split not in {"val", "train"}:
        raise ValueError("SPLIT must be 'val' or 'train'.")


    cfg.data.data_root = str(DATA_ROOT)
    cfg.data.version = str(VERSION)
    cfg.train.batch_size = int(BATCH_SIZE)
    cfg.data.num_workers = int(NUM_WORKERS)
    cfg.train.val_max_batches = int(MAX_BATCHES)
    cfg.train.dataset_subset_mode = str(SUBSET_MODE)
    cfg.train.dataset_subset_seed = int(SUBSET_SEED)
    cfg.train.val_print_per_class = bool(PRINT_PER_CLASS)

    if split == "val":
        cfg.train.val_max_samples = int(MAX_SAMPLES)
        cfg.train.val_dataset_percent = float(DATASET_PERCENT)
    else:
        cfg.train.train_max_samples = int(MAX_SAMPLES)
        cfg.train.train_dataset_percent = float(DATASET_PERCENT)

    if str(VAL_SCORE_THRESHOLDS).strip():
        cfg.train.val_score_thresholds = _parse_float_list(VAL_SCORE_THRESHOLDS)

    if str(VAL_DECODE_HEAT).strip():
        cfg.train.val_decode_heat_source = str(VAL_DECODE_HEAT).strip().lower()

    if SCORE_THRESHOLD is not None:
        cfg.head.score_threshold = float(SCORE_THRESHOLD)
        cfg.train.val_score_threshold = float(SCORE_THRESHOLD)
        cfg.train.viz_score_threshold = float(SCORE_THRESHOLD)

    device_name = str(DEVICE).strip().lower()
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() and str(cfg.train.device).lower() == "cuda" else "cpu")
    elif device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("DEVICE='cuda', but CUDA is not available.")
        device = torch.device("cuda")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError("DEVICE must be: auto, cuda or cpu.")

    amp_enabled = bool(AMP) and device.type == "cuda"

    checkpoint_path = _find_checkpoint()
    ckpt_parent = Path(checkpoint_path).resolve().parent
    output_dir = Path(OUTPUT_DIR).resolve() if str(OUTPUT_DIR).strip() else (ckpt_parent / "validate_results")

    print("=" * 100)
    print("[VALIDATE ONLY]")
    print(f"checkpoint     = {checkpoint_path}")
    print(f"data_root      = {cfg.data.data_root}")
    print(f"version        = {cfg.data.version}")
    print(f"profile        = {PROFILE} | model={os.environ.get('CARMA_MODEL', 'full')}")
    print(f"split          = {split} | subset={SUBSET_MODE} seed={SUBSET_SEED}")
    print(f"max_samples    = {MAX_SAMPLES}")
    print(f"max_batches    = {MAX_BATCHES}")
    print(f"batch_size     = {BATCH_SIZE}")
    print(f"num_workers    = {NUM_WORKERS}")
    print(f"device         = {device}")
    print(f"amp            = {amp_enabled}")
    print(f"nuScenes range = {bool(getattr(cfg.train, 'val_use_nuscenes_class_range', True))}")
    print(f"decode_heat    = {getattr(cfg.train, 'val_decode_heat_source', '')}")
    print(f"thresholds     = {getattr(cfg.train, 'val_score_thresholds', '')}")
    print(f"output_dir     = {output_dir}")
    print(f"result_name    = {RESULT_NAME}")
    print("=" * 100)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = CARMADet().to(device)
    ckpt = _load_model_weights(model, checkpoint_path, device)
    model.eval()

    ckpt_epoch = int(ckpt.get("epoch", -1)) if isinstance(ckpt, dict) else -1
    epoch_display = ckpt_epoch + 1 if ckpt_epoch >= 0 else 0

    print(f"[VALIDATE] Building dataloader split='{split}'...")
    loader = build_dataloader(split, eval_mode=True)
    print(f"[VALIDATE] Loader batches: {len(loader)}")

    t0 = time.time()
    stats = validate(
        model,
        loader,
        device,
        amp_enabled=amp_enabled,
        label="Validate",
        max_batches_override=int(MAX_BATCHES),
    )
    elapsed = time.time() - t0

    summary = _summary_to_text(epoch_display, stats)
    summary = summary + f"\n[VALIDATE] Total time: {elapsed / 60.0:.2f} min\n"
    print(summary, end="")

    meta = {
        "checkpoint": checkpoint_path,
        "checkpoint_epoch_stored": ckpt_epoch,
        "epoch_display": epoch_display,
        "profile": PROFILE,
        "data_root": cfg.data.data_root,
        "version": cfg.data.version,
        "split": split,
        "max_samples": MAX_SAMPLES,
        "max_batches": MAX_BATCHES,
        "dataset_percent": DATASET_PERCENT,
        "subset_mode": SUBSET_MODE,
        "subset_seed": SUBSET_SEED,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "device": str(device),
        "amp": amp_enabled,
        "nuscenes_class_range_filter": bool(getattr(cfg.train, "val_use_nuscenes_class_range", True)),
        "nuscenes_class_ranges_m": stats.get("nuscenes_class_ranges_m", None),
        "output_dir": str(output_dir),
        "result_name": RESULT_NAME,
        "elapsed_seconds": elapsed,
        "mAP": stats.get("mAP", None),
        "mAP_by_distance": stats.get("mAP_by_distance", None),
        "best_threshold_f1": stats.get("best_threshold_f1", None),
        "best_threshold_score": stats.get("best_threshold", None),
    }

    saved = _save_outputs(output_dir, RESULT_NAME, stats, summary, meta)

    print("[VALIDATE] Results saved:")
    for key, path in saved.items():
        print(f"  {key}: {path}")

    if SAVE_VISUALIZATIONS:
        print("[VALIDATE] Saving visualizations...")
        from visualize import save_epoch_visualizations

        cfg.train.viz_num_samples = int(max(1, VIZ_SAMPLES))
        cfg.train.viz_sample_mode = "sequential"
        cfg.train.viz_dir = str(output_dir / f"{RESULT_NAME}_viz")

        viz_dataset = NuScenesDataset(split)
        paths = save_epoch_visualizations(
            model=model,
            viz_dataset=viz_dataset,
            device=device,
            epoch=max(1, epoch_display),
            amp_enabled=amp_enabled,
            sample_idx=None,
        )
        print(f"[VALIDATE] Visualizations saved: {len(paths)}")
        for p in paths:
            print(f"  {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
