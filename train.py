import os
import time
import contextlib

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler

from config import cfg
if os.environ.get("CARMA_MODEL", "full").strip().lower() == "slim":
    from model_fusion_slim import CARMADetSlim as CARMADet
elif os.environ.get("CARMA_MODEL", "full").strip().lower() == "teacher":
    from model_lidar import CARMATeacher as CARMADet
else:
    from model_fusion import CARMADet
from processing import build_dataloader, NuScenesDataset
from lidar_input import lidar_kwargs
from visualize import save_epoch_visualizations
from utility import (
    focal_loss, reg_loss, quality_loss, candidate_verifier_loss, focal_loss_for_classes, validate,
    _print_validation_summary,
    _tensor_is_finite, _first_nonfinite_in_state_dict,
    _model_has_nonfinite, _batch_has_nonfinite, _losses_are_finite,
    _latest_finite_checkpoint, _save_training_checkpoint, _fmt_eta,
)
from lidar_aux import (
    compute_lidar_aux_loss,
    compute_lidar_focus_loss,
    compute_camera_2d_aux_loss, compute_camera_2d_box_loss, compute_camera_2d_mask_loss,
    compute_camera_2d_mask_metrics, compute_depth_aux_loss, compute_depth_aux_metrics,
)


# -----------------------------------------------------------------------------
# Name: _ddp_active
# Type: Function
# Description: Checks whether PyTorch distributed training is initialized.
# -----------------------------------------------------------------------------
def _ddp_active() -> bool:
    return dist.is_available() and dist.is_initialized()


# -----------------------------------------------------------------------------
# Name: _is_main_process
# Type: Function
# Description: Checks whether the current process should print logs and write checkpoints.
# -----------------------------------------------------------------------------
def _is_main_process() -> bool:
    return (not _ddp_active()) or dist.get_rank() == 0


# -----------------------------------------------------------------------------
# Name: _rank
# Type: Function
# Description: Returns the current distributed rank for training coordination.
# -----------------------------------------------------------------------------
def _rank() -> int:
    return dist.get_rank() if _ddp_active() else 0


# -----------------------------------------------------------------------------
# Name: _world_size
# Type: Function
# Description: Returns the number of distributed processes participating in training.
# -----------------------------------------------------------------------------
def _world_size() -> int:
    return dist.get_world_size() if _ddp_active() else 1


# -----------------------------------------------------------------------------
# Name: _unwrap_model
# Type: Function
# Description: Returns the underlying model when it is wrapped by DataParallel or DDP.
# -----------------------------------------------------------------------------
def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


# -----------------------------------------------------------------------------
# Name: _setup_ddp_device
# Type: Function
# Description: Initializes the CUDA device and DDP process group when launched with torchrun.
# -----------------------------------------------------------------------------
def _setup_ddp_device():

    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size_env <= 1:
        if cfg.train.device == "cuda" and not torch.cuda.is_available():
            print("CUDA is not available; running on CPU and disabling AMP.")
            return torch.device("cpu"), False, 0, 1
        return torch.device(cfg.train.device), False, 0, 1

    if not torch.cuda.is_available():
        raise RuntimeError("DDP was requested through torchrun, but CUDA is not available.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)

    if rank == 0:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
        print(
            f"[DDP] Active | world_size={world_size} | local_rank={local_rank} | "
            f"cuda_devices={torch.cuda.device_count()} | CUDA_VISIBLE_DEVICES={visible}"
        )
    return device, True, rank, world_size


# -----------------------------------------------------------------------------
# Name: _ddp_any_true
# Type: Function
# Description: Synchronizes a boolean condition so all ranks know if any rank triggered it.
# -----------------------------------------------------------------------------
def _ddp_any_true(flag: bool, device: torch.device) -> bool:

    local = 1 if bool(flag) else 0
    if not _ddp_active():
        return bool(local)
    t = torch.tensor([local], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(int(t.item()))


# -----------------------------------------------------------------------------
# Name: _ddp_broadcast_bool
# Type: Function
# Description: Broadcasts a boolean decision from one rank to every distributed process.
# -----------------------------------------------------------------------------
def _ddp_broadcast_bool(flag: bool, device: torch.device, src: int = 0) -> bool:
    if not _ddp_active():
        return bool(flag)
    t = torch.tensor([1 if bool(flag) else 0], device=device, dtype=torch.int32)
    dist.broadcast(t, src=src)
    return bool(int(t.item()))


# -----------------------------------------------------------------------------
# Name: _cleanup_ddp
# Type: Function
# Description: Destroys the distributed process group cleanly at the end of training.
# -----------------------------------------------------------------------------
def _cleanup_ddp():
    if _ddp_active():
        try:
            dist.barrier()
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# Name: _as_stage_name
# Type: Function
# Description: Reads the configured training stage name from cfg.train.
# -----------------------------------------------------------------------------
def _as_stage_name() -> str:
    return str(getattr(cfg.train, 'train_stage', 'all')).strip().lower()


# -----------------------------------------------------------------------------
# Name: _canonical_stage_name
# Type: Function
# Description: Normalizes stage aliases into the canonical names used by the stage controller.
# -----------------------------------------------------------------------------
def _canonical_stage_name(stage: str) -> str:
    aliases = {
        'camera_2d': 'camera2d',
        'cam2d': 'camera2d',
        'camera': 'camera_bev',
        'cam_bev': 'camera_bev',
        'radar_only': 'radar',
        'fusion_head': 'fusion',

        'head': 'main_head',
        'centerpoint': 'main_head',
        'centerpoint_head': 'main_head',
        'mainhead': 'main_head',
        'final_head': 'main_head',
        'all_heads': 'heads',
        'aux_heads': 'heads',
        'radar_enc': 'radar_encoder',
        'radarencoder': 'radar_encoder',
        'gate': 'camf_gate',
        'camf_gates': 'camf_gate',
        'fusion_gate': 'camf_gate',
        'candidate_verifier': 'verifier',
        'ped_verifier': 'verifier',
        'verifier_head': 'verifier',
    }
    return aliases.get(str(stage).strip().lower(), str(stage).strip().lower())


# -----------------------------------------------------------------------------
# Name: _get_module_by_path
# Type: Function
# Description: Resolves a dotted module or parameter path inside the CARMA model.
# -----------------------------------------------------------------------------
def _get_module_by_path(root: nn.Module, path: str):
    cur = root
    for part in path.split('.'):
        if not part:
            continue
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


# -----------------------------------------------------------------------------
# Name: _set_requires_grad
# Type: Function
# Description: Enables or disables gradients for a module or parameter and returns the affected size.
# -----------------------------------------------------------------------------
def _set_requires_grad(module, enabled: bool):
    if module is None:
        return 0


    if isinstance(module, torch.nn.Parameter):
        module.requires_grad = bool(enabled)
        return module.numel()
    if hasattr(module, 'parameters'):
        n = 0
        for p in module.parameters():
            p.requires_grad = bool(enabled)
            n += p.numel()
        return n
    if hasattr(module, 'requires_grad'):
        module.requires_grad = bool(enabled)
        return int(module.numel()) if hasattr(module, 'numel') else 0
    return 0


# -----------------------------------------------------------------------------
# Name: _freeze_all
# Type: Function
# Description: Disables gradients for the entire model before selectively unfreezing a stage.
# -----------------------------------------------------------------------------
def _freeze_all(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False


# -----------------------------------------------------------------------------
# Name: _split_freeze_modules
# Type: Function
# Description: Parses user-provided freeze-module aliases from environment configuration.
# -----------------------------------------------------------------------------
def _split_freeze_modules(raw) -> list:


    raw = str(raw or "").strip()
    if not raw:
        return []
    for sep in [";", "|", "\n", "\t"]:
        raw = raw.replace(sep, ",")
    parts = []
    for chunk in raw.split(','):
        chunk = chunk.strip()
        if not chunk:
            continue

        parts.extend([x.strip() for x in chunk.split() if x.strip()])
    return parts


# -----------------------------------------------------------------------------
# Name: _freeze_alias_to_paths
# Type: Function
# Description: Maps friendly freeze aliases to concrete model module paths.
# -----------------------------------------------------------------------------
def _freeze_alias_to_paths(name: str) -> list:


    key = str(name).strip().lower().replace('-', '_')

    camera_backbone = [
        'camera_encoder.stem', 'camera_encoder.layer1', 'camera_encoder.layer2',
        'camera_encoder.layer3', 'camera_encoder.layer4',
    ]
    camera2d = camera_backbone + [
        'camera_encoder.fpn',
        'camera_encoder.semantic_head',
    ]
    camera_semantic_bridge = [
        'camera_encoder.semantic_embed',
        'camera_encoder.semantic_bev_encoder',
        'camera_encoder.semantic_bev_fuse',
    ]
    heads = [
        'bev_neck', 'bev_transformer', 'camera_guided_fusion', 'head',
        'camera_bev_transformer', 'camera_bev_head', 'small_object_head',
        'lidar_aux_head',
        'camera_lidar_focus_head', 'camera_ray_head',
    ]

    aliases = {

        'camera2d': camera2d,
        'camera_2d': camera2d,
        'cam2d': camera2d,
        'camera2d_aux': camera2d,
        'camera_2d_aux': camera2d,
        'camera_backbone': camera_backbone,
        'backbone': camera_backbone,
        'resnet': camera_backbone,
        'fpn': ['camera_encoder.fpn'],
        'semantic_head': ['camera_encoder.semantic_head'],
        'cam2d_head': ['camera_encoder.semantic_head'],
        'camera_semantic_head': ['camera_encoder.semantic_head'],
        'semantic_bridge': camera_semantic_bridge,
        'camera_semantic_bridge': camera_semantic_bridge,


        'depth': ['camera_encoder.depth_net'],
        'depth_net': ['camera_encoder.depth_net'],
        'camera_encoder': ['camera_encoder'],
        'camera': ['camera_encoder'],
        'camera_bev': ['camera_encoder', 'camera_bev_transformer', 'camera_bev_head'],
        'camera_bev_backbone': ['camera_encoder.camera_bev_backbone'],
        'cam_bev_backbone': ['camera_encoder.camera_bev_backbone'],
        'camera_bev_head': ['camera_bev_head'],
        'camera_bev_transformer': ['camera_bev_transformer'],
        'cam_bev_transformer': ['camera_bev_transformer'],


        'radar': ['radar_encoder'],
        'radar_encoder': ['radar_encoder'],
        'camf': ['camf'],
        'fusion': ['camf', 'bev_neck', 'bev_transformer', 'camera_guided_fusion'],
        'camera_guided_fusion': ['camera_guided_fusion'],
        'camera_prior': ['camera_guided_fusion'],
        'cam_prior': ['camera_guided_fusion'],
        'camf_gate': ['camf.modality_gate', 'camf.camera_alpha', 'camf.radar_alpha'],
        'fusion_gate': ['camf.modality_gate', 'camf.camera_alpha', 'camf.radar_alpha'],
        'bev_neck': ['bev_neck'],
        'bev_transformer': ['bev_transformer'],
        'head': ['head'],
        'main_head': ['bev_neck', 'bev_transformer', 'camera_guided_fusion', 'head'],
        'verifier': ['head.candidate_verifier'],
        'heads': heads,
        'all_heads': heads,
        'small_object_head': ['small_object_head'],
        'small_rescue': ['small_object_head'],
        'lidar_aux_head': ['lidar_aux_head'],
        'camera_lidar_focus_head': ['camera_lidar_focus_head'],
    }
    return aliases.get(key, [str(name).strip()])


# -----------------------------------------------------------------------------
# Name: _resolve_freeze_module_paths
# Type: Function
# Description: Validates and deduplicates requested freeze paths before applying them.
# -----------------------------------------------------------------------------
def _resolve_freeze_module_paths(model: nn.Module, warn_missing: bool = True) -> list:

    requested = _split_freeze_modules(getattr(cfg.train, 'freeze_modules', ''))
    if not requested:
        return []

    strict = bool(getattr(cfg.train, 'freeze_modules_strict', False))
    named_params = dict(model.named_parameters())
    resolved = []
    missing = []

    for item in requested:
        item_paths = _freeze_alias_to_paths(item)
        item_found = False
        for path in item_paths:
            if not path:
                continue
            obj = _get_module_by_path(model, path)
            if obj is None and path in named_params:
                obj = named_params[path]
            if obj is None:
                continue
            resolved.append(path)
            item_found = True
        if not item_found:
            missing.append(item)


    unique = []
    seen = set()
    for path in resolved:
        if path not in seen:
            unique.append(path)
            seen.add(path)

    if missing and warn_missing:
        msg = f"[WARN] CARMA_FREEZE_MODULES: modules/aliases not found: {', '.join(missing)}"
        if strict:
            raise ValueError(msg)
        print(msg)

    return unique


# -----------------------------------------------------------------------------
# Name: _apply_extra_frozen_modules
# Type: Function
# Description: Freezes additional modules on top of the selected training stage.
# -----------------------------------------------------------------------------
def _apply_extra_frozen_modules(model: nn.Module) -> list:


    paths = _resolve_freeze_module_paths(model, warn_missing=True)
    if not paths:
        return []

    named_params = dict(model.named_parameters())
    frozen = []
    for path in paths:
        obj = _get_module_by_path(model, path)
        if obj is None and path in named_params:
            obj = named_params[path]
        n = _set_requires_grad(obj, False)
        if n > 0:
            frozen.append(path)
            if bool(getattr(cfg.train, 'freeze_modules_eval', True)) and isinstance(obj, nn.Module):
                obj.eval()

    return frozen


# -----------------------------------------------------------------------------
# Name: _apply_train_stage
# Type: Function
# Description: Selects which CARMA modules are trainable for staged fine-tuning.
# -----------------------------------------------------------------------------
def _apply_train_stage(model: nn.Module):


    stage = _canonical_stage_name(_as_stage_name())
    stage_modules = {
        'all': None,
        'camera2d': [
            'camera_encoder.stem', 'camera_encoder.layer1', 'camera_encoder.layer2',
            'camera_encoder.layer3', 'camera_encoder.layer4', 'camera_encoder.fpn',
            'camera_encoder.semantic_head',
        ],
        'depth': [
            'camera_encoder.stem', 'camera_encoder.layer1', 'camera_encoder.layer2',
            'camera_encoder.layer3', 'camera_encoder.layer4', 'camera_encoder.fpn',
            'camera_encoder.depth_net',
        ],
        'camera_bev': ['camera_encoder', 'camera_bev_transformer', 'camera_bev_head'],
        'radar': ['radar_encoder', 'camf', 'bev_neck', 'bev_transformer', 'camera_guided_fusion', 'head'],
        'fusion': ['camf', 'bev_neck', 'bev_transformer', 'camera_guided_fusion', 'head'],


        'main_head': ['bev_neck', 'bev_transformer', 'camera_guided_fusion', 'head'],
        'radar_encoder': ['radar_encoder'],
        'lidar': ['radar_encoder.lidar_encoder', 'radar_encoder.range_fusion'],
        'lidar_fusion': ['radar_encoder.lidar_encoder', 'radar_encoder.range_fusion', 'camf',
                         'bev_neck', 'bev_transformer', 'camera_guided_fusion', 'head'],
        'camf_gate': ['camf.modality_gate', 'camf.camera_alpha', 'camf.radar_alpha'],
        'heads': [
            'bev_neck', 'bev_transformer', 'camera_guided_fusion', 'head',
        'camera_bev_transformer', 'camera_bev_head', 'small_object_head',
            'lidar_aux_head', 'camera_lidar_focus_head',
        ],
    }
    if stage not in stage_modules:
        valid = ', '.join(sorted(stage_modules.keys()))
        raise ValueError(f"Unknown TRAIN_STAGE: {stage}. Valid options: {valid}")

    if stage == 'all':
        _set_requires_grad(model, True)
        return stage, ['model.*']

    _freeze_all(model)
    enabled_paths = []
    for path in stage_modules[stage]:
        module = _get_module_by_path(model, path)
        if module is not None:
            _set_requires_grad(module, True)
            enabled_paths.append(path)
    return stage, enabled_paths


# -----------------------------------------------------------------------------
# Name: _keep_frozen_top_modules_eval
# Type: Function
# Description: Keeps frozen BatchNorm and Dropout layers in eval mode during training.
# -----------------------------------------------------------------------------
def _keep_frozen_top_modules_eval(model: nn.Module):


    if bool(getattr(cfg.train, 'train_stage_freeze_eval', True)):
        for module in model.modules():

            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.Dropout, nn.Dropout2d)):
                params = list(module.parameters(recurse=False))
                if params and not any(p.requires_grad for p in params):
                    module.eval()

    if bool(getattr(cfg.train, 'freeze_modules_eval', True)):
        for path in _resolve_freeze_module_paths(model, warn_missing=False):
            obj = _get_module_by_path(model, path)
            if isinstance(obj, nn.Module):
                obj.eval()

# -----------------------------------------------------------------------------
# Name: _loss_weights_for_stage
# Type: Function
# Description: Returns the active loss weights for the current training stage.
# -----------------------------------------------------------------------------
def _loss_weights_for_stage() -> dict:
    defaults = {
        'hm': float(getattr(cfg.train, 'main_heatmap_loss_weight', 1.0)),
        'reg': float(getattr(cfg.train, 'main_reg_loss_weight', 1.0)),
        'lidar': float(getattr(cfg.train, 'lidar_aux_weight', 0.2)),
        'cam_focus': float(getattr(cfg.train, 'camera_lidar_focus_weight', 0.15)),
        'cam2d': float(getattr(cfg.train, 'camera_2d_aux_weight', 0.06)),
        'cam2d_box': float(getattr(cfg.train, 'camera_2d_box_weight', 0.015)),
        'cam2d_mask': float(getattr(cfg.train, 'camera_2d_mask_weight', 0.05)),
        'depth': float(getattr(cfg.train, 'depth_aux_weight', 1.0)),
        'cam_bev': float(getattr(cfg.train, 'camera_bev_det_weight', 0.35)),
        'quality': float(getattr(cfg.train, 'quality_loss_weight', 0.15)),
        'verifier': float(getattr(cfg.train, 'candidate_verifier_loss_weight', 0.08)),
        'small': float(getattr(cfg.train, 'small_object_rescue_loss_weight', 0.25)),
    }
    if not bool(getattr(cfg.train, 'train_stage_auto_loss_weights', True)):
        return defaults

    stage = _canonical_stage_name(_as_stage_name())
    zero = {k: 0.0 for k in defaults}
    if stage == 'all':
        return defaults
    if stage == 'camera2d':
        zero['cam2d'] = defaults['cam2d']
        zero['cam2d_box'] = defaults.get('cam2d_box', 0.0)
        zero['cam2d_mask'] = defaults.get('cam2d_mask', 0.0)
        return zero
    if stage == 'depth':
        zero['depth'] = defaults['depth']
        return zero
    if stage == 'camera_bev':
        zero['cam_bev'] = defaults['cam_bev']

        zero['cam2d'] = min(defaults['cam2d'], 0.03)
        zero['cam2d_box'] = min(defaults.get('cam2d_box', 0.0), 0.015)
        zero['cam2d_mask'] = min(defaults.get('cam2d_mask', 0.0), 0.03)
        zero['depth'] = min(defaults['depth'], 0.25)


        zero['cam_focus'] = min(defaults.get('cam_focus', 0.0), 0.06)
        return zero
    if stage == 'verifier':
        zero['verifier'] = defaults['verifier']
        return zero
    if stage == 'radar':
        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        return zero
    if stage == 'fusion':
        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        zero['quality'] = defaults['quality']
        zero['verifier'] = defaults.get('verifier', 0.0)
        return zero
    if stage == 'main_head':

        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        zero['quality'] = defaults['quality']
        zero['verifier'] = defaults.get('verifier', 0.0)
        return zero
    if stage == 'radar_encoder':
        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        return zero
    if stage == 'lidar':
        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        return zero
    if stage == 'lidar_fusion':
        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        zero['quality'] = defaults['quality']
        zero['verifier'] = defaults.get('verifier', 0.0)
        return zero
    if stage == 'camf_gate':

        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        zero['quality'] = defaults['quality']
        return zero
    if stage == 'heads':
        zero['hm'] = defaults['hm']
        zero['reg'] = defaults['reg']
        zero['cam_bev'] = defaults['cam_bev']
        zero['quality'] = defaults['quality']
        zero['small'] = defaults['small']

        return zero
    return defaults


# -----------------------------------------------------------------------------
# Name: _env_bool_local
# Type: Function
# Description: Reads a local boolean flag used by the training script.
# -----------------------------------------------------------------------------
def _env_bool_local(name: str, default: bool) -> bool:
    val = os.environ.get(name, str(int(default))).strip().lower()
    return val not in {"0", "false", "no", "off", ""}


# -----------------------------------------------------------------------------
# Name: _hotkey_stop_enabled
# Type: Function
# Description: Checks whether keyboard or file-based stop controls are active.
# -----------------------------------------------------------------------------
def _hotkey_stop_enabled() -> bool:

    return _env_bool_local("CARMA_ENABLE_SHIFT_S_STOP", True)


# -----------------------------------------------------------------------------
# Name: _stop_reason_forces_validation
# Type: Function
# Description: Determines whether a stop request should run validation before exiting.
# -----------------------------------------------------------------------------
def _stop_reason_forces_validation(reason: str) -> bool:


    reason = str(reason or "")
    reason_lower = reason.lower()
    return (
        ("Shift+Q" in reason)
        or ("stop_validate" in reason_lower)
        or ("validate stop file" in reason_lower)
        or _env_bool_local("CARMA_VALIDATE_ON_SHIFT_S_STOP", False)
        or _env_bool_local("CARMA_VALIDATE_ON_STOP_FILE", False)
    )


# -----------------------------------------------------------------------------
# Name: _maybe_consume_stop_file
# Type: Function
# Description: Reads and removes a stop-control file used by notebooks or remote sessions.
# -----------------------------------------------------------------------------
def _maybe_consume_stop_file(path: str) -> bool:


    path = str(path or "").strip()
    if not path:
        return False
    try:
        if not os.path.exists(path):
            return False
        if _env_bool_local("CARMA_DELETE_STOP_FILE_AFTER_DETECT", True):
            try:
                os.remove(path)
                print(f"[HOTKEY] Stop file consumed and deleted: {path}")
            except Exception as e:
                print(f"[WARN] Stop file detected, but it cannot be deleted ({path}): {e}")
        return True
    except Exception:
        return False


# -----------------------------------------------------------------------------
# Name: _training_stop_requested
# Type: Function
# Description: Checks keyboard and file signals to decide whether training should stop safely.
# -----------------------------------------------------------------------------
def _training_stop_requested():


    if not _hotkey_stop_enabled():
        return False, ""


    stop_validate_file = os.environ.get("CARMA_STOP_VALIDATE_FILE", "STOP_TRAINING_VALIDATE.txt")
    if _maybe_consume_stop_file(stop_validate_file):
        return True, f"STOP_VALIDATE / validation stop file detected: {stop_validate_file}"


    stop_file = os.environ.get("CARMA_STOP_FILE", "STOP_TRAINING.txt")
    if _maybe_consume_stop_file(stop_file):
        return True, f"stop file detected: {stop_file}"


    if os.name == "nt":
        try:
            import msvcrt
            while msvcrt.kbhit():
                ch = msvcrt.getwch()

                if ch in ("\x00", "\xe0"):
                    if msvcrt.kbhit():
                        _ = msvcrt.getwch()
                    continue

                if ch == "S":
                    return True, "Shift+S"
                if ch == "Q":
                    return True, "Shift+Q"
        except Exception:
            return False, ""

    return False, ""


# -----------------------------------------------------------------------------
# Name: _checkpoint_save_mode
# Type: Function
# Description: Chooses whether to save only the latest checkpoint or epoch-specific checkpoints too.
# -----------------------------------------------------------------------------
def _checkpoint_save_mode() -> str:
    return str(getattr(cfg.train, 'checkpoint_save_mode', 'epoch')).strip().lower()


# -----------------------------------------------------------------------------
# Name: _atomic_replace
# Type: Function
# Description: Replaces a file atomically so checkpoint writes are less likely to leave corrupt files.
# -----------------------------------------------------------------------------
def _atomic_replace(src: str, dst: str) -> None:

    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    os.replace(src, dst)


# -----------------------------------------------------------------------------
# Name: _cleanup_old_epoch_checkpoints
# Type: Function
# Description: Deletes older epoch checkpoints while keeping a configured number of recent files.
# -----------------------------------------------------------------------------
def _cleanup_old_epoch_checkpoints(checkpoint_dir: str, keep_last: int) -> None:

    keep_last = int(keep_last)
    if keep_last <= 0:
        return
    try:
        files = [
            os.path.join(checkpoint_dir, name)
            for name in os.listdir(checkpoint_dir)
            if name.startswith('epoch_') and name.endswith('.pth')
        ]
        files.sort()
        for old_path in files[:-keep_last]:
            try:
                os.remove(old_path)
                print(f"[CKPT] Deleted old checkpoint: {old_path}")
            except OSError as e:
                print(f"[WARN] Cannot delete old checkpoint {old_path}: {e}")
    except Exception as e:
        print(f"[WARN] Old-checkpoint cleanup failed: {e}")


# -----------------------------------------------------------------------------
# Name: _save_epoch_checkpoint
# Type: Function
# Description: Saves model, optimizer, scaler, scheduler, and best-mAP state for resuming training.
# -----------------------------------------------------------------------------
def _save_epoch_checkpoint(epoch, model, optimizer, scheduler, scaler, best_map, best_val_stats):


    checkpoint_dir = cfg.train.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    mode = _checkpoint_save_mode()
    rolling_modes = {'last_prelast', 'last-prelast', 'rolling', 'last'}

    if mode in rolling_modes:
        last_name = getattr(cfg.train, 'checkpoint_last_filename', 'checkpoint_last.pth')
        prelast_name = getattr(cfg.train, 'checkpoint_prelast_filename', 'checkpoint_prelast.pth')
        last_path = os.path.join(checkpoint_dir, last_name)
        prelast_path = os.path.join(checkpoint_dir, prelast_name)
        tmp_path = os.path.join(checkpoint_dir, f'.checkpoint_tmp_epoch_{epoch+1:03d}.pth')

        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        if not _save_training_checkpoint(tmp_path, epoch, model, optimizer, scheduler, scaler, best_map, best_val_stats):
            return False

        try:
            if os.path.isfile(last_path):
                _atomic_replace(last_path, prelast_path)
                print(f"[CKPT] checkpoint_prelast updated: {prelast_path}")
            _atomic_replace(tmp_path, last_path)
            print(f"[CKPT] checkpoint_last saved: {last_path}")
            return True
        except Exception as e:
            print(f"[WARN] Cannot rotate checkpoint_last/checkpoint_prelast: {e}")

            fallback_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1:03d}.pth")
            try:
                if os.path.isfile(tmp_path):
                    _atomic_replace(tmp_path, fallback_path)
                    print(f"[CKPT] Fallback saved: {fallback_path}")
                    return True
            except Exception as e2:
                print(f"[WARN] Fallback checkpoint failed: {e2}")
            return False


    path = os.path.join(checkpoint_dir, f"epoch_{epoch+1:03d}.pth")
    if _save_training_checkpoint(path, epoch, model, optimizer, scheduler, scaler, best_map, best_val_stats):
        print(f"Saved {path}")
        _cleanup_old_epoch_checkpoints(checkpoint_dir, int(getattr(cfg.train, 'checkpoint_keep_last', 0)))
        return True
    return False


# -----------------------------------------------------------------------------
# Name: train
# Type: Function
# Description: Runs the full CARMA training loop, including forward passes, losses, validation, and checkpoints.
# -----------------------------------------------------------------------------
def train():
    os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)

    device, use_ddp, rank, world_size = _setup_ddp_device()
    amp_enabled = bool(cfg.train.amp and device.type == "cuda")

    model = CARMADet().to(device)

    train_stage, trainable_paths = _apply_train_stage(model)
    extra_frozen_paths = _apply_extra_frozen_modules(model)
    loss_weights = _loss_weights_for_stage()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError(f"TRAIN_STAGE={train_stage} has no trainable parameters.")

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        "Config model | "
        f"backbone={cfg.camera.backbone} | img={cfg.data.img_size} | "
        f"BEV={cfg.data.bev_h}x{cfg.data.bev_w} | "
        f"radar_sweeps={cfg.data.num_radar_sweeps} | radar_pts={cfg.data.max_radar_points} | "
        f"radar_features={cfg.radar.in_features} | "
        f"params={n_params/1e6:.2f}M trainable={n_trainable/1e6:.2f}M | "
        f"stage={train_stage} | "
        f"CBGS={getattr(cfg.train, 'use_cbgs_sampler', False)} | "
        f"LiDAR_aux_train_only={getattr(cfg.train, 'use_lidar_aux', False)} | "
    )
    print(f"Trainable modules: {', '.join(trainable_paths)}")
    if extra_frozen_paths:
        n_frozen = n_params - n_trainable
        print(f"Frozen modules extra: {', '.join(extra_frozen_paths)}")
        print(f"Frozen params total: {n_frozen/1e6:.2f}M")
    print("Loss weights active: " + ", ".join(f"{k}={v:g}" for k, v in loss_weights.items() if v > 0.0))

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scaler = GradScaler("cuda", enabled=amp_enabled)

    train_loader = build_dataloader('train')

    grad_accum_steps = max(1, int(getattr(cfg.train, 'grad_accum_steps', 1)))
    optim_steps_per_epoch = max(1, (len(train_loader) + grad_accum_steps - 1) // grad_accum_steps)
    print(
        f"Gradient accumulation: steps={grad_accum_steps} | "
        f"local_batch={int(cfg.train.batch_size)} | "
        f"world_size={world_size} | "
        f"effective_batch={int(cfg.train.batch_size) * grad_accum_steps * world_size} | "
        f"optimizer_steps/epoch={optim_steps_per_epoch}"
    )

    val_loader = None
    if _is_main_process() and int(getattr(cfg.train, 'val_interval', 1)) > 0:
        try:
            val_split = 'train' if bool(getattr(cfg.train, 'validate_on_train', False)) else 'val'
            val_loader = build_dataloader(val_split, eval_mode=True)
            print(
                f"Validation active: split={val_split} | "
                f"interval={getattr(cfg.train, 'val_interval', 1)} | batches={len(val_loader)}"
            )
        except Exception as e:
            print(f"[WARN] Cannot initialize val_loader: {e}")
            val_loader = None


    train_eval_loader = None
    if _is_main_process() and int(getattr(cfg.train, 'train_eval_interval', 0)) > 0:
        try:
            train_eval_loader = build_dataloader('train', eval_mode=True)
            print(
                f"TrainEval active: interval={getattr(cfg.train, 'train_eval_interval', 0)} | "
                f"max_batches={getattr(cfg.train, 'train_eval_max_batches', 8)}"
            )
        except Exception as e:
            print(f"[WARN] Cannot initialize train_eval_loader: {e}")
            train_eval_loader = None


    viz_dataset = None
    if _is_main_process() and int(getattr(cfg.train, 'viz_interval', 1)) > 0:
        try:
            viz_split = 'train' if bool(getattr(cfg.train, 'visualize_on_train', False)) else 'val'
            viz_dataset = NuScenesDataset(viz_split)
            default_viz_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'epoch_results')
            viz_dir = getattr(cfg.train, 'viz_dir', default_viz_dir)
            os.makedirs(viz_dir, exist_ok=True)
            print(
                f"Visualization active: split={viz_split} | "
                f"{viz_dir} | "
                f"interval={getattr(cfg.train, 'viz_interval', 1)} | "
                f"mode={getattr(cfg.train, 'viz_sample_mode', 'fixed')} | "
                f"num_samples={getattr(cfg.train, 'viz_num_samples', 1)}"
            )
        except Exception as e:
            print(f"[WARN] Cannot initialize visualization dataset: {e}")
            viz_dataset = None

    total_steps  = optim_steps_per_epoch * cfg.train.epochs

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.train.lr,
        total_steps=total_steps,
        pct_start=cfg.train.pct_start,
    )
    scheduler_state_loaded = False

    best_map = -1.0
    best_val_stats = None

    if not cfg.train.resume:
        _latest_ckpt = _latest_finite_checkpoint(cfg.train.checkpoint_dir)
        if _latest_ckpt:
            cfg.train.resume = _latest_ckpt
            print(f"[INFO] Auto-resuming from last FINITE checkpoint: {cfg.train.resume}")

    start_epoch = 0
    if cfg.train.resume:
        print(f"[RESUME DEBUG] Checkpoint used: {cfg.train.resume}")
        try:


            ckpt = torch.load(cfg.train.resume, map_location=device, weights_only=False)
        except TypeError:

            ckpt = torch.load(cfg.train.resume, map_location=device)
        ckpt_epoch = int(ckpt.get('epoch', -1))


        ckpt_state = ckpt.get('model', ckpt)

        if isinstance(ckpt_state, dict) and any(str(k).startswith('module.') for k in ckpt_state.keys()):
            ckpt_state = {
                (str(k)[7:] if str(k).startswith('module.') else k): v
                for k, v in ckpt_state.items()
            }
        _bad_ckpt_tensors = _first_nonfinite_in_state_dict(ckpt_state)
        if _bad_ckpt_tensors:
            print(f"[FATAL] Loaded checkpoint is corrupted with NaN/Inf: {cfg.train.resume}")
            for item in _bad_ckpt_tensors:
                print(f"  - {item}")
            raise RuntimeError("Checkpoint is corrupted with NaN/Inf weights. Resume from a previous checkpoint or checkpoint_best_map.pth.")

        model_state = model.state_dict()
        compatible = {}
        skipped = []
        reset_prefixes = []
        if bool(getattr(cfg.train, 'reset_camera_2d_aux_on_resume', False)):
            reset_prefixes.extend([
                'camera_encoder.semantic_head',
                'camera_encoder.semantic_embed',
                'camera_encoder.semantic_bev_encoder',
                'camera_encoder.semantic_bev_fuse',
            ])
        if bool(getattr(cfg.train, 'reset_fusion_gate_on_resume', False)):
            reset_prefixes.extend(['camf.modality_gate', 'camf.camera_alpha', 'camf.radar_alpha'])
        if bool(getattr(cfg.train, 'reset_camera_guided_alpha_on_resume', False)):


            reset_prefixes.append('camera_guided_fusion.alpha')

        for k, v in ckpt_state.items():
            if any(k.startswith(prefix) for prefix in reset_prefixes):
                skipped.append(k)
                continue
            if k in model_state and tuple(model_state[k].shape) == tuple(v.shape):
                compatible[k] = v
            else:
                skipped.append(k)
        model_state.update(compatible)
        model.load_state_dict(model_state, strict=True)
        if skipped:
            print(f"Checkpoint partial load: {len(compatible)} tensors loaded, {len(skipped)} skipped")
            if bool(getattr(cfg.train, 'resume_debug_print_skipped', True)):
                print("[RESUME DEBUG] skipped tensors:")
                for name in skipped[:100]:
                    print(f"  - {name}")
                if len(skipped) > 100:
                    print(f"  ... and {len(skipped) - 100} more tensors")
            print("[INFO] Architecture changed; optimizer/scheduler are reset.")
        else:
            print(f"Checkpoint fully loaded: {len(compatible)} tensors")

        # RESUME_LOAD_OPTIMIZER=1 (pus de run_train_module la reluarea ACELEIAȘI rulări): reîncarcă
        # optimizerul/scheduler-ul indiferent de etapă, ca LR-ul să continue de unde a rămas.
        resume_same_run = os.environ.get("RESUME_LOAD_OPTIMIZER", "0").strip().lower() in {"1", "true", "yes", "on"}
        load_optim_state = (
            not skipped
            and (
                (
                    bool(getattr(cfg.train, 'train_stage_load_optimizer_state', False))
                    and train_stage == 'all'
                    and not extra_frozen_paths
                )
                or resume_same_run
            )
        )
        if not skipped:
            if load_optim_state:
                try:
                    optimizer.load_state_dict(ckpt['optimizer'])
                except Exception as e:
                    print(f"[WARN] Cannot load optimizer state: {e}")
                try:
                    scheduler.load_state_dict(ckpt['scheduler'])
                    scheduler_state_loaded = True
                    # dacă între timp s-au schimbat EPOCHS, nr. de GPU-uri sau de sample-uri, pașii rămași
                    # din scheduler nu mai corespund -> îl refacem pentru epocile rămase (altfel OneCycle crapă)
                    _left = int(getattr(scheduler, 'total_steps', 0)) - int(getattr(scheduler, 'last_epoch', 0))
                    _need = optim_steps_per_epoch * max(1, int(cfg.train.epochs) - (ckpt_epoch + 1))
                    if abs(_left - _need) > 2:
                        scheduler_state_loaded = False
                        print(f"[INFO] Scheduler încărcat, dar pașii rămași nu se potrivesc ({_left} vs {_need}); "
                              "îl refac pentru epocile rămase.")
                    else:
                        print(f"[INFO] Optimizer + scheduler reluate: {_left} pași rămași.")
                except Exception as e:
                    print(f"[WARN] Cannot load scheduler state: {e}")
                if 'scaler' in ckpt:
                    try:
                        scaler.load_state_dict(ckpt['scaler'])
                    except Exception as e:
                        print(f"[WARN] Cannot load scaler state: {e}")
            else:
                print("[INFO] Optimizer/scheduler/scaler reset for training stage.")
            start_epoch = ckpt_epoch + 1
        else:


            continue_epoch_on_partial = bool(
                getattr(cfg.train, 'resume_continue_epoch_on_partial', True)
            )
            if continue_epoch_on_partial:
                start_epoch = ckpt_epoch + 1
                print("[INFO] Partial load: continuing epoch numbering from checkpoint.")
            else:
                start_epoch = 0
                print("[INFO] Partial load: resetting epoch numbering to 0.")

        if bool(getattr(cfg.train, 'reset_best_map_on_resume', False)):
            old_best_map = float(ckpt.get('best_map', -1.0))
            best_map = -1.0
            best_val_stats = None
            print(
                f"[INFO] RESET_BEST_MAP_ON_RESUME=1: "
                f"best mAP reset from {old_best_map:.4f} to -1.0000"
            )
        else:
            best_map = float(ckpt.get('best_map', -1.0))
            best_val_stats = ckpt.get('best_val_stats', None)
        print(f"Resumed from epoch {start_epoch} | best mAP={best_map:.4f}")


    if cfg.train.resume and not scheduler_state_loaded:
        remaining_epochs = max(1, int(cfg.train.epochs) - int(start_epoch))
        total_steps = max(1, optim_steps_per_epoch * remaining_epochs)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.train.lr,
            total_steps=total_steps,
            pct_start=cfg.train.pct_start,
        )
        print(f"[INFO] OneCycle scheduler reset for the current stage: remaining_epochs={remaining_epochs}, total_steps={total_steps}")

    if use_ddp:
        model = DDP(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=True,
        )
        if _is_main_process():
            print("[DDP] Model wrapped with DistributedDataParallel(find_unused_parameters=True).")

    training_start_time = time.time()

    if _hotkey_stop_enabled():
        print("[HOTKEY] Press Shift+S in the console for save + controlled stop after the current iteration.")
        print("[HOTKEY] Press Shift+Q in the console for save + validation + controlled stop after the current iteration.")
        print("[HOTKEY] Backup: create STOP_TRAINING.txt for save+stop.")
        print("[HOTKEY] Jupyter: create STOP_TRAINING_VALIDATE.txt for save+validation+stop, similar to Shift+Q.")


    # -----------------------------------------------------------------------------
    # Name: train._compute_all_losses
    # Type: Function
    # Description: Computes main detection losses and all enabled auxiliary losses for one batch.
    # -----------------------------------------------------------------------------
    def _compute_all_losses(model, batch, device, loss_weights, amp_enabled,
                            imgs, cam2ego, intrinsics, radar,
                            heatmaps, reg_targets, reg_masks):

        use_lidar_aux = (
            bool(getattr(cfg.train, 'use_lidar_aux', False))
            and loss_weights.get('lidar', 0.0) > 0.0
            and ('lidar_bev_occ' in batch)
            and (getattr(model, 'lidar_aux_head', None) is not None)
        )
        use_drivable_area = False
        use_camera_lidar_focus = (
            bool(getattr(cfg.train, 'use_camera_lidar_focus_aux', False))
            and loss_weights.get('cam_focus', 0.0) > 0.0
            and ('lidar_focus_occ' in batch)
            and (getattr(model, 'camera_lidar_focus_head', None) is not None)
        )
        use_camera_ray = False
        use_camera_2d = (
            bool(getattr(cfg.train, 'use_camera_2d_aux', False))
            and loss_weights.get('cam2d', 0.0) > 0.0
            and ('camera_2d_heatmaps' in batch)
            and (getattr(model, 'camera_2d_aux_head', None) is not None)
        )
        use_camera_2d_box = (
            bool(getattr(cfg.train, 'use_camera_2d_box_aux', False))
            and loss_weights.get('cam2d_box', 0.0) > 0.0
            and ('camera_2d_box_targets' in batch)
            and ('camera_2d_box_masks' in batch)
            and (getattr(model, 'camera_2d_aux_head', None) is not None)
        )
        use_camera_2d_mask = (
            use_camera_2d
            and bool(getattr(cfg.train, 'use_camera_2d_mask_aux', False))
            and loss_weights.get('cam2d_mask', 0.0) > 0.0
            and ('camera_2d_instance_masks' in batch)
        )
        use_depth_aux = (
            bool(getattr(cfg.train, 'use_depth_aux', False))
            and loss_weights.get('depth', 0.0) > 0.0
            and ('lidar_depth_targets' in batch)
        )
        use_camera_bev_det = (
            bool(getattr(cfg.train, 'use_camera_bev_det_aux', True))
            and loss_weights.get('cam_bev', 0.0) > 0.0
            and (getattr(model, 'camera_bev_head', None) is not None)
        )
        use_quality_head = (
            bool(getattr(cfg.train, 'use_quality_head', True))
            and loss_weights.get('quality', 0.0) > 0.0
            and getattr(getattr(model, 'head', None), 'use_quality', False)
        )
        use_candidate_verifier = (
            bool(getattr(cfg.train, 'use_candidate_verifier_head', False))
            and loss_weights.get('verifier', 0.0) > 0.0
            and getattr(getattr(model, 'head', None), 'use_candidate_verifier', False)
        )
        use_small_rescue = (
            bool(getattr(cfg.train, 'use_small_object_camera_rescue', True))
            and bool(getattr(cfg.train, 'use_small_object_rescue_during_train', False))
            and loss_weights.get('small', 0.0) > 0.0
            and (getattr(model, 'small_object_head', None) is not None)
        )


        lidar_bev_occ = batch['lidar_bev_occ'].to(device, non_blocking=True) if use_lidar_aux else None
        lidar_focus_occ = batch['lidar_focus_occ'].to(device, non_blocking=True) if use_camera_lidar_focus else None
        camera_2d_heatmaps = batch['camera_2d_heatmaps'].to(device, non_blocking=True) if use_camera_2d else None
        camera_2d_box_targets = batch['camera_2d_box_targets'].to(device, non_blocking=True) if use_camera_2d_box else None
        camera_2d_box_masks = batch['camera_2d_box_masks'].to(device, non_blocking=True) if use_camera_2d_box else None
        camera_2d_instance_masks = batch['camera_2d_instance_masks'].to(device, non_blocking=True) if use_camera_2d_mask else None
        lidar_depth_targets = batch['lidar_depth_targets'].to(device, non_blocking=True) if use_depth_aux else None


        lidar_in = lidar_kwargs(batch, device)   # {} pentru CARMA, {'lidar_bev': ...} pentru profesor
        need_aux = any([
            use_lidar_aux, use_camera_lidar_focus,
            use_camera_2d, use_camera_2d_box, use_camera_2d_mask,
            use_depth_aux, use_camera_bev_det, use_quality_head,
            use_candidate_verifier, use_small_rescue,
        ])
        with autocast(device_type=device.type, enabled=amp_enabled):
            if need_aux:
                pred_heat, pred_reg, aux_preds = model(
                    imgs, cam2ego, intrinsics, radar, return_aux=True, **lidar_in)
            else:
                pred_heat, pred_reg = model(imgs, cam2ego, intrinsics, radar, **lidar_in)
                aux_preds = {}

            hm_w  = float(loss_weights.get('hm', 0.0))
            reg_w = float(loss_weights.get('reg', 0.0))
            zero_scalar = pred_heat.float().sum() * 0.0

            loss_h = focal_loss(pred_heat, heatmaps) if hm_w > 0.0 else (
                focal_loss(pred_heat.detach(), heatmaps).detach()
            )
            loss_r = reg_loss(pred_reg, reg_targets, reg_masks) if reg_w > 0.0 else (
                reg_loss(pred_reg.detach(), reg_targets, reg_masks).detach()
            )

            losses = {
                'hm': loss_h, 'reg': loss_r,
                'lidar': zero_scalar.clone(), 'road': zero_scalar.clone(),
                'cam_focus': zero_scalar.clone(),
                'cam2d': zero_scalar.clone(),
                'cam2d_box': zero_scalar.clone(),
                'cam2d_mask': zero_scalar.clone(),
                'depth': zero_scalar.clone(), 'cam_bev': zero_scalar.clone(),
                'cam_bev_h': zero_scalar.clone(), 'cam_bev_r': zero_scalar.clone(),
                'quality': zero_scalar.clone(), 'verifier': zero_scalar.clone(),
                'small_rescue': zero_scalar.clone(),
            }

            loss = zero_scalar
            if hm_w > 0.0:
                loss = loss + hm_w * loss_h
            if reg_w > 0.0:
                loss = loss + reg_w * loss_r

            if use_lidar_aux and 'lidar_occ' in aux_preds:
                losses['lidar'] = compute_lidar_aux_loss(aux_preds['lidar_occ'], lidar_bev_occ)
                loss = loss + loss_weights.get('lidar', 0.0) * losses['lidar']
            if use_camera_lidar_focus and 'camera_lidar_focus' in aux_preds:
                losses['cam_focus'] = compute_lidar_focus_loss(aux_preds['camera_lidar_focus'], lidar_focus_occ)
                loss = loss + loss_weights.get('cam_focus', 0.0) * losses['cam_focus']
            if use_camera_2d and 'camera_2d' in aux_preds:
                losses['cam2d'] = compute_camera_2d_aux_loss(aux_preds['camera_2d'], camera_2d_heatmaps)
                loss = loss + loss_weights.get('cam2d', 0.0) * losses['cam2d']
            if use_camera_2d_box and 'camera_2d_box' in aux_preds:
                losses['cam2d_box'] = compute_camera_2d_box_loss(
                    aux_preds['camera_2d_box'], camera_2d_box_targets, camera_2d_box_masks
                )
                loss = loss + loss_weights.get('cam2d_box', 0.0) * losses['cam2d_box']
            if use_camera_2d_mask and 'camera_2d_mask' in aux_preds:
                losses['cam2d_mask'] = compute_camera_2d_mask_loss(aux_preds['camera_2d_mask'], camera_2d_instance_masks)
                loss = loss + loss_weights.get('cam2d_mask', 0.0) * losses['cam2d_mask']
            if use_depth_aux and 'depth_logits' in aux_preds:
                losses['depth'] = compute_depth_aux_loss(aux_preds['depth_logits'], lidar_depth_targets)
                loss = loss + loss_weights.get('depth', 0.0) * losses['depth']
            if use_camera_bev_det and 'camera_bev_heat' in aux_preds and 'camera_bev_reg' in aux_preds:
                losses['cam_bev_h'] = focal_loss(aux_preds['camera_bev_heat'], heatmaps)
                losses['cam_bev_r'] = reg_loss(aux_preds['camera_bev_reg'], reg_targets, reg_masks)
                losses['cam_bev'] = losses['cam_bev_h'] + losses['cam_bev_r']
                loss = loss + loss_weights.get('cam_bev', 0.0) * losses['cam_bev']
            if use_quality_head and 'quality' in aux_preds:
                losses['quality'] = quality_loss(aux_preds['quality'], heatmaps)
                loss = loss + loss_weights.get('quality', 0.0) * losses['quality']
            if use_candidate_verifier and 'candidate_verifier' in aux_preds:
                _heat_for_verifier = aux_preds.get('pred_heat_raw', pred_heat)
                losses['verifier'] = candidate_verifier_loss(aux_preds['candidate_verifier'], _heat_for_verifier, heatmaps)
                loss = loss + loss_weights.get('verifier', 0.0) * losses['verifier']
            if use_small_rescue and 'small_object_heat' in aux_preds:
                losses['small_rescue'] = focal_loss_for_classes(
                    aux_preds['small_object_heat'], heatmaps,
                    getattr(cfg.train, 'small_object_rescue_classes', []),
                )
                loss = loss + loss_weights.get('small', 0.0) * losses['small_rescue']

        losses['total'] = loss
        return loss, losses, aux_preds, locals()

    # -----------------------------------------------------------------------------
    # Name: train._log_iteration
    # Type: Function
    # Description: Prints one training progress line with loss components, learning rate, and ETA.
    # -----------------------------------------------------------------------------
    def _log_iteration(epoch, i, train_loader, loss, losses, aux_preds,
                       optimizer, training_start_time, epoch_start_time,
                       use_flags):

        lr = optimizer.param_groups[0]['lr']

        # -----------------------------------------------------------------------------
        # Name: train._log_iteration._part
        # Type: Function
        # Description: Formats one loss component for compact training logs.
        # -----------------------------------------------------------------------------
        def _part(key, label, active=True):
            if not active:
                return ""
            v = losses.get(key)
            return f"  {label}={v.item():.4f}" if v is not None else ""

        parts = (
            _part('lidar',       'lidar',        use_flags.get('use_lidar_aux'))
            + _part('cam_focus', 'cam_focus',    use_flags.get('use_camera_lidar_focus'))
            + _part('cam2d',     'cam2d',        use_flags.get('use_camera_2d'))
            + _part('cam2d_box', 'cam2d_box',    use_flags.get('use_camera_2d_box'))
            + _part('cam2d_mask','cam2d_mask',   use_flags.get('use_camera_2d_mask'))
            + _part('depth',     'depth',        use_flags.get('use_depth_aux'))
            + _part('cam_bev',   'cam_bev',      use_flags.get('use_camera_bev_det'))
            + _part('quality',   'qual',         use_flags.get('use_quality_head'))
            + _part('verifier',  'verifier',     use_flags.get('use_candidate_verifier'))
            + _part('small_rescue','small',      use_flags.get('use_small_rescue'))
        )


        depth_metrics = ""
        if use_flags.get('use_depth_aux') and 'depth_logits' in aux_preds:
            try:
                from lidar_aux import compute_depth_aux_metrics
                lidar_depth_targets = use_flags.get('_lidar_depth_targets')
                if lidar_depth_targets is not None:
                    _dm = compute_depth_aux_metrics(aux_preds['depth_logits'], lidar_depth_targets)
                    if int(_dm.get('valid', 0)) > 0:
                        depth_metrics = (
                            f"  depth_mae={_dm['mae_m']:.2f}m"
                            f"  depth_acc2m={_dm['acc_thr']:.3f}"
                        )
            except Exception:
                pass

        _elapsed_ep = time.time() - epoch_start_time
        _iters_done = i + 1
        _eta_ep = _elapsed_ep / _iters_done * (len(train_loader) - _iters_done)
        _epochs_done_frac = (epoch - 0) + _iters_done / len(train_loader)
        _elapsed_tot = time.time() - training_start_time
        _eta_tot = _elapsed_tot / max(_epochs_done_frac, 1e-6) * max(0.0, cfg.train.epochs - _epochs_done_frac)

        print(
            f"Epoch {epoch+1}/{cfg.train.epochs} | Iter {i}/{len(train_loader)} | "
            f"loss={loss.item():.4f}  hm={losses['hm'].item():.4f}  reg={losses['reg'].item():.4f}"
            f"{parts}{depth_metrics} | "
            f"lr={lr:.2e} | ETA ep: {_fmt_eta(_eta_ep)} | ETA tot: {_fmt_eta(_eta_tot)}"
        )

    # -----------------------------------------------------------------------------
    # Name: train._run_epoch_end
    # Type: Function
    # Description: Runs end-of-epoch validation, visualization, and checkpoint updates.
    # -----------------------------------------------------------------------------
    def _run_epoch_end(epoch, model, val_loader, train_eval_loader, viz_dataset,
                       optimizer, scheduler, scaler, best_map, best_val_stats,
                       amp_enabled, stop_requested, stop_reason, epoch_start_time,
                       training_start_time, start_epoch):


        _epoch_time = time.time() - epoch_start_time
        _elapsed_tot = time.time() - training_start_time
        _avg_ep = _elapsed_tot / max(1, epoch - start_epoch + 1)
        _eta_remaining = _avg_ep * max(0, cfg.train.epochs - (epoch + 1))

        if stop_requested:
            print(f"--- Epoch {epoch+1}/{cfg.train.epochs} forced-done by {stop_reason} "
                  f"in {_fmt_eta(_epoch_time)} ---")
        else:
            print(f"--- Epoch {epoch+1}/{cfg.train.epochs} done in {_fmt_eta(_epoch_time)} | "
                  f"ETA remaining: {_fmt_eta(_eta_remaining)} ---")


        save_interval = int(getattr(cfg.train, 'save_interval', 0))
        force_save = bool(stop_requested)
        if force_save or (save_interval > 0 and ((epoch + 1) % save_interval == 0)):
            saved_ok = _save_epoch_checkpoint(
                epoch, model, optimizer, scheduler, scaler, best_map, best_val_stats
            )


            if force_save and _checkpoint_save_mode() not in {'last_prelast', 'last-prelast', 'rolling', 'last'}:
                interrupt_path = os.path.join(cfg.train.checkpoint_dir, "checkpoint_interrupt_safe.pth")
                if _save_training_checkpoint(interrupt_path, epoch, model, optimizer, scheduler, scaler, best_map, best_val_stats):
                    print(f"Saved interrupt-safe checkpoint: {interrupt_path}")

        force_validate = bool(stop_requested and _stop_reason_forces_validation(stop_reason))
        if stop_requested and not force_validate:
            print("[HOTKEY] Controlled stop completed. Skipping validation/visualization.")
            return best_map, best_val_stats, True


        val_interval = int(getattr(cfg.train, 'val_interval', 1))
        if val_loader is not None and (force_validate or (val_interval > 0 and (epoch + 1) % val_interval == 0)):
            try:
                val_stats = validate(_unwrap_model(model), val_loader, device, amp_enabled=amp_enabled, label="Val")
                _print_validation_summary(epoch + 1, val_stats)
                current_map = float(val_stats.get('mAP', 0.0))
                if torch.isfinite(torch.tensor(current_map)) and bool(getattr(cfg.train, 'save_best_map', True)) and current_map > best_map:
                    best_map = current_map
                    best_val_stats = val_stats
                    best_map_str = f"map{best_map:.4f}"
                    best_filename = getattr(cfg.train, 'best_map_filename', 'checkpoint_best_map.pth')

                    if best_filename.endswith('.pth'):
                        best_filename_with_map = best_filename[:-4] + f"_{best_map_str}.pth"
                    else:
                        best_filename_with_map = best_filename + f"_{best_map_str}"
                    best_path = os.path.join(cfg.train.checkpoint_dir, best_filename_with_map)
                    if _save_training_checkpoint(best_path, epoch, model, optimizer, scheduler, scaler, best_map, best_val_stats):
                        print(f"Saved BEST mAP checkpoint: {best_path} | mAP={best_map:.4f}")
            except Exception as e:
                import traceback
                print(f"[WARN] Validation for epoch {epoch+1} failed: {e}\n{traceback.format_exc()}")


        train_eval_interval = int(getattr(cfg.train, 'train_eval_interval', 0))
        if train_eval_loader is not None and train_eval_interval > 0 and (epoch + 1) % train_eval_interval == 0:
            try:
                train_eval_stats = validate(_unwrap_model(model), train_eval_loader, device, amp_enabled=amp_enabled,
                                            label="TrainEval",
                                            max_batches_override=int(getattr(cfg.train, 'train_eval_max_batches', 8)))
                _print_validation_summary(epoch + 1, train_eval_stats)
            except Exception as e:
                import traceback
                print(f"[WARN] TrainEval for epoch {epoch+1} failed: {e}\n{traceback.format_exc()}")


        viz_interval = int(getattr(cfg.train, 'viz_interval', 1))
        if viz_dataset is not None and viz_interval > 0 and (epoch + 1) % viz_interval == 0:
            try:
                saved_paths = save_epoch_visualizations(model=_unwrap_model(model), viz_dataset=viz_dataset,
                                                        device=device, epoch=epoch + 1,
                                                        amp_enabled=amp_enabled, sample_idx=None)
                print(f"Saved epoch visualizations: {len(saved_paths)} files")
                for p in saved_paths:
                    print(f"  {p}")
            except Exception as e:
                import traceback
                print(f"[WARN] Visualization for epoch {epoch+1} failed: {e}\n{traceback.format_exc()}")

        if stop_requested:
            print("[HOTKEY] Controlled stop completed after validation/visualization.")
            return best_map, best_val_stats, True

        return best_map, best_val_stats, False


    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, cfg.train.epochs):
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        _keep_frozen_top_modules_eval(_unwrap_model(model))
        epoch_start_time = time.time()
        is_new_best = False
        stop_training_requested = False
        stop_training_reason = ""
        stop_training_iter = -1

        for i, batch in enumerate(train_loader):
            _stop_now, _stop_reason = _training_stop_requested()
            if _ddp_any_true(_stop_now, device):
                stop_training_requested = True
                stop_training_reason = _stop_reason or "stop requested on another DDP rank"
                stop_training_iter = i
                if _is_main_process():
                    print(
                        f"[HOTKEY] Stop requested ({stop_training_reason}) at epoch={epoch+1}, iter={i}. "
                        "Saving the current epoch checkpoint and stopping the run."
                    )
                break
            imgs        = batch['imgs'].to(device, non_blocking=True)
            cam2ego     = batch['cam2ego'].to(device, non_blocking=True)
            intrinsics  = batch['intrinsics'].to(device, non_blocking=True)
            radar       = batch['radar'].to(device, non_blocking=True)
            heatmaps    = batch['heatmaps'].to(device, non_blocking=True)
            reg_targets = batch['reg_targets'].to(device, non_blocking=True)
            reg_masks   = batch['reg_masks'].to(device, non_blocking=True)

            local_bad_batch = _batch_has_nonfinite({
                'imgs': imgs, 'cam2ego': cam2ego, 'intrinsics': intrinsics,
                'radar': radar, 'heatmaps': heatmaps,
                'reg_targets': reg_targets, 'reg_masks': reg_masks,
            })
            if _ddp_any_true(local_bad_batch, device):
                optimizer.zero_grad(set_to_none=True)
                continue

            loss, losses, aux_preds, use_flags = _compute_all_losses(
                model, batch, device, loss_weights, amp_enabled,
                imgs, cam2ego, intrinsics, radar,
                heatmaps, reg_targets, reg_masks,
            )

            finite_loss_dict = dict(losses)
            finite_loss_dict['loss'] = loss
            local_bad_loss = not _losses_are_finite(finite_loss_dict)
            if _ddp_any_true(local_bad_loss, device):
                optimizer.zero_grad(set_to_none=True)
                local_model_bad = _model_has_nonfinite(model)
                if _ddp_any_true(local_model_bad, device):
                    raise RuntimeError(
                        f"Model corrupted with NaN/Inf at epoch={epoch+1}, iter={i}. "
                        "Resume from the last finite checkpoint / checkpoint_best_map.pth."
                    )
                if _is_main_process():
                    print(f"[WARN] Skip batch epoch={epoch+1}, iter={i} because loss is NaN/Inf on at least one rank.")
                continue

            is_update_step = ((i + 1) % grad_accum_steps == 0) or ((i + 1) == len(train_loader))
            loss_for_backward = loss / float(grad_accum_steps)
            sync_context = (
                model.no_sync()
                if use_ddp and hasattr(model, "no_sync") and not is_update_step
                else contextlib.nullcontext()
            )
            with sync_context:
                scaler.scale(loss_for_backward).backward()

            if is_update_step:
                scaler.unscale_(optimizer)
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, cfg.train.grad_clip)
                local_bad_grad = not _tensor_is_finite(grad_norm)
                if _ddp_any_true(local_bad_grad, device):
                    optimizer.zero_grad(set_to_none=True)
                    if _is_main_process():
                        print(f"[WARN] Skip optimizer step epoch={epoch+1}, iter={i}: grad_norm={float(grad_norm):.4g}")
                    local_model_bad = _model_has_nonfinite(model)
                    if _ddp_any_true(local_model_bad, device):
                        raise RuntimeError(
                            f"Model corrupted with NaN/Inf after backward at epoch={epoch+1}, iter={i}.")
                    if amp_enabled:
                        try:
                            scaler.update(new_scale=max(float(scaler.get_scale()) * 0.5, 1.0))
                        except TypeError:
                            scaler.update()
                    continue

                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                new_scale = scaler.get_scale()
                optimizer.zero_grad(set_to_none=True)
                if (not amp_enabled) or (new_scale >= old_scale):
                    scheduler.step()

                finite_check_interval = int(getattr(cfg.train, 'finite_check_interval', 50))
                if finite_check_interval > 0 and (i % finite_check_interval == 0):
                    local_model_bad = _model_has_nonfinite(model)
                    if _ddp_any_true(local_model_bad, device):
                        raise RuntimeError(
                            f"Model corrupted with NaN/Inf after optimizer.step at epoch={epoch+1}, iter={i}.")

                empty_cache_interval = int(getattr(cfg.train, 'empty_cache_interval', 0))
                if empty_cache_interval > 0 and device.type == 'cuda' and ((i + 1) % empty_cache_interval == 0):
                    torch.cuda.empty_cache()

            if _is_main_process() and i % cfg.train.log_interval == 0:
                _log_iteration(epoch, i, train_loader, loss, losses, aux_preds,
                               optimizer, training_start_time, epoch_start_time, use_flags)

            _stop_now, _stop_reason = _training_stop_requested()
            if _ddp_any_true(_stop_now, device):
                stop_training_requested = True
                stop_training_reason = _stop_reason or "stop requested on another DDP rank"
                stop_training_iter = i
                if _is_main_process():
                    print(f"[HOTKEY] Stop requested ({stop_training_reason}) at epoch={epoch+1}, iter={i}. "
                          "Treating the epoch as complete, saving, and stopping the run.")
                break

        should_exit = False
        if _is_main_process():
            best_map, best_val_stats, should_exit = _run_epoch_end(
                epoch, model, val_loader, train_eval_loader, viz_dataset,
                optimizer, scheduler, scaler, best_map, best_val_stats,
                amp_enabled, stop_training_requested, stop_training_reason,
                epoch_start_time, training_start_time, start_epoch,
            )

        should_exit = _ddp_broadcast_bool(should_exit, device, src=0)
        if should_exit:
            _cleanup_ddp()
            return

    _cleanup_ddp()


if __name__ == '__main__':
    train()
