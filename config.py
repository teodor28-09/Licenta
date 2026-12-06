import os
from dataclasses import dataclass, field
from typing import List, Tuple


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# Name: _env_bool
# Type: Function
# Description: Reads a boolean environment flag so profiles can switch features on or off without editing code.
# -----------------------------------------------------------------------------
def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(int(default))).lower() not in {"0", "false", "no", "off"}


# -----------------------------------------------------------------------------
# Name: _env_float_list
# Type: Function
# Description: Reads a numeric list from an environment variable for configurable class weights and thresholds.
# -----------------------------------------------------------------------------
def _env_float_list(name: str, default):

    raw = os.environ.get(name, None)
    if raw is None or str(raw).strip() == "":
        return list(default)
    txt = str(raw).replace(";", ",").replace("|", ",")
    vals = []
    for item in txt.split(","):
        item = item.strip()
        if not item:
            continue
        vals.append(float(item))
    return vals if vals else list(default)


# -----------------------------------------------------------------------------
# Name: _parse_class_size_priors
# Type: Function
# Description: Parses per-class 3D size priors used to encode and decode box dimensions consistently.
# -----------------------------------------------------------------------------
def _parse_class_size_priors(default):


    raw = os.environ.get("CLASS_SIZE_PRIORS", None)
    if raw is None or str(raw).strip() == "":
        return [tuple(map(float, x)) for x in default]
    priors = []
    for chunk in str(raw).replace("|", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        vals = [float(x.strip()) for x in chunk.split(",") if x.strip()]
        if len(vals) != 3:
            raise ValueError("CLASS_SIZE_PRIORS must contain w,l,h triplets separated by ';'")
        priors.append(tuple(vals))
    return priors if priors else [tuple(map(float, x)) for x in default]


# -----------------------------------------------------------------------------
# Name: _bev_step_from_env
# Type: Function
# Description: Derives the BEV cell size from the configured grid resolution so camera LSS and radar voxels stay aligned.
# -----------------------------------------------------------------------------
def _bev_step_from_env(default_bev: int = 200) -> float:


    if "BEV_STEP" in os.environ:
        return float(os.environ["BEV_STEP"])
    bev_h = int(os.environ.get("BEV_H", str(default_bev)))
    return 102.4 / float(max(1, bev_h))


# -----------------------------------------------------------------------------
# Name: DataConfig
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class DataConfig:

    data_root: str = os.environ.get(
        "NUSCENES_DATAROOT",
        os.path.join(os.path.expanduser("~"), "data", "nuscenes", "v1.0-mini"),
    )
    version: str = os.environ.get("NUSCENES_VERSION", "v1.0-mini")

    num_workers: int = int(os.environ.get("NUM_WORKERS", "0"))
    point_cloud_range: List[float] = field(default_factory=lambda: [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0])


    bev_h: int = int(os.environ.get("BEV_H", "192"))
    bev_w: int = int(os.environ.get("BEV_W", "192"))

    img_size: Tuple[int, int] = field(default_factory=lambda: (
        int(os.environ.get("IMG_H", "256")),
        int(os.environ.get("IMG_W", "704")),
    ))
    num_cameras: int = 6

    max_radar_points: int = int(os.environ.get("MAX_RADAR_POINTS", "2048"))
    num_radar_sweeps: int = int(os.environ.get("NUM_RADAR_SWEEPS", "13"))
    radar_keep_near_fraction: float = float(os.environ.get("RADAR_KEEP_NEAR_FRACTION", "0.70"))

    radar_temporal_alignment: bool = _env_bool("USE_RADAR_TEMPORAL_ALIGNMENT", False)
    radar_temp_align_max_shift: float = float(os.environ.get("RADAR_TEMP_ALIGN_MAX_SHIFT", "3.0"))
    radar_temp_align_sign: float = float(os.environ.get("RADAR_TEMP_ALIGN_SIGN", "1.0"))

    camera_names: List[str] = field(default_factory=lambda: [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
    ])
    radar_names: List[str] = field(default_factory=lambda: [
        'RADAR_FRONT', 'RADAR_FRONT_LEFT', 'RADAR_FRONT_RIGHT',
        'RADAR_BACK_LEFT', 'RADAR_BACK_RIGHT'
    ])
    img_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    img_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


# -----------------------------------------------------------------------------
# Name: CameraConfig
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class CameraConfig:
    backbone: str = os.environ.get("CAMERA_BACKBONE", "resnet34")
    pretrained: bool = _env_bool("CAMERA_PRETRAINED", True)
    fpn_out_channels: int = 256

    d_bound: List[float] = field(default_factory=lambda: [
        float(os.environ.get("DEPTH_MIN", "0.5")),
        float(os.environ.get("DEPTH_MAX", "58.0")),
        float(os.environ.get("DEPTH_STEP", "0.5")),
    ])

    x_bound: List[float] = field(default_factory=lambda: [-51.2, 51.2, _bev_step_from_env()])
    y_bound: List[float] = field(default_factory=lambda: [-51.2, 51.2, _bev_step_from_env()])
    z_bound: List[float] = field(default_factory=lambda: [-5.0, 3.0, 8.0])
    lss_out_channels: int = int(os.environ.get("LSS_OUT_CHANNELS", "64"))
    bev_channels: int = int(os.environ.get("CAM_BEV_CHANNELS", "80"))

    depth_net_channels: int = int(os.environ.get("DEPTH_NET_CHANNELS", "256"))
    depth_net_blocks: int = int(os.environ.get("DEPTH_NET_BLOCKS", "3"))
    depth_net_dropout: float = float(os.environ.get("DEPTH_NET_DROPOUT", "0.05"))

    use_camera_bev_backbone: bool = _env_bool("USE_CAMERA_BEV_BACKBONE", True)
    camera_bev_backbone_channels: int = int(os.environ.get("CAM_BEV_BB_CHANNELS", "96"))
    camera_bev_backbone_blocks: int = int(os.environ.get("CAM_BEV_BB_BLOCKS", "2"))
    camera_bev_backbone_dilations: List[int] = field(default_factory=lambda: [
        int(x) for x in os.environ.get("CAM_BEV_BB_DILATIONS", "1,2,4").replace(";", ",").split(",") if x.strip()
    ])
    camera_bev_backbone_residual_init: float = float(os.environ.get("CAM_BEV_BB_RESIDUAL_INIT", "0.20"))
    camera_bev_head_hidden: int = int(os.environ.get("CAM_BEV_HEAD_HIDDEN", "96"))

    use_radar_depth_hint: bool = _env_bool("USE_RADAR_DEPTH_HINT", True)
    radar_depth_hint_channels: int = 2
    radar_depth_hint_max_points: int = int(os.environ.get("RADAR_DEPTH_HINT_MAX_POINTS", "512"))
    radar_depth_hint_dilate_kernel: int = 7

    use_camera_semantic_bridge: bool = _env_bool("USE_CAMERA_SEMANTIC_BRIDGE", True)
    camera_semantic_bridge_channels: int = int(os.environ.get("CAM_SEM_BRIDGE_CHANNELS", "32"))


    camera_semantic_bridge_use_mask: bool = _env_bool("CAM_SEM_BRIDGE_USE_MASK", False)
    camera_semantic_bridge_mask_weight: float = float(os.environ.get("CAM_SEM_BRIDGE_MASK_WEIGHT", "0.50"))


    camera_semantic_bridge_compact_mask: bool = _env_bool("CAM_SEM_BRIDGE_COMPACT_MASK", True)
    camera_semantic_bridge_mask_thr: float = float(os.environ.get("CAM_SEM_BRIDGE_MASK_THR", "0.35"))
    camera_semantic_bridge_mask_sharpness: float = float(os.environ.get("CAM_SEM_BRIDGE_MASK_SHARP", "12.0"))
    camera_semantic_bridge_local_gate: bool = _env_bool("CAM_SEM_BRIDGE_LOCAL_GATE", True)
    camera_semantic_bridge_local_kernel: int = int(os.environ.get("CAM_SEM_BRIDGE_LOCAL_KERNEL", "5"))
    camera_semantic_bridge_gate_floor: float = float(os.environ.get("CAM_SEM_BRIDGE_GATE_FLOOR", "0.10"))


    camera_bev_object_prior_enabled: bool = _env_bool("USE_CAMERA_BEV_OBJECT_PRIOR", True)
    camera_bev_object_prior_floor: float = float(os.environ.get("CAM_BEV_OBJECT_PRIOR_FLOOR", "0.65"))
    camera_bev_object_prior_init: float = float(os.environ.get("CAM_BEV_OBJECT_PRIOR_INIT", "-1.0"))


    use_camera_bev_transformer: bool = _env_bool("USE_CAMERA_BEV_TRANSFORMER", False)
    camera_bev_transformer_layers: int = int(os.environ.get("CAMERA_BEV_TRANSFORMER_LAYERS", "1"))
    camera_bev_transformer_window: int = int(os.environ.get("CAMERA_BEV_TRANSFORMER_WINDOW", "8"))
    camera_bev_transformer_heads: int = int(os.environ.get("CAMERA_BEV_TRANSFORMER_HEADS", "4"))
    camera_bev_transformer_mlp_ratio: float = float(os.environ.get("CAMERA_BEV_TRANSFORMER_MLP_RATIO", "2.0"))
    camera_bev_transformer_dropout: float = float(os.environ.get("CAMERA_BEV_TRANSFORMER_DROPOUT", "0.05"))
    camera_bev_transformer_init: float = float(os.environ.get("CAMERA_BEV_TRANSFORMER_INIT", "-4.0"))

    camera_semantic_hidden: int = int(os.environ.get("CAM_SEM_HIDDEN", "192"))
    camera_semantic_dropout: float = float(os.environ.get("CAM_SEM_DROPOUT", "0.15"))

    camera_semantic_objectness_weight: float = float(os.environ.get("CAM_SEM_OBJ_WEIGHT", "0.0"))

    camera_semantic_init_bias: float = float(os.environ.get("CAM_SEM_INIT_BIAS", "-4.6"))
    camera_semantic_bridge_gate: bool = _env_bool("CAM_SEM_BRIDGE_GATE", True)

    camera_semantic_bridge_min_prob: float = float(os.environ.get("CAM_SEM_BRIDGE_MIN_PROB", "0.10"))
    camera_semantic_bridge_gate_sharpness: float = float(os.environ.get("CAM_SEM_BRIDGE_SHARP", "10.0"))
    camera_semantic_bridge_detach_depth: bool = _env_bool("CAM_SEM_DETACH_DEPTH", True)


# -----------------------------------------------------------------------------
# Name: RadarConfig
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class RadarConfig:

    in_features: int = int(os.environ.get("RADAR_IN_FEATURES", "13"))

    voxel_size: List[float] = field(default_factory=lambda: [_bev_step_from_env(), _bev_step_from_env(), 8.0])
    max_pillars: int = 16000
    max_points_per_pillar: int = 20
    use_explicit_dynamic_maps: bool = True
    stream1_channels: List[int] = field(default_factory=lambda: [64, 128, 192])
    stream2_channels: List[int] = field(default_factory=lambda: [64, 128, 192])
    rcs_embed_channels: int = 64
    out_channels: int = 192


# -----------------------------------------------------------------------------
# Name: FusionConfig
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class FusionConfig:

    camera_channels: int = 80
    radar_channels: int = 192
    out_channels: int = int(os.environ.get("FUSION_OUT_CHANNELS", "160"))
    num_heads: int = int(os.environ.get("FUSION_NUM_HEADS", "8"))
    num_layers: int = int(os.environ.get("FUSION_NUM_LAYERS", "3"))
    dropout: float = float(os.environ.get("FUSION_DROPOUT", "0.1"))

    attn_downsample: int = int(os.environ.get("ATTN_DOWNSAMPLE", "6"))

    use_bev_coordconv: bool = True

    use_modality_gates: bool = True
    use_camera_residual: bool = True
    use_radar_residual: bool = True

    camera_residual_init: float = float(os.environ.get("CAM_RESIDUAL_INIT", "-1.3"))
    radar_residual_init: float = float(os.environ.get("RADAR_RESIDUAL_INIT", "-0.3"))
    radar_gate_bias: float = float(os.environ.get("RADAR_GATE_BIAS", "0.6"))


    use_camera_guided_fusion: bool = _env_bool("USE_CAMERA_GUIDED_FUSION", True)
    camera_guided_fusion_init: float = float(os.environ.get("CAM_GUIDED_FUSION_INIT", "-2.2"))
    camera_guided_fusion_detach_heat: bool = _env_bool("CAM_GUIDED_FUSION_DETACH_HEAT", True)
    camera_guided_fusion_detach_cam_bev: bool = _env_bool("CAM_GUIDED_FUSION_DETACH_CAM_BEV", False)


    camera_guided_prior_floor: float = float(os.environ.get("CAM_GUIDED_PRIOR_FLOOR", "0.0"))
    camera_guided_obj_power: float = float(os.environ.get("CAM_GUIDED_OBJ_POWER", "0.75"))
    camera_guided_class_weights: List[float] = field(default_factory=lambda: _env_float_list(
        "CAM_GUIDED_CLASS_WEIGHTS",
        [0.70, 0.45, 0.45, 0.50, 0.35, 1.00, 1.20, 1.20, 1.60, 1.30],
    ))


    deformable_align_points: int = int(os.environ.get("DEFORMABLE_ALIGN_POINTS", "4"))
    deformable_align_max_offset: float = float(os.environ.get("DEFORMABLE_ALIGN_MAX_OFFSET", "2.0"))


    use_bev_transformer: bool = _env_bool("USE_BEV_TRANSFORMER", False)
    bev_transformer_layers: int = int(os.environ.get("BEV_TRANSFORMER_LAYERS", "1"))
    bev_transformer_window: int = int(os.environ.get("BEV_TRANSFORMER_WINDOW", "8"))
    bev_transformer_heads: int = int(os.environ.get("BEV_TRANSFORMER_HEADS", "4"))
    bev_transformer_mlp_ratio: float = float(os.environ.get("BEV_TRANSFORMER_MLP_RATIO", "2.0"))
    bev_transformer_dropout: float = float(os.environ.get("BEV_TRANSFORMER_DROPOUT", "0.05"))
    bev_transformer_init: float = float(os.environ.get("BEV_TRANSFORMER_INIT", "-4.0"))

# -----------------------------------------------------------------------------
# Name: NeckConfig
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class NeckConfig:

    out_channels: int = int(os.environ.get("NECK_OUT_CHANNELS", "160"))


# -----------------------------------------------------------------------------
# Name: HeadConfig
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class HeadConfig:
    in_channels: int = 160
    heatmap_channels: int = 64
    num_classes: int = 10
    score_threshold: float = float(os.environ.get("SCORE_THRESHOLD", "0.10"))
    nms_pool_size: int = 3
    max_detections: int = 1000
    class_names: List[str] = field(default_factory=lambda: [
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
        'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ])

    reg_dim: int = 10


    use_class_size_prior: bool = _env_bool("USE_CLASS_SIZE_PRIOR", True)


    box_z_mode: str = os.environ.get("BOX_Z_MODE", "bottom").strip().lower()
    class_size_priors: List[Tuple[float, float, float]] = field(default_factory=lambda: _parse_class_size_priors([
        (1.85, 4.65, 1.70),
        (2.60, 7.50, 3.00),
        (2.80, 6.50, 3.20),
        (2.95, 11.20, 3.30),
        (2.80, 12.00, 3.60),
        (0.55, 2.50, 1.00),
        (0.80, 2.20, 1.50),
        (0.60, 1.90, 1.50),
        (0.70, 0.80, 1.75),
        (0.45, 0.45, 0.90),
    ]))


    use_decoupled_box_head: bool = _env_bool("USE_DECOUPLED_BOX_HEAD", True)


# -----------------------------------------------------------------------------
# Name: TrainConfig
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = int(os.environ.get("EPOCHS", "100"))

    batch_size: int = int(os.environ.get("BATCH_SIZE", "16"))
    lr: float = float(os.environ.get("LR", "8e-5"))
    weight_decay: float = float(os.environ.get("WEIGHT_DECAY", "1e-2"))
    grad_clip: float = float(os.environ.get("GRAD_CLIP", "5.0"))

    grad_accum_steps: int = int(os.environ.get("GRAD_ACCUM_STEPS", os.environ.get("ACCUM_STEPS", "1")))


    use_groupnorm_bev_heads: bool = _env_bool("USE_GROUPNORM_BEV_HEADS", True)

    use_gradient_checkpointing: bool = _env_bool("USE_GRADIENT_CHECKPOINTING", False)

    empty_cache_interval: int = int(os.environ.get("EMPTY_CACHE_INTERVAL", "0"))

    use_camera_bev_depth_gate: bool = _env_bool("USE_CAMERA_BEV_DEPTH_GATE", False)
    camera_bev_depth_gate_min: float = float(os.environ.get("CAMERA_BEV_DEPTH_GATE_MIN", "0.50"))

    train_stage: str = os.environ.get("TRAIN_STAGE", "all")
    train_stage_auto_loss_weights: bool = _env_bool("TRAIN_STAGE_AUTO_LOSS_WEIGHTS", True)
    train_stage_freeze_eval: bool = _env_bool("TRAIN_STAGE_FREEZE_EVAL", True)

    train_stage_load_optimizer_state: bool = _env_bool("TRAIN_STAGE_LOAD_OPTIMIZER", False)

    freeze_modules: str = os.environ.get(
        "CARMA_FREEZE_MODULES",
        os.environ.get("FREEZE_MODULES", ""),
    )
    freeze_modules_eval: bool = _env_bool("FREEZE_MODULES_EVAL", True)
    freeze_modules_strict: bool = _env_bool("FREEZE_MODULES_STRICT", False)

    main_heatmap_loss_weight: float = float(os.environ.get("MAIN_HM_WEIGHT", "1.0"))
    main_reg_loss_weight: float = float(os.environ.get("MAIN_REG_WEIGHT", "1.0"))

    train_dataset_percent: float = float(os.environ.get("TRAIN_DATASET_PERCENT", "100.0"))
    val_dataset_percent: float = float(os.environ.get("VAL_DATASET_PERCENT", "5.0"))

    train_max_samples: int = int(os.environ.get("TRAIN_MAX_SAMPLES", "0"))
    val_max_samples: int = int(os.environ.get("VAL_MAX_SAMPLES", "0"))

    dataset_subset_mode: str = os.environ.get("DATASET_SUBSET_MODE", "random")
    dataset_subset_seed: int = int(os.environ.get("DATASET_SUBSET_SEED", "42"))


    validate_on_train: bool = _env_bool("VALIDATE_ON_TRAIN", False)
    visualize_on_train: bool = _env_bool("VISUALIZE_ON_TRAIN", False)

    use_cbgs_sampler: bool = _env_bool("USE_CBGS", True)
    cbgs_power: float = float(os.environ.get("CBGS_POWER", "0.50"))
    cbgs_min_weight: float = float(os.environ.get("CBGS_MIN_WEIGHT", "0.25"))
    cbgs_max_weight: float = float(os.environ.get("CBGS_MAX_WEIGHT", "6.0"))


    reg_loss_code_weights: List[float] = field(default_factory=lambda: _env_float_list("REG_LOSS_CODE_WEIGHTS", [
        2.0, 2.0, 2.0,
        1.5, 1.5, 2.0,
        2.0, 2.0,
        0.10, 0.10,
    ]))


    use_bev_regression_disk: bool = _env_bool("BEV_REGRESSION_DISK", True)
    bev_regression_radius: int = int(os.environ.get("BEV_REGRESSION_RADIUS", "1"))
    bev_regression_max_radius: int = int(os.environ.get("BEV_REGRESSION_MAX_RADIUS", "2"))
    bev_regression_edge_weight: float = float(os.environ.get("BEV_REGRESSION_EDGE_WEIGHT", "0.30"))

    near_ego_loss_enabled: bool = _env_bool("NEAR_EGO_LOSS", True)
    near_ego_loss_min_dist: float = float(os.environ.get("NEAR_EGO_LOSS_MIN_DIST", "0.0"))
    near_ego_loss_max_dist: float = float(os.environ.get("NEAR_EGO_LOSS_MAX_DIST", "8.0"))
    near_ego_heatmap_boost: float = float(os.environ.get("NEAR_EGO_HM_BOOST", "2.0"))
    near_ego_reg_boost: float = float(os.environ.get("NEAR_EGO_REG_BOOST", "2.0"))
    near_ego_negative_weight_factor: float = float(os.environ.get("NEAR_EGO_NEG_FACTOR", "0.0"))

    pct_start: float = 0.05
    log_interval: int = 50
    save_interval: int = int(os.environ.get("SAVE_INTERVAL", "0"))


    checkpoint_dir: str = os.environ.get(
        "CHECKPOINT_DIR",
        os.environ.get("CARMA_CHECKPOINT_DIR", os.path.join(PROJECT_DIR, "checkpoints")),
    )


    checkpoint_save_mode: str = os.environ.get("CHECKPOINT_SAVE_MODE", "epoch").strip().lower()
    checkpoint_last_filename: str = os.environ.get("CHECKPOINT_LAST_FILENAME", "checkpoint_last.pth")
    checkpoint_prelast_filename: str = os.environ.get("CHECKPOINT_PRELAST_FILENAME", "checkpoint_prelast.pth")

    checkpoint_keep_last: int = int(os.environ.get("CHECKPOINT_KEEP_LAST", "0"))

    resume: str = os.environ.get("RESUME", "")
    resume_debug_print_skipped: bool = True

    resume_continue_epoch_on_partial: bool = True


    device: str = os.environ.get("DEVICE", "cuda")
    amp: bool = _env_bool("AMP", True)

    viz_interval: int = int(os.environ.get("VIZ_INTERVAL", "1"))
    viz_dir: str = os.environ.get("VIZ_DIR", os.path.join(PROJECT_DIR, "epoch_results"))
    viz_sample_idx: int = 0
    viz_num_samples: int = int(os.environ.get("VIZ_NUM_SAMPLES", "1"))
    viz_sample_mode: str = os.environ.get("VIZ_SAMPLE_MODE", "sequential")
    viz_random_seed: int = 42
    viz_score_threshold: float = float(os.environ.get("VIZ_SCORE_THRESHOLD", "0.15"))
    viz_max_detections: int = 100
    viz_filter_unrealistic_boxes: bool = True
    viz_radar_max_points: int = 1000

    use_lidar_aux: bool = _env_bool("USE_LIDAR_AUX", True)
    lidar_aux_weight: float = float(os.environ.get("LIDAR_AUX_WEIGHT", "0.10"))
    lidar_aux_pos_weight: float = 3.0
    lidar_aux_dice_weight: float = 0.35
    lidar_aux_dilate_kernel: int = 3
    aux_head_init_bias: float = float(os.environ.get("AUX_HEAD_INIT_BIAS", "-3.0"))

    lidar_aux_object_mask_only: bool = _env_bool("LIDAR_AUX_OBJECT_MASK_ONLY", True)
    lidar_aux_object_margin_m: float = 0.60
    lidar_aux_object_z_margin_m: float = 0.40
    lidar_aux_object_classes: List[str] = field(default_factory=lambda: [
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
        'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ])


    use_camera_lidar_focus_aux: bool = _env_bool("USE_CAMERA_LIDAR_FOCUS_AUX", True)
    camera_lidar_focus_weight: float = float(os.environ.get("CAMERA_LIDAR_FOCUS_WEIGHT", "0.15"))
    camera_lidar_focus_pos_weight: float = 6.0
    camera_lidar_focus_dice_weight: float = 0.50
    camera_lidar_focus_dilate_kernel: int = 3
    camera_lidar_focus_min_radius: int = 1
    camera_lidar_focus_box_margin_m: float = 0.30

    camera_lidar_focus_classes: List[str] = field(default_factory=lambda: [
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
        'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ])


    use_camera_2d_aux: bool = _env_bool("USE_CAMERA_2D_AUX", True)
    camera_2d_aux_weight: float = float(os.environ.get("CAM2D_WEIGHT", "0.03"))
    camera_2d_aux_downsample: int = int(os.environ.get("CAM2D_DOWNSAMPLE", "8"))
    camera_2d_aux_min_radius: int = 1
    camera_2d_aux_max_radius: int = 4
    camera_2d_aux_radius_scale: float = 0.18


    use_camera_2d_box_aux: bool = _env_bool("USE_CAMERA_2D_BOX_AUX", False)
    camera_2d_box_weight: float = float(os.environ.get("CAM2D_BOX_WEIGHT", "0.015"))
    camera_2d_box_beta: float = float(os.environ.get("CAM2D_BOX_BETA", "0.05"))
    camera_2d_box_viz_score_thr: float = float(os.environ.get("CAM2D_BOX_VIZ_SCORE_THR", "0.25"))
    camera_2d_box_viz_topk_per_cam: int = int(os.environ.get("CAM2D_BOX_VIZ_TOPK", "60"))
    camera_2d_box_viz_min_size_px: float = float(os.environ.get("CAM2D_BOX_VIZ_MIN_SIZE_PX", "2.0"))

    camera_2d_aux_min_box_px: float = 2.0
    camera_2d_aux_projection_margin: float = 0.10
    camera_2d_aux_focal_alpha: float = 2.0
    camera_2d_aux_focal_beta: float = 4.0
    camera_2d_aux_neg_weight_factor: float = 0.25

    camera_2d_aux_positive_loss_weight: float = float(os.environ.get("CAM2D_POS_LOSS_WEIGHT", "1.0"))
    camera_2d_aux_negative_loss_weight: float = float(os.environ.get("CAM2D_NEG_LOSS_WEIGHT", "0.35"))
    camera_2d_aux_bg_suppress_weight: float = float(os.environ.get("CAM2D_BG_SUPPRESS_WEIGHT", "0.35"))
    camera_2d_aux_bg_suppress_threshold: float = float(os.environ.get("CAM2D_BG_SUPPRESS_THR", "0.06"))
    camera_2d_aux_mean_prob_weight: float = float(os.environ.get("CAM2D_MEAN_PROB_WEIGHT", "0.02"))


    camera_2d_aux_hard_negative_fraction: float = float(os.environ.get("CAM2D_HARD_NEG_FRACTION", "0.01"))
    camera_2d_aux_hard_negative_min: int = int(os.environ.get("CAM2D_HARD_NEG_MIN", "512"))
    camera_2d_aux_hard_negative_weight: float = float(os.environ.get("CAM2D_HARD_NEG_WEIGHT", "1.0"))

    camera_2d_aux_neg_normalizer: str = os.environ.get("CAM2D_NEG_NORMALIZER", "neg")
    reset_camera_2d_aux_on_resume: bool = _env_bool("RESET_CAMERA_2D_AUX_ON_RESUME", False)
    camera_2d_aux_classes: List[str] = field(default_factory=lambda: [
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
        'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ])
    camera_2d_aux_class_weights: List[float] = field(default_factory=lambda: [
        1.0, 0.8, 0.8, 0.8, 0.8,
        1.3, 1.6, 1.6, 2.8, 1.5
    ])


    use_camera_2d_mask_aux: bool = _env_bool("USE_CAMERA_2D_MASK_AUX", False)
    camera_2d_mask_from_gt_boxes: bool = _env_bool("CAM2D_MASK_FROM_GT_BOXES", True)
    camera_2d_mask_box_shrink: float = float(os.environ.get("CAM2D_MASK_BOX_SHRINK", "0.10"))
    camera_2d_mask_soft_edge: float = float(os.environ.get("CAM2D_MASK_SOFT_EDGE", "0.25"))
    camera_2d_mask_min_cells: int = int(os.environ.get("CAM2D_MASK_MIN_CELLS", "1"))
    camera_2d_mask_classes: List[str] = field(default_factory=lambda: [
        c.strip() for c in os.environ.get(
            "CAM2D_MASK_CLASSES",
            "car,truck,construction_vehicle,bus,trailer,barrier,motorcycle,bicycle,pedestrian,traffic_cone"
        ).replace(";", ",").split(",") if c.strip()
    ])

    camera_2d_mask_weight: float = float(os.environ.get("CAM2D_MASK_WEIGHT", "0.05"))
    camera_2d_mask_pos_weight: float = float(os.environ.get("CAM2D_MASK_POS_WEIGHT", "3.0"))
    camera_2d_mask_dice_weight: float = float(os.environ.get("CAM2D_MASK_DICE_WEIGHT", "0.75"))


    camera_2d_mask_bce_weight: float = float(os.environ.get("CAM2D_MASK_BCE_WEIGHT", "1.0"))
    camera_2d_mask_focal_weight: float = float(os.environ.get("CAM2D_MASK_FOCAL_WEIGHT", "0.35"))
    camera_2d_mask_hard_neg_weight: float = float(os.environ.get("CAM2D_MASK_HARD_NEG_WEIGHT", "0.25"))
    camera_2d_mask_hard_neg_ratio: float = float(os.environ.get("CAM2D_MASK_HARD_NEG_RATIO", "3.0"))
    camera_2d_mask_hard_neg_min: int = int(os.environ.get("CAM2D_MASK_HARD_NEG_MIN", "512"))
    camera_2d_mask_pos_thr: float = float(os.environ.get("CAM2D_MASK_POS_THR", "0.10"))
    camera_2d_mask_neg_thr: float = float(os.environ.get("CAM2D_MASK_NEG_THR", "0.01"))
    camera_2d_mask_metric_thr: float = float(os.environ.get("CAM2D_MASK_METRIC_THR", "0.35"))

    use_camera_bev_det_aux: bool = _env_bool("USE_CAMERA_BEV_DET_AUX", True)
    camera_bev_det_weight: float = float(os.environ.get("CAMERA_BEV_DET_WEIGHT", "0.35"))
    use_camera_bev_score_fusion: bool = _env_bool("USE_CAMERA_BEV_SCORE_FUSION", True)
    camera_bev_score_fusion_weight: float = float(os.environ.get("CAM_BEV_SCORE_FUSION_WEIGHT", "0.10"))
    use_camera_bev_score_class_weights: bool = _env_bool("CAM_BEV_SCORE_CLASS_WEIGHTS", True)
    camera_bev_score_fusion_class_weights: List[float] = field(default_factory=lambda: _env_float_list(
        "CAM_BEV_SCORE_CLASS_WEIGHTS_VALUES",
        [0.70, 0.45, 0.45, 0.50, 0.35, 1.00, 1.20, 1.20, 1.60, 1.30],
    ))

    use_camera_bev_score_fusion_during_train: bool = _env_bool("CAM_BEV_SCORE_FUSION_DURING_TRAIN", False)

    use_camera_bev_depth_gate: bool = _env_bool("USE_CAMERA_BEV_DEPTH_GATE", False)
    camera_bev_depth_gate_soft_min: float = float(os.environ.get("CAM_BEV_DEPTH_GATE_SOFT_MIN", "0.50"))

    use_depth_aux: bool = _env_bool("USE_DEPTH_AUX", True)
    depth_aux_weight: float = float(os.environ.get("DEPTH_AUX_WEIGHT", "0.75"))
    depth_aux_downsample: int = int(os.environ.get("DEPTH_AUX_DOWNSAMPLE", "8"))
    depth_aux_ignore_index: int = int(os.environ.get("DEPTH_AUX_IGNORE_INDEX", "-1"))


    depth_aux_label_smoothing: float = float(os.environ.get("DEPTH_AUX_LABEL_SMOOTHING", "0.02"))
    depth_aux_l1_weight: float = float(os.environ.get("DEPTH_AUX_L1_WEIGHT", "0.25"))
    depth_aux_l1_beta_m: float = float(os.environ.get("DEPTH_AUX_L1_BETA_M", "2.0"))
    depth_aux_lidar_object_mask_only: bool = _env_bool("DEPTH_AUX_LIDAR_OBJECT_MASK_ONLY", False)
    depth_aux_object_margin_m: float = float(os.environ.get("DEPTH_AUX_OBJECT_MARGIN_M", "0.80"))
    depth_aux_object_z_margin_m: float = float(os.environ.get("DEPTH_AUX_OBJECT_Z_MARGIN_M", "0.50"))
    depth_aux_min_points: int = int(os.environ.get("DEPTH_AUX_MIN_POINTS", "1"))
    depth_aux_metric_acc_thr_m: float = float(os.environ.get("DEPTH_AUX_METRIC_ACC_THR_M", "2.0"))


    depth_aux_hard_ce_weight: float = float(os.environ.get("DEPTH_AUX_HARD_CE_WEIGHT", "0.25"))
    depth_aux_soft_ce_weight: float = float(os.environ.get("DEPTH_AUX_SOFT_CE_WEIGHT", "1.00"))
    depth_aux_soft_sigma_bins: float = float(os.environ.get("DEPTH_AUX_SOFT_SIGMA_BINS", "1.50"))
    depth_aux_expected_temp: float = float(os.environ.get("DEPTH_AUX_EXPECTED_TEMP", "0.30"))

    use_class_balanced_heatmap_loss: bool = True


    heatmap_class_weights: List[float] = field(default_factory=lambda: _env_float_list(
        "HEATMAP_CLASS_WEIGHTS",
        [1.0, 2.5, 3.0, 2.5, 3.0, 1.2, 2.2, 2.2, 2.0, 2.2],
    ))
    heatmap_class_neg_weight_factor: float = float(os.environ.get("HEATMAP_CLASS_NEG_WEIGHT_FACTOR", "0.10"))

    use_quality_head: bool = _env_bool("USE_QUALITY_HEAD", True)
    quality_loss_weight: float = float(os.environ.get("QUALITY_LOSS_WEIGHT", "0.15"))
    quality_score_power: float = float(os.environ.get("QUALITY_SCORE_POWER", "0.35"))
    quality_score_floor: float = float(os.environ.get("QUALITY_SCORE_FLOOR", "0.75"))
    use_quality_score_at_inference: bool = _env_bool("USE_QUALITY_SCORE_AT_INFERENCE", True)

    use_candidate_verifier_head: bool = _env_bool("USE_CANDIDATE_VERIFIER_HEAD", False)
    use_candidate_verifier_at_inference: bool = _env_bool("USE_CANDIDATE_VERIFIER_AT_INFERENCE", True)
    candidate_verifier_loss_weight: float = float(os.environ.get("CANDIDATE_VERIFIER_LOSS_WEIGHT", "0.08"))
    candidate_verifier_score_power: float = float(os.environ.get("CANDIDATE_VERIFIER_SCORE_POWER", "0.75"))


    candidate_verifier_mode: str = os.environ.get("CANDIDATE_VERIFIER_MODE", "soft").strip().lower()
    candidate_verifier_floor: float = float(os.environ.get("CANDIDATE_VERIFIER_FLOOR", "0.80"))
    candidate_verifier_min_heat_score: float = float(os.environ.get("CANDIDATE_VERIFIER_MIN_HEAT_SCORE", "0.25"))
    candidate_verifier_pos_weight: float = float(os.environ.get("CANDIDATE_VERIFIER_POS_WEIGHT", "2.0"))
    candidate_verifier_neg_weight: float = float(os.environ.get("CANDIDATE_VERIFIER_NEG_WEIGHT", "1.0"))
    candidate_verifier_pos_thr: float = float(os.environ.get("CANDIDATE_VERIFIER_POS_THR", "0.30"))
    candidate_verifier_neg_thr: float = float(os.environ.get("CANDIDATE_VERIFIER_NEG_THR", "0.05"))
    candidate_verifier_hard_neg_score_thr: float = float(os.environ.get("CANDIDATE_VERIFIER_HARD_NEG_SCORE_THR", "0.12"))
    candidate_verifier_hard_neg_topk: int = int(os.environ.get("CANDIDATE_VERIFIER_HARD_NEG_TOPK", "192"))
    candidate_verifier_hard_neg_min: int = int(os.environ.get("CANDIDATE_VERIFIER_HARD_NEG_MIN", "32"))
    candidate_verifier_classes: List[str] = field(default_factory=lambda: [
        s.strip() for s in os.environ.get(
            "CANDIDATE_VERIFIER_CLASSES",
            "pedestrian,bicycle,traffic_cone,barrier,motorcycle"
        ).split(",") if s.strip()
    ])


    quality_pos_weight: float = 2.0

    use_small_object_camera_rescue: bool = _env_bool("USE_SMALL_OBJECT_RESCUE", True)
    use_small_object_rescue_during_train: bool = _env_bool("SMALL_RESCUE_DURING_TRAIN", False)
    use_small_object_rescue_at_inference: bool = _env_bool("SMALL_RESCUE_AT_INFERENCE", True)
    small_object_rescue_weight: float = float(os.environ.get("SMALL_RESCUE_WEIGHT", "0.06"))
    small_object_rescue_loss_weight: float = float(os.environ.get("SMALL_RESCUE_LOSS_WEIGHT", "0.10"))
    small_object_rescue_classes: List[str] = field(default_factory=lambda: [
        'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ])

    post_center_nms_enabled: bool = _env_bool("POST_CENTER_NMS", True)
    post_nms_same_class_radius: float = float(os.environ.get("POST_NMS_SAME_CLASS_RADIUS", "1.0"))
    post_nms_vehicle_same_radius: float = float(os.environ.get("POST_NMS_VEHICLE_SAME_RADIUS", "1.2"))
    post_nms_vehicle_cross_radius: float = float(os.environ.get("POST_NMS_VEHICLE_CROSS_RADIUS", "1.8"))
    post_nms_vru_same_radius: float = float(os.environ.get("POST_NMS_VRU_SAME_RADIUS", "0.75"))
    post_nms_barrier_radius: float = float(os.environ.get("POST_NMS_BARRIER_RADIUS", "0.80"))
    post_nms_traffic_cone_radius: float = float(os.environ.get("POST_NMS_TRAFFIC_CONE_RADIUS", "0.50"))

    val_interval: int = int(os.environ.get("VAL_INTERVAL", "1"))
    val_score_threshold: float = float(os.environ.get("SCORE_THRESHOLD", "0.10"))
    val_max_detections: int = 500
    val_match_distance: float = 2.0
    val_map_main_distance: float = 2.0
    val_use_nuscenes_class_range: bool = _env_bool("VAL_USE_NUSCENES_CLASS_RANGE", True)

    val_map_distances: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0])
    val_max_batches: int = int(os.environ.get("VAL_MAX_BATCHES", "30"))

    val_loss_on_raw_head: bool = _env_bool("VAL_LOSS_ON_RAW_HEAD", True)
    val_decode_heat_source: str = os.environ.get("VAL_DECODE_HEAT", "final").strip().lower()
    val_score_thresholds: List[float] = field(default_factory=lambda: _env_float_list(
        "VAL_SCORE_THRESHOLDS",
        [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50],
    ))
    val_report_train_like_loss: bool = _env_bool("VAL_REPORT_TRAIN_LIKE_LOSS", True)
    train_eval_interval: int = int(os.environ.get("TRAIN_EVAL_INTERVAL", "0"))
    train_eval_max_batches: int = int(os.environ.get("TRAIN_EVAL_MAX_BATCHES", "8"))

    val_print_per_class: bool = True
    save_best_map: bool = True
    best_map_filename: str = "checkpoint_best_map.pth"

    reset_best_map_on_resume: bool = _env_bool("RESET_BEST_MAP_ON_RESUME", False)

    focal_alpha: int = 2
    focal_beta: int = 4
    gaussian_min_overlap: float = 0.7
    bev_heatmap_min_radius: int = int(os.environ.get("BEV_HEATMAP_MIN_RADIUS", "2"))

    yaw_loss_weight: float = float(os.environ.get("YAW_LOSS_WEIGHT", "4.0"))

    reset_fusion_gate_on_resume: bool = _env_bool("RESET_FUSION_GATE_ON_RESUME", False)

    reset_camera_guided_alpha_on_resume: bool = _env_bool("RESET_CAMERA_GUIDED_ALPHA_ON_RESUME", False)


# -----------------------------------------------------------------------------
# Name: Config
# Type: Class
# Description: Groups configuration values consumed by the environment-driven configuration system for training, validation, and inference.
# -----------------------------------------------------------------------------
@dataclass
class Config:
    data:   DataConfig   = field(default_factory=DataConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    radar:  RadarConfig  = field(default_factory=RadarConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    neck:   NeckConfig   = field(default_factory=NeckConfig)
    head:   HeadConfig   = field(default_factory=HeadConfig)
    train:  TrainConfig  = field(default_factory=TrainConfig)


cfg = Config()
