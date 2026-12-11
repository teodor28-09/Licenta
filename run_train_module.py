
import sys
import re
from pathlib import Path
from datetime import datetime

import os
from typing import Dict

PROJECT_DIR = Path(__file__).resolve().parent

SELECTED_STAGE = "trainval"

STAGE = os.environ.get("CARMA_STAGE", SELECTED_STAGE).strip().lower()

FREEZE_MODULES = os.environ.get("CARMA_FREEZE_MODULES", os.environ.get("FREEZE_MODULES", "")).strip()

os.environ.setdefault(
    "RESUME",
    str(PROJECT_DIR / "checkpoints" / "CARMA_map0.4922.pth"),
)

DEFAULT_TRAINVAL_ROOT = os.environ.get(
    "CARMA_TRAINVAL_ROOT",
    os.environ.get("NUSCENES_DATAROOT",
                   str(PROJECT_DIR / "data" / "nuscenes"/ "v1.0-mini")),
)
DEFAULT_TRAINVAL_VERSION = os.environ.get(
    "CARMA_TRAINVAL_VERSION",
    os.environ.get("NUSCENES_VERSION", "v1.0-mini"),
)


PROFILES: Dict[str, Dict[str, str]] = {

    "trainval": {
        'NUM_WORKERS': '0',
        'BEV_H': '192',
        'BEV_W': '192',
        'BEV_STEP': '0.5333333333333333',
        'ATTN_DOWNSAMPLE': '6',


        'IMG_H': '320',
        'IMG_W': '896',
        'MAX_RADAR_POINTS': '3000',
        'NUM_RADAR_SWEEPS': '1',
        'RADAR_IN_FEATURES': '13',
        'USE_RADAR_TEMPORAL_ALIGNMENT': '1',
        'RADAR_DEPTH_HINT_MAX_POINTS': '2048',
        'DEFORMABLE_ALIGN_MAX_OFFSET': '2.0',
        'RADAR_TEMP_ALIGN_MAX_SHIFT': '3.0',
        'RADAR_TEMP_ALIGN_SIGN': '1.0',
        'CAMERA_BACKBONE': 'resnet50',
        'RESET_BEST_MAP_ON_RESUME': '0',
        'USE_CAMERA_BEV_TRANSFORMER': '1',
        'CAMERA_BEV_TRANSFORMER_LAYERS': '1',
        'CAMERA_BEV_TRANSFORMER_WINDOW': '8',
        'CAMERA_BEV_TRANSFORMER_HEADS': '4',
        'CAMERA_BEV_TRANSFORMER_MLP_RATIO': '2.0',
        'CAMERA_BEV_TRANSFORMER_DROPOUT': '0.05',
        'CAMERA_BEV_TRANSFORMER_INIT': '-4.0',
        'USE_BEV_TRANSFORMER': '1',
        'BEV_TRANSFORMER_LAYERS': '1',
        'BEV_TRANSFORMER_WINDOW': '8',
        'BEV_TRANSFORMER_HEADS': '4',
        'BEV_TRANSFORMER_MLP_RATIO': '2.0',
        'BEV_TRANSFORMER_DROPOUT': '0.05',
        'BEV_TRANSFORMER_INIT': '-4.0',
        'USE_CAMERA_GUIDED_FUSION': '1',
        'CAM_GUIDED_FUSION_INIT': '-1.0',


        'RESET_CAMERA_GUIDED_ALPHA_ON_RESUME': '1',
        'CAM_GUIDED_FUSION_DETACH_HEAT': '1',
        'CAM_GUIDED_FUSION_DETACH_CAM_BEV': '0',
        'CAM_GUIDED_CLASS_WEIGHTS': '0.70,0.45,0.45,0.50,0.35,1.00,1.20,1.20,1.60,1.30',
        'HEATMAP_CLASS_WEIGHTS': '1.0,2.5,3.0,2.5,3.0,1.2,2.2,2.2,2.0,2.2',
        'HEATMAP_CLASS_NEG_WEIGHT_FACTOR': '0.10',
        'CAM_GUIDED_OBJ_POWER': '0.75',
        'CAM_GUIDED_PRIOR_FLOOR': '0.0',
        'CAM_BEV_SCORE_CLASS_WEIGHTS': '1',
        'CAM_BEV_SCORE_CLASS_WEIGHTS_VALUES': '0.60,0.35,0.35,0.40,0.30,0.90,1.10,1.10,1.50,1.20',
        'RADAR_GATE_BIAS': '0.0',
        'CAM_RESIDUAL_INIT': '-0.8',
        'RADAR_RESIDUAL_INIT': '-0.8',
        'USE_CAMERA_BEV_BACKBONE': '1',
        'DEPTH_NET_CHANNELS': '256',
        'DEPTH_NET_BLOCKS': '4',
        'DEPTH_NET_DROPOUT': '0.05',
        'CAM_BEV_BB_CHANNELS': '96',
        'CAM_BEV_BB_BLOCKS': '2',
        'CAM_BEV_BB_DILATIONS': '1,2,4',
        'CAM_BEV_HEAD_HIDDEN': '96',
        'USE_CAMERA_BEV_DEPTH_GATE': '0',
        'CAM_BEV_DEPTH_GATE_SOFT_MIN': '0.50',
        'USE_CAMERA_BEV_OBJECT_PRIOR': '1',
        'CAM_BEV_OBJECT_PRIOR_FLOOR': '0.65',
        'CAM_BEV_OBJECT_PRIOR_INIT': '-1.0',
        'CAM_SEM_BRIDGE_COMPACT_MASK': '1',
        'CAM_SEM_BRIDGE_MASK_THR': '0.35',
        'CAM_SEM_BRIDGE_MASK_SHARP': '12.0',
        'CAM_SEM_BRIDGE_LOCAL_GATE': '1',
        'CAM_SEM_BRIDGE_LOCAL_KERNEL': '5',
        'CAM_SEM_BRIDGE_GATE_FLOOR': '0.10',
        'DEPTH_AUX_LABEL_SMOOTHING': '0.02',
        'DEPTH_AUX_L1_WEIGHT': '0.25',
        'DEPTH_AUX_L1_BETA_M': '2.0',
        'DEPTH_AUX_LIDAR_OBJECT_MASK_ONLY': '0',
        'DEPTH_AUX_OBJECT_MARGIN_M': '0.80',
        'DEPTH_AUX_OBJECT_Z_MARGIN_M': '0.50',
        'DEPTH_AUX_MIN_POINTS': '1',
        'DEPTH_AUX_METRIC_ACC_THR_M': '2.0',
        'DEPTH_AUX_HARD_CE_WEIGHT': '0.25',
        'DEPTH_AUX_SOFT_CE_WEIGHT': '1.00',
        'DEPTH_AUX_SOFT_SIGMA_BINS': '1.50',
        'DEPTH_AUX_EXPECTED_TEMP': '0.30',
        'BATCH_SIZE': '1',
        'LR': '8e-5',
        'WEIGHT_DECAY': '1e-2',
        'GRAD_CLIP': '5.0',
        'AMP': '1',
        'GRAD_ACCUM_STEPS': '2',
        'USE_GROUPNORM_BEV_HEADS': '1',
        'USE_GRADIENT_CHECKPOINTING': '1',
        'EMPTY_CACHE_INTERVAL': '0',
        'EPOCHS': '150',
        'TRAIN_STAGE_AUTO_LOSS_WEIGHTS': '1',
        'TRAIN_STAGE_FREEZE_EVAL': '1',
        'TRAIN_STAGE_LOAD_OPTIMIZER': '0',
        'CARMA_FREEZE_MODULES': FREEZE_MODULES,
        'FREEZE_MODULES_EVAL': '1',
        'FREEZE_MODULES_STRICT': '0',
        'VAL_MAX_BATCHES': '0',
        'VAL_LOSS_ON_RAW_HEAD': '1',
        'VAL_DECODE_HEAT': 'raw',
        'VAL_SCORE_THRESHOLDS': '0.05,0.10,0.15,0.20,0.30,0.40,0.50',
        'TRAIN_EVAL_INTERVAL': '0',
        'TRAIN_EVAL_MAX_BATCHES': '8',
        'VIZ_NUM_SAMPLES': '1',
        'VIZ_SAMPLE_MODE': 'random',
        'SCORE_THRESHOLD': '0.40',
        'VIZ_SCORE_THRESHOLD': '0.40',
        'POST_CENTER_NMS': '1',
        'POST_NMS_SAME_CLASS_RADIUS': '0.60',
        'POST_NMS_VEHICLE_SAME_RADIUS': '0.80',
        'POST_NMS_VEHICLE_CROSS_RADIUS': '1.10',
        'POST_NMS_VRU_SAME_RADIUS': '0.45',
        'POST_NMS_BARRIER_RADIUS': '0.50',
        'POST_NMS_TRAFFIC_CONE_RADIUS': '0.35',
        'CAM2D_HARD_NEG_FRACTION': '0.05',
        'CAM2D_HARD_NEG_MIN': '2048',
        'CAM2D_HARD_NEG_WEIGHT': '1.0',
        'USE_CLASS_SIZE_PRIOR': '1',
        'BOX_Z_MODE': 'bottom',
        'USE_DECOUPLED_BOX_HEAD': '1',
        'BEV_REGRESSION_DISK': '1',
        'BEV_REGRESSION_RADIUS': '1',
        'BEV_REGRESSION_MAX_RADIUS': '2',
        'BEV_REGRESSION_EDGE_WEIGHT': '0.30',
        'MAIN_REG_WEIGHT': '1.0',
        'REG_LOSS_CODE_WEIGHTS': '2.0,2.0,2.0,1.5,1.5,2.0,2.0,2.0,0.10,0.10',
        'YAW_LOSS_WEIGHT': '3.0',
        'NEAR_EGO_LOSS': '1',
        'NEAR_EGO_LOSS_MAX_DIST': '8.0',
        'NEAR_EGO_HM_BOOST': '2.0',
        'NEAR_EGO_REG_BOOST': '2.0',
        'NEAR_EGO_NEG_FACTOR': '0.0',
        'USE_MODALITY_DROPOUT': '1',
        'MODALITY_DROPOUT_STAGES': 'fusion,all',
        'MODALITY_DROPOUT_MAX_TOTAL': '0.50',
        'RADAR_DROPOUT_PROB': '0.15',
        'CAMERA_DROPOUT_PROB': '0.03',
        'USE_CANDIDATE_VERIFIER_HEAD': '1',
        'USE_CANDIDATE_VERIFIER_AT_INFERENCE': '1',
        'CANDIDATE_VERIFIER_CLASSES': 'pedestrian,bicycle,traffic_cone,barrier,motorcycle',
        'CANDIDATE_VERIFIER_LOSS_WEIGHT': '0.06',
        'CANDIDATE_VERIFIER_SCORE_POWER': '0.75',
        'CANDIDATE_VERIFIER_MODE': 'soft',
        'CANDIDATE_VERIFIER_FLOOR': '0.80',
        'CANDIDATE_VERIFIER_MIN_HEAT_SCORE': '0.25',
        'CANDIDATE_VERIFIER_HARD_NEG_SCORE_THR': '0.15',
        'CANDIDATE_VERIFIER_HARD_NEG_TOPK': '192',
        'CANDIDATE_VERIFIER_HARD_NEG_MIN': '32',
        'CANDIDATE_VERIFIER_POS_WEIGHT': '2.0',
        'CANDIDATE_VERIFIER_NEG_WEIGHT': '1.0',
        'CANDIDATE_VERIFIER_VIZ_CLASSES': 'pedestrian,bicycle,traffic_cone,barrier,motorcycle',
        'CANDIDATE_VERIFIER_VIZ_MAX_CLASSES': '5',
        'USE_CBGS': '0',
        'USE_LIDAR_AUX': '1',
        'USE_CAMERA_LIDAR_FOCUS_AUX': '1',
        'USE_CAMERA_2D_AUX': '1',
        'USE_DEPTH_AUX': '1',
        'USE_CAMERA_BEV_DET_AUX': '1',
        'USE_CAMERA_BEV_SCORE_FUSION': '1',
        'USE_QUALITY_HEAD': '1',
        'USE_SMALL_OBJECT_RESCUE': '1',
        'SMALL_RESCUE_DURING_TRAIN': '1',
        'SMALL_RESCUE_AT_INFERENCE': '1',
        'TRAIN_STAGE': 'all',
        'CAM_SEM_HIDDEN': '192',
        'LIDAR_AUX_WEIGHT': '0.04',
        'LIDAR_AUX_OBJECT_MASK_ONLY': '1',
        'CAMERA_LIDAR_FOCUS_WEIGHT': '0.08',
        'CAM2D_WEIGHT': '0.020',
        'USE_CAMERA_2D_BOX_AUX': '0',
        'CAM2D_BOX_WEIGHT': '0.015',
        'CAM2D_BOX_BETA': '0.05',
        'CAM2D_BOX_VIZ_SCORE_THR': '0.25',
        'CAM2D_BOX_VIZ_TOPK': '60',
        'CAM2D_POS_LOSS_WEIGHT': '1.0',
        'CAM2D_NEG_LOSS_WEIGHT': '0.80',
        'CAM2D_NEG_NORMALIZER': 'neg',
        'CAM2D_BG_SUPPRESS_WEIGHT': '1.5',
        'CAM2D_BG_SUPPRESS_THR': '0.03',
        'CAM2D_MEAN_PROB_WEIGHT': '0.10',
        'USE_CAMERA_2D_MASK_AUX': '1',
        'CAM2D_MASK_WEIGHT': '0.05',
        'CAM2D_MASK_POS_WEIGHT': '3.0',
        'CAM2D_MASK_DICE_WEIGHT': '0.75',
        'RESET_CAMERA_2D_AUX_ON_RESUME': '0',
        'DEPTH_AUX_WEIGHT': '0.5',
        'CAMERA_BEV_DET_WEIGHT': '0.15',
        'CAM_BEV_SCORE_FUSION_DURING_TRAIN': '1',
        'CAM_BEV_SCORE_FUSION_WEIGHT': '0.06',
        'QUALITY_LOSS_WEIGHT': '0.10',
        'QUALITY_SCORE_POWER': '0.25',
        'QUALITY_SCORE_FLOOR': '0.75',
        'SMALL_RESCUE_WEIGHT': '0.08',
        'SMALL_RESCUE_LOSS_WEIGHT': '0.08',
        'NUSCENES_DATAROOT': DEFAULT_TRAINVAL_ROOT,
        'NUSCENES_VERSION': DEFAULT_TRAINVAL_VERSION,
        'CHECKPOINT_DIR': str(PROJECT_DIR / "checkpoints"),
        'TRAIN_MAX_SAMPLES': '0',
        'VAL_MAX_SAMPLES': '0',
        'TRAIN_DATASET_PERCENT': '0',
        'DATASET_SUBSET_SEED': '42',
        'VAL_DATASET_PERCENT': '0',
        'VALIDATE_ON_TRAIN': '0',
        'VISUALIZE_ON_TRAIN': '0',
        'DATASET_SUBSET_MODE': 'random',
        'VAL_INTERVAL': '1',
        'VIZ_INTERVAL': '1',
        'SAVE_INTERVAL': '1',
        'CAM2D_MASK_FOCAL_WEIGHT': '0.35',
        'CAM2D_MASK_HARD_NEG_WEIGHT': '0.25',
        'CAM_SEM_BRIDGE_USE_MASK': '1',
        'CAM_SEM_BRIDGE_MASK_WEIGHT': '0.5',
    },

}





# -----------------------------------------------------------------------------
# Name: trainval_slim
# Type: Training Profile
# Description: Trains the compact MobileNetV3-based CARMA variant from model_fusion_slim.py.
# -----------------------------------------------------------------------------
PROFILES["trainval_slim"] = {
    **PROFILES["trainval"],

    "CARMA_MODEL": "slim",
    "RESUME": "",
    "CHECKPOINT_DIR": str(PROJECT_DIR / "checkpoints_slim"),

    "SLIM_CAMERA_BACKBONE": "mobilenet_v3_large",
    "SLIM_CAMERA_PRETRAINED": "1",
    "SLIM_FPN_CHANNELS": "96",
    "SLIM_DEPTH_CHANNELS": "96",
    "SLIM_DEPTH_BLOCKS": "1",
    "SLIM_LSS_CHANNELS": "24",
    "SLIM_CAMERA_BEV_CHANNELS": "32",
    "SLIM_CAMERA_BEV_BACKBONE_CHANNELS": "48",
    "SLIM_RADAR_CH1": "24",
    "SLIM_RADAR_CH2": "48",
    "SLIM_RADAR_CH3": "64",
    "SLIM_RCS_EMBED_CHANNELS": "24",
    "SLIM_RADAR_OUT_CHANNELS": "64",
    "SLIM_FUSION_CHANNELS": "48",
    "SLIM_FUSION_HEADS": "4",
    "SLIM_ATTN_DOWNSAMPLE": "6",
    "SLIM_HEAD_CHANNELS": "32",

    "USE_LIDAR_AUX": "0",
    "USE_CAMERA_LIDAR_FOCUS_AUX": "0",
    "USE_CAMERA_2D_AUX": "0",
    "USE_CAMERA_2D_BOX_AUX": "0",
    "USE_CAMERA_2D_MASK_AUX": "0",
    "USE_CAMERA_BEV_DET_AUX": "0",
    "USE_CAMERA_BEV_SCORE_FUSION": "0",
    "USE_CAMERA_GUIDED_FUSION": "0",
    "USE_QUALITY_HEAD": "0",
    "USE_CANDIDATE_VERIFIER_HEAD": "0",
    "USE_CANDIDATE_VERIFIER_AT_INFERENCE": "0",
    "USE_SMALL_OBJECT_RESCUE": "0",

    "USE_DEPTH_AUX": "1",
    "DEPTH_AUX_WEIGHT": "0.25",
    "TRAIN_STAGE": "all",
    "TRAIN_STAGE_LOAD_OPTIMIZER": "0",
    "RESET_BEST_MAP_ON_RESUME": "1",

    "LR": "1e-4",
    "WEIGHT_DECAY": "1e-2",
    "BATCH_SIZE": "1",
    "GRAD_ACCUM_STEPS": "2",
    "USE_GRADIENT_CHECKPOINTING": "0",
    "EPOCHS": "80",

    "VAL_DECODE_HEAT": "raw",
    "SCORE_THRESHOLD": "0.30",
    "VIZ_SCORE_THRESHOLD": "0.30",
}


PROFILES["trainval_one_epoch_on_val"] = {
    **PROFILES["trainval"],


    "TRAIN_SCENE_SPLIT": "val",
    "VAL_SCENE_SPLIT": "val",


    "VALIDATE_ON_TRAIN": "0",
    "VISUALIZE_ON_TRAIN": "0",


    "USE_CBGS": "0",


    "TRAIN_MAX_SAMPLES": "1",
    "VAL_MAX_SAMPLES": "1",
    "TRAIN_DATASET_PERCENT": "0",
    "VAL_DATASET_PERCENT": "0",
    "DATASET_SUBSET_MODE": "first",


    "TRAIN_STAGE_LOAD_OPTIMIZER": "0",
    "LR": "1e-5",


    "RESET_CAMERA_GUIDED_ALPHA_ON_RESUME": "0",


    "EPOCHS": "99",
}

# -----------------------------------------------------------------------------
# Name: apply_profile
# Type: Function
# Description: Applies a named training profile to environment variables before config is imported.
# -----------------------------------------------------------------------------
# Profesorul cu camera + LiDAR + radar (varianta A: concatenare LiDAR + radar inainte de CAMF).
# Porneste din checkpoint-ul CARMA: modulele CARMA se incarca, doar ramura LiDAR e noua.
# Pasul 1: TRAIN_STAGE=lidar        -> se antreneaza doar ramura LiDAR + fuziunea LiDAR/radar
# Pasul 2: TRAIN_STAGE=lidar_fusion -> + CAMF, neck, head (learning rate mai mic)
PROFILES["teacher_clr"] = {
    **PROFILES["trainval"],
    "CARMA_MODEL": "teacher",
    "USE_LIDAR_INPUT": "1",
    "LIDAR_BEV_SCALE": "2",
    "LIDAR_NUM_SWEEPS": "1",
    "LIDAR_SLICE_EDGES": "-0.4,0.15,0.6,1.3,3.0",
    "LIDAR_INTENSITY_MAX": "255",
    "TRAIN_STAGE": "lidar",
    "RADAR_DROPOUT_PROB": "0",
    "CAMERA_DROPOUT_PROB": "0",
    "TRAIN_STAGE_LOAD_OPTIMIZER": "0",
    "RESET_BEST_MAP_ON_RESUME": "1",
    "RESET_CAMERA_GUIDED_ALPHA_ON_RESUME": "0",
    "RESUME": str(PROJECT_DIR / "checkpoints" / "CARMA_map0.4922.pth"),
    # EPOCHS e epoca ȚINTĂ, nu numărul de epoci în plus: CARMA e la epoca 105 -> 113 = 8 epoci noi
    "EPOCHS": "113",
    # folder separat pe etapă; {TRAIN_STAGE} se înlocuiește după CARMA_OVERRIDES (ex. teacher_clr_lidar)
    "CHECKPOINT_DIR": str(PROJECT_DIR / "checkpoints" / "teacher_clr_{TRAIN_STAGE}"),
    # dacă folderul rulării are deja un checkpoint valid, continuă de acolo (după o întrerupere)
    "RESUME_FROM_RUN_DIR": "1",
}


_TRUTHY = {"1", "true", "yes", "on"}


def apply_overrides() -> None:
    """Aplică CARMA_OVERRIDES DUPĂ profil (profilul scrie peste variabilele de mediu obișnuite).

    Format: "CHEIE=valoare;CHEIE=valoare" (separator ';', pentru că unele valori conțin virgule,
    ex. LIDAR_SLICE_EDGES). Apoi înlocuiește {TRAIN_STAGE} din CHECKPOINT_DIR.
    """
    raw = os.environ.get("CARMA_OVERRIDES", "").strip()
    if raw:
        print("CARMA_OVERRIDES (aplicate după profil):")
        for item in raw.split(";"):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"CARMA_OVERRIDES: element fără '=': {item!r}")
            key, value = item.split("=", 1)
            os.environ[key.strip()] = value.strip()
            print(f"  {key.strip()}={value.strip()}")
    ckpt_dir = os.environ.get("CHECKPOINT_DIR", "")
    if "{TRAIN_STAGE}" in ckpt_dir:
        os.environ["CHECKPOINT_DIR"] = ckpt_dir.replace("{TRAIN_STAGE}", os.environ.get("TRAIN_STAGE", "all"))
        print(f"  CHECKPOINT_DIR={os.environ['CHECKPOINT_DIR']}")


def _checkpoint_is_finite(path: str) -> bool:
    try:
        import torch
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else {}
        for v in state.values():
            if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
                return False
        return True
    except Exception as e:
        print(f"[WARN] Nu pot citi checkpoint-ul {path}: {e}")
        return False


def resume_from_run_dir() -> None:
    """Cu RESUME_FROM_RUN_DIR=1: dacă CHECKPOINT_DIR are deja un checkpoint valid al ACESTEI rulări,
    RESUME trece pe el (în loc de checkpoint-ul de pornire, ex. CARMA) și se reîncarcă și
    optimizerul/scheduler-ul (RESUME_LOAD_OPTIMIZER=1), ca LR-ul să continue de unde a rămas."""
    if os.environ.get("RESUME_FROM_RUN_DIR", "0").strip().lower() not in _TRUTHY:
        return
    ckpt_dir = Path(os.environ.get("CHECKPOINT_DIR", ""))
    if not ckpt_dir.is_dir():
        print(f"[RESUME] Folder nou ({ckpt_dir}); pornesc din RESUME={os.environ.get('RESUME')}")
        return
    candidates = [ckpt_dir / os.environ.get("CHECKPOINT_LAST_FILENAME", "checkpoint_last.pth"),
                  ckpt_dir / os.environ.get("CHECKPOINT_PRELAST_FILENAME", "checkpoint_prelast.pth")]
    candidates += sorted(ckpt_dir.glob("epoch_*.pth"), reverse=True)
    for path in candidates:
        if path.is_file() and _checkpoint_is_finite(str(path)):
            os.environ["RESUME"] = str(path)
            os.environ["RESUME_LOAD_OPTIMIZER"] = "1"
            # aceeași rulare: păstrăm cel mai bun mAP de până acum, nu îl resetăm
            os.environ["RESET_BEST_MAP_ON_RESUME"] = "0"
            print(f"[RESUME] Continui rularea din {path} (cu optimizer/scheduler)")
            return
    print(f"[RESUME] Niciun checkpoint valid în {ckpt_dir}; pornesc din RESUME={os.environ.get('RESUME')}")


def apply_profile(stage: str) -> None:
    if stage not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unknown stage: {stage!r}. Valid options: {valid}")

    env = dict(PROFILES[stage])

    for key, value in env.items():
        os.environ[key] = str(value)

    print("=" * 80)
    print(f"CARMA training profile: {stage}")
    print("=" * 80)
    important = [
        "NUSCENES_DATAROOT", "NUSCENES_VERSION",
        "CARMA_MODEL",
        "TRAIN_STAGE", "CARMA_FREEZE_MODULES", "FREEZE_MODULES_EVAL",
        "TRAIN_MAX_SAMPLES", "VAL_MAX_SAMPLES", "TRAIN_DATASET_PERCENT", "VAL_DATASET_PERCENT",
        "VALIDATE_ON_TRAIN", "VISUALIZE_ON_TRAIN", "VAL_INTERVAL", "VIZ_INTERVAL", "SAVE_INTERVAL",
        "LR", "BATCH_SIZE", "GRAD_ACCUM_STEPS", "USE_CBGS", "USE_GRADIENT_CHECKPOINTING",
        "IMG_H", "IMG_W", "CAMERA_BACKBONE",
        "BEV_H", "BEV_W", "BEV_STEP", "ATTN_DOWNSAMPLE", "RADAR_IN_FEATURES",
        "MAX_RADAR_POINTS", "NUM_RADAR_SWEEPS",
        "DEPTH_MIN", "DEPTH_MAX", "DEPTH_STEP",
        "FUSION_NUM_LAYERS", "FUSION_NUM_HEADS",
        "USE_RADAR_TEMPORAL_ALIGNMENT", "RADAR_TEMP_ALIGN_MAX_SHIFT", "RADAR_TEMP_ALIGN_SIGN",
        "USE_CAMERA_SEMANTIC_BRIDGE",
        "USE_CAMERA_BEV_BACKBONE", "DEPTH_NET_CHANNELS", "DEPTH_NET_BLOCKS",
        "CAM_BEV_BB_CHANNELS", "CAM_BEV_BB_BLOCKS", "CAM_BEV_HEAD_HIDDEN",
        "USE_LIDAR_AUX",
        "USE_CAMERA_LIDAR_FOCUS_AUX",
        "USE_CAMERA_2D_AUX", "USE_CAMERA_2D_BOX_AUX", "CAM2D_BOX_WEIGHT", "USE_CAMERA_2D_MASK_AUX", "CAM2D_MASK_WEIGHT", "CAM_SEM_OBJ_WEIGHT",
        "USE_DEPTH_AUX", "USE_CAMERA_BEV_DET_AUX",
        "USE_CAMERA_BEV_SCORE_FUSION", "USE_QUALITY_HEAD", "USE_SMALL_OBJECT_RESCUE",
        "CAM2D_NEG_LOSS_WEIGHT", "CAM2D_HARD_NEG_WEIGHT",
        "USE_CLASS_SIZE_PRIOR", "BOX_Z_MODE", "USE_DECOUPLED_BOX_HEAD",
        "BEV_REGRESSION_DISK", "BEV_REGRESSION_RADIUS", "BEV_REGRESSION_EDGE_WEIGHT",
        "MAIN_REG_WEIGHT", "REG_LOSS_CODE_WEIGHTS", "YAW_LOSS_WEIGHT",
        "USE_MODALITY_DROPOUT", "MODALITY_DROPOUT_STAGES", "RADAR_DROPOUT_PROB", "CAMERA_DROPOUT_PROB",
        "USE_CAMERA_GUIDED_FUSION", "CAM_GUIDED_FUSION_INIT", "RESET_CAMERA_GUIDED_ALPHA_ON_RESUME", "RADAR_GATE_BIAS", "CAM_RESIDUAL_INIT", "RADAR_RESIDUAL_INIT",
        "USE_CAMERA_BEV_TRANSFORMER", "CAMERA_BEV_TRANSFORMER_LAYERS", "USE_BEV_TRANSFORMER", "BEV_TRANSFORMER_LAYERS",
    ]
    for key in important:
        print(f"  {key}={os.environ.get(key)}")
    print("=" * 80)


# -----------------------------------------------------------------------------
# Name: patch_train_stage_for_bev_neck
# Type: Function
# Description: Patches train-stage logic so selected profiles can fine-tune BEV neck modules correctly.
# -----------------------------------------------------------------------------
def patch_train_stage_for_bev_neck(train_module) -> None:


    # -----------------------------------------------------------------------------
    # Name: patch_train_stage_for_bev_neck._patched_apply_train_stage
    # Type: Function
    # Description: Wraps the train-stage selector with project-specific module enable rules.
    # -----------------------------------------------------------------------------
    def _patched_apply_train_stage(model):
        stage = train_module._canonical_stage_name(train_module._as_stage_name())
        stage_modules = {
            "all": None,
            "camera2d": [
                "camera_encoder.stem", "camera_encoder.layer1", "camera_encoder.layer2",
                "camera_encoder.layer3", "camera_encoder.layer4", "camera_encoder.fpn",
                "camera_encoder.semantic_head",
            ],
            "depth": [
                "camera_encoder.stem", "camera_encoder.layer1", "camera_encoder.layer2",
                "camera_encoder.layer3", "camera_encoder.layer4", "camera_encoder.fpn",
                "camera_encoder.depth_net",
            ],
            "camera_bev": ["camera_encoder", "camera_bev_transformer", "camera_bev_head"],


            "radar": ["radar_encoder", "camf", "bev_neck", "bev_transformer", "camera_guided_fusion", "head"],
            "fusion": ["camf", "bev_neck", "bev_transformer", "camera_guided_fusion", "head"],
            "main_head": ["bev_neck", "bev_transformer", "camera_guided_fusion", "head"],

            "verifier": ["head.candidate_verifier"],
            "radar_encoder": ["radar_encoder"],
            # profesorul cu LiDAR (CARMA_MODEL=teacher): întâi doar ramura LiDAR, apoi și fuziunea + head-ul
            "lidar": ["radar_encoder.lidar_encoder", "radar_encoder.range_fusion"],
            "lidar_fusion": [
                "radar_encoder.lidar_encoder", "radar_encoder.range_fusion",
                "camf", "bev_neck", "bev_transformer", "camera_guided_fusion", "head",
            ],
            "camf_gate": ["camf.modality_gate", "camf.camera_alpha", "camf.radar_alpha"],
            "heads": [
                "bev_neck", "bev_transformer", "camera_guided_fusion", "head",
                "camera_bev_transformer", "camera_bev_head", "small_object_head",
                "lidar_aux_head", "camera_lidar_focus_head",
            ],
        }
        if stage not in stage_modules:
            valid = ", ".join(sorted(stage_modules.keys()))
            raise ValueError(f"Unknown TRAIN_STAGE: {stage}. Valid options: {valid}")

        if stage == "all":
            train_module._set_requires_grad(model, True)
            return stage, ["model.*"]

        train_module._freeze_all(model)
        enabled_paths = []

        named_params = dict(model.named_parameters())

        for path in stage_modules[stage]:
            obj = train_module._get_module_by_path(model, path)

            if obj is None and path in named_params:
                obj = named_params[path]

            if obj is None:
                continue

            if hasattr(obj, "parameters") and callable(obj.parameters):
                train_module._set_requires_grad(obj, True)
                enabled_paths.append(path)
            elif hasattr(obj, "requires_grad"):
                obj.requires_grad_(True)
                enabled_paths.append(path)

        return stage, enabled_paths

    train_module._apply_train_stage = _patched_apply_train_stage


# -----------------------------------------------------------------------------
# Name: main
# Type: Function
# Description: Runs the script entry point for profile bootstrap and logging wrapper for training runs.
# -----------------------------------------------------------------------------
def main() -> None:
    apply_profile(STAGE)
    apply_overrides()
    resume_from_run_dir()

    import train as train_module

    patch_train_stage_for_bev_neck(train_module)

    train_module.train()


# -----------------------------------------------------------------------------
# Name: SummaryMetricLogger
# Type: Class
# Description: Extracts train and validation metrics from console output and writes compact summaries.
# -----------------------------------------------------------------------------
class SummaryMetricLogger:

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger.__init__
    # Type: Method
    # Description: Initializes SummaryMetricLogger with the layers, buffers, or state needed by profile bootstrap and logging wrapper for training runs.
    # -----------------------------------------------------------------------------
    def __init__(self, log_dir: Path, stage: str):
        self.stage = str(stage)
        self.txt_path = log_dir / "main_metrics.txt"
        self._buffer = ""

        self.txt_path.parent.mkdir(parents=True, exist_ok=True)


        if (not self.txt_path.exists()) or self.txt_path.stat().st_size == 0:
            with open(self.txt_path, "a", encoding="utf-8") as f:
                f.write("# CARMA main metrics log\n")
                f.write("# Continues automatically across runs and stages.\n\n")


        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write("\n" + "-" * 120 + "\n")
            f.write(f"RUN START | time={now} | stage={self.stage} | pid={os.getpid()}\n")
            f.write("-" * 120 + "\n")

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger._num
    # Type: Method
    # Description: Extracts a numeric metric value from a regex match or text fragment for logging.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _num(x, default=""):
        if x is None:
            return default
        try:
            return float(x)
        except Exception:
            return default

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger._kv_pairs
    # Type: Method
    # Description: Extrage perechi de forma: loss=1.23 hm=4.56 mAP@2m=0.1234 TP=123 for profile bootstrap and logging wrapper for training runs.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _kv_pairs(line: str):


        out = {}
        pattern = r"([A-Za-z_][A-Za-z0-9_@.]*)=([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)"
        for k, v in re.findall(pattern, line):
            out[k] = v
        return out

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger.feed
    # Type: Method
    # Description: Primeste bucati de stdout/stderr for profile bootstrap and logging wrapper for training runs.
    # -----------------------------------------------------------------------------
    def feed(self, data: str):


        self._buffer += data
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self.process_line(line.strip())

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger.process_line
    # Type: Method
    # Description: Routes one console line to train or validation metric parsers.
    # -----------------------------------------------------------------------------
    def process_line(self, line: str):
        if not line:
            return

        if line.startswith("Epoch ") and " | Iter " in line and "loss=" in line:
            self._log_train_line(line)
        elif line.startswith("Val Epoch "):
            self._log_val_line(line)

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger._append
    # Type: Method
    # Description: Adds one parsed metric row to the in-memory summary buffer.
    # -----------------------------------------------------------------------------
    def _append(self, txt_line: str, row: dict):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(f"{now} | {txt_line}\n")

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger._log_train_line
    # Type: Method
    # Description: Extracts and stores training loss, learning rate, and iteration metrics from a log line.
    # -----------------------------------------------------------------------------
    def _log_train_line(self, line: str):


        m = re.search(r"Epoch\s+(\d+)/(\d+)\s+\|\s+Iter\s+(\d+)/(\d+)", line)
        if not m:
            return

        epoch, total_epochs, it, total_it = m.groups()
        kv = self._kv_pairs(line)

        row = {
            "kind": "TRAIN",
            "epoch": epoch,
            "total_epochs": total_epochs,
            "iter": it,
            "total_iter": total_it,
            "loss": kv.get("loss", ""),
            "hm": kv.get("hm", ""),
            "reg": kv.get("reg", ""),
            "lidar": kv.get("lidar", ""),
            "road": kv.get("road", ""),
            "cam_focus": kv.get("cam_focus", ""),
            "cam2d": kv.get("cam2d", ""),
            "depth": kv.get("depth", ""),
            "cam_bev": kv.get("cam_bev", ""),
            "qual": kv.get("qual", ""),
            "small": kv.get("small", ""),
            "lr": kv.get("lr", ""),
            "raw": line,
        }

        txt = (
            f"TRAIN | stage={self.stage} | epoch={epoch}/{total_epochs} | "
            f"iter={it}/{total_it} | "
            f"loss={row['loss']} hm={row['hm']} reg={row['reg']} "
            f"cam2d={row['cam2d']} depth={row['depth']} cam_bev={row['cam_bev']} "
            f"qual={row['qual']} lr={row['lr']}"
        )
        self._append(txt, row)

    # -----------------------------------------------------------------------------
    # Name: SummaryMetricLogger._log_val_line
    # Type: Method
    # Description: Extracts and stores validation metrics from a validation summary line.
    # -----------------------------------------------------------------------------
    def _log_val_line(self, line: str):


        m = re.search(r"Val Epoch\s+(\d+)", line)
        if not m:
            return

        epoch = m.group(1)
        kv = self._kv_pairs(line)


        precision = ""
        for k, v in kv.items():
            if k.startswith("P@"):
                precision = v
                break

        row = {
            "kind": "VAL",
            "epoch": str(int(epoch)),
            "val_loss": kv.get("loss", ""),
            "val_hm": kv.get("hm", ""),
            "val_reg": kv.get("reg", ""),
            "precision": precision,
            "recall": kv.get("R", ""),
            "f1": kv.get("F1", ""),
            "mAP": kv.get("mAP@2m", kv.get("mAP", "")),
            "mAP_1m": kv.get("mAP@1m", ""),
            "mAP_2m": kv.get("mAP@2m", ""),
            "mAP_4m": kv.get("mAP@4m", ""),
            "mean_dist": kv.get("mean_dist", ""),
            "tp": kv.get("TP", ""),
            "fp": kv.get("FP", ""),
            "fn": kv.get("FN", ""),
            "raw": line,
        }

        txt = (
            f"VAL   | stage={self.stage} | epoch={int(epoch)} | "
            f"val_loss={row['val_loss']} hm={row['val_hm']} reg={row['val_reg']} | "
            f"P={row['precision']} R={row['recall']} F1={row['f1']} | "
            f"mAP@1m={row['mAP_1m']} mAP@2m={row['mAP_2m']} mAP@4m={row['mAP_4m']} | "
            f"mean_dist={row['mean_dist']} TP={row['tp']} FP={row['fp']} FN={row['fn']}"
        )
        self._append(txt, row)


# -----------------------------------------------------------------------------
# Name: TeeStream
# Type: Class
# Description: Mirrors console output to another stream or log file without losing normal terminal printing.
# -----------------------------------------------------------------------------
class TeeStream:

    # -----------------------------------------------------------------------------
    # Name: TeeStream.__init__
    # Type: Method
    # Description: Initializes TeeStream with the layers, buffers, or state needed by profile bootstrap and logging wrapper for training runs.
    # -----------------------------------------------------------------------------
    def __init__(self, *streams, summary_logger=None):
        self.streams = streams
        self.summary_logger = summary_logger

    # -----------------------------------------------------------------------------
    # Name: TeeStream.write
    # Type: Method
    # Description: Writes console text to every wrapped output stream used by continuous logging.
    # -----------------------------------------------------------------------------
    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass

        if self.summary_logger is not None:
            try:
                self.summary_logger.feed(data)
            except Exception:
                pass

    # -----------------------------------------------------------------------------
    # Name: TeeStream.flush
    # Type: Method
    # Description: Flushes wrapped streams so logs are visible and saved immediately.
    # -----------------------------------------------------------------------------
    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    # -----------------------------------------------------------------------------
    # Name: TeeStream.isatty
    # Type: Method
    # Description: Reports whether the wrapped stream behaves like an interactive terminal.
    # -----------------------------------------------------------------------------
    def isatty(self):
        return False


# -----------------------------------------------------------------------------
# Name: setup_continuous_logging
# Type: Function
# Description: Installs tee logging so training output is saved while still appearing in the console.
# -----------------------------------------------------------------------------
def setup_continuous_logging(stage: str):

    disable = os.environ.get("CARMA_DISABLE_LOG", "0").lower() in {"1", "true", "yes", "on"}
    if disable:
        return None

    log_dir = Path(os.environ.get("CARMA_LOG_DIR", "training_logs"))
    log_dir.mkdir(parents=True, exist_ok=True)


    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    if rank == 0:
        log_path = Path(os.environ.get("CARMA_LOG_FILE", str(log_dir / f"train_{stage}.log")))
    else:
        log_path = Path(os.environ.get("CARMA_LOG_FILE_RANK", str(log_dir / f"train_{stage}_rank{rank}.log")))

    f = open(log_path, "a", encoding="utf-8", buffering=1)

    f.write("\n\n" + "=" * 100 + "\n")
    f.write(f"RUN START: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"STAGE: {stage}\n")
    f.write(f"PID: {os.getpid()} | RANK: {rank} | LOCAL_RANK: {local_rank}\n")
    f.write("=" * 100 + "\n")
    f.flush()

    if rank == 0:
        summary_logger = SummaryMetricLogger(log_dir, stage)
        sys.stdout = TeeStream(sys.__stdout__, f, summary_logger=summary_logger)
        sys.stderr = TeeStream(sys.__stderr__, f, summary_logger=summary_logger)
        print(f"[LOG] Full output saved in append mode: {log_path.resolve()}")
        print(f"[LOG] Main metrics TXT: {(log_dir / 'main_metrics.txt').resolve()}")
        print(f"[LOG] Main metrics CSV: {(log_dir / 'main_metrics.csv').resolve()}")
    else:
        sys.stdout = TeeStream(f)
        sys.stderr = TeeStream(f)

    return f


_LOG_FILE_HANDLE = None


if __name__ == "__main__":
    _LOG_FILE_HANDLE = setup_continuous_logging(STAGE)
    main()
