import os
import json
import hashlib
import pickle
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
from pyquaternion import Quaternion
from config import cfg
from lidar_aux import (
    load_lidar_bev_occ, load_lidar_focus_occ,
    load_camera_2d_heatmaps, load_camera_2d_box_targets, load_camera_2d_instance_masks_from_gt, load_lidar_depth_targets,
    empty_lidar_bev_occ, empty_camera_2d_heatmaps, empty_camera_2d_box_targets, empty_camera_2d_instance_masks,
    empty_lidar_depth_targets,
)
from lidar_input import use_lidar_input, load_lidar_points_ref, rasterize_lidar_bev


# -----------------------------------------------------------------------------
# Name: _gaussian_radius
# Type: Function
# Description: Computes the target heatmap radius from object size and minimum overlap.
# -----------------------------------------------------------------------------
def _gaussian_radius(box_size_bev, min_overlap=None):
    if min_overlap is None:
        min_overlap = cfg.train.gaussian_min_overlap
    h, w = box_size_bev
    a = 1.0
    b = h + w
    c = w * h * (1 - min_overlap) / (1 + min_overlap)
    sq = np.sqrt(max(b ** 2 - 4 * a * c, 0))
    return max(1, int((b + sq) / (2 * a)))


# -----------------------------------------------------------------------------
# Name: _draw_gaussian
# Type: Function
# Description: Writes a Gaussian object center into the BEV detection heatmap target.
# -----------------------------------------------------------------------------
def _draw_gaussian(heatmap, cx, cy, radius):
    H, W = heatmap.shape
    sigma = (2 * radius + 1) / 6.0
    k = np.arange(-radius, radius + 1, dtype=np.float32)
    g1d = np.exp(-k ** 2 / (2 * sigma ** 2))
    g2d = np.outer(g1d, g1d)

    x1, x2 = max(0, cx - radius), min(W, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(H, cy + radius + 1)
    gx1, gx2 = x1 - (cx - radius), x2 - (cx - radius)
    gy1, gy2 = y1 - (cy - radius), y2 - (cy - radius)

    np.maximum(heatmap[y1:y2, x1:x2], g2d[gy1:gy2, gx1:gx2], out=heatmap[y1:y2, x1:x2])


CLASS_NAMES = cfg.head.class_names
CLASS_MAP   = {name: i for i, name in enumerate(CLASS_NAMES)}


# -----------------------------------------------------------------------------
# Name: _class_size_prior_np
# Type: Function
# Description: Returns the configured 3D size prior for one detector class.
# -----------------------------------------------------------------------------
def _class_size_prior_np(cls_idx: int) -> np.ndarray:

    priors = getattr(cfg.head, 'class_size_priors', None)
    if priors is None or int(cls_idx) >= len(priors):
        return np.ones(3, dtype=np.float32)
    return np.asarray(priors[int(cls_idx)], dtype=np.float32).reshape(3)


# -----------------------------------------------------------------------------
# Name: _encode_size_target_np
# Type: Function
# Description: Encodes GT box dimensions as log residuals relative to class-size priors.
# -----------------------------------------------------------------------------
def _encode_size_target_np(cls_idx: int, w: float, l: float, h: float) -> np.ndarray:


    size = np.asarray([w, l, h], dtype=np.float32)
    size = np.maximum(size, 1e-4)
    if bool(getattr(cfg.head, 'use_class_size_prior', True)):
        prior = np.maximum(_class_size_prior_np(cls_idx), 1e-4)
        return np.log(size / prior).astype(np.float32)
    return np.log(size).astype(np.float32)


# -----------------------------------------------------------------------------
# Name: _box_z_target_np
# Type: Function
# Description: Encodes the vertical box channel as bottom-z or center-z depending on configuration.
# -----------------------------------------------------------------------------
def _box_z_target_np(center_z: float, box_h: float) -> float:


    mode = str(getattr(cfg.head, 'box_z_mode', 'bottom')).strip().lower()
    if mode in {'bottom', 'bottom_z', 'base', 'ground'}:
        return float(center_z) - 0.5 * float(box_h)
    return float(center_z)


# -----------------------------------------------------------------------------
# Name: _regression_disk_offsets
# Type: Function
# Description: Builds soft neighboring offsets so regression supervision covers a small disk around centers.
# -----------------------------------------------------------------------------
def _regression_disk_offsets(radius: int, edge_weight: float):


    radius = max(0, int(radius))
    if radius <= 0:
        return [(0, 0, 1.0)]
    edge_weight = float(np.clip(edge_weight, 0.05, 0.49))
    out = []
    sigma = max(float(radius) / 2.0, 0.75)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            d2 = float(dr * dr + dc * dc)
            if d2 > float(radius * radius) + 1e-6:
                continue
            if dr == 0 and dc == 0:
                w = 1.0
            else:

                g = float(np.exp(-d2 / (2.0 * sigma * sigma)))
                w = edge_weight + (0.49 - edge_weight) * g
                w = float(np.clip(w, edge_weight, 0.49))
            out.append((dr, dc, w))
    return out


# -----------------------------------------------------------------------------
# Name: _category_to_class
# Type: Function
# Description: Converts nuScenes category names to detector class indices for target generation.
# -----------------------------------------------------------------------------
def _category_to_class(category_name):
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
        if category_name.startswith(prefix):
            return CLASS_MAP[cls_name]
    return None


# -----------------------------------------------------------------------------
# Name: NuScenesDataset
# Type: Class
# Description: Loads nuScenes camera, radar, LiDAR auxiliary targets, and GT annotations for CARMA training and validation.
# -----------------------------------------------------------------------------
class NuScenesDataset(Dataset):

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset.__init__
    # Type: Method
    # Description: Initializes NuScenesDataset with the layers, buffers, or state needed by nuScenes data pipeline that loads samples and builds detection targets.
    # -----------------------------------------------------------------------------
    def __init__(self, split='train'):
        self.nusc       = NuScenes(version=cfg.data.version, dataroot=cfg.data.data_root, verbose=False)
        self.split      = split
        self.img_h, self.img_w = cfg.data.img_size
        self.bev_h      = cfg.data.bev_h
        self.bev_w      = cfg.data.bev_w
        self.pc_range   = cfg.data.point_cloud_range
        self.max_pts    = cfg.data.max_radar_points
        self.num_sweeps = cfg.data.num_radar_sweeps
        self.img_mean   = np.array(cfg.data.img_mean, dtype=np.float32)
        self.img_std    = np.array(cfg.data.img_std,  dtype=np.float32)

        from nuscenes.utils.splits import create_splits_scenes
        splits = create_splits_scenes()


        requested_split = str(split).strip().lower()
        if requested_split == 'train':
            scene_split = os.environ.get(
                'TRAIN_SCENE_SPLIT',
                os.environ.get('CARMA_TRAIN_SCENE_SPLIT', 'train'),
            )
        elif requested_split == 'val':
            scene_split = os.environ.get(
                'VAL_SCENE_SPLIT',
                os.environ.get('CARMA_VAL_SCENE_SPLIT', 'val'),
            )
        else:
            scene_split = requested_split

        scene_split = str(scene_split).strip().lower()
        aliases = {
            'validation': 'val',
            'valid': 'val',
            'eval': 'val',
            'mini_validation': 'mini_val',
            'mini_valid': 'mini_val',
        }
        scene_split = aliases.get(scene_split, scene_split)

        if cfg.data.version == 'v1.0-mini':
            if scene_split in {'train', 'mini_train'}:
                split_key = 'mini_train'
            elif scene_split in {'val', 'mini_val'}:
                split_key = 'mini_val'
            else:
                raise ValueError(f"Invalid TRAIN/VAL_SCENE_SPLIT for mini: {scene_split!r}")
        else:
            if scene_split in {'train', 'mini_train'}:
                split_key = 'train'
            elif scene_split in {'val', 'mini_val'}:
                split_key = 'val'
            else:
                raise ValueError(f"Invalid TRAIN/VAL_SCENE_SPLIT: {scene_split!r}; use 'train' or 'val'.")

        self.scene_split = scene_split
        self.split_key = split_key
        print(f"[Dataset] requested_split={requested_split} | scene_split={scene_split} | split_key={split_key}")

        scene_names = set(splits[split_key])
        self.samples = [
            s for s in self.nusc.sample
            if self.nusc.get('scene', s['scene_token'])['name'] in scene_names
        ]


        if bool(getattr(cfg.data, 'skip_missing_files', True)):
            self.samples = self._filter_samples_with_missing_files(self.samples)


        self.sample_weights = self._build_sample_weights() if self.split == 'train' else None

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._valid_sample_cache_enabled
    # Type: Method
    # Description: Checks whether filtered valid sample lists should be cached on disk.
    # -----------------------------------------------------------------------------
    def _valid_sample_cache_enabled(self):


        if os.environ.get("CARMA_DISABLE_VALID_SAMPLE_CACHE", "0").strip().lower() in {"1", "true", "yes", "on"}:
            return False
        return bool(getattr(cfg.data, 'valid_sample_cache', True))

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._valid_sample_cache_key
    # Type: Method
    # Description: Builds a cache key that changes when dataset root, split, cameras, or auxiliary-file needs change.
    # -----------------------------------------------------------------------------
    def _valid_sample_cache_key(self, samples):


        needs_lidar = (
            self.split == 'train' and (
                bool(getattr(cfg.train, 'use_lidar_aux', False)) or
                bool(getattr(cfg.train, 'use_camera_lidar_focus_aux', False)) or
                bool(getattr(cfg.train, 'use_depth_aux', False))
            )
        )
        payload = {
            'data_root': os.path.abspath(str(cfg.data.data_root)),
            'version': str(cfg.data.version),
            'split': str(self.split),
            'scene_split': str(getattr(self, 'scene_split', '')),
            'split_key': str(getattr(self, 'split_key', '')),
            'camera_names': list(cfg.data.camera_names),
            'needs_lidar': bool(needs_lidar),
            'num_samples_before_filter': int(len(samples)),
            'first_token': samples[0].get('token', '') if samples else '',
            'last_token': samples[-1].get('token', '') if samples else '',
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.md5(raw.encode('utf-8')).hexdigest()[:16]

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._valid_sample_cache_path
    # Type: Method
    # Description: Resolves the file path where valid-sample cache data is stored.
    # -----------------------------------------------------------------------------
    def _valid_sample_cache_path(self, samples):
        cache_dir = getattr(cfg.data, 'valid_sample_cache_dir', None)
        if not cache_dir:
            cache_dir = os.path.join(str(cfg.data.data_root), "_cache")
        os.makedirs(cache_dir, exist_ok=True)

        key = self._valid_sample_cache_key(samples)
        safe_version = str(cfg.data.version).replace('/', '_').replace('\\', '_')
        return os.path.join(cache_dir, f"valid_samples_{safe_version}_{self.split}_{key}.pkl")

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._load_valid_sample_cache
    # Type: Method
    # Description: Loads cached valid sample tokens to skip expensive missing-file scans.
    # -----------------------------------------------------------------------------
    def _load_valid_sample_cache(self, samples):
        if not self._valid_sample_cache_enabled():
            return None

        if os.environ.get("CARMA_REBUILD_VALID_SAMPLE_CACHE", "0").strip().lower() in {"1", "true", "yes", "on"}:
            print(f"[Dataset] Split '{self.split}': cache rebuild requested from env; rescanning files.")
            return None

        cache_path = self._valid_sample_cache_path(samples)
        if not os.path.isfile(cache_path):
            return None

        try:
            with open(cache_path, "rb") as f:
                data = pickle.load(f)

            if isinstance(data, dict):
                valid_tokens = data.get("valid_sample_tokens", [])
                skipped = int(data.get("skipped", -1))
                total = int(data.get("total", len(samples)))
            else:

                valid_tokens = data
                skipped = -1
                total = len(samples)

            valid_token_set = set(valid_tokens)
            valid = [s for s in samples if s.get('token') in valid_token_set]

            if len(valid) == 0:
                print(f"[Dataset] Split '{self.split}': cache found but empty/incompatible; rescanning.")
                return None

            if skipped >= 0:
                print(
                    f"[Dataset] Split '{self.split}': loading {len(valid)} valid samples from cache "
                    f"out of {total} total | previously skipped={skipped}"
                )
            else:
                print(f"[Dataset] Split '{self.split}': loading {len(valid)} valid samples from cache")

            return valid
        except Exception as e:
            print(f"[WARN] Cannot load valid-sample cache for split '{self.split}': {e}. Rescanning.")
            return None

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._save_valid_sample_cache
    # Type: Method
    # Description: Stores valid sample tokens after filtering missing files.
    # -----------------------------------------------------------------------------
    def _save_valid_sample_cache(self, samples, valid, skipped, examples):
        if not self._valid_sample_cache_enabled():
            return

        cache_path = self._valid_sample_cache_path(samples)
        try:
            data = {
                "version": str(cfg.data.version),
                "split": str(self.split),
                "total": int(len(samples)),
                "valid": int(len(valid)),
                "skipped": int(skipped),
                "valid_sample_tokens": [s.get('token') for s in valid],
                "examples_missing": list(examples),
            }
            with open(cache_path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[Dataset] Split '{self.split}': cache saved: {cache_path}")
        except Exception as e:
            print(f"[WARN] Cannot save valid-sample cache for split '{self.split}': {e}")

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._required_filenames_for_sample
    # Type: Method
    # Description: Lists the files a sample must contain before it can be used safely.
    # -----------------------------------------------------------------------------
    def _required_filenames_for_sample(self, sample):

        filenames = []

        for cam in cfg.data.camera_names:
            token = sample.get('data', {}).get(cam)
            if token is None:
                filenames.append(f"__MISSING_TOKEN__/{cam}")
                continue
            sd = self.nusc.get('sample_data', token)
            filenames.append(sd['filename'])

        needs_lidar = (
            self.split == 'train' and (
                bool(getattr(cfg.train, 'use_lidar_aux', False)) or
                bool(getattr(cfg.train, 'use_camera_lidar_focus_aux', False)) or
                bool(getattr(cfg.train, 'use_depth_aux', False))
            )
        )
        if needs_lidar and 'LIDAR_TOP' in sample.get('data', {}):
            sd = self.nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            filenames.append(sd['filename'])

        return filenames

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._missing_required_files
    # Type: Method
    # Description: Detects which required sensor files are missing for a nuScenes sample.
    # -----------------------------------------------------------------------------
    def _missing_required_files(self, sample):
        missing = []

        for filename in self._required_filenames_for_sample(sample):
            if filename.startswith("__MISSING_TOKEN__/"):
                missing.append(filename)
                continue

            path = os.path.join(self.nusc.dataroot, filename)
            if not os.path.isfile(path):
                missing.append(filename)

        return missing

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._filter_samples_with_missing_files
    # Type: Method
    # Description: Removes dataset samples that would fail while loading images, radar, or auxiliary targets.
    # -----------------------------------------------------------------------------
    def _filter_samples_with_missing_files(self, samples):
        cached = self._load_valid_sample_cache(samples)
        if cached is not None:
            return cached

        valid = []
        skipped = 0
        examples = []

        for sample in samples:
            missing = self._missing_required_files(sample)
            if missing:
                skipped += 1
                if len(examples) < 8:
                    examples.append(missing[0])
                continue
            valid.append(sample)

        if skipped > 0:
            print(
                f"[Dataset] Split '{self.split}': skipped {skipped} samples with missing files "
                f"({len(valid)} valid out of {len(samples)} total)"
            )
            for ex in examples:
                print(f"[Dataset] missing example: {ex}")
        else:
            print(f"[Dataset] Split '{self.split}': all required files exist ({len(valid)} samples)")

        if len(valid) == 0:
            raise RuntimeError(
                f"Split '{self.split}' has no valid samples after missing-file filtering. "
                f"Check cfg.data.data_root or copy the missing files into the nuScenes folder."
            )

        self._save_valid_sample_cache(samples, valid, skipped, examples)
        return valid


    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._sample_class_ids
    # Type: Method
    # Description: Returns the detector classes present in one sample for class-balanced sampling.
    # -----------------------------------------------------------------------------
    def _sample_class_ids(self, sample):
        cls_ids = set()
        for ann_token in sample.get('anns', []):
            try:
                ann = self.nusc.get('sample_annotation', ann_token)
            except Exception:
                continue
            cls_idx = _category_to_class(ann.get('category_name', ''))
            if cls_idx is not None:
                cls_ids.add(int(cls_idx))
        return cls_ids

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._build_sample_weights
    # Type: Method
    # Description: Creates class-balanced sample weights to improve exposure for rare classes.
    # -----------------------------------------------------------------------------
    def _build_sample_weights(self):
        nc = len(CLASS_NAMES)
        class_counts = np.zeros(nc, dtype=np.float64)
        sample_cls = []

        for sample in self.samples:
            cls_ids = self._sample_class_ids(sample)
            sample_cls.append(cls_ids)
            for c in cls_ids:
                class_counts[c] += 1.0

        class_counts = np.maximum(class_counts, 1.0)
        freq = class_counts / max(1.0, float(class_counts.sum()))
        power = float(getattr(cfg.train, 'cbgs_power', 0.50))
        cls_weights = (1.0 / freq) ** power
        cls_weights = cls_weights / max(1e-6, float(cls_weights.mean()))
        cls_weights = np.clip(
            cls_weights,
            float(getattr(cfg.train, 'cbgs_min_weight', 0.25)),
            float(getattr(cfg.train, 'cbgs_max_weight', 6.0)),
        )

        weights = []
        for cls_ids in sample_cls:
            if cls_ids:

                weights.append(float(max(cls_weights[list(cls_ids)])))
            else:
                weights.append(0.5)
        return np.asarray(weights, dtype=np.float64)


    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset.__len__
    # Type: Method
    # Description: Returns the number of dataset samples available after split selection and filtering.
    # -----------------------------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset.__getitem__
    # Type: Method
    # Description: Returns one fully prepared dataset item for the DataLoader.
    # -----------------------------------------------------------------------------
    def __getitem__(self, idx):

        max_tries = min(len(self.samples), int(getattr(cfg.data, 'skip_missing_max_tries', 100)))
        last_error = None

        for attempt in range(max_tries):
            real_idx = (idx + attempt) % len(self.samples)
            try:
                return self._getitem_impl(real_idx)
            except (FileNotFoundError, OSError) as e:
                last_error = e
                print(f"[WARN] Skip sample idx={real_idx}: missing/corrupted file: {e}")
                continue

        raise RuntimeError(
            f"No valid sample found after {max_tries} attempts. "
            f"Last error: {last_error}"
        )

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._getitem_impl
    # Type: Method
    # Description: Loads cameras, radar, GT boxes, and auxiliary targets for one dataset index.
    # -----------------------------------------------------------------------------
    def _getitem_impl(self, idx):
        sample = self.samples[idx]
        imgs, intrinsics, cam2ego = self._load_cameras(sample)
        radar                     = self._load_radar(sample)
        heatmaps, reg_targets, reg_masks = self._load_annotations(sample)


        ref_sensor = self._reference_sensor_name(sample)

        if bool(getattr(cfg.train, 'use_lidar_aux', False)) and self.split == 'train':
            lidar_bev_occ = load_lidar_bev_occ(
                self.nusc, sample,
                pc_range=self.pc_range,
                bev_h=self.bev_h,
                bev_w=self.bev_w,
                dilate_kernel=getattr(cfg.train, 'lidar_aux_dilate_kernel', 3),
                ref_sensor=ref_sensor,
            )
        else:
            lidar_bev_occ = empty_lidar_bev_occ(self.bev_h, self.bev_w)

        if bool(getattr(cfg.train, 'use_camera_lidar_focus_aux', False)) and self.split == 'train':
            lidar_focus_occ = load_lidar_focus_occ(
                self.nusc, sample,
                pc_range=self.pc_range,
                bev_h=self.bev_h,
                bev_w=self.bev_w,
                dilate_kernel=getattr(cfg.train, 'camera_lidar_focus_dilate_kernel', 5),
                ref_sensor=ref_sensor,
                focus_classes=getattr(cfg.train, 'camera_lidar_focus_classes', None),
            )
        else:
            lidar_focus_occ = empty_lidar_bev_occ(self.bev_h, self.bev_w)


        if bool(getattr(cfg.train, 'use_camera_2d_aux', False)) and self.split == 'train':
            camera_2d_heatmaps = load_camera_2d_heatmaps(
                self.nusc, sample,
                img_h=self.img_h,
                img_w=self.img_w,
                camera_names=cfg.data.camera_names,
                focus_classes=getattr(cfg.train, 'camera_2d_aux_classes', None),
                downsample=getattr(cfg.train, 'camera_2d_aux_downsample', 8),
            )
        else:
            camera_2d_heatmaps = empty_camera_2d_heatmaps(
                num_cameras=len(cfg.data.camera_names),
                num_classes=len(getattr(cfg.train, 'camera_2d_aux_classes', [])) or None,
            )


        if bool(getattr(cfg.train, 'use_camera_2d_box_aux', False)) and self.split == 'train':
            camera_2d_box_targets, camera_2d_box_masks = load_camera_2d_box_targets(
                self.nusc, sample,
                img_h=self.img_h,
                img_w=self.img_w,
                camera_names=cfg.data.camera_names,
                focus_classes=getattr(cfg.train, 'camera_2d_aux_classes', None),
                downsample=getattr(cfg.train, 'camera_2d_aux_downsample', 8),
            )
        else:
            camera_2d_box_targets, camera_2d_box_masks = empty_camera_2d_box_targets(
                num_cameras=len(cfg.data.camera_names),
                img_h=self.img_h,
                img_w=self.img_w,
                downsample=getattr(cfg.train, 'camera_2d_aux_downsample', 8),
            )


        use_gt_box_mask = (
            bool(getattr(cfg.train, 'use_camera_2d_mask_aux', False))
            and bool(getattr(cfg.train, 'camera_2d_mask_from_gt_boxes', True))
            and self.split == 'train'
        )
        if use_gt_box_mask:
            camera_2d_instance_masks = load_camera_2d_instance_masks_from_gt(
                self.nusc, sample,
                img_h=self.img_h,
                img_w=self.img_w,
                camera_names=cfg.data.camera_names,
                focus_classes=getattr(cfg.train, 'camera_2d_mask_classes', getattr(cfg.train, 'camera_2d_aux_classes', None)),
                downsample=getattr(cfg.train, 'camera_2d_aux_downsample', 8),
            )
        else:
            camera_2d_instance_masks = empty_camera_2d_instance_masks(
                num_cameras=len(cfg.data.camera_names),
                img_h=self.img_h,
                img_w=self.img_w,
                downsample=getattr(cfg.train, 'camera_2d_aux_downsample', 8),
            )

        if bool(getattr(cfg.train, 'use_depth_aux', False)) and self.split == 'train':
            lidar_depth_targets = load_lidar_depth_targets(
                self.nusc, sample,
                img_h=self.img_h,
                img_w=self.img_w,
                camera_names=cfg.data.camera_names,
                downsample=getattr(cfg.train, 'depth_aux_downsample', 8),
                ref_sensor=ref_sensor,
            )
        else:
            lidar_depth_targets = empty_lidar_depth_targets(
                num_cameras=len(cfg.data.camera_names),
            )


        if self.split != 'train':
            gt_real = self._load_gt_boxes_real(sample)
        else:
            gt_real = {
                'gt_class_idx': torch.zeros((0,), dtype=torch.int64),
                'gt_center': torch.zeros((0, 3), dtype=torch.float32),
            }

        item = {
            'imgs':        imgs,
            'intrinsics':  intrinsics,
            'cam2ego':     cam2ego,
            'radar':       radar,
            'heatmaps':    heatmaps,
            'reg_targets': reg_targets,
            'reg_masks':   reg_masks,
            'lidar_bev_occ':   lidar_bev_occ,
            'lidar_focus_occ': lidar_focus_occ,
            'camera_2d_heatmaps': camera_2d_heatmaps,
            'camera_2d_box_targets': camera_2d_box_targets,
            'camera_2d_box_masks': camera_2d_box_masks,
            'camera_2d_instance_masks': camera_2d_instance_masks,
            'lidar_depth_targets':         lidar_depth_targets,
            'gt_class_idx': gt_real['gt_class_idx'],
            'gt_center':    gt_real['gt_center'],
        }
        if use_lidar_input():
            lidar_pts = load_lidar_points_ref(self.nusc, sample, self._reference_sensor_name(sample))
            item['lidar_bev'] = rasterize_lidar_bev(lidar_pts)
        return item

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._reference_sensor_name
    # Type: Method
    # Description: Selects the radar or fallback sensor that defines the sample reference ego frame.
    # -----------------------------------------------------------------------------
    def _reference_sensor_name(self, sample):


        data = sample.get('data', {})
        if 'RADAR_FRONT' in data:
            return 'RADAR_FRONT'
        if 'LIDAR_TOP' in data:
            return 'LIDAR_TOP'
        if 'CAM_FRONT' in data:
            return 'CAM_FRONT'
        return next(iter(data.keys()))

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._transform_from_rotation_translation
    # Type: Method
    # Description: 4x4 transform, conventie coloana: p_dst = T @ [p_src, 1] for nuScenes data pipeline that loads samples and builds detection targets.
    # -----------------------------------------------------------------------------
    def _transform_from_rotation_translation(self, rotation, translation):

        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = Quaternion(rotation).rotation_matrix.astype(np.float32)
        T[:3, 3] = np.asarray(translation, dtype=np.float32)
        return T

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._sensor_to_global_transform
    # Type: Method
    # Description: Returns the transform from a sensor frame to the global nuScenes frame.
    # -----------------------------------------------------------------------------
    def _sensor_to_global_transform(self, sample_data):
        cs = self.nusc.get('calibrated_sensor', sample_data['calibrated_sensor_token'])
        pose = self.nusc.get('ego_pose', sample_data['ego_pose_token'])
        T_sensor_to_ego = self._transform_from_rotation_translation(cs['rotation'], cs['translation'])
        T_ego_to_global = self._transform_from_rotation_translation(pose['rotation'], pose['translation'])
        return T_ego_to_global @ T_sensor_to_ego

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._global_to_refego_transform
    # Type: Method
    # Description: Returns the transform from global coordinates to the reference ego frame.
    # -----------------------------------------------------------------------------
    def _global_to_refego_transform(self, sample, ref_sensor=None):
        if ref_sensor is None:
            ref_sensor = self._reference_sensor_name(sample)
        ref_sd = self.nusc.get('sample_data', sample['data'][ref_sensor])
        ref_pose = self.nusc.get('ego_pose', ref_sd['ego_pose_token'])
        T_refego_to_global = self._transform_from_rotation_translation(
            ref_pose['rotation'], ref_pose['translation']
        )
        return np.linalg.inv(T_refego_to_global).astype(np.float32)

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._sensor_to_refego_transform
    # Type: Method
    # Description: Composes transforms from a source sensor frame into the reference ego frame.
    # -----------------------------------------------------------------------------
    def _sensor_to_refego_transform(self, sample, sensor_name, ref_sensor=None):

        sd = self.nusc.get('sample_data', sample['data'][sensor_name])
        return (self._global_to_refego_transform(sample, ref_sensor) @ self._sensor_to_global_transform(sd)).astype(np.float32)

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._load_cameras
    # Type: Method
    # Description: Loads and normalizes the six camera images with intrinsics and camera-to-ego matrices.
    # -----------------------------------------------------------------------------
    def _load_cameras(self, sample):
        imgs, intrinsics, cam2egos = [], [], []
        orig_h, orig_w = None, None
        ref_sensor = self._reference_sensor_name(sample)

        for cam in cfg.data.camera_names:
            sd  = self.nusc.get('sample_data', sample['data'][cam])
            cs  = self.nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])

            img_path = os.path.join(self.nusc.dataroot, sd['filename'])
            if not os.path.isfile(img_path):
                raise FileNotFoundError(img_path)

            with Image.open(img_path) as img:
                img = img.convert('RGB')
                if orig_h is None:
                    orig_h, orig_w = img.size[1], img.size[0]
                img = img.resize((self.img_w, self.img_h))
                arr = (np.array(img).astype(np.float32) / 255.0 - self.img_mean) / self.img_std
            imgs.append(arr.transpose(2, 0, 1))

            K = np.array(cs['camera_intrinsic'], dtype=np.float32)
            K[0] *= self.img_w / sd['width']
            K[1] *= self.img_h / sd['height']
            intrinsics.append(K)

            E = self._sensor_to_refego_transform(sample, cam, ref_sensor=ref_sensor)
            cam2egos.append(E)

        return (
            torch.from_numpy(np.stack(imgs)),
            torch.from_numpy(np.stack(intrinsics)),
            torch.from_numpy(np.stack(cam2egos)),
        )

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._load_radar
    # Type: Method
    # Description: Loads radar points, sweeps, and features into the reference BEV frame.
    # -----------------------------------------------------------------------------
    def _load_radar(self, sample):


        all_pts = []
        pr = np.asarray(self.pc_range, dtype=np.float32)
        max_xy_dist = float(np.linalg.norm([pr[3] - pr[0], pr[4] - pr[1]]) * 0.5)
        max_time = max(1e-6, float(self.num_sweeps) * 0.08)

        for radar in cfg.data.radar_names:
            if radar not in sample.get('data', {}):
                continue
            sd = self.nusc.get('sample_data', sample['data'][radar])
            cs = self.nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])

            try:
                pc, times = RadarPointCloud.from_file_multisweep(
                    self.nusc, sample, radar, radar,
                    nsweeps=self.num_sweeps, min_distance=1.0,
                )
            except Exception:
                continue

            points = pc.points.T
            if points.shape[0] == 0:
                continue


            pts6 = points[:, [0, 1, 2, 5, 8, 9]].astype(np.float32)

            times_np = np.asarray(times, dtype=np.float32).reshape(-1)
            if times_np.shape[0] != pts6.shape[0]:
                times_np = np.zeros((pts6.shape[0],), dtype=np.float32)


            T_sensor_to_refego = self._sensor_to_refego_transform(sample, radar)
            rot = T_sensor_to_refego[:3, :3].astype(np.float32)
            trans = T_sensor_to_refego[:3, 3].astype(np.float32)
            pts6[:, :3] = pts6[:, :3] @ rot.T + trans


            vel3 = np.concatenate([pts6[:, 4:6], np.zeros((pts6.shape[0], 1), dtype=np.float32)], axis=1)
            vel_ego = vel3 @ rot.T
            pts6[:, 4:6] = vel_ego[:, :2]

            if bool(getattr(cfg.data, 'radar_temporal_alignment', False)) and pts6.shape[0] > 0:
                dt = np.asarray(times_np, dtype=np.float32).reshape(-1)
                if dt.shape[0] == pts6.shape[0]:
                    sign = float(getattr(cfg.data, 'radar_temp_align_sign', 1.0))
                    shift = pts6[:, 4:6].astype(np.float32) * (sign * dt[:, None])
                    max_shift = float(getattr(cfg.data, 'radar_temp_align_max_shift', 3.0))
                    if max_shift > 0.0:
                        norm = np.linalg.norm(shift, axis=1, keepdims=True)
                        scale = np.minimum(1.0, max_shift / np.maximum(norm, 1e-6))
                        shift = shift * scale
                    pts6[:, 0:2] = pts6[:, 0:2] + shift

            mask = (
                (pts6[:, 0] > self.pc_range[0]) & (pts6[:, 0] < self.pc_range[3]) &
                (pts6[:, 1] > self.pc_range[1]) & (pts6[:, 1] < self.pc_range[4]) &
                (pts6[:, 2] > self.pc_range[2]) & (pts6[:, 2] < self.pc_range[5])
            )
            if not mask.any():
                continue

            pts6 = pts6[mask]
            times_np = times_np[mask]

            dist = np.sqrt(pts6[:, 0] ** 2 + pts6[:, 1] ** 2).astype(np.float32)
            speed = np.sqrt(pts6[:, 4] ** 2 + pts6[:, 5] ** 2).astype(np.float32)
            dist_norm = np.clip(dist / max(max_xy_dist, 1e-6), 0.0, 1.0).astype(np.float32)
            speed_norm = np.clip(speed / 30.0, 0.0, 1.0).astype(np.float32)
            time_norm = np.clip(np.abs(times_np) / max_time, 0.0, 1.0).astype(np.float32)

            vx_norm = np.clip(pts6[:, 4] / 30.0, -1.0, 1.0).astype(np.float32)
            vy_norm = np.clip(pts6[:, 5] / 30.0, -1.0, 1.0).astype(np.float32)

            rcs_clip = np.clip(pts6[:, 3], -50.0, 50.0).astype(np.float32)
            rcs_norm = (1.0 / (1.0 + np.exp(-rcs_clip / 10.0))).astype(np.float32)


            z_span = max(float(pr[5] - pr[2]), 1e-6)
            height_norm = np.clip((pts6[:, 2] - pr[2]) / z_span, 0.0, 1.0).astype(np.float32)

            pts = np.concatenate([
                pts6,
                dist_norm[:, None],
                speed_norm[:, None],
                time_norm[:, None],
                vx_norm[:, None],
                vy_norm[:, None],
                rcs_norm[:, None],
                height_norm[:, None],
            ], axis=1).astype(np.float32)
            all_pts.append(pts)

        if all_pts:
            all_pts = np.concatenate(all_pts, axis=0)
        else:
            all_pts = np.zeros((0, int(cfg.radar.in_features)), dtype=np.float32)


        if all_pts.shape[0] > self.max_pts:
            near_frac = float(getattr(cfg.data, 'radar_keep_near_fraction', 0.70))
            n_near = int(max(0, min(self.max_pts, round(self.max_pts * near_frac))))
            n_rand = int(self.max_pts - n_near)
            dist2 = all_pts[:, 0] ** 2 + all_pts[:, 1] ** 2
            near_idx = np.argpartition(dist2, n_near)[:n_near] if n_near > 0 else np.empty((0,), dtype=np.int64)
            if n_rand > 0:
                remaining = np.setdiff1d(np.arange(all_pts.shape[0]), near_idx, assume_unique=False)
                if remaining.shape[0] > n_rand:
                    rand_idx = np.random.choice(remaining, n_rand, replace=False)
                else:
                    rand_idx = remaining
                idx = np.concatenate([near_idx, rand_idx])
            else:
                idx = near_idx
            if idx.shape[0] > self.max_pts:
                idx = np.random.choice(idx, self.max_pts, replace=False)
            all_pts = all_pts[idx]

        feat_dim = int(cfg.radar.in_features)
        out = np.zeros((self.max_pts, feat_dim), dtype=np.float32)
        n = min(all_pts.shape[0], self.max_pts)
        out[:n, :min(feat_dim, all_pts.shape[1])] = all_pts[:n, :min(feat_dim, all_pts.shape[1])]
        return torch.from_numpy(out)

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._load_gt_boxes_real
    # Type: Method
    # Description: Loads full GT boxes for evaluation and visualization output.
    # -----------------------------------------------------------------------------
    def _load_gt_boxes_real(self, sample):


        ref_sensor = self._reference_sensor_name(sample)
        sd    = self.nusc.get('sample_data', sample['data'][ref_sensor])
        pose  = self.nusc.get('ego_pose', sd['ego_pose_token'])
        ego_q = Quaternion(pose['rotation'])
        e_rot = ego_q.rotation_matrix.astype(np.float32)
        e_tr  = np.array(pose['translation'], dtype=np.float32)

        cls_list = []
        center_list = []

        for ann_token in sample['anns']:
            ann = self.nusc.get('sample_annotation', ann_token)
            cls_idx = _category_to_class(ann['category_name'])
            if cls_idx is None:
                continue

            center_ego = e_rot.T @ (np.array(ann['translation'], dtype=np.float32) - e_tr)


            if not (self.pc_range[0] <= center_ego[0] < self.pc_range[3] and
                    self.pc_range[1] <= center_ego[1] < self.pc_range[4]):
                continue

            cls_list.append(int(cls_idx))
            center_list.append(center_ego.astype(np.float32))

        if cls_list:
            gt_class_idx = np.asarray(cls_list, dtype=np.int64)
            gt_center = np.stack(center_list, axis=0).astype(np.float32)
        else:
            gt_class_idx = np.zeros((0,), dtype=np.int64)
            gt_center = np.zeros((0, 3), dtype=np.float32)

        return {
            'gt_class_idx': torch.from_numpy(gt_class_idx),
            'gt_center': torch.from_numpy(gt_center),
        }

    # -----------------------------------------------------------------------------
    # Name: NuScenesDataset._load_annotations
    # Type: Method
    # Description: Builds BEV heatmaps, regression targets, masks, and GT metadata from nuScenes annotations.
    # -----------------------------------------------------------------------------
    def _load_annotations(self, sample):
        nc  = len(CLASS_NAMES)
        rd  = cfg.head.reg_dim
        heatmaps    = np.zeros((nc, self.bev_h, self.bev_w), dtype=np.float32)
        reg_targets = np.zeros((rd, self.bev_h, self.bev_w), dtype=np.float32)
        reg_masks   = np.zeros((1,  self.bev_h, self.bev_w), dtype=np.float32)


        ref_sensor = self._reference_sensor_name(sample)
        sd    = self.nusc.get('sample_data', sample['data'][ref_sensor])
        pose  = self.nusc.get('ego_pose', sd['ego_pose_token'])
        ego_q = Quaternion(pose['rotation'])
        e_rot = ego_q.rotation_matrix.astype(np.float32)
        e_tr  = np.array(pose['translation'], dtype=np.float32)

        for ann_token in sample['anns']:
            ann     = self.nusc.get('sample_annotation', ann_token)
            cls_idx = _category_to_class(ann['category_name'])
            if cls_idx is None:
                continue

            center_ego = e_rot.T @ (np.array(ann['translation'], dtype=np.float32) - e_tr)

            gx = (center_ego[0] - self.pc_range[0]) / (self.pc_range[3] - self.pc_range[0]) * self.bev_h
            gy = (center_ego[1] - self.pc_range[1]) / (self.pc_range[4] - self.pc_range[1]) * self.bev_w

            if not (0 <= gx < self.bev_h and 0 <= gy < self.bev_w):
                continue

            row_x = int(gx)
            col_y = int(gy)

            w, l, h = ann['size']

            yaw = (ego_q.inverse * Quaternion(ann['rotation'])).yaw_pitch_roll[0]

            range_x = max(float(self.pc_range[3] - self.pc_range[0]), 1e-6)
            range_y = max(float(self.pc_range[4] - self.pc_range[1]), 1e-6)
            box_rows_x = (abs(l * np.cos(yaw)) + abs(w * np.sin(yaw))) / range_x * self.bev_h
            box_cols_y = (abs(l * np.sin(yaw)) + abs(w * np.cos(yaw))) / range_y * self.bev_w
            radius = _gaussian_radius((box_rows_x, box_cols_y))
            radius = max(int(getattr(cfg.train, 'bev_heatmap_min_radius', 1)), radius)
            _draw_gaussian(heatmaps[cls_idx], col_y, row_x, radius)
            vel = self.nusc.box_velocity(ann_token)[:2]
            if np.any(np.isnan(vel)):
                vel = np.zeros(2, dtype=np.float32)
            vel3 = np.array([vel[0], vel[1], 0.0], dtype=np.float32)
            vel_ego = e_rot.T @ vel3

            size_target = _encode_size_target_np(cls_idx, w, l, h)
            z_target = _box_z_target_np(center_ego[2], h)


            if bool(getattr(cfg.train, 'use_bev_regression_disk', True)):
                reg_radius = int(getattr(cfg.train, 'bev_regression_radius', 1))
                reg_radius = min(reg_radius, int(getattr(cfg.train, 'bev_regression_max_radius', 2)))
            else:
                reg_radius = 0
            edge_w = float(getattr(cfg.train, 'bev_regression_edge_weight', 0.30))

            for dr, dc, rw in _regression_disk_offsets(reg_radius, edge_w):
                rr = row_x + dr
                cc = col_y + dc
                if rr < 0 or rr >= self.bev_h or cc < 0 or cc >= self.bev_w:
                    continue


                if float(rw) < float(reg_masks[0, rr, cc]):
                    continue
                reg_targets[:, rr, cc] = [
                    gx - rr, gy - cc,
                    z_target,
                    size_target[0], size_target[1], size_target[2],
                    np.sin(yaw), np.cos(yaw),
                    vel_ego[0], vel_ego[1],
                ]
                reg_masks[0, rr, cc] = float(rw)

        return (
            torch.from_numpy(heatmaps),
            torch.from_numpy(reg_targets),
            torch.from_numpy(reg_masks),
        )


# -----------------------------------------------------------------------------
# Name: _apply_dataset_subset
# Type: Function
# Description: Applies sample count or percentage limits for faster experiments and validation runs.
# -----------------------------------------------------------------------------
def _apply_dataset_subset(dataset, split='train'):

    n_total = len(dataset)
    if n_total <= 0:
        return dataset, None

    if split == 'train':
        percent = float(getattr(cfg.train, 'train_dataset_percent', 100.0))
        max_samples = int(getattr(cfg.train, 'train_max_samples', 0))
    elif split == 'val':
        percent = float(getattr(cfg.train, 'val_dataset_percent', 100.0))
        max_samples = int(getattr(cfg.train, 'val_max_samples', 0))
    else:
        percent = 100.0
        max_samples = 0

    percent = max(0.0, min(percent, 100.0))

    if percent <= 0.0:
        n_keep = 0
    else:
        n_keep = int(round(n_total * percent / 100.0))
        n_keep = max(1, n_keep)

    if max_samples > 0:
        n_keep = min(n_keep, max_samples)

    n_keep = min(n_keep, n_total)

    if n_keep <= 0 or n_keep >= n_total:
        print(f"[DATASET] {split}: using full dataset: {n_total}/{n_total} samples")
        return dataset, None

    mode = str(getattr(cfg.train, 'dataset_subset_mode', 'random')).lower()
    seed = int(getattr(cfg.train, 'dataset_subset_seed', 42))

    if mode == 'first':
        indices = list(range(n_keep))
    else:
        rng = np.random.default_rng(seed + (0 if split == 'train' else 10000))
        indices = rng.choice(n_total, size=n_keep, replace=False).astype(int).tolist()
        indices.sort()

    subset = Subset(dataset, indices)

    print(
        f"[DATASET] {split}: subset active "
        f"{n_keep}/{n_total} samples ({100.0 * n_keep / n_total:.1f}%) | mode={mode}"
    )

    return subset, indices


# -----------------------------------------------------------------------------
# Name: _collate_with_variable_gt
# Type: Function
# Description: Collates batches while preserving variable-length GT metadata lists.
# -----------------------------------------------------------------------------
def _collate_with_variable_gt(batch):


    from torch.utils.data._utils.collate import default_collate

    variable_keys = ('gt_class_idx', 'gt_center')
    fixed = [{k: v for k, v in sample.items() if k not in variable_keys} for sample in batch]
    out = default_collate(fixed)
    for k in variable_keys:
        if k in batch[0]:
            out[k] = [sample[k] for sample in batch]
    return out


# -----------------------------------------------------------------------------
# Name: build_dataloader
# Type: Function
# Description: Creates the PyTorch DataLoader with optional balanced sampling and distributed support.
# -----------------------------------------------------------------------------
def build_dataloader(split='train', eval_mode: bool = False):


    base_dataset = NuScenesDataset(split)
    dataset, subset_indices = _apply_dataset_subset(base_dataset, split)

    is_train_split = (split == 'train')
    sampler = None
    shuffle = (is_train_split and not bool(eval_mode))
    ddp_is_active = dist.is_available() and dist.is_initialized()

    if ddp_is_active and is_train_split and not bool(eval_mode):
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=True,
            drop_last=True,
        )
        shuffle = False
        if dist.get_rank() == 0:
            print(
                f"[DDP] DistributedSampler active | samples_per_rank={len(sampler)} | "
                f"world_size={dist.get_world_size()} | CBGS disabled in DDP"
            )

    elif is_train_split and (not bool(eval_mode)) and bool(getattr(cfg.train, 'use_cbgs_sampler', False)):
        weights = getattr(base_dataset, 'sample_weights', None)

        if weights is not None:
            if subset_indices is not None:
                weights = weights[subset_indices]

            if len(weights) == len(dataset):
                sampler = WeightedRandomSampler(
                    weights=torch.as_tensor(weights, dtype=torch.double),
                    num_samples=len(dataset),
                    replacement=True,
                )
                shuffle = False
                print(
                    f"[CBGS] sampler active | samples={len(dataset)} | "
                    f"w_min={float(np.min(weights)):.2f} w_max={float(np.max(weights)):.2f}"
                )

    if is_train_split and bool(eval_mode) and bool(getattr(cfg.train, 'use_cbgs_sampler', False)):
        if (not ddp_is_active) or dist.get_rank() == 0:
            print(f"[CBGS] disabled for eval_mode on split='{split}' | fixed evaluation, no replacement/shuffle")

    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(is_train_split and not bool(eval_mode)),
        collate_fn=_collate_with_variable_gt,
    )
