import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from pyquaternion import Quaternion
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points


NUSC_CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]


# -----------------------------------------------------------------------------
# Name: _nusc_path
# Type: Function
# Description: Builds a robust filesystem path for nuScenes files across Windows and Linux separators.
# -----------------------------------------------------------------------------
def _nusc_path(dataroot, filename):

    return os.path.join(str(dataroot), str(filename).replace("\\", "/"))


# -----------------------------------------------------------------------------
# Name: load_lidar_points_global
# Type: Function
# Description: Loads LiDAR points and transforms them to the global frame for cross-camera visualization.
# -----------------------------------------------------------------------------
def load_lidar_points_global(nusc, sample):

    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_sd = nusc.get("sample_data", lidar_token)

    lidar_path = _nusc_path(nusc.dataroot, lidar_sd["filename"])
    pc = LidarPointCloud.from_file(lidar_path)

    cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])


    pc.rotate(Quaternion(cs["rotation"]).rotation_matrix)
    pc.translate(np.array(cs["translation"]))


    pc.rotate(Quaternion(pose["rotation"]).rotation_matrix)
    pc.translate(np.array(pose["translation"]))

    return pc.points[:3, :]


# -----------------------------------------------------------------------------
# Name: transform_global_to_camera
# Type: Function
# Description: Transforms global LiDAR points into one camera frame for projection.
# -----------------------------------------------------------------------------
def transform_global_to_camera(nusc, points_global, cam_token):

    cam_sd = nusc.get("sample_data", cam_token)
    cs_cam = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    pose_cam = nusc.get("ego_pose", cam_sd["ego_pose_token"])

    points = points_global.copy()


    points -= np.array(pose_cam["translation"]).reshape(3, 1)
    points = Quaternion(pose_cam["rotation"]).rotation_matrix.T @ points


    points -= np.array(cs_cam["translation"]).reshape(3, 1)
    points = Quaternion(cs_cam["rotation"]).rotation_matrix.T @ points

    return points, cam_sd, cs_cam


# -----------------------------------------------------------------------------
# Name: save_lidar_bev
# Type: Function
# Description: Saves a BEV scatter plot of LiDAR points for dataset and calibration debugging.
# -----------------------------------------------------------------------------
def save_lidar_bev(nusc, sample, out_path, x_range=(-50, 50), y_range=(-50, 50)):

    points = load_lidar_points_global(nusc, sample)

    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_sd = nusc.get("sample_data", lidar_token)
    pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])

    pts = points.copy()
    pts -= np.array(pose["translation"]).reshape(3, 1)
    pts = Quaternion(pose["rotation"]).rotation_matrix.T @ pts

    x = pts[0, :]
    y = pts[1, :]
    z = pts[2, :]

    mask = (
        (x >= x_range[0]) & (x <= x_range[1]) &
        (y >= y_range[0]) & (y <= y_range[1]) &
        (z > -3) & (z < 5)
    )

    x = x[mask]
    y = y[mask]
    dist = np.sqrt(x ** 2 + y ** 2)

    plt.figure(figsize=(8, 8))
    plt.scatter(y, x, c=dist, s=0.5, cmap="turbo")
    plt.xlabel("Left / Right [m]")
    plt.ylabel("Forward / Backward [m]")
    plt.title("LiDAR BEV")
    plt.xlim(y_range)
    plt.ylim(x_range)
    plt.grid(True, linewidth=0.3)
    plt.colorbar(label="Distance [m]")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -----------------------------------------------------------------------------
# Name: save_lidar_on_cameras
# Type: Function
# Description: Saves LiDAR projections on the six camera images to inspect sensor alignment.
# -----------------------------------------------------------------------------
def save_lidar_on_cameras(nusc, sample, out_path, max_dist=80.0):

    points_global = load_lidar_points_global(nusc, sample)

    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    axes = axes.flatten()

    for ax, cam_name in zip(axes, NUSC_CAMERAS):
        cam_token = sample["data"][cam_name]
        points_cam, cam_sd, cs_cam = transform_global_to_camera(
            nusc, points_global, cam_token
        )

        img_path = _nusc_path(nusc.dataroot, cam_sd["filename"])
        img = Image.open(img_path).convert("RGB")

        intrinsic = np.array(cs_cam["camera_intrinsic"])
        projected = view_points(points_cam, intrinsic, normalize=True)

        depth = points_cam[2, :]
        width, height = img.size
        finite = (
            np.isfinite(projected[0, :]) &
            np.isfinite(projected[1, :]) &
            np.isfinite(depth)
        )

        mask = (
            finite &
            (depth > 1.0) &
            (projected[0, :] >= 0) &
            (projected[0, :] < width) &
            (projected[1, :] >= 0) &
            (projected[1, :] < height) &
            (depth < max_dist)
        )

        ax.imshow(img)
        if np.any(mask):
            ax.scatter(
                projected[0, mask],
                projected[1, mask],
                c=depth[mask],
                s=1.0,
                cmap="turbo",
                vmin=0,
                vmax=max_dist,
                clip_on=True,
            )
        else:
            ax.text(
                0.5, 0.5, "no visible LiDAR",
                transform=ax.transAxes,
                ha="center", va="center",
                color="white", fontsize=8,
                bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=2),
            )
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_title(cam_name)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -----------------------------------------------------------------------------
# Name: save_lidar_debug_views
# Type: Function
# Description: Writes all LiDAR BEV and camera debug views for one sample.
# -----------------------------------------------------------------------------
def save_lidar_debug_views(nusc, sample, out_dir, prefix):

    os.makedirs(out_dir, exist_ok=True)

    bev_path = os.path.join(out_dir, f"{prefix}_lidar_bev.png")
    cams_path = os.path.join(out_dir, f"{prefix}_lidar_on_cameras.png")

    save_lidar_bev(nusc, sample, bev_path)
    save_lidar_on_cameras(nusc, sample, cams_path)

    print(f"[LiDAR] BEV saved: {bev_path}")
    print(f"[LiDAR] Camera views saved: {cams_path}")
