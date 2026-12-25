"""File and folder names of the released dataset. Every path rule of the package lives here."""
from __future__ import annotations

from pathlib import Path

MANIFEST = "manifest.json"
METADATA_SUFFIX = "_metadata.xlsx"          # <place>_metadata.xlsx
INSTANCE_DIR = "INSTANCE"

COLOR_DIR = "d455_color"
DEPTH_DIR = "d455_depth"
LIDAR_DIR = "ouster_lidar"
IMU_DIR = "imu"
INDEX_DIR = "index"
CALIBRATION_FILE = "calibration/calib_all.yaml"
INDEX_COLOR = "d455_color.csv"
INDEX_DEPTH = "d455_depth.csv"
INDEX_LIDAR = "ouster_lidar.csv"
INDEX_RGBD_PAIRS = "rgbd_pairs.csv"
TRAJ_CAMERA = "traj_camera.txt"
TRAJ_LIDAR = "traj_lidar.txt"
SEMANTIC_MESH = "semantic_map/semantic_mesh.ply"
INSTANCE_POSES = "semantic_map/instance_poses.json"
SCENE_GRAPH = "scene_graph/scene_graph.json"
SCENE_GRAPH_DELTA = "scene_graph/scene_graph_delta.json"
IMAGE_EXT = ".png"


def capture_input(session_dir: Path, capture: str) -> Path:
    return Path(session_dir) / "input" / capture


def capture_pose(session_dir: Path, capture: str) -> Path:
    return Path(session_dir) / "pose" / capture


def frame_name(idx: int) -> str:
    return f"{int(idx):06d}{IMAGE_EXT}"
