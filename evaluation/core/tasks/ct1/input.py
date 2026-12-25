"""CT1 input of one session (supplementary Sec. C.1, "Inputs"; C.3).

``frames()`` yields every RGB frame of the session's SPARSE capture that has a paired depth frame, in time order, with
the pose of the chosen trajectory: the ground truth (mapping setting), the provided ORB-SLAM3 estimate or none.
Methods choose which frames to use. The ground-truth initial pose is the camera pose of the first frame that has a
ground-truth pose; the provided ORB-SLAM3 estimate is placed in the room frame with it (its first map; later maps
stay in ORB-SLAM3's frame and are told apart by ``Frame.map_index``). Other streams of the capture (IMU, LiDAR) are
read from the dataset with ``session``.

    inp = CT1Input(place, definitions, "DAY_05/EVENT_03_MEAL")
    for f in inp.frames(trajectory="provided_orbslam3"):
        f.rgb_path, f.depth_path, f.t_ns, f.T_world_camera   # T is None where no pose is given
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import numpy as np

from ...dataset import Place
from ...definitions import Definitions
from ..formats import trajectory_poses

TRAJECTORIES = ("none", "ground_truth", "provided_orbslam3")


@dataclass
class Frame:
    index: int
    rgb_idx: int
    depth_idx: int
    t_ns: int
    rgb_path: Path
    depth_path: Path
    T_world_camera: Optional[np.ndarray]
    map_index: Optional[int]


class SessionInput:
    def __init__(self, place: Place, definitions: Definitions, session: str) -> None:
        self.place, self.definitions, self.session_id = place, definitions, session
        self.session = place.session(session)
        pairs, times = self.session.rgbd_pairs(), self.session.color_times()
        self.rgb_idx = [r for r in sorted(pairs, key=lambda r: times.get(r, -1)) if r in times]
        self.depth_idx = [pairs[r] for r in self.rgb_idx]
        self.t_ns = [int(times[r]) for r in self.rgb_idx]

    @property
    def camera(self):
        """``(K, width, height, depth scale m/unit)``."""
        return self.session.camera()

    def initial_pose(self) -> np.ndarray:
        """Ground-truth pose of the first frame that has one (given to every method by default)."""
        gt = self.session.gt_trajectory()
        for t in self.t_ns:
            T = gt.pose_at(t)
            if T is not None:
                return T
        raise ValueError(f"{self.session_id}: no frame with a ground-truth pose")

    def poses(self, trajectory: str = "none") -> Dict[int, Tuple[np.ndarray, int]]:
        """``{t_ns: (T_world_camera, map index)}`` of the frames that have a pose in ``trajectory``."""
        if trajectory not in TRAJECTORIES:
            raise ValueError(f"trajectory must be one of {TRAJECTORIES}")
        if trajectory == "none":
            return {}
        if trajectory == "ground_truth":
            gt = self.session.gt_trajectory()
            out = {}
            for t in self.t_ns:
                T = gt.pose_at(t)
                if T is not None:
                    out[t] = (T, 0)
            return out
        gt = self.session.gt_trajectory()
        tracks = self.definitions.orbslam3.anchored(self.place.id, self.session_id, gt.pose_at)
        t, T, m = trajectory_poses(tracks)
        return {int(a): (b, int(c)) for a, b, c in zip(t, T, m)}

    def frames(self, trajectory: str = "none") -> Iterator[Frame]:
        poses = self.poses(trajectory)
        for k, (r, d, t) in enumerate(zip(self.rgb_idx, self.depth_idx, self.t_ns)):
            T, m = poses.get(t, (None, None))
            yield Frame(k, r, d, t, self.session.color_path(r), self.session.depth_path(d), T, m)


class CT1Input(SessionInput):
    pass
