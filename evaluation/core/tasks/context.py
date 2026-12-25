"""What every task evaluation needs: the places, the definitions, the built ground truth and how a map or a
trajectory of a session is placed in the room frame."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np

from ..dataset import Place
from ..dataset.session import Trajectory
from ..definitions import Definitions
from ..fileio import read_trajectory_maps
from ..ground_truth.store import GroundTruthStore
from ..metrics.alignment import IDENTITY, Alignment
from ..metrics.instance_f1 import GtSurfaceIndex
from ..metrics.trajectory import evaluate_session, reference_poses
from .formats import trajectory_poses

if TYPE_CHECKING:
    from ...config import EvaluationConfig


class EvaluationContext:
    def __init__(self, config: "EvaluationConfig", definitions: Optional[Definitions] = None) -> None:
        self.cfg = config
        self.definitions = definitions or Definitions()
        self.places = {p: Place(Path(config.dataset[p])) for p in config.places}
        self.gt = GroundTruthStore(Path(config.ground_truth))
        th = self.definitions.thresholds
        self.th_f1, self.th_match, self.th_traj = th.instance_f1, th.matching, th.trajectory
        self.move = th.move
        self.tolerances = th.motion_tolerances

    @lru_cache(maxsize=128)
    def index(self, place: str, session: str) -> GtSurfaceIndex:
        return GtSurfaceIndex(self.gt.surface(place, session), self.gt.instances(place, session))

    def groups(self, place: str):
        return list(self.places[place].metadata.identical_groups().values())

    # ---------------------------------------------------------------- trajectories
    def tracks(self, place: str, session: str, folder: Optional[Path], trajectory: str):
        """The maps of the trajectory a session's map was built with (``estimated``: the ``trajectory_<k>.txt`` files
        in ``folder``; ``provided_orbslam3``: the provided ORB-SLAM3 estimate placed in the room frame as the input
        loaders hand it out)."""
        if trajectory == "provided_orbslam3":
            if not self.definitions.orbslam3.has(place, session):
                raise FileNotFoundError(f"no provided ORB-SLAM3 trajectory for {place}/{session}")
            gt = self.gt.trajectory(place, session)
            return self.definitions.orbslam3.anchored(place, session, Trajectory(gt["t_ns"], gt["T_wc"]).pose_at)
        return read_trajectory_maps(folder) if folder is not None else []

    def session_trajectory(self, place: str, session: str, folder: Optional[Path], trajectory: str
                           ) -> Tuple[Alignment, Optional[Dict[str, Any]]]:
        """Placement of a session's map and, unless the trajectory is the ground truth, the trajectory metrics of
        the session."""
        if trajectory == "ground_truth":
            return IDENTITY, None
        tracks = self.tracks(place, session, folder, trajectory)
        t, Tp, map_id = trajectory_poses(tracks)
        gt = self.gt.trajectory(place, session)
        tol_ns = int(round(1e6 * float(self.th_traj["gt_time_tolerance_ms"])))
        gap_ns = int(round(1e9 * float(self.th_traj["gt_max_gap_s"])))
        G, Tg = reference_poses(gt["t_ns"], gt["T_wc"], t, tol_ns, gap_ns)
        res = evaluate_session(Tg, G, Tp, map_id, len(tracks), self.th_traj, self.cfg.rgb_only,
                               self.cfg.trajectory_maps)
        if res["alignment"] is None or res["alignment"]["A"] is None:
            return IDENTITY, res
        a = res["alignment"]
        return Alignment(np.asarray(a["A"]), a["scale"], a["method"], a["n_fit_poses"]), res

    def map_alignment(self, place: str, session: str, folder: Optional[Path]) -> Alignment:
        if self.cfg.map_alignment == "none":
            return IDENTITY
        al, _ = self.session_trajectory(place, session, folder, self.cfg.trajectory)
        return al
