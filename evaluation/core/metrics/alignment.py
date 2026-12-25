"""Placing an estimated trajectory (and the map built with it) in the room frame (supplementary Sec. C.5).

Each estimated trajectory is fitted to the ground truth with one SE(3) transform per session (Sim(3) for methods
that use RGB only), using the poses of its first map that have a ground-truth pose. With fewer than ``min_fit_poses``
such poses, the trajectory is placed by its first one. Each map is moved by the fit of its own trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from ..geometry import fit_similarity


@dataclass
class Alignment:
    A: Optional[np.ndarray]          # method world -> room ([[s R, t], [0, 1]])
    scale: float
    method: str
    n_fit_poses: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "scale": self.scale, "n_fit_poses": self.n_fit_poses,
                "A": None if self.A is None else np.asarray(self.A).tolist()}


IDENTITY = Alignment(np.eye(4), 1.0, "identity")


def fit_trajectory(Tp: np.ndarray, Tg: np.ndarray, valid: np.ndarray, map_id: np.ndarray, with_scale: bool,
                   min_fit_poses: int = 3) -> Alignment:
    """``valid``: estimated poses that have a ground-truth pose; ``map_id``: map of every estimated pose (the first map
    is the map of the earliest valid pose)."""
    if not valid.any():
        return Alignment(None, 1.0, "no_valid_poses")
    first = int(np.nonzero(valid)[0][0])
    fit = valid & (map_id == map_id[first])
    A, s, how = None, 1.0, "fewer_than_min_fit_poses"
    if fit.sum() >= min_fit_poses:
        A, s, how = fit_similarity(Tp[fit, :3, 3], Tg[fit, :3, 3], with_scale)
    if A is None:
        A, s, how = Tg[first] @ np.linalg.inv(Tp[first]), 1.0, f"first_valid_pose ({how})"
    return Alignment(A, s, how, int(fit.sum()))
