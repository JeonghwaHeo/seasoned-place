"""Poses of another sensor, or at other times -> camera poses at chosen times.

``camera_poses_at`` moves each pose to the colour optical frame with the extrinsic ``T_sensor_camera`` (the camera in
the sensor frame: ``T_world_camera = T_world_sensor @ T_sensor_camera``), shifts the times by ``offset_ns`` and
interpolates (position linearly, rotation by slerp) at each requested time whose two neighbouring poses are at most
``max_gap_ns`` apart. Other times get no pose; nothing is extrapolated. Typical requested times are the RGB times of
the frames a method processed (``CT1Input.frames``).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..geometry import interpolate_pose


def camera_poses_at(times_ns: np.ndarray, T_world_sensor: np.ndarray, t_ns: np.ndarray,
                    T_sensor_camera: Optional[np.ndarray] = None, max_gap_ns: int = 400_000_000,
                    offset_ns: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Returns ``(valid (N,), T_world_camera (N, 4, 4))`` at the times ``t_ns``."""
    t = np.asarray(times_ns, dtype=np.int64) + int(offset_ns)
    order = np.argsort(t)
    t = t[order]
    P = np.asarray(T_world_sensor, dtype=np.float64)[order]
    if T_sensor_camera is not None:
        P = P @ np.asarray(T_sensor_camera, dtype=np.float64)
    n = len(t_ns)
    out = np.full((n, 4, 4), np.nan)
    valid = np.zeros(n, bool)
    for i, ft in enumerate(np.asarray(t_ns, dtype=np.int64)):
        k = int(np.searchsorted(t, ft))
        if k < len(t) and t[k] == ft:
            out[i], valid[i] = P[k], True
            continue
        if k == 0 or k >= len(t) or t[k] - t[k - 1] > max_gap_ns:
            continue
        T = interpolate_pose(t[k - 1:k + 1], P[k - 1:k + 1], int(ft))
        if T is not None:
            out[i], valid[i] = T, True
    return valid, out
