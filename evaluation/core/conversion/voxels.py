"""Voxel maps -> points: one point at the centre of every occupied voxel."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def voxels_to_points(ijk: np.ndarray, instance_id: np.ndarray, voxel_m: float,
                     origin_m: Sequence[float] = (0.0, 0.0, 0.0)) -> Tuple[np.ndarray, np.ndarray]:
    """Voxel indices (N, 3) with ``voxel = floor((p - origin) / voxel_m)`` -> voxel centres and their instance ids."""
    ijk = np.asarray(ijk, dtype=np.float64)
    return np.asarray(origin_m, np.float64) + (ijk + 0.5) * float(voxel_m), np.asarray(instance_id, np.int64)
