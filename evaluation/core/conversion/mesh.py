"""Object meshes -> points: a barycentric grid on every triangle with at most ``spacing_m`` between neighbouring
samples along the longest edge (it includes the triangle corners), exact duplicates removed. The default spacing,
1.25 cm, is half the ground-truth voxel."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def _barycentric(n: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (i + j) <= n
    a, b = i[keep] / n, j[keep] / n
    return np.stack([1.0 - a - b, a, b], axis=1)


def sample_mesh(vertices: np.ndarray, faces: np.ndarray, spacing_m: float = 0.0125) -> np.ndarray:
    """Points (N, 3) float32 on the surface of one triangle mesh (only the vertices when it has no faces)."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(F) == 0:
        return V.astype(np.float32)
    tri = V[F]
    edge = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1), np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                     np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], axis=1).max(axis=1)
    n_sub = np.maximum(1, np.ceil(edge / spacing_m - 1e-9)).astype(np.int64)
    pts = [np.einsum("sk,fkd->fsd", _barycentric(int(n)), tri[n_sub == n]).reshape(-1, 3) for n in np.unique(n_sub)]
    xyz = np.concatenate(pts).astype(np.float32)
    _, keep = np.unique(xyz, axis=0, return_index=True)
    return xyz[np.sort(keep)]


def meshes_to_points(meshes: Sequence[Tuple[int, np.ndarray, np.ndarray]], spacing_m: float = 0.0125
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """``[(instance id, vertices, faces), ...]`` -> ``(xyz, instance_id)`` ready for ``write_points_ply``."""
    xyz, ids = [], []
    for iid, v, f in meshes:
        p = sample_mesh(v, f, spacing_m)
        xyz.append(p)
        ids.append(np.full(len(p), int(iid), np.int64))
    if not xyz:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int64)
    return np.concatenate(xyz), np.concatenate(ids)
