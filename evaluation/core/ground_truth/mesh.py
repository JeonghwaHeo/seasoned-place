"""The session's semantic mesh (``semantic_map/semantic_mesh.ply``) and its voxelisation.

``SemanticMesh``    ``semantic_map/semantic_mesh.ply``: the empty room and every instance of the session at its
                    pose, with a per-face ``instance_id`` (0 = room structure)
``MeshVoxelizer``   deterministic barycentric samples on every triangle (spacing <= ``sample_step_m`` along each
                    edge, so every voxel the surface crosses gets samples), voted per (voxel, instance id)
                    -> voxel arrays with the majority label of each voxel (ties: ``valid=false``)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


_FACE_DTYPE = np.dtype([("n", "u1"), ("v", "<i4", (3,)), ("sem", "<u2"), ("inst", "<u4"), ("src", "u1"),
                        ("rgb", "u1", (3,))])
_EXPECTED_PROPS = ["property float x", "property float y", "property float z",
                   "property list uchar int vertex_indices", "property ushort semantic_id",
                   "property uint instance_id", "property uchar source", "property uchar red",
                   "property uchar green", "property uchar blue"]


@dataclass
class SemanticMesh:
    vertices: np.ndarray        # (V, 3) float32, room frame, metre
    faces: np.ndarray           # (F, 3) int32
    face_instance: np.ndarray   # (F,) int32 GT id (0 = room structure)
    face_source: np.ndarray     # (F,) uint8 release source code
    path: Optional[Path] = None

    @classmethod
    def read(cls, path: Path) -> "SemanticMesh":
        path = Path(path)
        with open(path, "rb") as f:
            header = []
            while True:
                line = f.readline()
                if not line:
                    raise ValueError(f"{path}: truncated PLY header")
                header.append(line.decode("ascii").strip())
                if header[-1] == "end_header":
                    break
            props = [h for h in header if h.startswith("property")]
            if "format binary_little_endian 1.0" not in header or props != _EXPECTED_PROPS:
                raise ValueError(f"{path}: unexpected semantic mesh header")
            n_v = next(int(h.split()[-1]) for h in header if h.startswith("element vertex"))
            n_f = next(int(h.split()[-1]) for h in header if h.startswith("element face"))
            verts = np.frombuffer(f.read(n_v * 12), dtype="<f4").reshape(n_v, 3)
            faces = np.frombuffer(f.read(n_f * _FACE_DTYPE.itemsize), dtype=_FACE_DTYPE)
        if len(faces) != n_f or (faces["n"] != 3).any():
            raise ValueError(f"{path}: truncated or non-triangle faces")
        return cls(verts.copy(), faces["v"].astype(np.int32), faces["inst"].astype(np.int32),
                   faces["src"].copy(), path)

    def instance_counts(self) -> Dict[str, int]:
        ids, n = np.unique(self.face_instance, return_counts=True)
        return {str(int(i)): int(c) for i, c in zip(ids, n)}

    def split(self, gt_ids: Sequence[int]) -> Dict[int, "SemanticMesh"]:
        """One mesh per requested GT id with faces (vertices re-indexed); ids without faces are left out."""
        order = np.argsort(self.face_instance, kind="stable")
        sorted_ids = self.face_instance[order]
        out: Dict[int, SemanticMesh] = {}
        for g in sorted(set(int(x) for x in gt_ids)):
            lo, hi = np.searchsorted(sorted_ids, g, "left"), np.searchsorted(sorted_ids, g, "right")
            if lo == hi:
                continue
            sel = order[lo:hi]
            faces = self.faces[sel]
            used, inv = np.unique(faces.reshape(-1), return_inverse=True)
            out[g] = SemanticMesh(self.vertices[used], inv.reshape(-1, 3).astype(np.int32), self.face_instance[sel],
                                  self.face_source[sel], self.path)
        return out


class VoxelVoteAccumulator:
    """Counts surface samples per (voxel, label); voxel = floor((p - origin) / voxel_m)."""

    _BITS = 18                      # per axis: +-131072 voxels (+-3.2 km at 2.5 cm)
    _OFF = 1 << (_BITS - 1)
    _LABEL_BITS = 9                 # GT ids < 512

    def __init__(self, voxel_m: float, origin_m: Tuple[float, float, float]) -> None:
        self.voxel_m = float(voxel_m)
        self.origin = np.asarray(origin_m, dtype=np.float64)
        self._keys: List[np.ndarray] = []
        self._counts: List[np.ndarray] = []
        self._pending = 0

    def _pack(self, ijk: np.ndarray, label: np.ndarray) -> np.ndarray:
        q = ijk + self._OFF
        if (q < 0).any() or (q >= (1 << self._BITS)).any():
            raise ValueError("voxel index out of the packable range")
        if (label < 0).any() or (label >= (1 << self._LABEL_BITS)).any():
            raise ValueError("label out of the packable range")
        b, lb = self._BITS, self._LABEL_BITS
        return (((q[:, 0] << (2 * b)) | (q[:, 1] << b) | q[:, 2]) << lb) | label.astype(np.int64)

    def add(self, points: np.ndarray, labels: np.ndarray) -> None:
        if len(points) == 0:
            return
        ijk = np.floor((points.astype(np.float64) - self.origin) / self.voxel_m).astype(np.int64)
        keys, counts = np.unique(self._pack(ijk, labels.astype(np.int64)), return_counts=True)
        self._keys.append(keys)
        self._counts.append(counts.astype(np.int64))
        self._pending += len(keys)
        if self._pending > 20_000_000:
            self._compact()

    def _compact(self) -> None:
        if len(self._keys) <= 1:
            return
        k = np.concatenate(self._keys)
        c = np.concatenate(self._counts)
        uk, inv = np.unique(k, return_inverse=True)
        self._keys, self._counts = [uk], [np.bincount(inv, weights=c).astype(np.int64)]
        self._pending = len(uk)

    def result(self, sample_step_m: float) -> Dict[str, np.ndarray]:
        self._compact()
        keys = self._keys[0] if self._keys else np.zeros(0, np.int64)
        counts = self._counts[0] if self._counts else np.zeros(0, np.int64)
        lb, b = self._LABEL_BITS, self._BITS
        label = (keys & ((1 << lb) - 1)).astype(np.int32)
        vox = keys >> lb
        # rows are sorted by (voxel, label): reduce per voxel
        uv, start = np.unique(vox, return_index=True)
        support = np.add.reduceat(counts, start).astype(np.int32) if len(start) else np.zeros(0, np.int32)
        group = np.repeat(np.arange(len(uv)), np.diff(np.append(start, len(vox))))
        best_votes = np.zeros(len(uv), np.int64)
        np.maximum.at(best_votes, group, counts)
        is_best = counts == best_votes[group]
        n_best = np.bincount(group[is_best], minlength=len(uv))
        first_best = np.full(len(uv), np.iinfo(np.int64).max, np.int64)
        idx = np.nonzero(is_best)[0]
        np.minimum.at(first_best, group[idx], idx)        # first (smallest-label) best row per voxel
        mask = (1 << b) - 1
        ijk = np.stack([(uv >> (2 * b)) & mask, (uv >> b) & mask, uv & mask], 1) - self._OFF
        return {"voxel_ijk": ijk.astype(np.int64), "instance_id": label[first_best], "valid": n_best == 1,
                "support_count": support, "voxel_m": np.asarray([self.voxel_m]), "origin_m": self.origin.copy()}


class MeshVoxelizer:
    def __init__(self, voxel_m: float, origin_m: Tuple[float, float, float], sample_step_m: float,
                 chunk_points: int = 4_000_000) -> None:
        if not 0 < sample_step_m <= voxel_m:
            raise ValueError("sample_step_m must be in (0, voxel_m]")
        self.voxel_m = voxel_m
        self.origin = origin_m
        self.step = sample_step_m
        self.chunk_points = chunk_points

    @staticmethod
    def _bary_grid(n: int) -> np.ndarray:
        """(K, 2) barycentric (a, b) with i + j <= n on an n-subdivision of the triangle."""
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (i + j) <= n
        return np.stack([i[keep], j[keep]], 1).astype(np.float64) / n

    def voxelize(self, mesh: SemanticMesh) -> Dict[str, np.ndarray]:
        acc = VoxelVoteAccumulator(self.voxel_m, self.origin)
        V = mesh.vertices.astype(np.float64)
        A, B, C = V[mesh.faces[:, 0]], V[mesh.faces[:, 1]], V[mesh.faces[:, 2]]
        edge = np.maximum.reduce([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - A, axis=1),
                                  np.linalg.norm(C - B, axis=1)])
        n_sub = np.maximum(1, np.ceil(edge / self.step)).astype(np.int64)
        for n in np.unique(n_sub):
            idx = np.nonzero(n_sub == n)[0]
            grid = self._bary_grid(int(n))                    # (K, 2)
            per_chunk = max(1, self.chunk_points // len(grid))
            for s in range(0, len(idx), per_chunk):
                t = idx[s: s + per_chunk]
                a, b = grid[:, 0][None, :, None], grid[:, 1][None, :, None]
                pts = A[t][:, None, :] + a * (B[t] - A[t])[:, None, :] + b * (C[t] - A[t])[:, None, :]
                labels = np.repeat(mesh.face_instance[t], len(grid))
                acc.add(pts.reshape(-1, 3), labels)
        return acc.result(self.step)
