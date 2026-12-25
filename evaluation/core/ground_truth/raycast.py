"""GPU ray casting of the semantic meshes with NVIDIA Warp (CUDA); used only to build the scoring ground truth.

``warp_device``      initialises Warp once per process and returns the CUDA device
``FrameObserver``    one session: casts every pixel of a frame into the session's semantic mesh at the GT pose,
                     compares the rendered z-depth with the sensor depth (``MaskReason`` per pixel) and
                     accumulates, on the GPU, per-instance pixel counts by reason and the mesh-surface voxels hit by
                     valid pixels (hits and frames per voxel)
``PlaceEvidence``    the GT placement of removed / added instances cast into the other session's frames: pixels where
                     that session's sensor depth reaches the place (it was observed, so absence can be claimed)

Rays leave the camera centre through integer pixel coordinates ``(u, v)`` of the cropped grid (OpenCV K), so z-depth
is ``t / |K^-1 (u, v, 1)|``. Reason precedence: miss, beyond range, boundary, no depth, occluded, behind, valid.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mesh import SemanticMesh
from .reasons import MaskReason


@dataclass(frozen=True)
class ObservationSettings:
    max_depth_m: float
    tol_abs_m: float
    tol_rel: float
    boundary_px: int

    @classmethod
    def from_thresholds(cls, gt: dict) -> "ObservationSettings":
        return cls(float(gt["max_depth_m"]), float(gt["depth_tolerance_abs_m"]), float(gt["depth_tolerance_rel"]),
                   int(gt["boundary_px"]))

_wp = None
_KERNELS: Dict[str, object] = {}
_OFF = 1 << 17                      # voxel index offset (18 bits per axis)
N_REASONS = len(MaskReason.NAMES)


def warp_device(device: str = "cuda:0"):
    """Import + initialise Warp (quiet) and build the kernels once; returns the device object."""
    global _wp
    if _wp is None:
        import warp as wp

        wp.config.quiet = True
        wp.init()
        from . import warp_kernels as k

        _KERNELS.update(cast=k.cast, classify=k.classify, evidence=k.evidence)
        _wp = wp
    dev = _wp.get_device(device)
    if not dev.is_cuda:
        raise RuntimeError(f"{device} is not a CUDA device")
    return dev


def voxel_keys(ijk: np.ndarray) -> np.ndarray:
    """int64 key of voxel indices (must match the GPU kernel)."""
    q = ijk.astype(np.int64) + _OFF
    if (q < 0).any() or (q >= (1 << 18)).any():
        raise ValueError("voxel index out of the 18-bit range")
    return q[:, 0] * (1 << 36) + q[:, 1] * (1 << 18) + q[:, 2]


def _mesh(wp, mesh: SemanticMesh, device):
    return wp.Mesh(points=wp.array(np.ascontiguousarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3,
                                   device=device),
                   indices=wp.array(np.ascontiguousarray(mesh.faces.reshape(-1), dtype=np.int32), dtype=wp.int32,
                                    device=device))


@dataclass
class FrameObservation:
    counts: np.ndarray            # (n_label, N_REASONS) pixels per GT id and reason
    stats: np.ndarray             # (8,) pixels per reason (+ [7] valid hits outside the mesh voxels)


class FrameObserver:
    """Per-session GPU state: mesh BVH, mesh-voxel lookup and the per-voxel accumulators."""

    def __init__(self, mesh: SemanticMesh, voxel_ijk: np.ndarray, voxel_m: float, origin_m: Sequence[float],
                 K: np.ndarray, width: int, height: int, settings: ObservationSettings, device: str = "cuda:0") -> None:
        dev = warp_device(device)
        wp = _wp
        self.wp, self.dev, self.s = wp, dev, settings
        self.W, self.H = int(width), int(height)
        self.K = np.asarray(K, dtype=np.float64)
        self.n_label = int(mesh.face_instance.max()) + 1 if len(mesh.face_instance) else 1
        self.mesh = _mesh(wp, mesh, dev)
        self.face_label = wp.array(mesh.face_instance.astype(np.int32), dtype=wp.int32, device=dev)
        keys = voxel_keys(voxel_ijk)
        order = np.argsort(keys, kind="stable")
        self.n_keys = len(keys)
        self.keys = wp.array(keys[order], dtype=wp.int64, device=dev)
        self.order = wp.array(order.astype(np.int64), dtype=wp.int64, device=dev)
        self.voxel_m = float(voxel_m)
        self.origin = wp.vec3(*[float(x) for x in origin_m])
        n_px, V = self.W * self.H, len(keys)
        self.label = wp.empty(n_px, dtype=wp.int32, device=dev)
        self.zdepth = wp.empty(n_px, dtype=wp.float32, device=dev)
        self.hit = wp.empty(n_px, dtype=wp.vec3, device=dev)
        self.sensor = wp.empty(n_px, dtype=wp.float32, device=dev)
        self.counts = wp.zeros((self.n_label, N_REASONS), dtype=wp.int32, device=dev)
        self.stats = wp.zeros(8, dtype=wp.int32, device=dev)
        self.hit_count = wp.zeros(V, dtype=wp.int32, device=dev)
        self.frame_count = wp.zeros(V, dtype=wp.int32, device=dev)
        self.last_frame = wp.full(V, -1, dtype=wp.int32, device=dev)
        self._frame_no = 0

    def observe(self, T_wc: np.ndarray, depth_m: np.ndarray) -> FrameObservation:
        wp, s = self.wp, self.s
        R = wp.mat33(*np.asarray(T_wc[:3, :3], dtype=np.float32).reshape(-1).tolist())
        t = wp.vec3(*np.asarray(T_wc[:3, 3], dtype=np.float32).tolist())
        fx, fy, cx, cy = (float(self.K[0, 0]), float(self.K[1, 1]), float(self.K[0, 2]), float(self.K[1, 2]))
        n_px = self.W * self.H
        self.sensor.assign(np.ascontiguousarray(depth_m, dtype=np.float32).reshape(-1))
        self.counts.zero_()
        self.stats.zero_()
        wp.launch(_KERNELS["cast"], dim=n_px, device=self.dev,
                  inputs=[self.mesh.id, self.face_label, R, t, fx, fy, cx, cy, self.W, self.label, self.zdepth,
                          self.hit])
        wp.launch(_KERNELS["classify"], dim=n_px, device=self.dev,
                  inputs=[self.label, self.zdepth, self.sensor, self.hit, self.W, self.H, s.boundary_px, s.tol_abs_m,
                          s.tol_rel, s.max_depth_m, self.n_label, self.keys, self.order, self.n_keys, self.voxel_m,
                          self.origin, self._frame_no, self.counts, self.hit_count, self.last_frame,
                          self.frame_count, self.stats])
        self._frame_no += 1
        return FrameObservation(self.counts.numpy().copy(), self.stats.numpy().copy())

    def voxel_counts(self) -> Tuple[np.ndarray, np.ndarray]:
        """(hits, frames) per mesh voxel, in the order of the ``voxel_ijk`` given at construction."""
        return self.hit_count.numpy().copy(), self.frame_count.numpy().copy()

    def render_labels(self, T_wc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(label, z-depth) images of one pose (tests / visual checks)."""
        wp = self.wp
        R = wp.mat33(*np.asarray(T_wc[:3, :3], dtype=np.float32).reshape(-1).tolist())
        t = wp.vec3(*np.asarray(T_wc[:3, 3], dtype=np.float32).tolist())
        wp.launch(_KERNELS["cast"], dim=self.W * self.H, device=self.dev,
                  inputs=[self.mesh.id, self.face_label, R, t, float(self.K[0, 0]), float(self.K[1, 1]),
                          float(self.K[0, 2]), float(self.K[1, 2]), self.W, self.label, self.zdepth, self.hit])
        return (self.label.numpy().reshape(self.H, self.W).copy(), self.zdepth.numpy().reshape(self.H, self.W).copy())


class PlaceEvidence:
    """Casts the placements of several instances (one mesh each) into one session's frames."""

    COLS = ("in_view", "observed", "occluded", "no_depth")

    def __init__(self, meshes: Sequence[SemanticMesh], K: np.ndarray, width: int, height: int,
                 settings: ObservationSettings, device: str = "cuda:0") -> None:
        dev = warp_device(device)
        wp = _wp
        self.wp, self.dev, self.s = wp, dev, settings
        self.W, self.H = int(width), int(height)
        self.K = np.asarray(K, dtype=np.float64)
        self._meshes = [_mesh(wp, m, dev) for m in meshes]
        self.mesh_ids = wp.array(np.asarray([m.id for m in self._meshes], dtype=np.uint64), dtype=wp.uint64,
                                 device=dev)
        lo = np.stack([m.vertices.min(0) for m in meshes]) if meshes else np.zeros((0, 3))
        hi = np.stack([m.vertices.max(0) for m in meshes]) if meshes else np.zeros((0, 3))
        sel = np.array([[(b >> 0) & 1, (b >> 1) & 1, (b >> 2) & 1] for b in range(8)], bool)
        self.corners = np.where(sel[None], hi[:, None, :], lo[:, None, :]).astype(np.float64)   # (J, 8, 3)
        self.sensor = wp.empty(self.W * self.H, dtype=wp.float32, device=dev)
        self.counts = wp.zeros((max(len(meshes), 1), len(self.COLS)), dtype=wp.int32, device=dev)

    def boxes(self, T_wc: np.ndarray, margin: int = 2) -> List[Tuple[int, int, int, int, int]]:
        """(job, u0, v0, u1, v1) pixel boxes of the jobs whose bounding box is in front of the camera."""
        R, t = T_wc[:3, :3], T_wc[:3, 3]
        pc = (self.corners - t) @ R                     # (J, 8, 3) camera coordinates
        z = pc[..., 2]
        out = []
        for j in range(len(pc)):
            front = z[j] > 1e-3
            if not front.any():
                continue
            if not front.all():
                out.append((j, 0, 0, self.W, self.H))
                continue
            u = self.K[0, 0] * pc[j, :, 0] / z[j] + self.K[0, 2]
            v = self.K[1, 1] * pc[j, :, 1] / z[j] + self.K[1, 2]
            u0, u1 = max(int(np.floor(u.min())) - margin, 0), min(int(np.ceil(u.max())) + margin + 1, self.W)
            v0, v1 = max(int(np.floor(v.min())) - margin, 0), min(int(np.ceil(v.max())) + margin + 1, self.H)
            if u0 < u1 and v0 < v1:
                out.append((j, u0, v0, u1, v1))
        return out

    def observe(self, T_wc: np.ndarray, depth_m: np.ndarray) -> Optional[np.ndarray]:
        """(J, 4) pixel counts [in_view, observed, occluded, no_depth] of one frame (None: nothing in view)."""
        boxes = self.boxes(T_wc)
        if not boxes:
            return None
        wp, s = self.wp, self.s
        b = np.asarray(boxes, dtype=np.int64)
        w, h = b[:, 3] - b[:, 1], b[:, 4] - b[:, 2]
        off = np.concatenate(([0], np.cumsum(w * h))).astype(np.int64)
        self.sensor.assign(np.ascontiguousarray(depth_m, dtype=np.float32).reshape(-1))
        self.counts.zero_()
        R = wp.mat33(*np.asarray(T_wc[:3, :3], dtype=np.float32).reshape(-1).tolist())
        t = wp.vec3(*np.asarray(T_wc[:3, 3], dtype=np.float32).tolist())
        arr = lambda x, dt: wp.array(np.ascontiguousarray(x), dtype=dt, device=self.dev)  # noqa: E731
        wp.launch(_KERNELS["evidence"], dim=int(off[-1]), device=self.dev,
                  inputs=[self.mesh_ids, arr(b[:, 0].astype(np.int32), wp.int32),
                          arr(b[:, 1].astype(np.int32), wp.int32), arr(b[:, 2].astype(np.int32), wp.int32),
                          arr(w.astype(np.int32), wp.int32), arr(off, wp.int64), len(b), R, t,
                          float(self.K[0, 0]), float(self.K[1, 1]), float(self.K[0, 2]), float(self.K[1, 2]),
                          self.W, self.sensor, s.tol_abs_m, s.tol_rel, s.max_depth_m, self.counts])
        return self.counts.numpy()[: len(self._meshes)].copy()
