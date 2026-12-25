"""Rigid-body geometry in numpy.

Conventions: 4x4 homogeneous matrices (float64), column vectors, ``p_a = T_ab @ [p_b, 1]``. Quaternions are in TUM
order ``(qx, qy, qz, qw)``. Invalid poses are all-NaN matrices.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

RIGID_TOL = 1e-6


def nan_pose() -> np.ndarray:
    return np.full((4, 4), np.nan, dtype=np.float64)


def make_pose(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def inv(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform (exact: R^T, -R^T t)."""
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def compose(*Ts: np.ndarray) -> np.ndarray:
    """``Ts[0] @ Ts[1] @ ...``."""
    out = np.eye(4, dtype=np.float64)
    for T in Ts:
        out = out @ np.asarray(T, dtype=np.float64)
    return out


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply ``T`` to ``(N, 3)`` points."""
    pts = np.asarray(points, dtype=np.float64)
    return pts @ np.asarray(T, dtype=np.float64)[:3, :3].T + np.asarray(T, dtype=np.float64)[:3, 3]


def rigid_problems(T: np.ndarray, tol: float = RIGID_TOL) -> List[str]:
    """Reasons why ``T`` is not a finite rigid 4x4 transform (empty list when it is)."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        return [f"shape {T.shape} != (4, 4)"]
    if not np.isfinite(T).all():
        return ["non-finite entries"]
    out = []
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=tol):
        out.append(f"last row {T[3].tolist()} != [0, 0, 0, 1]")
    R = T[:3, :3]
    err = float(np.abs(R.T @ R - np.eye(3)).max())
    if err > tol:
        out.append(f"rotation not orthonormal (max |R^T R - I| = {err:.2e})")
    det = float(np.linalg.det(R))
    if abs(det - 1.0) > tol:
        out.append(f"det(R) = {det:.6f} != 1")
    return out


def is_rigid(T: np.ndarray, tol: float = RIGID_TOL) -> bool:
    return not rigid_problems(T, tol)


def is_nan_pose(T: np.ndarray) -> bool:
    return bool(np.isnan(np.asarray(T, dtype=np.float64)).all())


def quat_to_rotmat(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a unit quaternion given as ``(qx, qy, qz, qw)`` (normalised first)."""
    x, y, z, w = (float(v) for v in q)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError(f"invalid quaternion {q}")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """``(qx, qy, qz, qw)`` of a rotation matrix, unit norm, ``qw >= 0``."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def pose_from_tum(t: Sequence[float], q_xyzw: Sequence[float]) -> np.ndarray:
    return make_pose(quat_to_rotmat(q_xyzw), t)


def tum_from_pose(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(t, q_xyzw)`` of a pose."""
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3].copy(), rotmat_to_quat(T[:3, :3])


def rotation_angle(R: np.ndarray) -> float:
    """Geodesic angle (rad) of a rotation matrix: ``atan2(|axis part|, trace part)``.

    Same value as the trace formula ``arccos((tr R - 1) / 2)`` but well conditioned near 0 and pi (arccos turns
    float rounding of an identity into ~1e-8 rad).
    """
    R = np.asarray(R, dtype=np.float64)
    c = (np.trace(R) - 1.0) / 2.0
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    return float(np.arctan2(np.linalg.norm(v), c))


def pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> Tuple[float, float]:
    """Translation (m) and rotation (rad) of ``T_ref^-1 T_est``."""
    E = inv(T_ref) @ np.asarray(T_est, dtype=np.float64)
    return float(np.linalg.norm(E[:3, 3])), rotation_angle(E[:3, :3])


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    return (np.sin((1 - u) * theta) * q0 + np.sin(u * theta) * q1) / np.sin(theta)


def interpolate_pose(times: np.ndarray, poses: np.ndarray, t: float) -> Optional[np.ndarray]:
    """Pose at time ``t`` on a track (rotation slerp, translation linear); None outside ``[times[0], times[-1]]``.

    ``times`` must be strictly increasing. Extrapolation is never done.
    """
    times = np.asarray(times)
    if len(times) == 0 or t < times[0] or t > times[-1]:
        return None
    k = int(np.searchsorted(times, t, side="right")) - 1
    if k >= len(times) - 1:
        return np.array(poses[-1], dtype=np.float64)
    t0, t1 = float(times[k]), float(times[k + 1])
    u = 0.0 if t1 == t0 else (float(t) - t0) / (t1 - t0)
    if u == 0.0:
        return np.array(poses[k], dtype=np.float64)
    q = _slerp(rotmat_to_quat(poses[k][:3, :3]), rotmat_to_quat(poses[k + 1][:3, :3]), u)
    p = (1 - u) * np.asarray(poses[k][:3, 3]) + u * np.asarray(poses[k + 1][:3, 3])
    return make_pose(quat_to_rotmat(q), p)


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix (SVD), for cleaning up accumulated float error."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def rotation_angles_deg(R: np.ndarray) -> np.ndarray:
    """Geodesic angles (deg) of a stack of rotations (N, 3, 3), atan2 form (accurate near 0)."""
    c = (np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1) / 2.0
    return np.degrees(np.arctan2(np.linalg.norm(v, axis=1), c))


def fit_similarity(src: np.ndarray, dst: np.ndarray, with_scale: bool = False
                   ) -> Tuple[Optional[np.ndarray], float, str]:
    """``(A, s, how)`` minimising ``|s R src + t - dst|`` (Umeyama); ``A = [[s R, t], [0, 1]]``, ``s = 1`` without
    scale. ``A`` is None when the points are degenerate (fewer than 3, collinear or coincident)."""
    if len(src) < 3:
        return None, 1.0, "fewer_than_3_points"
    ms, md = src.mean(0), dst.mean(0)
    S, D = src - ms, dst - md
    sv = np.linalg.svd(S, compute_uv=False)
    if sv[1] < 1e-6 * max(sv[0], 1e-12):
        return None, 1.0, "degenerate_positions"
    U, d, Vt = np.linalg.svd(D.T @ S)
    E = np.eye(3)
    E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = float((d * np.diag(E)).sum() / (S ** 2).sum()) if with_scale else 1.0
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = s * R, md - s * R @ ms
    return A, s, "umeyama_sim3" if with_scale else "umeyama_se3"


def transform(A: Optional[np.ndarray], xyz: np.ndarray) -> np.ndarray:
    """Points (N, 3) moved by ``A`` (None = identity)."""
    if A is None:
        return np.asarray(xyz, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    return xyz @ A[:3, :3].T + A[:3, 3]
