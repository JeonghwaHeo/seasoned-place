"""Trajectory metrics (supplementary Sec. C.5, "Trajectory"; Tab. 16).

Every pose of the estimated trajectory is compared with the ground-truth pose at its time (``reference_poses``). The
trajectory is fitted to the ground truth with the poses of its first map (``alignment.py``); APE is the position and
rotation error of each scored pose after the fit, so a map that is never merged keeps its misplacement. RPE compares
the relative motion between each scored pose and the first later one whose ground-truth path length from it reaches
``rpe_path_length_m``, without alignment (the Sim(3) scale is applied). With ``maps="first"`` only the poses of the
first map are scored. A session fails if it has no trajectory, ends in two or more maps, or diverges (APE above
``divergence_ape_m``). Failed sessions (only diverged ones with ``exclude_all_failed=False``) are excluded from APE
and RPE. Group values are root mean squares over the scored poses of the remaining sessions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ..geometry import interpolate_pose, rotation_angles_deg
from .alignment import fit_trajectory

MAPS = ("all", "first")


def reference_poses(gt_t_ns: np.ndarray, gt_T: np.ndarray, t_ns: np.ndarray, tolerance_ns: int, max_gap_ns: int
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """``(valid, T)``: the ground-truth pose at each time of ``t_ns``: the ground-truth pose within ``tolerance_ns``
    if there is one, otherwise the interpolation between the two neighbouring ground-truth poses when they are at
    most ``max_gap_ns`` apart."""
    n = len(t_ns)
    T = np.full((n, 4, 4), np.nan)
    valid = np.zeros(n, bool)
    if not len(gt_t_ns):
        return valid, T
    k = np.searchsorted(gt_t_ns, t_ns)
    for i, t in enumerate(np.asarray(t_ns, np.int64)):
        near = [j for j in (k[i] - 1, k[i]) if 0 <= j < len(gt_t_ns) and abs(int(gt_t_ns[j]) - int(t)) <= tolerance_ns]
        if near:
            j = min(near, key=lambda j: abs(int(gt_t_ns[j]) - int(t)))
            T[i], valid[i] = gt_T[j], True
            continue
        a, b = k[i] - 1, k[i]
        if 0 <= a and b < len(gt_t_ns) and int(gt_t_ns[b]) - int(gt_t_ns[a]) <= max_gap_ns:
            P = interpolate_pose(gt_t_ns[a:b + 1], gt_T[a:b + 1], int(t))
            if P is not None:
                T[i], valid[i] = P, True
    return valid, T


def ape_errors(A: np.ndarray, scale: float, Tp: np.ndarray, Tg: np.ndarray):
    pos = Tp[:, :3, 3] @ A[:3, :3].T + A[:3, 3]
    et = np.linalg.norm(pos - Tg[:, :3, 3], axis=1)
    R = (A[:3, :3] / scale)[None] @ Tp[:, :3, :3]
    er = rotation_angles_deg(np.transpose(Tg[:, :3, :3], (0, 2, 1)) @ R)
    return et, er


def rpe_errors(G: np.ndarray, P: np.ndarray, Tp: np.ndarray, Tg: np.ndarray, scale: float, delta_m: float):
    n = len(G)
    rpe_t = np.full(n, np.nan)
    rpe_r = np.full(n, np.nan)
    g = np.nonzero(G)[0]
    if len(g) < 2:
        return rpe_t, rpe_r
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Tg[g, :3, 3], axis=0), axis=1))])
    nxt = np.searchsorted(cum, cum + delta_m, side="left")
    for a, b in enumerate(nxt):
        if b >= len(g):
            continue
        i, j = int(g[a]), int(g[b])
        if P[i] and P[j]:
            dg = np.linalg.inv(Tg[i]) @ Tg[j]
            dp = np.linalg.inv(Tp[i]) @ Tp[j]
            dp[:3, 3] *= scale
            E = np.linalg.inv(dg) @ dp
            rpe_t[i] = np.linalg.norm(E[:3, 3])
            rpe_r[i] = rotation_angles_deg(E[None, :3, :3])[0]
    return rpe_t, rpe_r


def evaluate_session(Tg: np.ndarray, gt_valid: np.ndarray, Tp: np.ndarray, map_id: np.ndarray, n_maps: int,
                     thresholds: Dict[str, Any], with_scale: bool = False, maps: str = "all") -> Dict[str, Any]:
    """Per-session result for the estimated poses ``Tp`` (ordered by time, ``map_id`` 0 = the map that starts first)
    and the ground-truth poses ``Tg`` at the same times; the squared errors are kept for pooling (``_sq``)."""
    n = len(map_id)
    if n == 0:
        return {"n_poses": 0, "n_scored": 0, "failure": "no_trajectory", "alignment": None,
                "ape_t_m": None, "ape_r_deg": None, "rpe_t_m": None, "rpe_r_deg": None,
                "_sq": {k: np.zeros(0) for k in ("ape_t", "ape_r", "rpe_t", "rpe_r")}}
    G = gt_valid.astype(bool)
    P = np.ones(n, bool) if maps == "all" else (map_id == 0)
    V = G & P
    al = fit_trajectory(Tp, Tg, G, map_id, with_scale, int(thresholds["min_fit_poses"]))
    et = np.full(n, np.nan)
    er = np.full(n, np.nan)
    if al.A is not None and V.any():
        et[V], er[V] = ape_errors(al.A, al.scale, Tp[V], Tg[V])
    rpe_t, rpe_r = rpe_errors(G, P, Tp, Tg, al.scale, float(thresholds["rpe_path_length_m"]))
    rp = ~np.isnan(rpe_t)
    ape_t = float(np.sqrt(np.mean(et[V] ** 2))) if V.any() else None
    failure = None
    if not G.any():
        failure = "no_trajectory"
    elif n_maps >= 2:
        failure = "unmerged_maps"
    if ape_t is not None and ape_t > float(thresholds["divergence_ape_m"]):
        failure = "diverged"
    return {"n_poses": n, "n_scored": int(V.sum()), "failure": failure, "alignment": al.to_dict(),
            "ape_t_m": ape_t, "ape_r_deg": float(np.sqrt(np.mean(er[V] ** 2))) if V.any() else None,
            "rpe_t_m": float(np.sqrt(np.mean(rpe_t[rp] ** 2))) if rp.any() else None,
            "rpe_r_deg": float(np.sqrt(np.mean(rpe_r[rp] ** 2))) if rp.any() else None,
            "_sq": {"ape_t": et[V] ** 2, "ape_r": er[V] ** 2, "rpe_t": rpe_t[rp] ** 2, "rpe_r": rpe_r[rp] ** 2}}


def aggregate(sessions: List[Dict[str, Any]], exclude_all_failed: bool = True) -> Dict[str, Any]:
    """Pooled RMSE over the scored poses of the sessions; failed sessions (or, without ``exclude_all_failed``, only
    diverged ones) are left out of APE and RPE."""
    keep = [s for s in sessions if s["failure"] != "diverged" and not (exclude_all_failed and s["failure"])]
    out: Dict[str, Any] = {"sessions": len(sessions),
                           "failed": sum(1 for s in sessions if s["failure"]),
                           "failures": {}, "excluded_from_errors": len(sessions) - len(keep)}
    for s in sessions:
        if s["failure"]:
            out["failures"][s["failure"]] = out["failures"].get(s["failure"], 0) + 1
    for k, name in (("ape_t", "ape_t_m"), ("ape_r", "ape_r_deg"), ("rpe_t", "rpe_t_m"), ("rpe_r", "rpe_r_deg")):
        v = np.concatenate([s["_sq"][k] for s in keep]) if keep else np.zeros(0)
        out[name] = float(np.sqrt(v.mean())) if len(v) else None
    return out
