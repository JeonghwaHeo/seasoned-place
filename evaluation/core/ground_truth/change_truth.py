"""Change ground truth of a pair (p, c) (supplementary Sec. C.5, "Change labels").

Every instance present in p or c gets one row:
  persistent   present in both; GT pose change ``F = T_object_c @ inv(T_object_p)`` (in the room frame) measured at
               the origin of its object frame in p; moved / unchanged is decided at evaluation time with the
               thresholds.
  removed      present only in p; scored when its place is observed in c (the placement of p is cast into the ground-
               truth frames of c: enough frames with enough pixels whose measured depth reaches the place).
  added        present only in c; scored when its place is observed in p.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from ..dataset import Place
from ..geometry import inv, rotation_angle
from .mesh import SemanticMesh
from .observed_surface import GroundTruthFrames, gt_poses, prefetch_depth
from .raycast import ObservationSettings, PlaceEvidence

EvidenceKey = Tuple[str, int, str, str]     # (kind, instance id, geometry session, target session)


def pose_change(Tp: np.ndarray, Tc: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Displacement of the object-frame origin (m), rotation change (deg) and ``F`` with ``F @ Tp = Tc``."""
    F = Tc @ inv(Tp)
    dt = float(np.linalg.norm(Tc[:3, 3] - Tp[:3, 3]))
    dr = math.degrees(rotation_angle(Tc[:3, :3] @ Tp[:3, :3].T))
    return dt, dr, F


def evidence_jobs(place: Place, p: str, c: str) -> List[EvidenceKey]:
    ip, ic = place.session(p).instance_poses, place.session(c).instance_poses
    jobs = [("removed", g, p, c) for g in sorted(set(ip) - set(ic))]
    jobs += [("added", g, c, p) for g in sorted(set(ic) - set(ip))]
    return jobs


def run_evidence(place: Place, jobs: Iterable[EvidenceKey], thresholds: Dict[str, Any], device: str,
                 log=print) -> Dict[EvidenceKey, Dict[str, int]]:
    """Per job the number of ground-truth frames of the target session whose measured depth reaches the place
    (``frames_observed``) and whether the place counts as observed."""
    th = thresholds
    jobs = sorted(set(jobs), key=lambda j: (j[3], j[2], j[1], j[0]))
    meshes: Dict[Tuple[str, int], SemanticMesh] = {}
    by_geom: Dict[str, set] = defaultdict(set)
    for j in jobs:
        by_geom[j[2]].add(j[1])
    for sid, ids in sorted(by_geom.items()):
        mesh = SemanticMesh.read(place.session(sid).semantic_mesh_path)
        for g, sub in mesh.split(ids).items():
            meshes[(sid, int(g))] = sub
    by_target: Dict[str, List[EvidenceKey]] = defaultdict(list)
    out: Dict[EvidenceKey, Dict[str, int]] = {}
    for j in jobs:
        if (j[2], j[1]) in meshes:
            by_target[j[3]].append(j)
        else:                                  # no faces in the semantic mesh: no place to check
            out[j] = {"frames_observed": 0, "place_observed": False}
    for target, tjobs in sorted(by_target.items()):
        frames = GroundTruthFrames.of(place, target, int(th["frame_step"]))
        valid, T = gt_poses(place, target, frames)
        K, W, H, scale = place.session(target).camera()
        pe = PlaceEvidence([meshes[(j[2], j[1])] for j in tjobs], K, W, H, ObservationSettings.from_thresholds(th),
                           device)
        observed_frames = np.zeros(len(tjobs), np.int64)
        idx = [k for k in range(len(frames)) if valid[k]]
        for k, depth in prefetch_depth(place, target, frames, idx, scale):
            cnt = pe.observe(T[k], depth)
            if cnt is not None:
                observed_frames += cnt[:, 1] >= int(th["place_min_pixels"])
        for i, j in enumerate(tjobs):
            out[j] = {"frames_observed": int(observed_frames[i]),
                      "place_observed": bool(observed_frames[i] >= int(th["place_min_frames"]))}
        log(f"[{place.id}/{target}] place evidence for {len(tjobs)} instances")
    return out


def pair_truth(place: Place, p: str, c: str, inst_p: Dict[int, Dict[str, Any]], inst_c: Dict[int, Dict[str, Any]],
               evidence: Dict[EvidenceKey, Dict[str, int]]) -> List[Dict[str, Any]]:
    """Rows of one pair. ``inst_p`` / ``inst_c``: the session ground truth records by instance id."""
    ip, ic = place.session(p).instance_poses, place.session(c).instance_poses
    md = place.metadata
    rows = []
    for g in sorted(set(ip) | set(ic)):
        pp, pc = g in ip, g in ic
        rp, rc = inst_p.get(g, {}), inst_c.get(g, {})
        row: Dict[str, Any] = {
            "id": g, "in_scope": md.in_scope(g), "present_p": pp, "present_c": pc,
            "in_mesh_p": bool(pp and rp.get("in_semantic_mesh")), "in_mesh_c": bool(pc and rc.get("in_semantic_mesh")),
            "observable_p": bool(pp and rp.get("observable")), "observable_c": bool(pc and rc.get("observable"))}
        if pp and pc:
            dt, dr, F = pose_change(ip[g]["T_object"], ic[g]["T_object"])
            row.update({"kind": "persistent", "dt_m": dt, "drot_deg": dr, "F": F.tolist(),
                        "anchor_p": ip[g]["T_object"][:3, 3].tolist()})
        else:
            kind = "removed" if pp else "added"
            job = ("removed", g, p, c) if pp else ("added", g, c, p)
            ev = evidence.get(job, {"frames_observed": 0, "place_observed": False})
            own_mesh, own_obs = (row["in_mesh_p"], row["observable_p"]) if pp else (row["in_mesh_c"],
                                                                                       row["observable_c"])
            row.update({"kind": kind, "place_frames_observed": ev["frames_observed"],
                        "place_observed": ev["place_observed"],
                        "scored": bool(row["in_scope"] and own_mesh and own_obs and ev["place_observed"])})
        rows.append(row)
    return rows
