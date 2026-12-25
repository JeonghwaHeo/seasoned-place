"""Scoring ground truth of one session (supplementary Sec. C.5, "Scoring ground truth").

The semantic mesh is rendered at the ground-truth pose of the frames of ``GroundTruthFrames`` (every RGB frame whose
index is divisible by ``frame_step`` and that has a paired depth frame) and compared with the measured depth. A pixel
is valid when the depths agree within ``abs + rel * depth``, up to the maximum depth, and outside a band around
instance boundaries. The mesh voxels hit by valid pixels form the *observed surface*; an instance is *observable* when
it has enough valid pixels in enough frames. Only ground-truth poses are used.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np

from ..dataset import Place
from .mesh import MeshVoxelizer, SemanticMesh
from .raycast import FrameObserver, ObservationSettings
from .reasons import MaskReason


@dataclass(frozen=True)
class GroundTruthFrames:
    """The frames a session's ground truth is built from: every RGB frame whose index is divisible by ``frame_step``
    and that has a paired depth frame."""
    rgb_idx: np.ndarray
    depth_idx: np.ndarray
    t_ns: np.ndarray

    @classmethod
    def of(cls, place: Place, session: str, frame_step: int) -> "GroundTruthFrames":
        sess = place.session(session)
        pairs, times = sess.rgbd_pairs(), sess.color_times()
        rgb = [r for r in sorted(pairs) if r % int(frame_step) == 0 and r in times]
        return cls(np.asarray(rgb, np.int64), np.asarray([pairs[r] for r in rgb], np.int64),
                   np.asarray([times[r] for r in rgb], np.int64))

    def __len__(self) -> int:
        return len(self.rgb_idx)


def gt_poses(place: Place, session: str, frames: GroundTruthFrames) -> Tuple[np.ndarray, np.ndarray]:
    """``(valid (N,), T_world_camera (N, 4, 4))`` at the frames."""
    traj = place.session(session).gt_trajectory()
    T = np.full((len(frames), 4, 4), np.nan)
    valid = np.zeros(len(frames), bool)
    for k, t in enumerate(frames.t_ns):
        pose = traj.pose_at(int(t))
        if pose is not None:
            T[k], valid[k] = pose, True
    return valid, T


def prefetch_depth(place: Place, session: str, frames: GroundTruthFrames, indices: Sequence[int], scale: float,
                   workers: int = 6, ahead: int = 12) -> Iterator[Tuple[int, np.ndarray]]:
    """``(index, depth_m)`` in order, decoded by a thread pool ahead of the GPU."""
    sess = place.session(session)

    def load(k: int):
        return k, sess.depth_m(int(frames.depth_idx[k]), scale=scale)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(load, k) for k in indices[:ahead]]
        nxt = len(futs)
        while futs:
            res = futs.pop(0).result()
            if nxt < len(indices):
                futs.append(ex.submit(load, indices[nxt]))
                nxt += 1
            yield res


class InstanceVisibility:
    """Valid pixels per instance and frame -> the observability rule."""

    def __init__(self, min_pixels: int, min_frames: int) -> None:
        self.min_pixels, self.min_frames = int(min_pixels), int(min_frames)
        self.frames: Dict[int, int] = {}
        self.max_pixels: Dict[int, int] = {}

    def add(self, counts: np.ndarray) -> None:
        visible = counts[:, MaskReason.VALID]
        for gid in np.nonzero(visible)[0]:
            if gid == 0:
                continue
            v = int(visible[gid])
            g = int(gid)
            self.max_pixels[g] = max(self.max_pixels.get(g, 0), v)
            if v >= self.min_pixels:
                self.frames[g] = self.frames.get(g, 0) + 1

    def observable(self, gid: int) -> bool:
        return self.frames.get(int(gid), 0) >= self.min_frames


def build_session(place: Place, session: str, thresholds: Dict[str, Any], device: str = "cuda:0",
                  log=print) -> Dict[str, Any]:
    """Returns ``{"surface": arrays, "trajectory": arrays, "instances": [...], "summary": {...}}``; the trajectory is
    the full ground-truth camera trajectory of the session."""
    t0 = time.time()
    th = thresholds
    frames = GroundTruthFrames.of(place, session, int(th["frame_step"]))
    sess = place.session(session)
    K, W, H, scale = sess.camera()
    valid, T = gt_poses(place, session, frames)
    mesh = SemanticMesh.read(sess.semantic_mesh_path)
    face_counts = mesh.instance_counts()
    surface = MeshVoxelizer(float(th["voxel_m"]), tuple(th["voxel_origin_m"]),
                            float(th["surface_sample_step_m"])).voxelize(mesh)
    obs = FrameObserver(mesh, surface["voxel_ijk"], float(surface["voxel_m"][0]), surface["origin_m"], K, W, H,
                        ObservationSettings.from_thresholds(th), device)
    vis = InstanceVisibility(th["observable_min_pixels"], th["observable_min_frames"])
    idx = [k for k in range(len(frames)) if valid[k]]
    for k, depth in prefetch_depth(place, session, frames, idx, scale):
        res = obs.observe(T[k], depth)
        vis.add(res.counts)
    hits, nframes = obs.voxel_counts()
    keep = np.nonzero(nframes >= max(int(th["observed_voxel_min_frames"]), 1))[0]
    observed = {"voxel_ijk": surface["voxel_ijk"][keep], "instance_id": surface["instance_id"][keep],
                "valid": surface["valid"][keep], "frame_count": nframes[keep].astype(np.int32),
                "voxel_m": np.asarray(surface["voxel_m"], np.float64),
                "origin_m": np.asarray(surface["origin_m"], np.float64)}
    ids, n = np.unique(observed["instance_id"][observed["valid"]], return_counts=True)
    n_obs = {int(i): int(c) for i, c in zip(ids, n)}
    md = place.metadata
    instances: List[Dict[str, Any]] = []
    for gid, rec in sorted(sess.instance_poses.items()):
        instances.append({
            "id": gid, "name": str(rec.get("name", "")), "in_scope": md.in_scope(gid),
            "in_semantic_mesh": int(face_counts.get(str(gid), 0)) > 0, "observable": vis.observable(gid),
            "n_visible_frames": int(vis.frames.get(gid, 0)), "max_visible_pixels": int(vis.max_pixels.get(gid, 0)),
            "n_observed_voxels": n_obs.get(gid, 0), "T_object": rec["T_object"].tolist()})
    summary = {"place": place.id, "session": session, "frames": len(frames), "frames_with_gt_pose": int(valid.sum()),
               "instances_present": len(instances),
               "instances_observable": sum(1 for r in instances if r["observable"]),
               "surface_voxels": int(len(surface["valid"])), "observed_voxels": int(len(keep)),
               "device": device, "wall_s": round(time.time() - t0, 1)}
    log(f"[{place.id}/{session}] {len(idx)} frames, {summary['instances_observable']}/{len(instances)} observable, "
        f"{summary['observed_voxels']}/{summary['surface_voxels']} voxels observed, {summary['wall_s']} s")
    gt = sess.gt_trajectory()
    return {"surface": observed, "trajectory": {"t_ns": np.asarray(gt.times_ns, np.int64),
                                                "T_wc": np.asarray(gt.poses, np.float64)},
            "instances": instances, "summary": summary}
