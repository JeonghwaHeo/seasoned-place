"""One captured session of a place: sensor streams of a capture, GT trajectory, semantic map and scene graph."""
from __future__ import annotations

import csv
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..fileio import read_depth_png_m, read_json, read_tum, read_yaml
from ..geometry import interpolate_pose
from . import layout


class Trajectory:
    """Poses ``T_world_camera`` at strictly increasing times; ``pose_at`` returns exact rows or interpolates inside
    the range (rotation slerp, translation linear) and never extrapolates."""

    def __init__(self, times_ns: np.ndarray, poses: np.ndarray) -> None:
        self.times_ns = np.asarray(times_ns, dtype=np.int64)
        self.poses = np.asarray(poses, dtype=np.float64)
        self._exact = {int(t): k for k, t in enumerate(self.times_ns)}

    @classmethod
    def read(cls, path: Path) -> "Trajectory":
        return cls(*read_tum(path))

    def pose_at(self, t_ns: int) -> Optional[np.ndarray]:
        k = self._exact.get(int(t_ns))
        if k is not None:
            return self.poses[k].copy()
        if len(self.times_ns) == 0:
            return None
        return interpolate_pose(self.times_ns, self.poses, int(t_ns))


class Session:
    """``folder`` is the session id of the manifest, e.g. ``DAY_05/EVENT_03_MEAL``."""

    def __init__(self, place_root: Path, folder: str, info: Optional[Dict[str, Any]] = None) -> None:
        self.place_root = Path(place_root)
        self.folder = folder
        self.dir = self.place_root / folder
        self.info = info or {}

    def __repr__(self) -> str:
        return f"Session({self.folder})"

    # ---------------------------------------------------------------- captures
    @property
    def captures(self) -> List[str]:
        return list(self.info.get("captures") or sorted(p.name for p in (self.dir / "input").iterdir()))

    @property
    def sparse_capture(self) -> str:
        caps = [c for c in self.captures if c.startswith("SPARSE")]
        if len(caps) != 1:
            raise ValueError(f"{self.folder}: expected one SPARSE capture, found {caps}")
        return caps[0]

    def input_dir(self, capture: Optional[str] = None) -> Path:
        return layout.capture_input(self.dir, capture or self.sparse_capture)

    def pose_dir(self, capture: Optional[str] = None) -> Path:
        return layout.capture_pose(self.dir, capture or self.sparse_capture)

    def color_path(self, idx: int, capture: Optional[str] = None) -> Path:
        return self.input_dir(capture) / layout.COLOR_DIR / layout.frame_name(idx)

    def depth_path(self, idx: int, capture: Optional[str] = None) -> Path:
        return self.input_dir(capture) / layout.DEPTH_DIR / layout.frame_name(idx)

    def _index(self, name: str, capture: Optional[str]) -> List[Dict[str, str]]:
        with open(self.input_dir(capture) / layout.INDEX_DIR / name, newline="") as f:
            return list(csv.DictReader(f))

    def color_times(self, capture: Optional[str] = None) -> Dict[int, int]:
        """``{rgb idx: t_ns}``."""
        return {int(r["idx"]): int(r["t_ns"]) for r in self._index(layout.INDEX_COLOR, capture)}

    def depth_times(self, capture: Optional[str] = None) -> Dict[int, int]:
        return {int(r["idx"]): int(r["t_ns"]) for r in self._index(layout.INDEX_DEPTH, capture)}

    def lidar_times(self, capture: Optional[str] = None) -> Dict[int, int]:
        return {int(r["idx"]): int(r["t_ns"]) for r in self._index(layout.INDEX_LIDAR, capture)}

    def rgbd_pairs(self, capture: Optional[str] = None) -> Dict[int, int]:
        """``{rgb idx: depth idx}`` (the depth frame of each colour frame)."""
        return {int(r["color_idx"]): int(r["depth_idx"]) for r in self._index(layout.INDEX_RGBD_PAIRS, capture)}

    def calibration(self, capture: Optional[str] = None) -> Dict[str, Any]:
        return read_yaml(self.input_dir(capture) / layout.CALIBRATION_FILE)

    def camera(self, capture: Optional[str] = None) -> Tuple[np.ndarray, int, int, float]:
        """``(K, width, height, depth scale m/unit)`` of the pixel-aligned colour / depth grid."""
        cal = self.calibration(capture)
        c, d = cal["d455_color"], cal.get("d455_depth", {})
        K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
        w, h = c["resolution"]
        return K, int(w), int(h), float(d.get("depth_scale_m_per_unit", 0.001))

    def depth_m(self, depth_idx: int, capture: Optional[str] = None, scale: float = 0.001) -> np.ndarray:
        return read_depth_png_m(self.depth_path(depth_idx, capture), scale)

    def gt_trajectory(self, capture: Optional[str] = None) -> Trajectory:
        """Ground-truth pose of the colour optical frame (room frame) at every RGB frame of the capture."""
        return Trajectory.read(self.pose_dir(capture) / layout.TRAJ_CAMERA)

    # ---------------------------------------------------------------- ground truth of the session
    @property
    def semantic_mesh_path(self) -> Path:
        return self.dir / layout.SEMANTIC_MESH

    @cached_property
    def instance_poses(self) -> Dict[int, Dict[str, Any]]:
        """``{instance id: record}`` with ``T`` and ``T_object`` as 4x4 arrays (the room structure, id 0, excluded)."""
        doc = read_json(self.dir / layout.INSTANCE_POSES)
        out = {}
        for r in doc["instances"]:
            i = int(r["id"])
            if i == 0:
                continue
            rec = dict(r)
            rec["T"] = np.asarray(r["T"], dtype=np.float64)
            rec["T_object"] = np.asarray(r["T_object"], dtype=np.float64)
            out[i] = rec
        return out

    @cached_property
    def scene_graph(self) -> Dict[str, Any]:
        return read_json(self.dir / layout.SCENE_GRAPH)

    @cached_property
    def scene_graph_delta(self) -> Dict[str, Any]:
        return read_json(self.dir / layout.SCENE_GRAPH_DELTA)

    def scene(self) -> Dict[str, Any]:
        """Objects of the scene graph: ``{"objects": {id: {label, support, T, area, aabb, is_receptacle}},
        "structure": {id: {name, kind}}}`` (ids as strings; the support is an object id or a room part id)."""
        graph = self.scene_graph
        nodes = {n["id"]: n for n in graph["nodes"]}
        support: Dict[Any, Any] = {}
        for e in graph["edges"]:
            if e.get("support") and nodes.get(e["source"], {}).get("type") == "instance":
                if e["source"] in support:
                    raise ValueError(f"{self.folder}: instance {e['source']} has more than one support edge")
                support[e["source"]] = e["target"]
        objects, structure = {}, {}
        for nid, n in nodes.items():
            if n.get("type") == "root":
                structure[str(nid)] = {"name": structure_name(str(nid), n.get("root") or ""), "kind": n.get("root")}
            elif n.get("type") == "instance":
                if nid not in support:
                    raise ValueError(f"{self.folder}: instance {nid} has no support edge")
                objects[str(nid)] = {"label": n["name"], "support": str(support[nid]), "T": n["pose"]["T"],
                                     "area": n.get("area"), "aabb": n.get("aabb"),
                                     "is_receptacle": bool(n.get("is_receptacle"))}
        return {"objects": objects, "structure": structure}


STRUCTURE_PREFIX = {"wall": "Wall", "column": "Column", "partition": "Partition"}


def structure_name(node_id: str, kind: str) -> str:
    """floor -> Floor, ceiling -> Ceiling, W1 -> Wall W1, C1 -> Column C1, P1 -> Partition P1."""
    if kind in ("floor", "ceiling"):
        return kind.capitalize()
    return "%s %s" % (STRUCTURE_PREFIX.get(kind, kind.capitalize()), node_id)
