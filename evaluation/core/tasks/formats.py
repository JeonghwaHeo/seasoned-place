"""Output files shared by the tasks (supplementary Sec. C.3, C.4).

``map.ply``                 objects as 3D points in the world frame of the method: one vertex per point with
                            ``x y z`` (float32) and ``instance_id`` (int32). Only the final map; labels are not used.
                            Ties between objects (e.g. two objects with the same points) are broken by the order
                            in which the objects first appear in the file.
``trajectory_<k>.txt``      camera poses (colour optical frame -> world) in TUM format ``t[s] x y z qx qy qz qw`` at
                            any times; one file per map, in that map's own frame (``trajectory_0.txt`` when the method
                            ends with one map). Two or more files = the session ended with maps that were never merged.
``correspondences.json``    ``{"correspondences": [{"p": id, "c": id, "F": 4x4 | "translation": [x, y, z]}, ...]}``;
                            ``F`` maps the object's points in the frame of map p to their place in the frame of map c;
                            the pose change is optional. ``"alignment"`` (4x4, map p -> map c) may be given; it is not
                            scored.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..fileio import read_json, read_points_ply, write_json, write_points_ply, write_tum
from ..metrics.matching import Correspondence

MAP_FILE = "map.ply"
CORRESPONDENCES_FILE = "correspondences.json"


@dataclass
class PointMap:
    ids: List[str]                    # object ids as strings
    points: np.ndarray                # (P, 3) float64, method world frame
    owner: np.ndarray                 # (P,) object index into ids

    @classmethod
    def empty(cls) -> "PointMap":
        return cls([], np.zeros((0, 3)), np.zeros(0, np.int64))

    @classmethod
    def read(cls, path: Path) -> "PointMap":
        xyz, iid = read_points_ply(path)
        finite = np.isfinite(xyz).all(1)
        xyz, iid = xyz[finite], iid[finite]
        uniq, first, inv = np.unique(iid, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")          # objects in the order of their first point in the file
        rank = np.empty(len(uniq), np.int64)
        rank[order] = np.arange(len(uniq))
        return cls([str(int(u)) for u in uniq[order]], xyz, rank[inv.reshape(-1)])

    def write(self, path: Path) -> None:
        ids = np.asarray([int(i) for i in self.ids], np.int64)
        write_points_ply(path, self.points, ids[self.owner] if len(self.owner) else np.zeros(0, np.int64))

    def __len__(self) -> int:
        return len(self.ids)


def trajectory_poses(tracks: Sequence[Tuple[np.ndarray, np.ndarray]]
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t_ns, T, map_id)`` of every pose of the maps, ordered by time. ``tracks`` are ordered by the time of their
    first pose (map 0 starts first); a time held by several maps keeps the pose of the map that starts first."""
    if not tracks:
        return np.zeros(0, np.int64), np.zeros((0, 4, 4)), np.zeros(0, np.int64)
    t = np.concatenate([np.asarray(tr[0], np.int64) for tr in tracks])
    T = np.concatenate([np.asarray(tr[1], np.float64) for tr in tracks])
    m = np.concatenate([np.full(len(tr[0]), k, np.int64) for k, tr in enumerate(tracks)])
    order = np.lexsort((m, t))
    t, T, m = t[order], T[order], m[order]
    keep = np.ones(len(t), bool)
    keep[1:] = t[1:] != t[:-1]
    return t[keep], T[keep], m[keep]


def write_trajectory(folder: Path, k: int, times_ns, poses) -> None:
    write_tum(Path(folder) / f"trajectory_{k}.txt", times_ns, poses)


def read_correspondences(path: Path) -> List[Correspondence]:
    if not Path(path).is_file():
        return []
    doc = read_json(path)
    out = []
    for k, r in enumerate(doc.get("correspondences", [])):
        F = np.asarray(r["F"], float) if r.get("F") is not None else None
        tr = np.asarray(r["translation"], float) if r.get("translation") is not None else None
        out.append(Correspondence(f"{k:06d}", str(int(r["p"])), str(int(r["c"])), F, tr))
    return out


def write_correspondences(path: Path, rows: Sequence[Dict], alignment: Optional[np.ndarray] = None) -> None:
    doc: Dict = {"correspondences": list(rows)}
    if alignment is not None:
        doc["alignment"] = np.asarray(alignment).tolist()
    write_json(path, doc, indent=None)
