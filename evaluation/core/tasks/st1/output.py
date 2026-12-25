"""ST1 output, one folder per pair: ``<output>/<place>/<pair>/``

``map.ply``                 the semantic map S_c: objects of the history keep their history id (the instance id of the
                            dataset under the ground-truth history); objects new to the history get ids not in it
``correspondences.json``    optional: the motion of objects of the history (pairs with equal ids, ``p`` = ``c``);
                            objects without an entry are scored with the shift between the centres of their two
                            shapes
``trajectory_<k>.txt``      SLAM setting with an estimated trajectory
``map_p.ply``               only with ``history: built``: the method's own S_p (room frame)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from ..formats import CORRESPONDENCES_FILE, MAP_FILE, PointMap, read_correspondences

MAP_P = "map_p.ply"


class ST1Output:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def folder(self, place: str, pair: str) -> Path:
        return self.root / place / pair

    def map_c(self, place: str, pair: str) -> Optional[PointMap]:
        p = self.folder(place, pair) / MAP_FILE
        return PointMap.read(p) if p.is_file() else None

    def map_p(self, place: str, pair: str) -> Optional[PointMap]:
        p = self.folder(place, pair) / MAP_P
        return PointMap.read(p) if p.is_file() else None

    def motions(self, place: str, pair: str):
        """``{object id: Correspondence}`` of the equal-id motions given by the method."""
        return {c.obj_c: c for c in read_correspondences(self.folder(place, pair) / CORRESPONDENCES_FILE)
                if c.obj_p == c.obj_c}

    def validate(self, place: str, pair: str, history_ids: set) -> List[str]:
        f = self.folder(place, pair)
        if not f.is_dir():
            return [f"{place}/{pair}: missing (scored as a failed run)"]
        if not (f / MAP_FILE).is_file():
            return [f"{place}/{pair}: {MAP_FILE} missing"]
        out = []
        try:
            m = PointMap.read(f / MAP_FILE)
        except ValueError as e:
            return [str(e)]
        try:
            for c in read_correspondences(f / CORRESPONDENCES_FILE):
                if c.obj_p != c.obj_c:
                    out.append(f"{place}/{pair}: correspondences must pair equal ids ({c.obj_p} != {c.obj_c})")
                elif c.obj_c not in m.ids:
                    out.append(f"{place}/{pair}: correspondence for object {c.obj_c} that is not in map.ply")
        except (ValueError, KeyError) as e:
            out.append(f"{place}/{pair}: {CORRESPONDENCES_FILE}: {e}")
        del history_ids
        return out
