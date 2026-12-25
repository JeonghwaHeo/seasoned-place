"""CT2 output, one folder per pair: ``<output>/<place>/<pair>/`` with ``map_p.ply``, ``map_c.ply`` (objects of both
sessions, as in CT1) and ``correspondences.json``. When the maps were built with estimated trajectories, the folders
``trajectory_p/`` and ``trajectory_c/`` hold their ``trajectory_<k>.txt`` files so that each map is moved by the fit of
its own trajectory. A missing pair folder is a failed run (empty output)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from ..formats import CORRESPONDENCES_FILE, PointMap, read_correspondences

MAP_P, MAP_C = "map_p.ply", "map_c.ply"


class CT2Output:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def folder(self, place: str, pair: str) -> Path:
        return self.root / place / pair

    def map(self, place: str, pair: str, side: str) -> Optional[PointMap]:
        p = self.folder(place, pair) / (MAP_P if side == "p" else MAP_C)
        return PointMap.read(p) if p.is_file() else None

    def correspondences(self, place: str, pair: str):
        return read_correspondences(self.folder(place, pair) / CORRESPONDENCES_FILE)

    def trajectory_dir(self, place: str, pair: str, side: str) -> Optional[Path]:
        d = self.folder(place, pair) / f"trajectory_{side}"
        return d if d.is_dir() else None

    def validate(self, place: str, pair: str) -> List[str]:
        f = self.folder(place, pair)
        if not f.is_dir():
            return [f"{place}/{pair}: missing (scored as a failed run)"]
        out = []
        maps = {}
        for side, name in (("p", MAP_P), ("c", MAP_C)):
            if not (f / name).is_file():
                out.append(f"{place}/{pair}: {name} missing")
                continue
            try:
                maps[side] = set(PointMap.read(f / name).ids)
            except ValueError as e:
                out.append(str(e))
        try:
            cors = self.correspondences(place, pair)
        except (ValueError, KeyError) as e:
            return out + [f"{place}/{pair}: {CORRESPONDENCES_FILE}: {e}"]
        for c in cors:
            if "p" in maps and c.obj_p not in maps["p"]:
                out.append(f"{place}/{pair}: correspondence to unknown object {c.obj_p} of map p")
            if "c" in maps and c.obj_c not in maps["c"]:
                out.append(f"{place}/{pair}: correspondence to unknown object {c.obj_c} of map c")
            if c.F is not None and c.F.shape != (4, 4):
                out.append(f"{place}/{pair}: F must be 4x4")
        return out
