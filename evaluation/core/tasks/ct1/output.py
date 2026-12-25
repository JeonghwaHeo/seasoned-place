"""CT1 output: ``<output>/<place>/<session>/map.ply`` and, in the SLAM setting with an estimated trajectory,
``trajectory_<k>.txt`` in the same folder (see ``tasks/formats.py``). A missing session folder is a failed run: it is
scored as an empty map without trajectory. A result without any map.ply (a tracker evaluated on its trajectories only)
is a trajectory-only result: Instance F1 is not reported."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from ...fileio import trajectory_files
from ..formats import MAP_FILE, PointMap


class CT1Output:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def folder(self, place: str, session: str) -> Path:
        return self.root / place / session

    def map(self, place: str, session: str) -> Optional[PointMap]:
        p = self.folder(place, session) / MAP_FILE
        return PointMap.read(p) if p.is_file() else None

    def has_maps(self, places, sessions_of) -> bool:
        """Whether any session folder holds a map (False: trajectory-only result)."""
        return any((self.folder(pl, s) / MAP_FILE).is_file() for pl in places for s in sessions_of(pl))

    def validate(self, place: str, session: str, needs_trajectory: bool, maps: bool = True) -> List[str]:
        f = self.folder(place, session)
        if not f.is_dir():
            return [f"{place}/{session}: missing (scored as a failed run)"]
        out = []
        if not maps:
            pass
        elif not (f / MAP_FILE).is_file():
            out.append(f"{place}/{session}: {MAP_FILE} missing")
        else:
            try:
                PointMap.read(f / MAP_FILE)
            except ValueError as e:
                out.append(str(e))
        if needs_trajectory and not trajectory_files(f):
            out.append(f"{place}/{session}: no trajectory_<k>.txt")
        return out
