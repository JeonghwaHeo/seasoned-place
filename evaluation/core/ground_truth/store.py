"""Read access to a built scoring ground truth folder (``scripts/build.py``).

Layout::

    <gt>/manifest.json
    <gt>/<place>/sessions/<session>/{observed_surface.npz, trajectory.npz, instances.json, summary.json}
                                                    (trajectory.npz: the ground-truth camera trajectory)
    <gt>/<place>/pairs/{ct,st}/<pair>.json          change ground truth of a pair
    <gt>/<place>/st2/<pair>.json                    receptacle ground truth (ST2)
    <gt>/<place>/st3/<pair>.json                    event ground truth (ST3)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..fileio import read_json, write_json


class GroundTruthStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    # ---------------------------------------------------------------- paths
    def session_dir(self, place: str, session: str) -> Path:
        return self.root / place / "sessions" / session

    def pair_path(self, place: str, kind: str, pair: str) -> Path:
        return self.root / place / "pairs" / kind / f"{pair}.json"

    def answer_path(self, place: str, task: str, pair: str) -> Path:
        return self.root / place / task / f"{pair}.json"

    # ---------------------------------------------------------------- write
    def write_session(self, place: str, session: str, res: Dict[str, Any]) -> None:
        d = self.session_dir(place, session)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "observed_surface.npz", **res["surface"])
        np.savez_compressed(d / "trajectory.npz", **res["trajectory"])
        write_json(d / "instances.json", res["instances"])
        write_json(d / "summary.json", res["summary"])

    def has_session(self, place: str, session: str) -> bool:
        return (self.session_dir(place, session) / "summary.json").is_file()

    # ---------------------------------------------------------------- read
    @lru_cache(maxsize=64)
    def surface(self, place: str, session: str) -> Dict[str, np.ndarray]:
        with np.load(self.session_dir(place, session) / "observed_surface.npz") as z:
            return {k: z[k] for k in z.files}

    @lru_cache(maxsize=256)
    def trajectory(self, place: str, session: str) -> Dict[str, np.ndarray]:
        with np.load(self.session_dir(place, session) / "trajectory.npz") as z:
            return {k: z[k] for k in z.files}

    @lru_cache(maxsize=256)
    def instances(self, place: str, session: str) -> Dict[int, Dict[str, Any]]:
        return {int(r["id"]): r for r in read_json(self.session_dir(place, session) / "instances.json")}

    def pair(self, place: str, kind: str, pair: str) -> List[Dict[str, Any]]:
        return read_json(self.pair_path(place, kind, pair))["rows"]

    def answer(self, place: str, task: str, pair: str) -> Dict[str, Any]:
        return read_json(self.answer_path(place, task, pair))

    def manifest(self) -> Dict[str, Any]:
        return read_json(self.root / "manifest.json")
