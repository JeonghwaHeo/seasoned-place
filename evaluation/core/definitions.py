"""Reader of the definition files of the benchmark (``evaluation/definitions``): the evaluation sets, the provided
ORB-SLAM3 trajectories, the reference vocabulary and the thresholds, plus the check that none of them was changed
(``SHA256SUMS``; a score computed with changed files is marked in its score file).

Layout::

    evaluation_sets/ct_set.yaml        CT1 sessions and CT2 pairs of each place
    evaluation_sets/st_set.yaml        ST pairs (ID / OOD) with their evaluation times and ST2 visible region
    provided_trajectories/orbslam3/<place>/<session>/trajectory_<k>.txt
                                       ORB-SLAM3 estimate of every evaluated capture, one file per map, each in
                                       ORB-SLAM3's own world frame (TUM, camera = colour optical frame)
    vocabulary/reference_vocabulary.txt
    thresholds.yaml
"""
from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .fileio import read_trajectory_maps, read_yaml
from .geometry import inv

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "definitions"
CHECKSUMS = "SHA256SUMS"
Track = Tuple[np.ndarray, np.ndarray]           # (t_ns (N,), T_world_camera (N, 4, 4))


# ---------------------------------------------------------------------------------------------------- evaluation sets
@dataclass(frozen=True)
class CTSession:
    place: str
    session: str
    capture: str


@dataclass(frozen=True)
class CTPair:
    place: str
    pair: str
    p: str
    c: str
    category: str


@dataclass(frozen=True)
class STPair:
    place: str
    pair: str
    split: str                     # ID | OOD
    p: str
    c: str
    st2_visible_region: str
    t_p_eval: Optional[dt.datetime]
    t_c_eval: Optional[dt.datetime]
    time_from: Optional[Dict[str, str]]


def _time(v) -> Optional[dt.datetime]:
    return None if v is None else dt.datetime.fromisoformat(str(v))


class CTSet:
    def __init__(self, doc: Dict[str, Any]) -> None:
        self.sessions: Dict[str, List[CTSession]] = {}
        self.pairs: Dict[str, List[CTPair]] = {}
        for place, d in doc["places"].items():
            self.sessions[place] = [CTSession(place, s["session"], s["capture"]) for s in d["sessions"]]
            self.pairs[place] = [CTPair(place, p["pair"], p["p"], p["c"], p["category"]) for p in d["pairs"]]

    def pair(self, place: str, pair: str) -> CTPair:
        return next(p for p in self.pairs[place] if p.pair == pair)


class STSet:
    def __init__(self, doc: Dict[str, Any]) -> None:
        self.pairs: Dict[str, List[STPair]] = {}
        for place, d in doc["places"].items():
            self.pairs[place] = [STPair(place, p["pair"], p["split"], p["p"], p["c"], p["st2_visible_region"],
                                        _time(p.get("t_p_eval")), _time(p.get("t_c_eval")), p.get("time_from"))
                                 for p in d["pairs"]]

    def pair(self, place: str, pair: str) -> STPair:
        return next(p for p in self.pairs[place] if p.pair == pair)


# ---------------------------------------------------------------------------------------------- provided trajectories
class ProvidedTrajectories:
    """The ORB-SLAM3 estimate of each session: one track per map, ordered by the time of its first pose. A session
    with two or more maps ended with maps that were never merged."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def folder(self, place: str, session: str) -> Path:
        return self.root / place / session

    def has(self, place: str, session: str) -> bool:
        return (self.folder(place, session) / "trajectory_0.txt").is_file()

    def maps(self, place: str, session: str) -> List[Track]:
        """Every map in ORB-SLAM3's own world frame."""
        return read_trajectory_maps(self.folder(place, session))

    def anchored(self, place: str, session: str, gt_pose_at: Callable[[int], Optional[np.ndarray]]) -> List[Track]:
        """The maps with the first one placed in the room frame by one rigid transform: its first pose that has a
        ground-truth pose takes that ground-truth pose. Later maps stay in ORB-SLAM3's frame."""
        tracks = self.maps(place, session)
        if not tracks:
            return tracks
        t, T = tracks[0]
        for k, tk in enumerate(t):
            G = gt_pose_at(int(tk))
            if G is not None:
                A = np.asarray(G, dtype=np.float64) @ inv(T[k])
                return [(t, A[None] @ T)] + tracks[1:]
        raise ValueError(f"{place}/{session}: no ORB-SLAM3 pose of the first map has a ground-truth pose")


# ----------------------------------------------------------------------------------------------------------- thresholds
@dataclass(frozen=True)
class Thresholds:
    raw: Dict[str, Any]

    @property
    def gt(self) -> Dict[str, Any]:
        return self.raw["scoring_ground_truth"]

    @property
    def trajectory(self) -> Dict[str, Any]:
        return self.raw["trajectory"]

    @property
    def instance_f1(self) -> Dict[str, Any]:
        return self.raw["instance_f1"]

    @property
    def matching(self) -> Dict[str, Any]:
        return self.raw["matching"]

    @property
    def move(self) -> Tuple[float, float]:
        c = self.raw["change_labels"]
        return float(c["move_m"]), float(c["move_deg"])

    @property
    def motion_tolerances(self) -> List[Tuple[float, float]]:
        return [(float(a), float(b)) for a, b in self.raw["motion_accuracy"]["tolerances_m_deg"]]


# ---------------------------------------------------------------------------------------------------------- definitions
class Definitions:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else DEFAULT_ROOT
        if not (self.root / "thresholds.yaml").is_file():
            raise FileNotFoundError(f"{self.root}: not a definitions folder")

    @cached_property
    def ct_set(self) -> CTSet:
        return CTSet(read_yaml(self.root / "evaluation_sets/ct_set.yaml"))

    @cached_property
    def st_set(self) -> STSet:
        return STSet(read_yaml(self.root / "evaluation_sets/st_set.yaml"))

    @cached_property
    def thresholds(self) -> Thresholds:
        return Thresholds(read_yaml(self.root / "thresholds.yaml"))

    @cached_property
    def orbslam3(self) -> ProvidedTrajectories:
        return ProvidedTrajectories(self.root / "provided_trajectories/orbslam3")

    def vocabulary(self) -> List[str]:
        """The object vocabulary of the reference system, the default object vocabulary of the benchmark."""
        path = self.root / "vocabulary/reference_vocabulary.txt"
        return [line.rstrip("\n") for line in open(path, encoding="utf-8") if line.strip()]

    # ------------------------------------------------------------------------------------------------ integrity
    def file_hashes(self) -> Dict[str, str]:
        return {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(self.root.rglob("*")) if p.is_file() and p.name != CHECKSUMS}

    def digest(self) -> str:
        h = hashlib.sha256()
        for k, v in self.file_hashes().items():
            h.update(f"{k}\0{v}\n".encode())
        return h.hexdigest()

    def changes(self) -> Dict[str, List[str]]:
        """Files that differ from the released checksum list."""
        ref_path = self.root / CHECKSUMS
        if not ref_path.is_file():
            return {"modified": [], "missing": [], "added": [], "no_checksum_file": [CHECKSUMS]}
        ref = {}
        for line in ref_path.read_text().splitlines():
            if line.strip():
                h, name = line.split(None, 1)
                ref[name.strip()] = h
        cur = self.file_hashes()
        return {"modified": sorted(k for k in ref if k in cur and cur[k] != ref[k]),
                "missing": sorted(k for k in ref if k not in cur),
                "added": sorted(k for k in cur if k not in ref)}

    def modified(self) -> bool:
        return any(v for v in self.changes().values())

    def write_checksums(self) -> None:
        lines = [f"{v}  {k}" for k, v in self.file_hashes().items()]
        (self.root / CHECKSUMS).write_text("\n".join(lines) + "\n")
