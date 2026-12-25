"""Evaluation config (one YAML file per evaluated result). The score file keeps a full copy of it.

Required fields
  task            ct1 | ct2 | st1 | st2 | st3
  dataset         {office: <folder>, conference_room: <folder>} (the released dataset)
  ground_truth    folder written by ``scripts/build.py``
  outputs         output folder(s) of the method; several folders = several seeds (their metrics are averaged)
  result          score file to write (JSON; a ``*.units.jsonl`` file with per-session / per-pair values is written
                  next to it)
  setting         ct1, st1: slam | mapping
  trajectory      ct1, ct2, st1: trajectory of the maps (and of the reported poses):
                  estimated (submitted trajectory files) | provided_orbslam3 | ground_truth
  output_scope    ct2: all_objects | changed_objects_only
Optional fields
  places                        default: both places
  rgb_only                      false; true: trajectories and maps are fitted with Sim(3)
  map_alignment                 trajectory_fit (default) | none (maps already in the room frame)
  trajectory_maps               all (default): every map of a trajectory is scored | first: only the map that starts
                                first (two or more maps count as a tracking failure either way)
  exclude_all_failed_sessions   true; false: only diverged sessions are left out of APE and RPE (not every failed one)
  history                       st1-st3: ground_truth (default) | built (st1: map_p.ply holds the method's S_p)
  random_reference              st3: also report the expected scores of a uniformly random event type
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core.fileio import read_yaml
from .core.metrics.trajectory import MAPS

TASKS = ("ct1", "ct2", "st1", "st2", "st3")
PLACES = ("office", "conference_room")
TRAJECTORIES = ("estimated", "provided_orbslam3", "ground_truth")
REQUIRED = ("task", "dataset", "ground_truth", "outputs", "result")


@dataclass
class EvaluationConfig:
    task: str
    dataset: Dict[str, str]
    ground_truth: str
    outputs: List[str]
    result: str
    places: List[str] = field(default_factory=lambda: list(PLACES))
    setting: Optional[str] = None
    trajectory: Optional[str] = None
    trajectory_maps: str = "all"
    output_scope: str = "all_objects"
    rgb_only: bool = False
    map_alignment: str = "trajectory_fit"
    exclude_all_failed_sessions: bool = True
    history: str = "ground_truth"
    random_reference: bool = False
    name: Optional[str] = None

    @classmethod
    def load(cls, path: Path, **overrides: Any) -> "EvaluationConfig":
        raw = dict(read_yaml(path) or {})
        raw.update({k: v for k, v in overrides.items() if v is not None})
        if isinstance(raw.get("outputs"), str):
            raw["outputs"] = [raw["outputs"]]
        missing = [k for k in REQUIRED if raw.get(k) in (None, "", [], {})]
        if missing:
            raise ValueError(f"{path}: required config fields missing: {missing}")
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"{path}: unknown config fields {unknown}")
        cfg = cls(**raw)
        cfg.check()
        return cfg

    def check(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        for p in self.places:
            if p not in PLACES:
                raise ValueError(f"unknown place {p!r}")
            if p not in self.dataset:
                raise ValueError(f"dataset folder of {p!r} missing")
        if not self.outputs:
            raise ValueError("outputs: at least one output folder")
        if self.task in ("ct1", "st1"):
            if self.setting not in ("mapping", "slam"):
                raise ValueError(f"{self.task}: setting must be slam or mapping")
        if self.task in ("ct1", "ct2", "st1"):
            if self.trajectory not in TRAJECTORIES:
                raise ValueError(f"{self.task}: trajectory must be one of {TRAJECTORIES}")
            if self.task in ("ct1", "st1") and self.setting == "mapping" and self.trajectory != "ground_truth":
                raise ValueError("the mapping setting is given the ground-truth trajectory")
        if self.trajectory_maps not in MAPS:
            raise ValueError(f"trajectory_maps must be one of {MAPS}")
        if self.task == "ct2" and self.output_scope not in ("all_objects", "changed_objects_only"):
            raise ValueError("output_scope must be all_objects or changed_objects_only")
        if self.map_alignment not in ("trajectory_fit", "none"):
            raise ValueError("map_alignment must be trajectory_fit or none")
        if self.history not in ("ground_truth", "built"):
            raise ValueError("history must be ground_truth or built")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
