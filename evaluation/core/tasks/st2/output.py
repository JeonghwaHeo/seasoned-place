"""ST2 output: ``<output>/<place>/<pair>.json`` =
``{"placements": [{"object_id": "<id>", "receptacle": "<candidate id or room part id>" | "absent"}, ...]}``,
one entry per query. A missing file is a failed run: every query is scored as its state in p."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ...fileio import read_json, write_json
from ..input_package import ABSENT


class ST2Output:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, place: str, pair: str) -> Path:
        return self.root / place / f"{pair}.json"

    def read(self, place: str, pair: str) -> Optional[Dict[str, str]]:
        p = self.path(place, pair)
        if not p.is_file():
            return None
        return {str(r["object_id"]): str(r["receptacle"]) for r in read_json(p).get("placements", [])}

    @staticmethod
    def write(path: Path, preds: Dict[str, str]) -> None:
        write_json(path, {"placements": [{"object_id": k, "receptacle": v} for k, v in preds.items()]}, indent=None)

    def validate(self, place: str, pair: str, queries: List[str], candidates: List[str]) -> List[str]:
        preds = self.read(place, pair)
        if preds is None:
            return [f"{place}/{pair}: missing (scored as a failed run)"]
        out = []
        missing = [q for q in queries if q not in preds]
        if missing:
            out.append(f"{place}/{pair}: {len(missing)} queries without an answer (scored as their state in p)")
        allowed = set(candidates) | {ABSENT}
        bad = [k for k, v in preds.items() if v not in allowed]
        if bad:
            out.append(f"{place}/{pair}: {len(bad)} answers are not candidates (e.g. {bad[0]} -> {preds[bad[0]]})")
        return out
