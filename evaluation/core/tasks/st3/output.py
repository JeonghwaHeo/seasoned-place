"""ST3 output: ``<output>/<place>/<pair>.json`` = ``{"events": ["<event type>", ...]}`` in temporal order (an empty
list is allowed and scores zero). A missing file is a failed run (empty answer)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from ...fileio import read_json, write_json


class ST3Output:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, place: str, pair: str) -> Path:
        return self.root / place / f"{pair}.json"

    def read(self, place: str, pair: str) -> Optional[List[str]]:
        p = self.path(place, pair)
        return [str(e) for e in read_json(p).get("events", [])] if p.is_file() else None

    @staticmethod
    def write(path: Path, events: List[str]) -> None:
        write_json(path, {"events": list(events)}, indent=None)

    def validate(self, place: str, pair: str, event_types: List[str]) -> List[str]:
        ev = self.read(place, pair)
        if ev is None:
            return [f"{place}/{pair}: missing (scored as an empty answer)"]
        bad = [e for e in ev if e not in event_types]
        return [f"{place}/{pair}: unknown event types {bad}"] if bad else []
