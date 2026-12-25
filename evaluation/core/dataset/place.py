"""One released place (``office`` or ``conference_room``): manifest, metadata and sessions in capture order."""
from __future__ import annotations

import datetime as dt
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..fileio import read_json
from . import layout
from .metadata import PlaceMetadata
from .session import Session

# The manifest gives month/day, weekday and time but no year; this year matches the published weekdays and is
# used only for time arithmetic (differences, time of day, weekday).
CALENDAR_YEAR = 2026


class Place:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if not (self.root / layout.MANIFEST).is_file():
            raise FileNotFoundError(f"{self.root}: no {layout.MANIFEST}; is this a Seasoned Place folder?")

    @cached_property
    def manifest(self) -> Dict[str, Any]:
        return read_json(self.root / layout.MANIFEST)

    @property
    def id(self) -> str:
        return str(self.manifest["dataset"])

    @cached_property
    def sessions(self) -> List[Dict[str, Any]]:
        """Manifest session records in capture order."""
        return list(self.manifest["sessions"])

    @cached_property
    def order(self) -> Dict[str, int]:
        return {s["folder"]: k for k, s in enumerate(self.sessions)}

    def session(self, folder: str) -> Session:
        if folder not in self.order:
            raise KeyError(f"{self.id}: unknown session {folder!r}")
        return Session(self.root, folder, self.sessions[self.order[folder]])

    @cached_property
    def metadata(self) -> PlaceMetadata:
        return PlaceMetadata(self.root / f"{self.id}{layout.METADATA_SUFFIX}")

    def time(self, folder: str) -> Optional[dt.datetime]:
        """Visit time of a session (None when the manifest gives none, e.g. the initial office session)."""
        s = self.sessions[self.order[folder]]
        if not s.get("date") or not s.get("time"):
            return None
        return dt.datetime.strptime(f"{CALENDAR_YEAR}/{s['date']} {s['time']}", "%Y/%m/%d %H:%M")
