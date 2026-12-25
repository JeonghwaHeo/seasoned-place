"""``<place>_metadata.xlsx``: the instance list (identical instances, receptacles, evaluation targets) and event
types."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class InstanceInfo:
    id: int
    name: str
    area: Optional[str]              # "Group" column (area of the place, e.g. Lounge)
    descriptor: Optional[str]
    receptacle: bool
    identical_group: Optional[int]   # id of the group's first instance (None: no identical instance)
    shape_variable: bool
    evaluated: bool                  # "Evaluated" column: an evaluation target of the benchmark


def _flag(v) -> bool:
    return str(v).strip().upper() == "Y" if v is not None else False


def _int(v) -> Optional[int]:
    if v is None or str(v).strip() in ("", "-", "–", "N/A"):
        return None
    return int(float(v))


class PlaceMetadata:
    """Reads the ``instance_id`` and ``event_schedule`` sheets once."""

    def __init__(self, path: Path) -> None:
        import openpyxl

        self.path = Path(path)
        wb = openpyxl.load_workbook(self.path, read_only=True, data_only=True)
        self.instances: Dict[int, InstanceInfo] = {}
        rows = list(wb["instance_id"].iter_rows(values_only=True))
        header = [str(h).replace("\n", " ") if h is not None else "" for h in rows[0]]

        def col(prefix: str) -> int:
            return next(i for i, h in enumerate(header) if h.startswith(prefix))

        c = {k: col(k) for k in ("Group", "Instance name", "Instance id", "Descriptor", "Receptacle",
                                 "Identical instance", "Articulated or shape-changing", "Evaluated")}
        for r in rows[1:]:
            r = list(r) + [None] * (len(header) - len(r))
            iid = _int(r[c["Instance id"]])
            if iid is None:
                continue
            self.instances[iid] = InstanceInfo(
                id=iid, name=str(r[c["Instance name"]] or ""), area=r[c["Group"]], descriptor=r[c["Descriptor"]],
                receptacle=_flag(r[c["Receptacle"]]), identical_group=_int(r[c["Identical instance"]]),
                shape_variable=_flag(r[c["Articulated or shape-changing"]]), evaluated=_flag(r[c["Evaluated"]]))
        self.event_types: List[str] = []
        self.event_codes: Dict[str, str] = {}      # code letter (conference room) -> event type
        sched = list(wb["event_schedule"].iter_rows(values_only=True))
        for k, r in enumerate(sched):
            if r and r[0] == "Event" and len(r) > 1 and r[1] == "Code":
                for rr in sched[k + 1:]:
                    if not rr or rr[0] in (None, "Total"):
                        break
                    self.event_types.append(str(rr[0]))
                    if rr[1]:
                        self.event_codes[str(rr[1])] = str(rr[0])
                break
        wb.close()

    def identical_groups(self) -> Dict[int, List[int]]:
        """``{first id: sorted member ids}`` of every group of visually identical instances."""
        out: Dict[int, List[int]] = {}
        for i in self.instances.values():
            if i.identical_group is not None:
                out.setdefault(i.identical_group, []).append(i.id)
        return {g: sorted(set(m) | {g}) for g, m in sorted(out.items()) if len(set(m) | {g}) > 1}

    def out_of_scope(self) -> Dict[int, str]:
        """Instances outside the evaluation scope: the room structure (id 0) and the instances not marked as
        evaluation targets."""
        return {i.id: ("room structure" if i.id == 0 else "not evaluated")
                for i in self.instances.values() if i.id == 0 or not i.evaluated}

    def in_scope(self, iid: int) -> bool:
        """An instance is in the evaluation scope when the metadata marks it as evaluated (``Evaluated`` = Y)."""
        info = self.instances.get(int(iid))
        return int(iid) != 0 and info is not None and info.evaluated

    def receptacles(self) -> List[int]:
        return sorted(i.id for i in self.instances.values() if i.receptacle)
