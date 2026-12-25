"""ST3 ground truth of a pair: the event types between p and c in temporal order."""
from __future__ import annotations

from typing import Any, Dict

from ..definitions import STPair
from ..tasks.input_package import InputPackageBuilder


def event_answer(ipb: InputPackageBuilder, pair: STPair) -> Dict[str, Any]:
    ip = ipb.folders.index(pair.p)
    events = ipb.gap_events[ip]
    if events is None:
        raise ValueError(f"{pair.pair}: the events between p and c were not recorded")
    return {"place": ipb.place.id, "pair": pair.pair, "split": pair.split, "p": pair.p, "c": pair.c,
            "events": list(events), "event_types": ipb.event_types}
