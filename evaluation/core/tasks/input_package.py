"""Input package of an ST pair (supplementary Sec. C.4, "Input package" and "Context").

Everything is read from the dataset when it is needed; nothing of session c beyond what the task allows and nothing
after c is handed out. A package holds:

  history      the sessions 1..p in capture order, each with its visit time (None when the manifest gives none)
               and its objects (label, support, pose, receptacle flag) from the scene graph; for every gap between
               consecutive sessions whether its events were recorded (``recorded``) and their types (``events``,
               None when not recorded)
  times        t_p and t_c used for evaluation (ID: the true times; OOD: the times of another pair, shifted)
  events       E_pc, the event types between p and c (ST1, ST2)
  c            ST1: the session (its sensor data are read from the dataset); ST2: the partial semantic map of c
               (visible objects, fixtures, queries, receptacle candidates); ST3: the semantic map of c

The context (none, time, events, time + events) withholds the visit and evaluation times and / or the event types;
``recorded`` is given in every context, so a method without events still knows which gaps were observed.

Event types follow the dataset metadata. The conference room adds the label ``Other use`` for the use and tidying of
the room by others between sessions. Office rules: a start-of-day OFF record (the room before anyone arrives) is not
an event; "A/B" records both types; gaps over uncaptured days have unknown events.
"""
from __future__ import annotations

import datetime as dt
from functools import cached_property, lru_cache
from typing import Any, Dict, List, Optional

from ..dataset import Place
from ..definitions import Definitions, STPair

ABSENT = "absent"
OTHER_USE = "Other use"
CONTEXTS = ("none", "time", "events", "time_events")
ZONE_Y_FRONT = 2.0
ZONE_X_SIDE = 2.0


def natural_key(s: str):
    return (0, int(s), "") if str(s).isdigit() else (1, 0, str(s))


class InputPackageBuilder:
    def __init__(self, place: Place, definitions: Definitions) -> None:
        self.place = place
        self.definitions = definitions
        self.office = place.id == "office"

    # ---------------------------------------------------------------- place-level facts
    @cached_property
    def folders(self) -> List[str]:
        return [s["folder"] for s in self.place.sessions]

    @cached_property
    def event_types(self) -> List[str]:
        types = list(self.place.metadata.event_types)
        return types if self.office else types + [OTHER_USE]

    @lru_cache(maxsize=None)
    def scene(self, folder: str) -> Dict[str, Any]:
        return self.place.session(folder).scene()

    @cached_property
    def structure(self) -> Dict[str, Dict[str, str]]:
        return self.scene(self.folders[0])["structure"]

    def _event_tokens(self, record: Dict[str, Any]) -> List[str]:
        if self.office:
            if str(record.get("key", "")).endswith("/EVENT_00"):
                return []                       # the room before anyone arrives: not an event
            return [t.strip().upper() for t in str(record["event"]).split("/") if t.strip()]
        key = str(record["key"])
        if key.startswith("~"):
            return [OTHER_USE]
        code = key[2:] if key.startswith("T-") else key
        return [self.place.metadata.event_codes[code[0]]]

    @cached_property
    def gap_events(self) -> List[Optional[List[str]]]:
        """``gap_events[k]``: event types between sessions k and k+1 in capture order (None: not recorded)."""
        out: List[Optional[List[str]]] = []
        for k in range(len(self.folders) - 1):
            a, b = self.folders[k], self.folders[k + 1]
            delta = self.place.session(b).scene_graph_delta
            if delta.get("previous") != a:
                raise ValueError(f"{b}: scene graph delta does not start at {a}")
            if self.office and self.place.sessions[k + 1]["day"] - self.place.sessions[k]["day"] > 1:
                out.append(None)
                continue
            out.append([x for e in delta["events"] for x in self._event_tokens(e)])
        return out

    def time(self, folder: str) -> Optional[dt.datetime]:
        return self.place.time(folder)

    # ---------------------------------------------------------------- history and partial maps
    def history(self, p: str) -> Dict[str, Any]:
        ip = self.folders.index(p)
        sessions = []
        for f in self.folders[:ip + 1]:
            t = self.time(f)
            sessions.append({"session": f, "time": t.isoformat() if t else None,
                             "objects": self.scene(f)["objects"]})
        gaps = self.gap_events[:ip]
        return {"sessions": sessions, "recorded": [e is not None for e in gaps],
                "events": [None if e is None else list(e) for e in gaps],
                "structure": self.structure, "event_types": self.event_types}

    def region(self, objects: Dict[str, Any], oid: str) -> Optional[str]:
        """Area (office; inherited along the support chain) or zone (conference room) of an object."""
        if self.office:
            seen, cur = set(), oid
            while True:
                area = objects[cur].get("area")
                if area and area != "N/A":
                    return area
                nxt = objects[cur]["support"]
                if nxt in seen or nxt not in objects:
                    return None
                seen.add(nxt)
                cur = nxt
        (x0, y0, _), (x1, y1, _) = objects[oid]["aabb"]
        x, y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        return "front" if y > ZONE_Y_FRONT else "side" if x > ZONE_X_SIDE else "center"

    def known(self, ip: int) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for f in self.folders[:ip + 1]:
            for i, o in self.scene(f)["objects"].items():
                out[i] = o["label"]
        return out

    def candidates(self, ip: int) -> List[Dict[str, str]]:
        known = self.known(ip)
        ids = set(self.structure)
        for f in self.folders[:ip + 1]:
            for i, o in self.scene(f)["objects"].items():
                ids.add(o["support"])
                if o.get("is_receptacle"):
                    ids.add(i)
        return [{"id": i, "name": self.structure[i]["name"] if i in self.structure else known[i]}
                for i in sorted(ids, key=natural_key)]

    def partial_map(self, pair: STPair) -> Dict[str, Any]:
        """ST2: the visible part of c, the fixtures, the queries and the receptacle candidates."""
        ip = self.folders.index(pair.p)
        objs_p, objs_c = self.scene(pair.p)["objects"], self.scene(pair.c)["objects"]
        fixtures = sorted((i for i, o in objs_p.items() if o["support"] in self.structure and o["support"] != "floor"),
                          key=natural_key)
        fix = set(fixtures)
        region = pair.st2_visible_region
        visible = {i: {"label": objs_c[i]["label"], "support": objs_c[i]["support"]}
                   for i in sorted(objs_c, key=natural_key) if i not in fix and self.region(objs_c, i) == region}
        known = self.known(ip)
        queries = [{"id": i, "label": known[i], "p_state": objs_p[i]["support"] if i in objs_p else ABSENT}
                   for i in sorted(known, key=natural_key) if i not in visible and i not in fix]
        return {"visible_region": region, "fixtures": fixtures, "visible": visible, "queries": queries,
                "candidates": self.candidates(ip)}

    # ---------------------------------------------------------------- packages
    def package(self, pair: STPair, task: str, context: str = "time_events") -> Dict[str, Any]:
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}")
        use_time, use_events = context in ("time", "time_events"), context in ("events", "time_events")
        ip, ic = self.folders.index(pair.p), self.folders.index(pair.c)
        if ic != ip + 1:
            raise ValueError(f"{pair.pair}: p and c are not consecutive sessions")
        hist = self.history(pair.p)
        if not use_time:
            for s in hist["sessions"]:
                s["time"] = None
        if not use_events:
            hist["events"] = [None] * len(hist["events"])
        pkg: Dict[str, Any] = {"place": self.place.id, "pair": pair.pair, "split": pair.split, "task": task,
                               "context": context, "p": pair.p, "history": hist,
                               "t_p": pair.t_p_eval.isoformat() if (use_time and pair.t_p_eval) else None,
                               "t_c": pair.t_c_eval.isoformat() if (use_time and pair.t_c_eval) else None}
        if task in ("st1", "st2"):
            pkg["events_pc"] = list(self.gap_events[ip] or []) if use_events else None
        if task == "st1":
            pkg["c"] = pair.c
        elif task == "st2":
            pkg["partial_map_c"] = self.partial_map(pair)
        elif task == "st3":
            pkg["map_c"] = self.scene(pair.c)["objects"]
        else:
            raise ValueError(f"unknown task {task!r}")
        return pkg
