"""ST2 ground truth of a pair: the state in c (receptacle or absence) of every query object and its change label.

A query is scored when it is present in p or in c. Labels: unchanged (same receptacle), move (another receptacle),
remove (absent in c), add (absent in p). ``group`` is the group of visually identical instances (metadata), whose
members are interchangeable."""
from __future__ import annotations

from typing import Any, Dict

from ..definitions import STPair
from ..tasks.input_package import ABSENT, InputPackageBuilder


def change_label(p_state: str, c_state: str) -> str:
    if p_state == ABSENT and c_state == ABSENT:
        return "unscored"
    if p_state == c_state:
        return "unchanged"
    if c_state == ABSENT:
        return "remove"
    if p_state == ABSENT:
        return "add"
    return "move"


def receptacle_answer(ipb: InputPackageBuilder, pair: STPair) -> Dict[str, Any]:
    pm = ipb.partial_map(pair)
    objs_p, objs_c = ipb.scene(pair.p)["objects"], ipb.scene(pair.c)["objects"]
    member = {str(m): str(g) for g, ms in ipb.place.metadata.identical_groups().items() for m in ms}
    rows = {}
    for q in pm["queries"]:
        i = q["id"]
        p_state = objs_p[i]["support"] if i in objs_p else ABSENT
        c_state = objs_c[i]["support"] if i in objs_c else ABSENT
        lab = change_label(p_state, c_state)
        rows[i] = {"label_name": q["label"], "p_state": p_state, "c_state": c_state, "label": lab,
                   "scored": lab != "unscored", "group": member.get(i)}
    return {"place": ipb.place.id, "pair": pair.pair, "split": pair.split, "p": pair.p, "c": pair.c, "objects": rows}
