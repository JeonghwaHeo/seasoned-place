"""ST2 metrics (supplementary Sec. C.5, "ST2 and ST3"; Tab. 16).

Each scored query is moved (its receptacle changed), removed (absent in c), added (absent in p) or unchanged. A
prediction is correct when its receptacle or absence equals the state in c; within a group of identical instances,
predicted and true states are matched so that swaps count as correct. Change detection: a predicted change is a
prediction that differs from p, a true change a state in c that differs from p (counted per group). A failed pair is
scored as the state in p for every query.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Tuple

LABELS = ("unchanged", "move", "remove", "add")
COUNT_FIELDS = tuple(f"n_{x}" for x in LABELS) + tuple(f"ok_{x}" for x in LABELS) + ("tp", "fp", "fn")


def score_pair(answer: Mapping[str, Any], preds: Mapping[str, str]) -> Tuple[Dict[str, int], List[str]]:
    """``preds``: {object id: receptacle id or "absent"}. Returns (counts, ids of scored queries without a
    prediction, which are scored as their state in p)."""
    objs = answer["objects"]
    scored = [u for u, o in objs.items() if o["scored"]]
    missing = [u for u in scored if u not in preds]
    pred = {u: preds.get(u, objs[u]["p_state"]) for u in scored}
    correct = {u: pred[u] == objs[u]["c_state"] for u in scored}
    groups: Dict[str, List[str]] = defaultdict(list)
    for u in scored:
        g = objs[u].get("group")
        groups[g if g is not None else "__single__" + u].append(u)
    counts = {k: 0 for k in COUNT_FIELDS}
    for members in groups.values():
        if len(members) > 1:
            left = [u for u in members if not correct[u]]
            pool = Counter(pred[u] for u in left)
            for u in left:
                s = objs[u]["c_state"]
                if pool[s] > 0:
                    pool[s] -= 1
                    correct[u] = True
        n_pred = sum(pred[u] != objs[u]["p_state"] for u in members)
        n_real = sum(objs[u]["c_state"] != objs[u]["p_state"] for u in members)
        tp = min(n_pred, n_real)
        counts["tp"] += tp
        counts["fp"] += n_pred - tp
        counts["fn"] += n_real - tp
    for u in scored:
        lab = objs[u]["label"]
        counts["n_" + lab] += 1
        counts["ok_" + lab] += int(correct[u])
    return counts, missing


def metrics(c: Mapping[str, float]) -> Dict[str, Optional[float]]:
    def pct(a, b):
        return 100.0 * a / b if b else None
    out = {"acc_moved": pct(c["ok_move"], c["n_move"]), "acc_removed": pct(c["ok_remove"], c["n_remove"]),
           "acc_added": pct(c["ok_add"], c["n_add"])}
    n_chg = c["n_move"] + c["n_remove"] + c["n_add"]
    out["acc_all_changed"] = pct(c["ok_move"] + c["ok_remove"] + c["ok_add"], n_chg)
    out["change_precision"] = pct(c["tp"], c["tp"] + c["fp"])
    out["change_recall"] = pct(c["tp"], c["tp"] + c["fn"])
    out["change_f1"] = pct(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])
    return out
