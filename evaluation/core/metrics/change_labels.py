"""Change classification of a pair (supplementary Sec. C.5, "Change labels"; Tab. 15 and 16).

Every scored instance becomes one *unit* with one ground-truth label:
  persistent (a ground-truth correspondence of the matching assignment): moved when its pose changes by at least
      ``move_m`` or ``move_deg`` at the origin of its object frame, unchanged otherwise. With a credited
      correspondence the method's pose change is expressed in the room frame through the fits of the two maps
      (``G_c @ F @ inv(G_p)``) and labelled with the same rule; a translation-only output has no rotation; an output
      without pose change gets the shift between the centres of the two corresponded shapes. A changed-objects-only
      output: a linked pair is moved, an object it reports on neither side is unchanged.
  removed / added: present only in p (c), scored when its place was observed in the other session; right when the
      map of p (c) holds an object linked to it that is in no scored correspondence.
Accuracy is reported per label (added, removed, moved) and over the three changed labels together ("all changed").
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..geometry import inv, rotation_angle
from .matching import Correspondence, MapLinking, MatchingResult

EPS = 1e-9
CHANGED = ("add", "remove", "move")
LABELS = ("add", "remove", "move", "unchanged")


def predicted_target(c: Correspondence, anchor: np.ndarray, lp: MapLinking, lc: MapLinking):
    """(predicted position of the anchor in c, rotation in the room frame or None, source)."""
    GA = lp.alignment if lp.alignment is not None else np.eye(4)
    GB = lc.alignment if lc.alignment is not None else np.eye(4)
    h = np.append(anchor, 1.0)
    if c.F is not None:
        Fw = GB @ np.asarray(c.F, float) @ inv(GA)
        return (Fw @ h)[:3], Fw, "rigid"
    if c.translation is not None:
        p = GB @ np.append((inv(GA) @ h)[:3] + np.asarray(c.translation, float), 1.0)
        return p[:3], None, "translation"
    ca, cb = lp.centroid(c.obj_p), lc.centroid(c.obj_c)
    if ca is None or cb is None:
        return None, None, "none"
    return anchor + (cb - ca), None, "centroid"


def _fill_motion(u: Dict[str, Any], target: np.ndarray, R: Optional[np.ndarray], Fgt: np.ndarray,
                 anchor: np.ndarray) -> None:
    Rm = np.eye(3) if R is None else np.asarray(R, float)[:3, :3]
    gt_target = (Fgt @ np.append(anchor, 1.0))[:3]
    u["pred_dt_m"] = round(float(np.linalg.norm(target - anchor)), 6)
    u["pred_drot_deg"] = round(math.degrees(rotation_angle(Rm)), 4)
    u["err_t_m"] = round(float(np.linalg.norm(target - gt_target)), 6)
    u["err_r_deg"] = round(math.degrees(rotation_angle(Fgt[:3, :3].T @ Rm)), 4)


def build_units(rows: Dict[str, Dict[str, Any]], m: MatchingResult, cors: Sequence[Correspondence],
                lp: MapLinking, lc: MapLinking, changed_only: bool,
                pose_p: Dict[str, np.ndarray], pose_c: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """``rows``: change ground truth by instance id (string); ``pose_*``: ground-truth T_object by id."""
    by_id = {c.id: c for c in cors}
    cred_by_edge = {e: cid for cid, e in m.credited.items()}
    scored = [c for c in cors if not m.outcome.get(c.id, "skip").startswith("skip")]
    used_p, used_c = {c.obj_p for c in scored}, {c.obj_c for c in scored}
    obj_p_of = {g: o for o, g in lp.gt_of.items()}
    obj_c_of = {g: o for o, g in lc.gt_of.items()}
    reported_p, reported_c = lp.linked_gt(), lc.linked_gt()
    units: List[Dict[str, Any]] = []
    for e in m.assignment:
        x, y = e
        if x == y:
            Fgt = np.asarray(rows[x]["F"], float)
            anchor = np.asarray(rows[x]["anchor_p"], float)
        else:
            Ta, Tb = pose_p.get(x), pose_c.get(y)
            if Ta is None or Tb is None:
                continue
            Fgt, anchor = Tb @ inv(Ta), Ta[:3, 3]
        target_gt = (Fgt @ np.append(anchor, 1.0))[:3]
        u = {"kind": "persistent", "id_p": x, "id_c": y, "cross_id": x != y,
             "gt_dt_m": round(float(np.linalg.norm(target_gt - anchor)), 6),
             "gt_drot_deg": round(math.degrees(rotation_angle(Fgt[:3, :3])), 4),
             "claim": "missed", "source": "missed", "correspondence": cred_by_edge.get(e),
             "pred_dt_m": None, "pred_drot_deg": None, "err_t_m": None, "err_r_deg": None,
             "motion_applicable": not changed_only}
        cid = cred_by_edge.get(e)
        if cid is not None:
            u["claim"] = "linked" if changed_only else "matched"
            target, R, u["source"] = predicted_target(by_id[cid], anchor, lp, lc)
            if target is not None:
                _fill_motion(u, target, R, Fgt, anchor)
        elif changed_only and x not in reported_p and y not in reported_c:
            u["claim"] = u["source"] = "unreported"
            _fill_motion(u, anchor, None, Fgt, anchor)
        units.append(u)
    in_h_p, in_h_c = {e[0] for e in m.assignment}, {e[1] for e in m.assignment}
    for g, r in rows.items():
        if not (r["in_scope"] and r.get("scored")):
            continue
        if r["kind"] == "removed" and g not in in_h_p:
            kind, right, obj, used = "removed", "remove", obj_p_of.get(g), used_p
        elif r["kind"] == "added" and g not in in_h_c:
            kind, right, obj, used = "added", "add", obj_c_of.get(g), used_c
        else:
            continue
        claim = ("not_in_map" if obj is None else
                 ("linked" if changed_only else "associated") if obj in used else right)
        units.append({"kind": kind, "id_p": g if kind == "removed" else None, "id_c": g if kind == "added" else None,
                      "cross_id": False, "claim": claim, "object": obj})
    return units


class LabelScorer:
    def __init__(self, move_m: float, move_deg: float) -> None:
        self.move_m, self.move_deg = move_m, move_deg

    def moved(self, dt: Optional[float], dr: Optional[float]) -> bool:
        return (dt or 0.0) >= self.move_m - EPS or (dr or 0.0) >= self.move_deg - EPS

    def gt_label(self, u: Dict[str, Any]) -> str:
        if u["kind"] == "added":
            return "add"
        if u["kind"] == "removed":
            return "remove"
        return "move" if self.moved(u["gt_dt_m"], u["gt_drot_deg"]) else "unchanged"

    def pred_label(self, u: Dict[str, Any]) -> Optional[str]:
        claim = u["claim"]
        if u["kind"] != "persistent":
            return claim if claim in ("add", "remove") else None
        if claim == "matched":
            if u.get("pred_dt_m") is None:
                return None
            return "move" if self.moved(u["pred_dt_m"], u.get("pred_drot_deg")) else "unchanged"
        if claim == "linked":
            return "move"
        if claim == "unreported":
            return "unchanged"
        return None

    def counts(self, units: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
        by = {lab: {"units": 0, "right": 0} for lab in LABELS}
        for u in units:
            g = self.gt_label(u)
            by[g]["units"] += 1
            by[g]["right"] += int(self.pred_label(u) == g)
        return by


def accuracies(by: Dict[str, Dict[str, int]]) -> Dict[str, Optional[float]]:
    """Accuracy (%) on added, removed and moved objects and on all changed objects together."""
    out = {}
    for lab, name in (("add", "added"), ("remove", "removed"), ("move", "moved")):
        n = by[lab]["units"]
        out[f"acc_{name}"] = 100.0 * by[lab]["right"] / n if n else None
    n = sum(by[lab]["units"] for lab in CHANGED)
    out["acc_all_changed"] = 100.0 * sum(by[lab]["right"] for lab in CHANGED) / n if n else None
    return out
