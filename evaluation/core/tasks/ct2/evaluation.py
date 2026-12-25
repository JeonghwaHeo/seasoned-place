"""CT2 evaluation (supplementary Sec. C.3, "CT2 scoring"; C.5): matching P / R / F1, change classification accuracy
on added, removed, moved and all changed objects, and motion accuracy @10 / @20 over the pairs of the CT set."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ...geometry import transform
from ...metrics.aggregation import sum_counts
from ...metrics.change_labels import LabelScorer, accuracies, build_units
from ...metrics.instance_f1 import prf
from ...metrics.matching import AllowedGraph, MapLinking, link_map, score_matching
from ...metrics.motion_accuracy import motion_accuracy, motion_counts
from ..context import EvaluationContext
from ..formats import PointMap
from .output import CT2Output


def link(ctx: EvaluationContext, place: str, session: str, pmap: Optional[PointMap], alignment) -> MapLinking:
    index = ctx.index(place, session)
    if pmap is None or len(pmap) == 0:
        return MapLinking(alignment=alignment)
    return link_map(index, pmap.ids, transform(alignment, pmap.points), pmap.owner, ctx.th_f1, ctx.th_match,
                    alignment)


def pair_rows(ctx: EvaluationContext, place: str, kind: str, pair: str) -> Dict[str, Dict[str, Any]]:
    return {str(r["id"]): r for r in ctx.gt.pair(place, kind, pair)}


def gt_poses(ctx: EvaluationContext, place: str, session: str) -> Dict[str, np.ndarray]:
    return {str(k): np.asarray(v["T_object"], float) for k, v in ctx.gt.instances(place, session).items()}


def evaluate_pair(ctx: EvaluationContext, place: str, kind: str, pair: str, p: str, c: str, lp: MapLinking,
                  lc: MapLinking, cors, changed_only: bool) -> Dict[str, Any]:
    rows = pair_rows(ctx, place, kind, pair)
    graph = AllowedGraph(rows, ctx.groups(place))
    m = score_matching(graph, cors, lp, lc)
    units = build_units(rows, m, cors, lp, lc, changed_only, gt_poses(ctx, place, p), gt_poses(ctx, place, c))
    scorer = LabelScorer(*ctx.move)
    return {"matching": m.counts, "labels": scorer.counts(units), "motion": motion_counts(units, ctx.tolerances),
            "n_units": len(units)}


def group_metrics(ctx: EvaluationContext, units: List[Dict[str, Any]]) -> Dict[str, Any]:
    mc = sum_counts({k: u["matching"][k] for k in ("tp", "fp", "fn")} for u in units)
    lab: Dict[str, Dict[str, int]] = {}
    for u in units:
        for k, v in u["labels"].items():
            lab.setdefault(k, {"units": 0, "right": 0})
            lab[k]["units"] += v["units"]
            lab[k]["right"] += v["right"]
    mot = {"units": sum(u["motion"]["units"] for u in units),
           "applicable": all(u["motion"]["applicable"] for u in units) if units else False,
           "pass": sum_counts(u["motion"]["pass"] for u in units)}
    pr = prf(mc.get("tp", 0), mc.get("fp", 0), mc.get("fn", 0))
    return {"pairs": len(units), "matching_precision": pr["precision"], "matching_recall": pr["recall"],
            "matching_f1": pr["f1"], "matching_counts": mc, **accuracies(lab), "label_counts": lab,
            **motion_accuracy(mot)}


def evaluate(ctx: EvaluationContext, output_root: Path) -> Dict[str, Any]:
    out = CT2Output(output_root)
    cfg = ctx.cfg
    changed_only = cfg.output_scope == "changed_objects_only"
    units: List[Dict[str, Any]] = []
    for place in cfg.places:
        for pr in ctx.definitions.ct_set.pairs[place]:
            present = out.folder(place, pr.pair).is_dir()
            maps, links = {}, {}
            for side, session in (("p", pr.p), ("c", pr.c)):
                maps[side] = out.map(place, pr.pair, side) if present else None
                al = ctx.map_alignment(place, session, out.trajectory_dir(place, pr.pair, side))
                links[side] = link(ctx, place, session, maps[side], al.A)
            cors = out.correspondences(place, pr.pair) if present else []
            res = evaluate_pair(ctx, place, "ct", pr.pair, pr.p, pr.c, links["p"], links["c"], cors, changed_only)
            units.append({"place": place, "pair": pr.pair, "category": pr.category, "p": pr.p, "c": pr.c,
                          "status": "evaluated" if present else "missing", **res})
    groups = {place: group_metrics(ctx, [u for u in units if u["place"] == place]) for place in cfg.places}
    return {"groups": groups, "units": units}
