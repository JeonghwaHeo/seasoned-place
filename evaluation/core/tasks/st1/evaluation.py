"""ST1 evaluation (supplementary Sec. C.4, "ST1"; C.5): Instance F1 on S_c as in CT1, and matching / change
classification as in CT2 on the pairs of equal ids of S_p and S_c. Under the ground-truth history, S_p is the set of
scored instances of p (their observed voxels) with their instance ids."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ...geometry import transform
from ...metrics.aggregation import f1_from, sum_counts
from ...metrics.instance_f1 import score_instances
from ...metrics.matching import Correspondence
from ..context import EvaluationContext
from ..ct2.evaluation import evaluate_pair, group_metrics, link
from ..formats import PointMap
from .output import ST1Output


def gt_history_map(ctx: EvaluationContext, place: str, p: str) -> PointMap:
    """S_p under the ground-truth history: the observed voxels of every scored instance of p, labelled with its id."""
    index = ctx.index(place, p)
    pts, owner = [], []
    for k, g in enumerate(index.gt_ids):
        c = index.gt_centers(k)
        pts.append(c)
        owner.append(np.full(len(c), k, np.int64))
    if not pts:
        return PointMap.empty()
    return PointMap(list(index.gt_ids), np.concatenate(pts), np.concatenate(owner))


def evaluate(ctx: EvaluationContext, output_root: Path) -> Dict[str, Any]:
    out = ST1Output(output_root)
    cfg = ctx.cfg
    units: List[Dict[str, Any]] = []
    for place in cfg.places:
        for pr in ctx.definitions.st_set.pairs[place]:
            folder = out.folder(place, pr.pair)
            present = folder.is_dir()
            mc = out.map_c(place, pr.pair) if present else None
            al_c = ctx.map_alignment(place, pr.c, folder if present else None)
            index_c = ctx.index(place, pr.c)
            if mc is None or len(mc) == 0:
                inst = score_instances(index_c, None, None, 0, ctx.th_f1)
            else:
                inst = score_instances(index_c, transform(al_c.A, mc.points), mc.owner, len(mc), ctx.th_f1)
            mp = out.map_p(place, pr.pair) if (present and cfg.history == "built") else gt_history_map(ctx, place, pr.p)
            lp = link(ctx, place, pr.p, mp, np.eye(4))
            lc = link(ctx, place, pr.c, mc, al_c.A)
            motions = out.motions(place, pr.pair) if present else {}
            ids_c = set(mc.ids) if mc is not None else set()
            cors = []
            for k, g in enumerate(sorted(set(mp.ids) & ids_c, key=lambda x: (len(x), x))):
                m = motions.get(g)
                cors.append(Correspondence(f"{k:06d}", g, g, None if m is None else m.F,
                                           None if m is None else m.translation))
            res = evaluate_pair(ctx, place, "st", pr.pair, pr.p, pr.c, lp, lc, cors, False)
            units.append({"place": place, "pair": pr.pair, "split": pr.split, "p": pr.p, "c": pr.c,
                          "status": "evaluated" if present else "missing", "instance": inst, **res})
    groups = {}
    for split in ("ID", "OOD"):
        us = [u for u in units if u["split"] == split]
        g = group_metrics(ctx, us)
        for tau in ("0.25", "0.50"):
            c = sum_counts({k: u["instance"][tau][k] for k in ("tp", "fp", "fn")} for u in us)
            g[f"instance_f1@{tau}"] = f1_from(c)
        for k in [k for k in g if k.startswith("motion_at")]:
            g.pop(k)                         # ST1 reports no motion accuracy (Tab. 16)
        groups[split] = g
    return {"groups": groups, "units": units}
