"""ST3 evaluation (supplementary Sec. C.4, "ST3"; C.5): top-1 accuracy, set precision / recall / F1, exact match
and the number of answered types, averaged over the pairs of a group (ID, OOD)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ...metrics.aggregation import mean
from ...metrics.event_metrics import pair_metrics, random_expected
from ..context import EvaluationContext
from .output import ST3Output

PCT = ("top1", "precision", "recall", "f1", "exact")


def evaluate(ctx: EvaluationContext, output_root: Path) -> Dict[str, Any]:
    out = ST3Output(output_root)
    units: List[Dict[str, Any]] = []
    for place in ctx.cfg.places:
        for pr in ctx.definitions.st_set.pairs[place]:
            answer = ctx.gt.answer(place, "st3", pr.pair)
            pred = out.read(place, pr.pair)
            m = pair_metrics(pred or [], answer["events"])
            u = {"place": place, "pair": pr.pair, "split": pr.split,
                 "status": "evaluated" if pred is not None else "missing", "answer": pred, "metrics": m}
            if ctx.cfg.random_reference:
                u["random"] = random_expected(len(set(answer["events"])), len(answer["event_types"]))
            units.append(u)
    groups = {}
    for split in ("ID", "OOD"):
        us = [u for u in units if u["split"] == split]
        g = {"pairs": len(us)}
        for k in PCT:
            g[k] = 100.0 * mean(u["metrics"][k] for u in us)
        g["n_types"] = mean(u["metrics"]["n_types"] for u in us)
        if ctx.cfg.random_reference:
            g["random"] = {**{k: 100.0 * mean(u["random"][k] for u in us) for k in PCT},
                           "n_types": mean(u["random"]["n_types"] for u in us)}
        groups[split] = g
    return {"groups": groups, "units": units}
