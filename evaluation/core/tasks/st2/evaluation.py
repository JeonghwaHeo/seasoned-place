"""ST2 evaluation (supplementary Sec. C.4, "ST2"; C.5): receptacle accuracy on moved, removed, added and all changed
queries and change detection P / R / F1, pooled over the pairs of a group (ID, OOD)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ...metrics.aggregation import sum_counts
from ...metrics.receptacle_accuracy import metrics, score_pair
from ..context import EvaluationContext
from .output import ST2Output


def evaluate(ctx: EvaluationContext, output_root: Path) -> Dict[str, Any]:
    out = ST2Output(output_root)
    units: List[Dict[str, Any]] = []
    for place in ctx.cfg.places:
        for pr in ctx.definitions.st_set.pairs[place]:
            answer = ctx.gt.answer(place, "st2", pr.pair)
            preds = out.read(place, pr.pair)
            counts, missing = score_pair(answer, preds or {})
            units.append({"place": place, "pair": pr.pair, "split": pr.split,
                          "status": "evaluated" if preds is not None else "missing",
                          "n_unanswered": len(missing), "counts": counts})
    groups = {}
    for split in ("ID", "OOD"):
        us = [u for u in units if u["split"] == split]
        c = sum_counts(u["counts"] for u in us)
        groups[split] = {"pairs": len(us), **metrics(c), "counts": c}
    return {"groups": groups, "units": units}
