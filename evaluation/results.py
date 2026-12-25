"""Running an evaluation (``scripts/evaluate.py``): score one result (one or more seeds) and write the score file.

The score file holds the metrics per reported group (CT: per place; ST: ID and OOD pairs of both places), the
metrics of every seed, the full evaluation config, the code version, the digest of the definition files with the list
of files that differ from the released ones (``definitions.modified``) and the manifest of the ground truth used.
Per-session / per-pair values go to ``<result>.units.jsonl``.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .config import EvaluationConfig
from .core.definitions import Definitions
from .core.fileio import write_json, write_jsonl
from .core.tasks import evaluator
from .core.tasks.context import EvaluationContext


def _numeric(d: Dict[str, Any]) -> Dict[str, float]:
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def average_groups(per_seed: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    if len(per_seed) == 1:
        return per_seed[0]
    out: Dict[str, Dict[str, Any]] = {}
    for g in per_seed[0]:
        nums = [_numeric(s[g]) for s in per_seed]
        keys = set.intersection(*(set(n) for n in nums))
        out[g] = {k: sum(n[k] for n in nums) / len(nums) for k in sorted(keys)}
        out[g]["seeds"] = len(per_seed)
        stds = {}
        for k in sorted(keys):
            vals = [n[k] for n in nums]
            m = sum(vals) / len(vals)
            stds[k] = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
        out[g]["std_over_seeds"] = stds
    return out


def run_evaluation(cfg: EvaluationConfig, definitions: Optional[Definitions] = None) -> Dict[str, Any]:
    definitions = definitions or Definitions()
    ctx = EvaluationContext(cfg, definitions)
    evaluate = evaluator(cfg.task)
    per_seed, units = [], []
    for k, folder in enumerate(cfg.outputs):
        res = evaluate(ctx, Path(folder))
        per_seed.append(res["groups"])
        for u in res["units"]:
            units.append({"seed": k, **u})
    score = {"task": cfg.task, "name": cfg.name, "groups": average_groups(per_seed),
             "per_seed": per_seed if len(per_seed) > 1 else None,
             "config": cfg.to_dict(), "version": __version__,
             "definitions": {"digest": definitions.digest(), "modified": definitions.modified(),
                             "changes": definitions.changes()},
             "ground_truth": ctx.gt.manifest() if (Path(cfg.ground_truth) / "manifest.json").is_file() else None,
             "evaluated": dt.datetime.now().isoformat(timespec="seconds")}
    out = Path(cfg.result)
    write_json(out, score)
    write_jsonl(out.with_suffix(".units.jsonl"), units)
    return score
