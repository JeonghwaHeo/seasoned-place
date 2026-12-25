"""Checking the output files of a result before it is evaluated (``scripts/validate.py``; ``scripts/evaluate.py`` runs
it first). Problems are reported, not fatal: a missing session or pair is evaluated as a failed run."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List

from ..dataset import Place
from ..definitions import Definitions
from .ct1.output import CT1Output
from .ct2.output import CT2Output
from .input_package import InputPackageBuilder
from .st1.output import ST1Output
from .st2.output import ST2Output
from .st3.output import ST3Output

if TYPE_CHECKING:
    from ...config import EvaluationConfig


def validate_outputs(cfg: "EvaluationConfig", definitions: Definitions) -> List[str]:
    problems: List[str] = []
    for folder in cfg.outputs:
        root = Path(folder)
        if not root.is_dir():
            problems.append(f"{root}: output folder missing")
            continue
        if cfg.task == "ct1":
            out = CT1Output(root)
            maps = out.has_maps(cfg.places, lambda pl: [x.session for x in definitions.ct_set.sessions[pl]])
            if not maps:
                problems.append(f"{root}: no map.ply in any session: trajectory-only result (Instance F1 is not "
                                "reported)")
            for place in cfg.places:
                for s in definitions.ct_set.sessions[place]:
                    problems += out.validate(place, s.session, cfg.trajectory == "estimated", maps)
        elif cfg.task == "ct2":
            out = CT2Output(root)
            for place in cfg.places:
                for p in definitions.ct_set.pairs[place]:
                    problems += out.validate(place, p.pair)
        elif cfg.task == "st1":
            out = ST1Output(root)
            for place in cfg.places:
                for p in definitions.st_set.pairs[place]:
                    problems += out.validate(place, p.pair, set())
        else:
            for place in cfg.places:
                ipb = InputPackageBuilder(Place(Path(cfg.dataset[place])), definitions)
                for p in definitions.st_set.pairs[place]:
                    if cfg.task == "st2":
                        pm = ipb.partial_map(p)
                        problems += ST2Output(root).validate(place, p.pair, [q["id"] for q in pm["queries"]],
                                                             [c["id"] for c in pm["candidates"]])
                    else:
                        problems += ST3Output(root).validate(place, p.pair, ipb.event_types)
    return problems
