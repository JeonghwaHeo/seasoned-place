"""CT1 evaluation (supplementary Sec. C.3, "CT1 scoring"): Instance F1 at IoU 0.25 and 0.50 on the observable
in-scope instances of every CT session, after the map is moved by the fit of its trajectory; APE, RPE and tracking
failures for estimated trajectories (a method that uses the provided ORB-SLAM3 trajectory is assigned its errors)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ...geometry import transform
from ...metrics import trajectory as traj_metrics
from ...metrics.aggregation import f1_from, sum_counts
from ...metrics.alignment import IDENTITY
from ...metrics.instance_f1 import score_instances
from ..context import EvaluationContext
from .output import CT1Output


def evaluate(ctx: EvaluationContext, output_root: Path) -> Dict[str, Any]:
    out = CT1Output(output_root)
    cfg = ctx.cfg
    maps = out.has_maps(cfg.places, lambda pl: [x.session for x in ctx.definitions.ct_set.sessions[pl]])
    units: List[Dict[str, Any]] = []
    for place in cfg.places:
        for s in ctx.definitions.ct_set.sessions[place]:
            folder = out.folder(place, s.session)
            pmap = out.map(place, s.session)
            al, tr = ctx.session_trajectory(place, s.session, folder if folder.is_dir() else None, cfg.trajectory)
            if cfg.map_alignment == "none":
                al = IDENTITY
            if not maps:                        # trajectory-only result
                units.append({"place": place, "session": s.session, "status": "trajectory_only", "n_objects": 0,
                              "n_gt": None, "instance": None, "map_alignment": al.to_dict(), "trajectory": tr})
                continue
            index = ctx.index(place, s.session)
            if pmap is None or len(pmap) == 0:
                counts = score_instances(index, None, None, 0, ctx.th_f1)
            else:
                counts = score_instances(index, transform(al.A, pmap.points), pmap.owner, len(pmap), ctx.th_f1)
            units.append({"place": place, "session": s.session, "status": "evaluated" if pmap else "missing",
                          "n_objects": len(pmap) if pmap else 0, "n_gt": len(index.gt_ids), "instance": counts,
                          "map_alignment": al.to_dict(), "trajectory": tr})
    groups = {}
    for place in cfg.places:
        us = [u for u in units if u["place"] == place]
        g: Dict[str, Any] = {"sessions": len(us)}
        for tau in ("0.25", "0.50"):
            if not maps:
                g[f"instance_f1@{tau}"] = None
                continue
            c = sum_counts({k: u["instance"][tau][k] for k in ("tp", "fp", "fn")} for u in us)
            g[f"instance_f1@{tau}"] = f1_from(c)
            g[f"instance_counts@{tau}"] = c
        if cfg.trajectory != "ground_truth":
            agg = traj_metrics.aggregate([u["trajectory"] for u in us], cfg.exclude_all_failed_sessions)
            g.update({"ape_t_cm": None if agg["ape_t_m"] is None else 100 * agg["ape_t_m"],
                      "ape_r_deg": agg["ape_r_deg"],
                      "rpe_t_cm": None if agg["rpe_t_m"] is None else 100 * agg["rpe_t_m"],
                      "rpe_r_deg": agg["rpe_r_deg"], "failed_sessions": agg["failed"],
                      "failures": agg["failures"], "excluded_from_errors": agg["excluded_from_errors"]})
        groups[place] = g
    for u in units:
        if u["trajectory"]:
            u["trajectory"] = {k: v for k, v in u["trajectory"].items() if k != "_sq"}
    return {"groups": groups, "units": units}
