"""Motion accuracy (supplementary Sec. C.5, "Motion accuracy"; Tab. 16).

For every instance present in both sessions (a persistent unit), the predicted pose change is compared with the
ground-truth pose change at the origin of the object frame. The instance passes when its correspondence is correct and
both errors are within the tolerance; missing or wrong correspondences fail. Not applicable to outputs that list
changed objects only.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

EPS = 1e-9


def tolerance_key(d: float, th: float) -> str:
    return f"{int(round(d * 100))}"           # @10, @20 (cm; the angle tolerance is the same number of degrees)


def motion_counts(units: Iterable[Dict[str, Any]], tolerances: List[Tuple[float, float]]) -> Dict[str, Any]:
    persistent = applicable = 0
    passed = {tolerance_key(d, th): 0 for d, th in tolerances}
    for u in units:
        if u["kind"] != "persistent":
            continue
        persistent += 1
        if not u.get("motion_applicable", True):
            continue
        applicable += 1
        if u["claim"] == "matched" and u.get("err_t_m") is not None:
            for d, th in tolerances:
                passed[tolerance_key(d, th)] += int(u["err_t_m"] <= d + EPS and u["err_r_deg"] <= th + EPS)
    return {"units": persistent, "applicable": applicable > 0, "pass": passed}


def motion_accuracy(c: Dict[str, Any]) -> Dict[str, Optional[float]]:
    if not c["applicable"] or not c["units"]:
        return {f"motion_at{k}": None for k in c["pass"]}
    return {f"motion_at{k}": 100.0 * v / c["units"] for k, v in c["pass"].items()}
