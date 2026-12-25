"""Group values (supplementary Sec. C.5, "Aggregation"): within a reported group of sessions or pairs, trajectory
errors are root mean squares over all scored poses, ST3 metrics are means over pairs, and all other metrics are
computed from counts summed over the group. Results of several seeds are averaged metric by metric."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from .instance_f1 import prf


def sum_counts(rows: Iterable[Dict[str, int]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        for k, v in r.items():
            out[k] = out.get(k, 0) + int(v)
    return out


def f1_from(c: Dict[str, int]) -> Optional[float]:
    return prf(c.get("tp", 0), c.get("fp", 0), c.get("fn", 0))["f1"]


def mean_over_seeds(per_seed: List[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    keys = sorted({k for m in per_seed for k in m})
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        vals = [m.get(k) for m in per_seed if isinstance(m.get(k), (int, float))]
        out[k] = sum(vals) / len(vals) if vals and len(vals) == len(per_seed) else (None if not vals else
                                                                                    sum(vals) / len(vals))
    return out


def mean(values: Iterable[float]) -> Optional[float]:
    v = list(values)
    return sum(v) / len(v) if v else None


def pct(x: Optional[float]) -> Optional[float]:
    return None if x is None else 100.0 * x


def merge(*dicts: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for d in dicts:
        out.update(d)
    return out
