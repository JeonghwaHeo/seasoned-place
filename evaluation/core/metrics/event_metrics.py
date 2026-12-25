"""ST3 metrics (supplementary Sec. C.5, "ST2 and ST3"; Tab. 16).

The answer is compared with the true event types as a set (order and repetitions are not scored); the first answered
type is used for top-1 accuracy. An empty answer scores zero on every metric. Group values are means over pairs.
"""
from __future__ import annotations

from typing import Dict, Sequence

METRICS = ("top1", "precision", "recall", "f1", "exact")


def pair_metrics(pred: Sequence[str], gt: Sequence[str]) -> Dict[str, float]:
    P, G = set(pred), set(gt)
    if not P:
        out = dict.fromkeys(METRICS, 0.0)
    else:
        tp = len(P & G)
        prec = tp / len(P)
        rec = tp / len(G) if G else 0.0
        out = {"top1": float(pred[0] in G), "precision": prec, "recall": rec,
               "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "exact": float(P == G)}
    out["n_types"] = float(len(P))
    return out


def random_expected(n_true: int, n_types: int) -> Dict[str, float]:
    """Expected metrics of one uniformly random event type out of ``n_types`` when the pair has ``n_true`` true
    types (the Random reference row)."""
    n, K = n_true, n_types
    return {"top1": n / K, "precision": n / K, "recall": 1 / K, "f1": (n / K) * 2 / (1 + n),
            "exact": (1 / K) if n == 1 else 0.0, "n_types": 1.0}
