"""Matching of correspondences between two maps (supplementary Sec. C.5, "Matching"; Tab. 16).

1. Linking: the objects of each map are linked one to one to the scored instances of their session at an IoU of at
   least ``linking_iou`` (the same covering rule as Instance F1, after the map is moved by its trajectory fit).
   An unlinked object holding at least ``fragment_min_share`` of its covered voxels on one instance is a fragment of
   that instance.
2. Allowed graph: nodes are the scored instances observable in p (c); edges join equal ids and, within a group of
   visually identical instances, every member in p to every member in c. K = maximum matching size.
3. Assignment: among the size-K matchings, the one that agrees with the most correspondences of the method (ties: equal
   ids) credits at most one correspondence per edge. TP = credited, FP = scored correspondences - TP, FN = K - TP.
A correspondence is not scored when both objects are unlinked, when one of them is ignored as in Instance F1, or
when an unlinked object is a fragment of the instance linked to the other object.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .instance_f1 import GtSurfaceIndex, gt_sort_key, max_cardinality_max_iou, prf


@dataclass
class Correspondence:
    id: str
    obj_p: str
    obj_c: str
    F: Optional[np.ndarray] = None            # 4x4: object points of map p -> map c
    translation: Optional[np.ndarray] = None  # (3,) translation only


@dataclass
class MapLinking:
    """Objects of one map linked to the scored instances of their session (ids are strings)."""
    alignment: Optional[np.ndarray] = None
    gt_of: Dict[str, str] = field(default_factory=dict)
    status: Dict[str, str] = field(default_factory=dict)
    fragment_of: Dict[str, Optional[str]] = field(default_factory=dict)
    points: Dict[str, np.ndarray] = field(default_factory=dict)

    def linked_gt(self) -> Set[str]:
        return set(self.gt_of.values())

    def centroid(self, oid: str) -> Optional[np.ndarray]:
        p = self.points.get(oid)
        return None if p is None or len(p) == 0 else p.mean(0)


def link_map(index: GtSurfaceIndex, ids: Sequence[str], points_room: np.ndarray, owner: np.ndarray,
             thresholds_f1: Dict[str, Any], thresholds_matching: Dict[str, Any],
             alignment: Optional[np.ndarray]) -> MapLinking:
    """``points_room``: points already moved into the room frame; ``owner``: object index of every point."""
    out = MapLinking(alignment=alignment)
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(len(ids) + 1))
    out.points = {oid: points_room[order[bounds[k]:bounds[k + 1]]] for k, oid in enumerate(ids)}
    if not len(ids):
        return out
    tau = float(thresholds_matching["linking_iou"])
    cov = index.covered_voxels(points_room, owner, len(ids), float(thresholds_f1["cover_radius_m"]))
    matches = max_cardinality_max_iou(cov.edge_obj, cov.edge_col, cov.edge_iou, tau)
    won = {k: (c, u) for k, c, u in matches}
    max_iou = cov.max_iou()
    ignorable = (cov.size > 0) & (cov.ignore_fraction >= float(thresholds_f1["ignore_fraction"]))
    best_share: Dict[int, tuple] = {}
    for o, c, i in zip(cov.edge_obj, cov.edge_col, cov.edge_inter):
        if i > best_share.get(int(o), (0, -1))[0]:
            best_share[int(o)] = (int(i), int(c))
    share_min = float(thresholds_matching["fragment_min_share"])
    for k, oid in enumerate(ids):
        if k in won:
            c, _ = won[k]
            out.gt_of[oid], out.status[oid] = index.gt_ids[c], "linked"
            continue
        out.status[oid] = ("empty" if cov.size[k] == 0 else
                           "ignored" if ignorable[k] and max_iou[k] < tau else
                           "no_overlap" if max_iou[k] == 0 else
                           "lost_to_other" if max_iou[k] >= tau else "below_iou")
        bs = best_share.get(k)
        share = bs[0] / cov.size[k] if bs and cov.size[k] else 0.0
        out.fragment_of[oid] = index.gt_ids[bs[1]] if bs and share >= share_min else None
    return out


def max_matching(a_nodes: Sequence[str], b_nodes: Sequence[str], edges: Set[Tuple[str, str]]) -> int:
    if not edges:
        return 0
    ai = {g: i for i, g in enumerate(a_nodes)}
    bi = {g: j for j, g in enumerate(b_nodes)}
    M = np.zeros((len(a_nodes), len(b_nodes)))
    for a, b in edges:
        if a in ai and b in bi:
            M[ai[a], bi[b]] = 1.0
    r, c = linear_sum_assignment(M, maximize=True)
    return int(M[r, c].sum())


class AllowedGraph:
    def __init__(self, rows: Dict[str, Dict[str, Any]], groups: Sequence[Sequence[int]]) -> None:
        self.a_nodes = sorted((g for g, r in rows.items() if r["in_scope"] and r["present_p"] and r["observable_p"]),
                              key=gt_sort_key)
        self.b_nodes = sorted((g for g, r in rows.items() if r["in_scope"] and r["present_c"] and r["observable_c"]),
                              key=gt_sort_key)
        A, B = set(self.a_nodes), set(self.b_nodes)
        self.edges: Dict[Tuple[str, str], str] = {(g, g): "same_id" for g in sorted(A & B, key=gt_sort_key)}
        for k, grp in enumerate(groups):
            members = {str(m) for m in grp}
            for x in members & A:
                for y in members & B:
                    if x != y:
                        self.edges.setdefault((x, y), f"group:{k}")
        self.K = max_matching(self.a_nodes, self.b_nodes, set(self.edges))

    def best_assignment(self, predicted: Set[Tuple[str, str]]) -> List[Tuple[str, str]]:
        if not self.edges:
            return []
        a_used = sorted({a for a, _ in self.edges}, key=gt_sort_key)
        b_used = sorted({b for _, b in self.edges}, key=gt_sort_key)
        ai = {g: i for i, g in enumerate(a_used)}
        bi = {g: j for j, g in enumerate(b_used)}
        n = min(len(a_used), len(b_used))
        C = float(n + 1)
        BIG = (n + 1) * (C + 1.0)
        W = np.zeros((len(a_used), len(b_used)))
        for (a, b), why in self.edges.items():
            W[ai[a], bi[b]] = BIG + C * ((a, b) in predicted) + (1.0 if why == "same_id" else 0.0)
        r, c = linear_sum_assignment(W, maximize=True)
        H = sorted(((a_used[i], b_used[j]) for i, j in zip(r, c) if W[i, j] > 0), key=lambda e: gt_sort_key(e[0]))
        if len(H) != self.K:
            raise AssertionError(f"assignment size {len(H)} != K {self.K}")
        return H


def classify(cor: Correspondence, lp: MapLinking, lc: MapLinking) -> Tuple[Optional[Tuple], str]:
    xa, xb = lp.gt_of.get(cor.obj_p), lc.gt_of.get(cor.obj_c)
    sa, sb = lp.status.get(cor.obj_p, "unknown_object"), lc.status.get(cor.obj_c, "unknown_object")
    if xa is None and xb is None:
        return None, "skip:unlinked_both"
    if sa == "ignored" or sb == "ignored":
        return None, "skip:endpoint_ignored"
    if xa is None:
        return (None, xb), ("skip:fragment_same_instance" if lp.fragment_of.get(cor.obj_p) == xb else "fp:p_unlinked")
    if xb is None:
        return (xa, None), ("skip:fragment_same_instance" if lc.fragment_of.get(cor.obj_c) == xa else "fp:c_unlinked")
    return (xa, xb), "linked"


@dataclass
class MatchingResult:
    counts: Dict[str, Any]
    assignment: List[Tuple[str, str]]   # ground-truth correspondences used (identical groups resolved)
    credited: Dict[str, Tuple[str, str]]            # correspondence id -> ground-truth correspondence it is credited to
    outcome: Dict[str, str]                          # correspondence id -> tp / fp:... / skip:...


def score_matching(graph: AllowedGraph, cors: Sequence[Correspondence], lp: MapLinking,
                   lc: MapLinking) -> MatchingResult:
    cls = {c.id: classify(c, lp, lc) for c in cors}
    scored = [c for c in cors if not cls[c.id][1].startswith("skip")]
    claims: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for c in scored:
        e, why = cls[c.id]
        if why == "linked" and e in graph.edges:
            claims[e].append(c.id)
    H = graph.best_assignment(set(claims))
    credited: Dict[str, Tuple[str, str]] = {}
    for e in H:
        if claims.get(e):
            credited[sorted(claims[e])[0]] = e
    Hset = set(H)
    outcome: Dict[str, str] = {}
    for c in cors:
        e, why = cls[c.id]
        if why.startswith("skip"):
            outcome[c.id] = why
        else:
            outcome[c.id] = ("tp" if c.id in credited else why if why.startswith("fp") else
                             "fp:not_allowed" if e not in graph.edges else
                             "fp:duplicate" if e in Hset else "fp:not_in_assignment")
    tp = len(credited)
    fp = len(scored) - tp
    counts = {"K": graph.K, "submitted": len(cors), "scored": len(scored), "tp": tp, "fp": fp, "fn": graph.K - tp,
              **prf(tp, fp, graph.K - tp)}
    return MatchingResult(counts, H, credited, outcome)
