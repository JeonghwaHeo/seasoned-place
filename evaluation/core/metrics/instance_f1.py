"""Instance F1 (supplementary Sec. C.5, "Instance F1").

A predicted object *covers* the observed voxels of its session within ``cover_radius_m`` of its points; its IoU with an
instance is computed on these voxels. Predictions and scored instances are matched one to one at an IoU of at least
the threshold, maximising the number of matches and then the total IoU. Unmatched instances are false negatives. An
unmatched prediction is a false positive unless at least ``ignore_fraction`` of its covered voxels lie on surfaces
that are not scored and it reaches the threshold with no scored instance, in which case it is ignored; a prediction
that covers no voxel is a false positive.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

IGNORE_LABELS = ("out_of_scope", "room_structure", "not_observable")

ELIGIBLE, IGNORE, OTHER, TIE = 0, 1, 2, 3
ROOM_STRUCTURE_ID = 0
THREADS = int(os.environ.get("SEASONED_PLACE_THREADS", "-1"))   # KD-tree query threads (-1: all cores)


def gt_sort_key(gt_id: str) -> Tuple[int, str]:
    return (int(gt_id), "") if gt_id.isdigit() else (1 << 30, gt_id)


@dataclass
class CoveredVoxels:
    """Voxels covered by each of ``n`` objects. Edges list every (object, eligible GT) pair with a non-empty
    intersection."""

    n_points: np.ndarray            # (n,) points considered
    n_far: np.ndarray               # (n,) points with no GT voxel within the tolerance
    n_tie: np.ndarray               # (n,) points that joined a tie voxel
    size: np.ndarray                # (n,) |F(P)|
    n_ignore: np.ndarray            # (n,) covered voxels on surfaces that are not scored
    dominant_label: np.ndarray      # (n,) GT label holding most covered voxels (-1 when empty)
    dominant_count: np.ndarray      # (n,)
    edge_obj: np.ndarray            # (E,)
    edge_col: np.ndarray            # (E,)
    edge_inter: np.ndarray          # (E,)
    edge_iou: np.ndarray            # (E,)

    @property
    def ignore_fraction(self) -> np.ndarray:
        return np.where(self.size > 0, self.n_ignore / np.maximum(self.size, 1), 0.0)

    def max_iou(self) -> np.ndarray:
        out = np.zeros(len(self.size))
        if len(self.edge_obj):
            np.maximum.at(out, self.edge_obj, self.edge_iou)
        return out


class GtSurfaceIndex:
    """One session's GT surface voxels with roles, a KD-tree over voxel centres and the eligible GT columns."""

    def __init__(self, surface: Dict[str, np.ndarray], instances: Dict[int, Dict[str, Any]],
                 ignore_labels: Sequence[str] = IGNORE_LABELS, require_observable: bool = True) -> None:
        labels = surface["instance_id"].astype(np.int64)
        valid = surface["valid"].astype(bool)
        recs = {str(k): SimpleNamespace(**v) for k, v in instances.items()}
        present = np.unique(labels[valid])
        n_vox = {str(int(x)): int(c) for x, c in zip(*np.unique(labels[valid], return_counts=True))}
        self.excluded: Dict[str, str] = {}          # present GT id -> why it is not eligible
        for g, r in recs.items():
            why = ("out_of_scope" if not r.in_scope else "not_in_semantic_mesh" if not r.in_semantic_mesh else
                   "not_observable" if require_observable and not getattr(r, "observable", True) else
                   "no_gt_voxels" if n_vox.get(g, 0) == 0 else None)
            if why:
                self.excluded[g] = why
        self.gt_ids: List[str] = sorted((g for g in recs if g not in self.excluded), key=gt_sort_key)
        self.gt_names: Dict[str, str] = {g: recs[g].name for g in self.gt_ids}
        col_of = {int(g): j for j, g in enumerate(self.gt_ids) if g.isdigit()}
        ignore_ids = set()
        if "room_structure" in ignore_labels:
            ignore_ids.add(ROOM_STRUCTURE_ID)
        if "out_of_scope" in ignore_labels:
            ignore_ids |= {int(g) for g, why in self.excluded.items() if why == "out_of_scope" and g.isdigit()}
        if "not_observable" in ignore_labels:
            ignore_ids |= {int(g) for g, why in self.excluded.items()
                           if why in ("not_observable", "no_gt_voxels") and g.isdigit()}
        self.labels = labels
        self.col = np.full(len(labels), -1, np.int64)
        self.role = np.full(len(labels), OTHER, np.int8)
        for lab in np.unique(labels[valid]):
            sel = valid & (labels == lab)
            if int(lab) in col_of:
                self.col[sel] = col_of[int(lab)]
                self.role[sel] = ELIGIBLE
            elif int(lab) in ignore_ids:
                self.role[sel] = IGNORE
        self.role[~valid] = TIE
        self.gt_size = np.bincount(self.col[self.col >= 0], minlength=len(self.gt_ids)).astype(np.int64)
        self.unknown_labels = sorted(int(x) for x in present if int(x) != ROOM_STRUCTURE_ID and str(int(x)) not in recs)
        self.tree = cKDTree(np.asarray(surface["origin_m"], np.float64)
                            + (surface["voxel_ijk"] + 0.5) * float(np.asarray(surface["voxel_m"]).reshape(-1)[0]))
        self.n_voxels = len(labels)

    def excluded_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for why in self.excluded.values():
            out[why] = out.get(why, 0) + 1
        return out

    def role_counts(self) -> Dict[str, int]:
        names = {ELIGIBLE: "eligible", IGNORE: "ignore", OTHER: "other", TIE: "tie"}
        return {names[k]: int((self.role == k).sum()) for k in names}

    def claims(self, points: np.ndarray, radius_m: float, rule: str = "radius",
               chunk: int = 200_000) -> Tuple[np.ndarray, np.ndarray]:
        """(point index, voxel index) pairs: every voxel centre within ``radius_m`` (``radius``) or only the nearest
        one (``nearest``)."""
        if rule not in ("radius", "nearest"):
            raise ValueError(f"unknown cover rule {rule!r}")
        pi: List[np.ndarray] = []
        vi: List[np.ndarray] = []
        for s in range(0, len(points), chunk):
            q = points[s:s + chunk]
            k = 1 if rule == "nearest" else 32
            while True:
                d, i = self.tree.query(q, k=k, distance_upper_bound=radius_m, workers=THREADS)
                d, i = d.reshape(len(q), k), i.reshape(len(q), k)
                if rule == "nearest" or not np.isfinite(d[:, -1]).any() or k >= self.n_voxels:
                    break
                k *= 2                                            # a point with more than k voxels in reach
            ok = np.isfinite(d)
            pi.append(np.nonzero(ok)[0] + s)
            vi.append(i[ok].astype(np.int64))
        if not pi:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(pi), np.concatenate(vi)

    def covered_voxels(self, points: np.ndarray, owner: np.ndarray, n_objects: int, radius_m: float,
                   rule: str = "radius") -> CoveredVoxels:
        """``points`` (P, 3) in the GT room frame, ``owner`` (P,) object index in [0, n_objects)."""
        n = n_objects
        V = self.n_voxels
        n_points = np.bincount(owner, minlength=n)
        p, v = self.claims(points, radius_m, rule)
        hit = np.zeros(len(points), bool)
        hit[p] = True
        n_far = np.bincount(owner[~hit], minlength=n)
        keep = self.role[v] != TIE
        useful = np.zeros(len(points), bool)
        useful[p[keep]] = True
        n_tie = np.bincount(owner[hit & ~useful], minlength=n)    # reached only tied voxels
        o, v = owner[p[keep]], v[keep]
        key = np.unique(o.astype(np.int64) * V + v)              # unique (object, voxel)
        fo, fv = key // V, key % V
        size = np.bincount(fo, minlength=n)
        n_ignore = np.bincount(fo[self.role[fv] == IGNORE], minlength=n)
        # dominant label per object (diagnostics: merges, what an FP sits on)
        dom_label = np.full(n, -1, np.int64)
        dom_count = np.zeros(n, np.int64)
        if len(fo):
            lab = self.labels[fv]
            lk, lc = np.unique(np.stack([fo, lab], 1), axis=0, return_counts=True)
            order = np.lexsort((-lc, lk[:, 0]))                  # per object, largest count first
            lk, lc = lk[order], lc[order]
            first = np.ones(len(lk), bool)
            first[1:] = lk[1:, 0] != lk[:-1, 0]
            dom_label[lk[first, 0]] = lk[first, 1]
            dom_count[lk[first, 0]] = lc[first]
        e = self.col[fv] >= 0
        G = max(len(self.gt_ids), 1)
        ek, inter = np.unique(fo[e] * G + self.col[fv[e]], return_counts=True)
        eo, ec = ek // G, ek % G
        union = size[eo] + self.gt_size[ec] - inter
        iou = inter / np.maximum(union, 1)
        return CoveredVoxels(n_points, n_far, n_tie, size, n_ignore, dom_label, dom_count, eo, ec, inter, iou)

    def gt_centers(self, col: int) -> np.ndarray:
        """Voxel centres of eligible GT column ``col``."""
        if not hasattr(self, "_col_index"):
            order = np.argsort(self.col, kind="stable")
            self._col_index = (order, np.searchsorted(self.col[order], np.arange(-1, len(self.gt_ids) + 1)))
        order, bounds = self._col_index
        return self.tree.data[order[bounds[col + 1]:bounds[col + 2]]]


def max_cardinality_max_iou(rows: np.ndarray, cols: np.ndarray, iou: np.ndarray,
                            tau: float) -> List[Tuple[int, int, float]]:
    """One-to-one assignment on the edges with ``iou >= tau``: maximum cardinality, then maximum total IoU.
    ``[(row, col, iou), ...]`` sorted by row."""
    keep = iou >= tau
    if not keep.any():
        return []
    r, c, w = rows[keep], cols[keep], iou[keep]
    ur, ri = np.unique(r, return_inverse=True)
    uc, ci = np.unique(c, return_inverse=True)
    K = float(min(len(ur), len(uc)) + 1)
    W = np.zeros((len(ur), len(uc)))
    U = np.zeros_like(W)
    W[ri, ci] = K + w
    U[ri, ci] = w
    sr, sc = linear_sum_assignment(W, maximize=True)
    return sorted((int(ur[a]), int(uc[b]), float(U[a, b])) for a, b in zip(sr, sc) if W[a, b] > 0)


def prf(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {"precision": p, "recall": r, "f1": f}


def score_instances(index: GtSurfaceIndex, points: np.ndarray, owner: np.ndarray, n_obj: int,
                    thresholds: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Counts per IoU threshold for one map whose ``points`` are already in the room frame."""
    n_gt = len(index.gt_ids)
    out: Dict[str, Dict[str, Any]] = {}
    if n_obj == 0 or len(points) == 0:
        for tau in thresholds["iou_thresholds"]:
            out[f"{float(tau):.2f}"] = {"tp": 0, "fp": n_obj, "fn": n_gt, "ignored": 0, **prf(0, n_obj, n_gt)}
        return out
    cov = index.covered_voxels(points, owner, n_obj, float(thresholds["cover_radius_m"]))
    max_iou = cov.max_iou()
    ignorable = (cov.size > 0) & (cov.ignore_fraction >= float(thresholds["ignore_fraction"]))
    for tau in thresholds["iou_thresholds"]:
        tau = float(tau)
        m = max_cardinality_max_iou(cov.edge_obj, cov.edge_col, cov.edge_iou, tau)
        status = np.full(n_obj, "fp", dtype=object)
        status[ignorable & (max_iou < tau)] = "ignored"
        for k, _, _ in m:
            status[k] = "tp"
        tp = len(m)
        fpn = int((status == "fp").sum())
        out[f"{tau:.2f}"] = {"tp": tp, "fp": fpn, "fn": n_gt - tp, "ignored": int((status == "ignored").sum()),
                             **prf(tp, fpn, n_gt - tp)}
    return out
