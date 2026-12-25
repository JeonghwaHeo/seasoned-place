"""Warp CUDA kernels of ``ground_truth.raycast`` (imported lazily; needs the ``warp-lang`` package).

No ``from __future__ import annotations`` here: Warp reads the kernel annotations when the decorators run.
"""
import warp as wp

from .reasons import MaskReason

MISS = wp.constant(MaskReason.MISS)
VALID = wp.constant(MaskReason.VALID)
BEYOND = wp.constant(MaskReason.BEYOND_RANGE)
BOUNDARY = wp.constant(MaskReason.BOUNDARY)
NO_DEPTH = wp.constant(MaskReason.NO_DEPTH)
OCCLUDED = wp.constant(MaskReason.OCCLUDED)
BEHIND = wp.constant(MaskReason.BEHIND)
UNMATCHED = wp.constant(7)              # stats slot: valid hit outside every mesh voxel


@wp.func
def lower_bound(keys: wp.array(dtype=wp.int64), n: int, key: wp.int64):
    lo = int(0)
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo


@wp.kernel
def cast(mesh: wp.uint64, face_label: wp.array(dtype=wp.int32), R: wp.mat33, t: wp.vec3, fx: float, fy: float,
         cx: float, cy: float, width: int, label: wp.array(dtype=wp.int32), zdepth: wp.array(dtype=wp.float32),
         hit: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    u = tid % width
    v = tid // width
    dc = wp.vec3((float(u) - cx) / fx, (float(v) - cy) / fy, 1.0)
    n = wp.length(dc)
    d = wp.mul(R, dc / n)
    q = wp.mesh_query_ray(mesh, t, d, 1.0e4)
    if q.result:
        label[tid] = face_label[q.face]
        zdepth[tid] = q.t / n
        hit[tid] = t + d * q.t
    else:
        label[tid] = -1
        zdepth[tid] = 0.0


@wp.kernel
def classify(label: wp.array(dtype=wp.int32), zdepth: wp.array(dtype=wp.float32),
             sensor: wp.array(dtype=wp.float32), hit: wp.array(dtype=wp.vec3), width: int, height: int,
             bpx: int, tol_abs: float, tol_rel: float, max_depth: float, n_label: int,
             keys: wp.array(dtype=wp.int64), order: wp.array(dtype=wp.int64), n_keys: int, voxel_m: float,
             origin: wp.vec3, frame_no: int, counts: wp.array2d(dtype=wp.int32),
             hit_count: wp.array(dtype=wp.int32), last_frame: wp.array(dtype=wp.int32),
             frame_count: wp.array(dtype=wp.int32), stats: wp.array(dtype=wp.int32)):
    tid = wp.tid()
    lab = label[tid]
    if lab < 0:
        wp.atomic_add(stats, MISS, 1)
        return
    u = tid % width
    v = tid // width
    zr = zdepth[tid]
    zs = sensor[tid]
    has = zs > 0.0
    bnd = int(0)
    for dv in range(-bpx, bpx + 1):
        for du in range(-bpx, bpx + 1):
            uu = wp.clamp(u + du, 0, width - 1)
            vv = wp.clamp(v + dv, 0, height - 1)
            if label[vv * width + uu] != lab:
                bnd = 1
    tol = tol_abs + tol_rel * zr
    res = zs - zr
    reason = int(VALID)
    if zr > max_depth or (has and zs > max_depth):
        reason = BEYOND
    elif bnd == 1:
        reason = BOUNDARY
    elif not has:
        reason = NO_DEPTH
    elif res < -tol:
        reason = OCCLUDED
    elif res > tol:
        reason = BEHIND
    wp.atomic_add(stats, reason, 1)
    if lab < n_label:
        wp.atomic_add(counts, lab, reason, 1)
    if reason == VALID:
        p = (hit[tid] - origin) / voxel_m
        i = wp.int64(int(wp.floor(p[0])) + 131072)
        j = wp.int64(int(wp.floor(p[1])) + 131072)
        k = wp.int64(int(wp.floor(p[2])) + 131072)
        key = i * wp.int64(68719476736) + j * wp.int64(262144) + k
        pos = lower_bound(keys, n_keys, key)
        if pos < n_keys and keys[pos] == key:
            m = int(order[pos])
            wp.atomic_add(hit_count, m, 1)
            old = wp.atomic_max(last_frame, m, frame_no)
            if old < frame_no:
                wp.atomic_add(frame_count, m, 1)
        else:
            wp.atomic_add(stats, UNMATCHED, 1)


@wp.kernel
def evidence(meshes: wp.array(dtype=wp.uint64), box_job: wp.array(dtype=wp.int32),
             box_u0: wp.array(dtype=wp.int32), box_v0: wp.array(dtype=wp.int32), box_w: wp.array(dtype=wp.int32),
             box_off: wp.array(dtype=wp.int64), n_boxes: int, R: wp.mat33, t: wp.vec3, fx: float, fy: float,
             cx: float, cy: float, width: int, sensor: wp.array(dtype=wp.float32), tol_abs: float,
             tol_rel: float, max_depth: float, counts: wp.array2d(dtype=wp.int32)):
    tid = wp.tid()
    g = wp.int64(tid)
    lo = int(0)
    hi = n_boxes                        # last box b with box_off[b] <= g
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if box_off[mid] <= g:
            lo = mid
        else:
            hi = mid
    b = lo
    local = int(g - box_off[b])
    u = box_u0[b] + local % box_w[b]
    v = box_v0[b] + local // box_w[b]
    job = box_job[b]
    dc = wp.vec3((float(u) - cx) / fx, (float(v) - cy) / fy, 1.0)
    n = wp.length(dc)
    d = wp.mul(R, dc / n)
    q = wp.mesh_query_ray(meshes[job], t, d, 1.0e4)
    if q.result:
        z = q.t / n
        if z <= max_depth:
            wp.atomic_add(counts, job, 0, 1)            # in view
            zs = sensor[v * width + u]
            if zs <= 0.0:
                wp.atomic_add(counts, job, 3, 1)        # no depth
            elif zs >= z - (tol_abs + tol_rel * z):
                wp.atomic_add(counts, job, 1, 1)        # observed: the sensor reaches the place
            else:
                wp.atomic_add(counts, job, 2, 1)        # occluded
