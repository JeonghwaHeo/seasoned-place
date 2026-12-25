"""Small readers and writers shared by the package: JSON / YAML, TUM trajectories, point PLY files, depth PNGs."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from .geometry import pose_from_tum, tum_from_pose

PathLike = Union[str, Path]


# ---------------------------------------------------------------------- JSON / YAML
def read_json(path: PathLike) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: PathLike, obj: Any, indent: int = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def write_jsonl(path: PathLike, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: PathLike) -> List[Any]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_yaml(path: PathLike) -> Any:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: PathLike, obj: Any) -> None:
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True, width=120)


# ---------------------------------------------------------------------- TUM trajectories
def parse_seconds_ns(text: str) -> int:
    """Exact integer nanoseconds of a decimal seconds string (no float rounding)."""
    text = text.strip()
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    whole, _, frac = text.partition(".")
    if not whole.isdigit() or (frac and not frac.isdigit()):
        raise ValueError(f"not a decimal time: {text!r}")
    ns = int(whole) * 1_000_000_000 + int((frac + "000000000")[:9] or 0)
    return -ns if neg else ns


def read_tum(path: PathLike) -> Tuple[np.ndarray, np.ndarray]:
    """``(t_ns (N,), T (N, 4, 4))`` of a TUM file ``t[s] x y z qx qy qz qw`` (comments and blank lines skipped)."""
    times, poses = [], []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) != 8:
                raise ValueError(f"{path}:{lineno}: expected 8 columns (t x y z qx qy qz qw), got {len(parts)}")
            vals = [float(v) for v in parts[1:]]
            times.append(parse_seconds_ns(parts[0]))
            poses.append(pose_from_tum(vals[:3], vals[3:]))
    if not times:
        return np.zeros(0, np.int64), np.zeros((0, 4, 4))
    return np.asarray(times, dtype=np.int64), np.asarray(poses, dtype=np.float64)


TRAJECTORY_FILE = re.compile(r"^trajectory_(\d+)\.txt$")


def trajectory_files(folder: PathLike) -> List[Path]:
    """The ``trajectory_<k>.txt`` files of a folder, by k."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    files = [f for f in folder.iterdir() if TRAJECTORY_FILE.match(f.name)]
    return sorted(files, key=lambda f: int(TRAJECTORY_FILE.match(f.name).group(1)))


def read_trajectory_maps(folder: PathLike) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Every non-empty ``trajectory_<k>.txt`` of a folder, one track per map, ordered by the time of its first pose."""
    tracks = [read_tum(f) for f in trajectory_files(folder)]
    return sorted((t for t in tracks if len(t[0])), key=lambda t: int(t[0].min()))


def write_tum(path: PathLike, times_ns, poses) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t, T in zip(times_ns, poses):
            p, q = tum_from_pose(np.asarray(T, dtype=np.float64))
            t = int(t)
            f.write(f"{t // 1_000_000_000}.{t % 1_000_000_000:09d} " + " ".join(f"{v:.9f}" for v in p) + " "
                    + " ".join(f"{v:.9f}" for v in q) + "\n")


# ---------------------------------------------------------------------- point PLY (map.ply)
_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def write_points_ply(path: PathLike, xyz: np.ndarray, instance_id: np.ndarray) -> None:
    """Binary little-endian PLY with one vertex per point: ``x y z`` (float32) and ``instance_id`` (int32)."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    ids = np.asarray(instance_id, dtype=np.int32).reshape(-1)
    if len(xyz) != len(ids):
        raise ValueError("xyz and instance_id differ in length")
    rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("instance_id", "<i4")])
    rec["x"], rec["y"], rec["z"], rec["instance_id"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], ids
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(rec)}\n"
              "property float x\nproperty float y\nproperty float z\nproperty int instance_id\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def read_points_ply(path: PathLike) -> Tuple[np.ndarray, np.ndarray]:
    """``(xyz float64 (N, 3), instance_id int64 (N,))`` of a point PLY. Accepts binary little-endian or ASCII files
    whose vertex element has (at least) ``x``, ``y``, ``z`` and ``instance_id``; other vertex properties are ignored.
    Faces are not allowed."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        fmt, props, n_vertex, other_elements = None, [], None, []
        current = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: truncated header")
            parts = line.decode("ascii", "replace").split()
            if not parts or parts[0] in ("comment", "obj_info"):
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current = parts[1]
                if current == "vertex":
                    n_vertex = int(parts[2])
                elif int(parts[2]) > 0:
                    other_elements.append(current)
            elif parts[0] == "property" and current == "vertex":
                if parts[1] == "list":
                    raise ValueError(f"{path}: list properties are not allowed on vertices")
                if parts[1] not in _PLY_TYPES:
                    raise ValueError(f"{path}: unknown property type {parts[1]}")
                props.append((parts[2], _PLY_TYPES[parts[1]]))
            elif parts[0] == "end_header":
                break
        if n_vertex is None:
            raise ValueError(f"{path}: no vertex element")
        if other_elements:
            raise ValueError(f"{path}: only a vertex element is allowed (found {other_elements})")
        names = [p[0] for p in props]
        for need in ("x", "y", "z", "instance_id"):
            if need not in names:
                raise ValueError(f"{path}: vertex property {need!r} missing")
        if fmt == "binary_little_endian":
            dt = np.dtype([(n, "<" + t) for n, t in props])
            data = np.frombuffer(f.read(n_vertex * dt.itemsize), dtype=dt)
            if len(data) != n_vertex:
                raise ValueError(f"{path}: truncated vertex data")
            xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
            ids = data["instance_id"].astype(np.int64)
        elif fmt == "ascii":
            arr = np.loadtxt(f, max_rows=n_vertex, ndmin=2) if n_vertex else np.zeros((0, len(names)))
            col = {n: i for i, n in enumerate(names)}
            xyz = arr[:, [col["x"], col["y"], col["z"]]].astype(np.float64)
            ids = arr[:, col["instance_id"]].astype(np.int64)
        else:
            raise ValueError(f"{path}: unsupported PLY format {fmt!r}")
    return xyz, ids


# ---------------------------------------------------------------------- images
def read_depth_png_m(path: PathLike, scale_m_per_unit: float = 0.001) -> np.ndarray:
    """Depth image in metres (float32); 0 where the sensor has no measurement."""
    from PIL import Image

    with Image.open(path) as im:
        d = np.asarray(im)
    if d.dtype != np.uint16:
        d = d.astype(np.uint16)
    return d.astype(np.float32) * float(scale_m_per_unit)


def as_float_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in d.items()}
