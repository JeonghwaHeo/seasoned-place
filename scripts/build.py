"""Build the scoring ground truth from the dataset (NVIDIA GPU).

    python scripts/build.py
    python scripts/build.py --dataset office=data/seasoned_place/office \
        conference_room=data/seasoned_place/conference_room --out data/ground_truth --device 2,3
    python scripts/build.py --stages answers
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for the evaluation package

from evaluation.config import PLACES  # noqa: E402
from evaluation.core.dataset import Place  # noqa: E402
from evaluation.core.definitions import Definitions  # noqa: E402
from evaluation.core.ground_truth.builder import STAGES, GroundTruthBuilder  # noqa: E402
from evaluation.core.ground_truth.store import GroundTruthStore  # noqa: E402


def parse_places(items):
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--dataset expects place=folder, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def parse_devices(text):
    if not re.fullmatch(r"\d+(,\d+)*", text):
        raise SystemExit(f"--device expects GPU indices separated by commas (e.g. 0 or 2,3), got {text!r}")
    ids = text.split(",")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"--device lists a GPU twice: {text!r}")
    return [f"cuda:{i}" for i in ids]


def parse_stages(text):
    stages = [s for s in text.split(",") if s]
    unknown = [s for s in stages if s not in STAGES]
    if unknown or not stages:
        raise SystemExit(f"--stages expects a comma-separated subset of {','.join(STAGES)}, got {text!r}")
    return stages


def main():
    ap = argparse.ArgumentParser(description="Build the scoring ground truth from the dataset (NVIDIA GPU).")
    ap.add_argument("--dataset", nargs="+", default=[f"{p}=data/seasoned_place/{p}" for p in PLACES],
                    help="place=folder for each place (default: data/seasoned_place/<place>)")
    ap.add_argument("--out", default="data/ground_truth",
                    help="ground-truth folder to write (default: data/ground_truth)")
    ap.add_argument("--device", default="0",
                    help="GPU indices separated by commas, as numbered by nvidia-smi (default: 0); several GPUs run "
                         "in parallel")
    ap.add_argument("--stages", default=",".join(STAGES),
                    help=f"comma-separated subset of {','.join(STAGES)} (default: all)")
    a = ap.parse_args()
    places = {k: Place(Path(v)) for k, v in parse_places(a.dataset).items()}
    builder = GroundTruthBuilder(places, Definitions(), GroundTruthStore(Path(a.out)), parse_devices(a.device),
                                 lambda m: print(m, flush=True))
    builder.run(parse_stages(a.stages))


if __name__ == "__main__":
    main()
