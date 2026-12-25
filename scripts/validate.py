"""Check the output files of a result.

    python scripts/validate.py configs/ct1.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for the evaluation package

from evaluation.config import EvaluationConfig  # noqa: E402
from evaluation.core.definitions import Definitions  # noqa: E402
from evaluation.core.tasks.validation import validate_outputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Check the output files of a result.")
    ap.add_argument("config", help="evaluation config (YAML)")
    a = ap.parse_args()
    problems = validate_outputs(EvaluationConfig.load(Path(a.config)), Definitions())
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
