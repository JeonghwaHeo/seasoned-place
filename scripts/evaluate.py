"""Evaluate a result and write its score file (and ``<score>.units.jsonl`` with per-session / per-pair values).

    python scripts/evaluate.py configs/ct1.yaml
    python scripts/evaluate.py configs/ct1.yaml --result results/scores/ct1_test.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for the evaluation package

from evaluation.config import EvaluationConfig  # noqa: E402
from evaluation.core.definitions import Definitions  # noqa: E402
from evaluation.core.tasks.validation import validate_outputs  # noqa: E402
from evaluation.results import run_evaluation  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Evaluate a result and write its score file.")
    ap.add_argument("config", help="evaluation config (YAML)")
    ap.add_argument("--result", default=None, help="score file to write instead of the one in the config")
    ap.add_argument("--skip-validation", action="store_true", help="do not check the output files first")
    a = ap.parse_args()
    cfg = EvaluationConfig.load(Path(a.config), result=a.result)
    definitions = Definitions()
    if not a.skip_validation:
        problems = validate_outputs(cfg, definitions)
        if problems:
            print(f"validation: {len(problems)} problem(s), e.g. {problems[0]} (missing outputs are evaluated as "
                  "failed runs)")
    score = run_evaluation(cfg, definitions)
    print(json.dumps({g: {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
                      for g, m in score["groups"].items()}, indent=1))
    if score["definitions"]["modified"]:
        print("NOTE: the definition files differ from the released ones (definitions.modified in the score file)")
    print(f"score file: {cfg.result}")


if __name__ == "__main__":
    main()
