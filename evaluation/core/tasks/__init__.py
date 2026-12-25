"""The five benchmark tasks: inputs, output formats and evaluation."""
from importlib import import_module

TASKS = ("ct1", "ct2", "st1", "st2", "st3")


def evaluator(task: str):
    """``evaluate(context, output_folder) -> {"groups": ..., "units": ...}`` of a task."""
    return import_module(f"{__name__}.{task}.evaluation").evaluate
