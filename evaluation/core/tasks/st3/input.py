"""ST3 input of one pair: the input package (see ``tasks/input_package.py``).

    pkg = ST3Input(place, definitions, "ood_03").package(context="time_events")
"""
from __future__ import annotations

from typing import Any, Dict

from ...dataset import Place
from ...definitions import Definitions
from ..input_package import InputPackageBuilder


class ST3Input:
    def __init__(self, place: Place, definitions: Definitions, pair: str) -> None:
        self.builder = InputPackageBuilder(place, definitions)
        self.pair = definitions.st_set.pair(place.id, pair)

    def package(self, context: str = "time_events") -> Dict[str, Any]:
        return self.builder.package(self.pair, "st3", context)
