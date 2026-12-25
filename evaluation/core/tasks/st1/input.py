"""ST1 input of one pair: the input package (see ``tasks/input_package.py``) and the measurements of session c
(as in CT1).

    pkg = ST1Input(place, definitions, "ood_03").package(context="time_events")
"""
from __future__ import annotations

from typing import Any, Dict

from ...dataset import Place
from ...definitions import Definitions
from ..input_package import InputPackageBuilder
from ..ct1.input import SessionInput


class ST1Input:
    def __init__(self, place: Place, definitions: Definitions, pair: str) -> None:
        self.builder = InputPackageBuilder(place, definitions)
        self.pair = definitions.st_set.pair(place.id, pair)
        self.c = SessionInput(place, definitions, self.pair.c)

    def package(self, context: str = "time_events") -> Dict[str, Any]:
        return self.builder.package(self.pair, "st1", context)
