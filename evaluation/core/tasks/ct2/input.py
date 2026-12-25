"""CT2 input of one pair: the two sessions (as in CT1) or the maps a method built for them (CT1 outputs)."""
from __future__ import annotations

from ...dataset import Place
from ...definitions import Definitions
from ..ct1.input import SessionInput


class CT2Input:
    def __init__(self, place: Place, definitions: Definitions, pair: str) -> None:
        self.pair = definitions.ct_set.pair(place.id, pair)
        self.p = SessionInput(place, definitions, self.pair.p)
        self.c = SessionInput(place, definitions, self.pair.c)
