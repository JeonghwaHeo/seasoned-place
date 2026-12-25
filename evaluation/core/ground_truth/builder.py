"""Building the scoring ground truth of every session and pair of the evaluation sets (``scripts/build.py``).

Three stages: ``sessions`` (observed surface, observable instances and ground-truth trajectory of each session; GPU),
``pairs`` (change ground truth of each CT and ST pair; GPU) and ``answers`` (ST2 and ST3 answers; CPU). With several
GPUs, one worker per GPU takes sessions from a shared queue, then the pairs of each place are split between the
workers. Items already in the output folder are skipped, so an interrupted build continues where it stopped.
"""
from __future__ import annotations

import datetime as dt
import multiprocessing as mp
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ... import __version__
from ..dataset import Place
from ..definitions import Definitions
from ..fileio import write_json
from .change_truth import evidence_jobs, pair_truth, run_evidence
from .observed_surface import build_session
from .store import GroundTruthStore

STAGES = ("sessions", "pairs", "answers")
PairJob = Tuple[str, str, str, str]              # (set, pair, p, c) with set "ct" or "st"


class GroundTruthBuilder:
    def __init__(self, places: Dict[str, Place], definitions: Definitions, store: GroundTruthStore,
                 devices: Sequence[str] = ("cuda:0",), log: Callable[[str], None] = print) -> None:
        self.places = places
        self.definitions = definitions
        self.store = store
        self.devices = list(devices)
        self.log = log
        self.th = definitions.thresholds.gt

    # ---------------------------------------------------------------- what is needed
    def sessions(self, place: str) -> List[str]:
        out = [s.session for s in self.definitions.ct_set.sessions.get(place, [])]
        for p in self.definitions.st_set.pairs.get(place, []):
            out += [p.p, p.c]
        order = self.places[place].order
        return sorted(set(out), key=order.get)

    def pairs(self, place: str) -> List[PairJob]:
        out = [("ct", p.pair, p.p, p.c) for p in self.definitions.ct_set.pairs.get(place, [])]
        out += [("st", p.pair, p.p, p.c) for p in self.definitions.st_set.pairs.get(place, [])]
        return out

    # ---------------------------------------------------------------- units of work
    def build_one_session(self, place: str, session: str, device: str) -> None:
        res = build_session(self.places[place], session, self.th, device, self.log)
        self.store.write_session(place, session, res)

    def build_pair_group(self, place: str, jobs: Sequence[PairJob], device: str) -> None:
        """Change ground truth of a group of pairs of one place (their place evidence is computed together)."""
        pl = self.places[place]
        evidence = run_evidence(pl, [j for _, _, p, c in jobs for j in evidence_jobs(pl, p, c)], self.th, device,
                                self.log)
        for kind, pair, p, c in jobs:
            rows = pair_truth(pl, p, c, self.store.instances(place, p), self.store.instances(place, c), evidence)
            write_json(self.store.pair_path(place, kind, pair),
                       {"place": place, "pair": pair, "set": kind, "p": p, "c": c, "rows": rows})
        self.log(f"[{place}] change ground truth of {len(jobs)} pairs")

    # ---------------------------------------------------------------- stages
    def build_sessions(self) -> None:
        todo = [(pl, s) for pl in self.places for s in self.sessions(pl) if not self.store.has_session(pl, s)]
        if len(self.devices) == 1:
            for pl, s in todo:
                self.build_one_session(pl, s, self.devices[0])
        else:
            self._parallel(_session_task, todo)

    def build_pairs(self) -> None:
        groups = []
        for pl in self.places:
            todo = [j for j in self.pairs(pl) if not self.store.pair_path(pl, j[0], j[1]).is_file()]
            n = min(len(self.devices), len(todo))
            groups += [(pl, todo[i::n]) for i in range(n)]
        if len(self.devices) == 1:
            for pl, jobs in groups:
                self.build_pair_group(pl, jobs, self.devices[0])
        else:
            self._parallel(_pair_task, groups)

    def build_answers(self) -> None:
        from ..tasks.input_package import InputPackageBuilder
        from .event_truth import event_answer
        from .receptacle_truth import receptacle_answer

        for pl, place in self.places.items():
            ipb = InputPackageBuilder(place, self.definitions)
            pairs = self.definitions.st_set.pairs.get(pl, [])
            for pr in pairs:
                write_json(self.store.answer_path(pl, "st2", pr.pair), receptacle_answer(ipb, pr))
                write_json(self.store.answer_path(pl, "st3", pr.pair), event_answer(ipb, pr))
            self.log(f"[{pl}] ST2 / ST3 ground truth of {len(pairs)} pairs")

    def write_manifest(self) -> None:
        write_json(self.store.root / "manifest.json", {
            "version": __version__, "built": dt.datetime.now().isoformat(timespec="seconds"),
            "definitions_digest": self.definitions.digest(), "definitions_changes": self.definitions.changes(),
            "places": {pl: {"dataset": str(p.root), "sessions": len(self.sessions(pl)), "pairs": len(self.pairs(pl))}
                       for pl, p in self.places.items()}})

    def run(self, stages: Sequence[str] = STAGES) -> None:
        t0 = time.time()
        if "sessions" in stages:
            self.build_sessions()
        if "pairs" in stages:
            self.build_pairs()
        if "answers" in stages:
            self.build_answers()
        self.write_manifest()
        self.log(f"build finished in {time.time() - t0:.0f} s")

    # ---------------------------------------------------------------- one worker per GPU
    def _parallel(self, task, items: List) -> None:
        if not items:
            return
        ctx = mp.get_context("spawn")
        devices = ctx.Queue()
        for d in self.devices:
            devices.put(d)
        args = ({k: str(p.root) for k, p in self.places.items()}, str(self.definitions.root), str(self.store.root),
                devices)
        with ctx.Pool(len(self.devices), initializer=_init_worker, initargs=args) as pool:
            for _ in pool.imap_unordered(task, items, chunksize=1):
                pass


_WORKER: Optional[Tuple[GroundTruthBuilder, str]] = None


def _init_worker(place_roots: Dict[str, str], definitions_root: str, store_root: str, devices) -> None:
    global _WORKER
    device = devices.get()
    places = {k: Place(Path(v)) for k, v in place_roots.items()}
    builder = GroundTruthBuilder(places, Definitions(Path(definitions_root)), GroundTruthStore(Path(store_root)),
                                 [device], lambda m: print(m, flush=True))
    _WORKER = (builder, device)


def _session_task(item: Tuple[str, str]) -> None:
    builder, device = _WORKER
    builder.build_one_session(item[0], item[1], device)


def _pair_task(item: Tuple[str, List[PairJob]]) -> None:
    builder, device = _WORKER
    builder.build_pair_group(item[0], item[1], device)
