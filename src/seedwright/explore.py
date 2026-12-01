"""Exploration: run a target many times under a strategy until it fails."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from .dpor import Explorer
from .rng import SplitMix, derive
from .strategy import (
    SCHED,
    Decisions,
    FifoStrategy,
    MutationStrategy,
    PCTStrategy,
    RandomStrategy,
    Strategy,
)
from .target import Target
from .trace import RunResult

STRATEGIES = ("random", "pct", "coverage", "dpor", "fifo")


@dataclass
class ExploreResult:
    """Outcome of an exploration."""

    strategy: str
    runs: int = 0
    steps: int = 0
    failures: list[RunResult] = field(default_factory=list)
    first_failure: int | None = None
    complete: bool = False
    redundant: int = 0
    coverage: int = 0
    seconds: float = 0.0


class EnvStrategy:
    """Faults and latencies from a seed; scheduling is left to a controller."""

    def __init__(self, seed: int) -> None:
        self._random = RandomStrategy(seed)

    def schedule(self, k: int, options: Any) -> int:
        return 0

    def pick(self, stream: str, k: int, n: int, bias: float) -> int:
        return self._random.pick(stream, k, n, bias)


_DIGITS = re.compile(r"\d+")


def coverage_of(run: RunResult) -> set[int]:
    """Features of a run: per-host state transitions and message-shape pairs."""
    texts: dict[int, str] = {}
    last: dict[str, str] = {}
    features: set[int] = set()
    for e in run.events:
        if e.kind == "send":
            texts[e.data["id"]] = _DIGITS.sub("#", e.data["text"])[:40]
            continue
        if e.kind == "recv":
            shape = "recv " + texts.get(e.data["id"], "")
        elif e.kind == "state":
            shape = "state " + repr(sorted(e.data.items()))
        elif e.kind == "step":
            continue
        else:
            shape = e.kind
        prev = last.get(e.host, "")
        last[e.host] = shape
        features.add(derive(0, e.host, prev, shape))
    return features


class _Coverage:
    """A corpus of schedules that reached something new, and its mutations."""

    def __init__(self, seed: int) -> None:
        self._rng = SplitMix(derive(seed, "corpus"))
        self._corpus: list[tuple[Decisions, dict[str, int]]] = []
        self.seen: set[int] = set()

    def strategy(self, seed: int) -> Strategy:
        rng = self._rng
        if not self._corpus or rng.unit() < 0.25:
            return RandomStrategy(seed) if rng.unit() < 0.5 else PCTStrategy(seed)
        size = len(self._corpus)
        # Prefer recent entries: the better of two uniform draws.
        parent, counts = self._corpus[max(rng.below(size), rng.below(size))]
        cut: dict[str, int] = {}
        for stream, n in sorted(counts.items()):
            if rng.unit() < (0.7 if stream == SCHED else 0.3):
                cut[stream] = rng.below(n + 1)
        return MutationStrategy(parent, seed, cut, 0.85 + 0.15 * rng.unit())

    def learn(self, run: RunResult) -> None:
        features = coverage_of(run)
        if not features <= self.seen:
            self.seen |= features
            counts = {s: max(d) + 1 for s, d in run.decisions.items() if d}
            self._corpus.append((run.decisions, counts))


def make_strategy(name: str, seed: int, depth: int = 3, horizon: int = 200) -> Strategy:
    if name == "random":
        return RandomStrategy(seed)
    if name == "pct":
        return PCTStrategy(seed, depth, horizon)
    if name == "fifo":
        return FifoStrategy()
    raise ValueError(f"unknown strategy {name!r}")


def _seeded_runs(target: Target, name: str, seed: int, depth: int) -> Iterator[tuple[RunResult, int]]:
    horizon = 200
    cover = _Coverage(seed)
    k = 0
    while True:
        run_seed = seed + k if name in ("random", "pct", "fifo") else derive(seed, "run", k)
        strategy = cover.strategy(run_seed) if name == "coverage" else make_strategy(
            name, run_seed, depth, horizon)
        run = target.run(strategy, run_seed)
        if name == "pct":
            # PCT's guarantee needs the length of a run; learn it as we go.
            horizon = max(horizon if k else 1, run.steps)
        if name == "coverage":
            cover.learn(run)
        yield run, len(cover.seen)
        k += 1


def dpor_explorer(target: Target, env_seed: int | None = None, *, reduce: bool = True,
                  sleep_sets: bool = True) -> Explorer:
    """An exhaustive search; the environment is benign unless ``env_seed`` is given."""

    def execute(controller: Explorer) -> RunResult:
        env: Strategy = FifoStrategy() if env_seed is None else EnvStrategy(env_seed)
        return target.run(env, env_seed or 0, controller)

    return Explorer(execute, reduce=reduce, sleep_sets=sleep_sets)


def explore(
    target: Target,
    strategy: str = "random",
    runs: int = 1000,
    seed: int = 0,
    *,
    stop_on_failure: bool = True,
    depth: int = 3,
    env_seeds: bool = False,
    per_env: int = 50,
    on_run: Callable[[RunResult], None] | None = None,
) -> ExploreResult:
    """Explore schedules and faults.

    With ``strategy="dpor"`` and ``env_seeds`` the search restarts with a new
    random environment whenever one is exhausted or has used ``per_env`` runs.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(STRATEGIES)}")
    result = ExploreResult(strategy)
    began = time.perf_counter()

    def record(run: RunResult) -> bool:
        result.runs += 1
        result.steps += run.steps
        if on_run is not None:
            on_run(run)
        if run.failure is not None:
            if result.first_failure is None:
                result.first_failure = result.runs
            result.failures.append(run)
            return stop_on_failure
        return False

    if strategy == "dpor":
        env = 0
        while result.runs < runs:
            explorer = dpor_explorer(target, derive(seed, "env", env) if env_seeds else None)
            stop, used = False, 0
            while result.runs < runs and (not env_seeds or used < per_env):
                found = explorer.next()
                if found is None:
                    break
                used += 1
                stop = record(found)
                if stop:
                    break
            result.redundant += explorer.redundant
            if stop or not env_seeds:
                result.complete = explorer.complete and not stop
                break
            env += 1
    else:
        for run, covered in _seeded_runs(target, strategy, seed, depth):
            result.coverage = covered
            if record(run) or result.runs >= runs:
                break
    result.seconds = time.perf_counter() - began
    return result


