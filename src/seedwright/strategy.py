"""Decisions and the strategies that make them.

Every nondeterministic choice in a run is a *decision*: an integer in
``[0, n)`` drawn from a named stream. Zero is always the most benign option
(first-come-first-served scheduling, lowest latency, no fault). A run is fully
described by its non-zero decisions, which is what makes replay and shrinking
simple: a trace is a sparse map ``stream -> {index: value}``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple, Protocol

from .rng import SplitMix, derive

Decisions = dict[str, dict[int, int]]
SCHED = "sched"


class Candidate(NamedTuple):
    """One strand that could run next."""

    strand: str
    host: str
    seq: int


class Strategy(Protocol):
    """Supplies values for decisions during one run."""

    def schedule(self, k: int, options: Sequence[Candidate]) -> int: ...

    def pick(self, stream: str, k: int, n: int, bias: float) -> int: ...


class RandomStrategy:
    """Uniform choice among ready strands; faults drawn with their own bias."""

    def __init__(self, seed: int) -> None:
        self._seed = seed
        self._streams: dict[str, SplitMix] = {}

    def _rng(self, stream: str) -> SplitMix:
        rng = self._streams.get(stream)
        if rng is None:
            rng = self._streams[stream] = SplitMix(derive(self._seed, stream))
        return rng

    def schedule(self, k: int, options: Sequence[Candidate]) -> int:
        return self._rng(SCHED).below(len(options))

    def pick(self, stream: str, k: int, n: int, bias: float) -> int:
        rng = self._rng(stream)
        if rng.unit() >= bias:
            return 0
        return 1 + rng.below(n - 1)


class FifoStrategy:
    """First-come-first-served, no faults: the behaviour closest to plain asyncio."""

    def schedule(self, k: int, options: Sequence[Candidate]) -> int:
        return 0

    def pick(self, stream: str, k: int, n: int, bias: float) -> int:
        return 0


class PCTStrategy(RandomStrategy):
    """Probabilistic concurrency testing (Burckhardt et al., ASPLOS 2010).

    Strands get random distinct priorities, the highest-priority ready strand
    always runs, and at ``depth - 1`` random steps the running strand's priority
    drops below all others. Network and fault decisions stay random.
    """

    def __init__(self, seed: int, depth: int = 3, horizon: int = 200) -> None:
        super().__init__(seed)
        if depth < 1 or horizon < 1:
            raise ValueError("PCT needs depth >= 1 and horizon >= 1")
        rng = SplitMix(derive(seed, "pct"))
        self._prio_rng = rng
        self._prio: dict[str, int] = {}
        points = sorted(rng.below(horizon) for _ in range(depth - 1))
        self._change = {step: i for i, step in enumerate(points)}
        self._low = 0

    def schedule(self, k: int, options: Sequence[Candidate]) -> int:
        for c in options:
            if c.strand not in self._prio:
                # 32 random bits above all the "lowered" priorities; ties are
                # broken by arrival order.
                self._prio[c.strand] = 1 + self._prio_rng.below(1 << 32)
        best = max(range(len(options)), key=lambda i: (self._prio[options[i].strand], -i))
        if k in self._change:
            self._low -= 1
            self._prio[options[best].strand] = self._low
            best = max(range(len(options)), key=lambda i: (self._prio[options[i].strand], -i))
        return best


class ReplayStrategy:
    """Replays recorded decisions; anything unrecorded or out of range is zero."""

    def __init__(self, decisions: Mapping[str, Mapping[int, int]]) -> None:
        self._decisions = decisions

    def schedule(self, k: int, options: Sequence[Candidate]) -> int:
        return self.pick(SCHED, k, len(options), 0.0)

    def pick(self, stream: str, k: int, n: int, bias: float) -> int:
        v = self._decisions.get(stream, {}).get(k, 0)
        return v if 0 <= v < n else 0


class MutationStrategy:
    """Replays a parent run up to edits, then continues with fresh random choices.

    ``keep`` is the probability that a decision is taken from the parent. Streams
    are treated independently: after ``cut[stream]`` every choice is fresh.
    """

    def __init__(self, parent: Decisions, seed: int, cut: Mapping[str, int], keep: float) -> None:
        self._parent = ReplayStrategy(parent)
        self._fresh = RandomStrategy(derive(seed, "mutate"))
        self._coin = SplitMix(derive(seed, "coin"))
        self._cut = cut
        self._keep = keep

    def _from_parent(self, stream: str, k: int) -> bool:
        return k < self._cut.get(stream, 1 << 60) and self._coin.unit() < self._keep

    def schedule(self, k: int, options: Sequence[Candidate]) -> int:
        fresh = self._fresh.schedule(k, options)
        if self._from_parent(SCHED, k):
            return self._parent.schedule(k, options)
        return fresh

    def pick(self, stream: str, k: int, n: int, bias: float) -> int:
        fresh = self._fresh.pick(stream, k, n, bias)
        if self._from_parent(stream, k):
            return self._parent.pick(stream, k, n, bias)
        return fresh


class Decider:
    """Numbers the decisions of one run and records the non-zero ones."""

    def __init__(self, strategy: Strategy) -> None:
        self.strategy = strategy
        self.recorded: Decisions = {}
        self.counts: dict[str, int] = {}

    def _note(self, stream: str, k: int, v: int, n: int) -> int:
        if not 0 <= v < n:
            raise ValueError(f"strategy chose {v} of {n} in stream {stream!r}")
        if v:
            self.recorded.setdefault(stream, {})[k] = v
        return v

    def choose(self, stream: str, n: int, bias: float) -> int:
        """Pick a value in ``[0, n)``; non-zero with probability about ``bias``."""
        if n <= 1:
            return 0
        k = self.counts.get(stream, 0)
        self.counts[stream] = k + 1
        return self._note(stream, k, self.strategy.pick(stream, k, n, bias), n)

    def schedule(self, options: Sequence[Candidate]) -> int:
        k = self.counts.get(SCHED, 0)
        self.counts[SCHED] = k + 1
        return self._note(SCHED, k, self.strategy.schedule(k, options), len(options))

    def choose_index(self, index: int, n: int) -> None:
        """Record a scheduling choice that a controller already made."""
        k = self.counts.get(SCHED, 0)
        self.counts[SCHED] = k + 1
        self._note(SCHED, k, index, n)


def decisions_to_json(decisions: Decisions) -> dict[str, list[list[int]]]:
    return {s: [[k, v] for k, v in sorted(d.items())] for s, d in sorted(decisions.items()) if d}


def decisions_from_json(raw: object) -> Decisions:
    if not isinstance(raw, dict):
        raise ValueError("decisions must be a JSON object")
    out: Decisions = {}
    for stream, pairs in raw.items():
        if not isinstance(pairs, list):
            raise ValueError(f"decisions for stream {stream!r} must be a list")
        table: dict[int, int] = {}
        for pair in pairs:
            ok = isinstance(pair, list) and len(pair) == 2 and all(type(x) is int and x >= 0 for x in pair)
            if not ok:
                raise ValueError(f"bad decision entry {pair!r} in stream {stream!r}")
            table[pair[0]] = pair[1]
        out[str(stream)] = table
    return out


def count_decisions(decisions: Decisions) -> int:
    return sum(len(d) for d in decisions.values())


def flatten(decisions: Decisions) -> list[tuple[str, int, int]]:
    return [(s, k, v) for s, d in sorted(decisions.items()) for k, v in sorted(d.items())]


def unflatten(items: Iterable[tuple[str, int, int]]) -> Decisions:
    out: Decisions = {}
    for s, k, v in items:
        out.setdefault(s, {})[k] = v
    return out
