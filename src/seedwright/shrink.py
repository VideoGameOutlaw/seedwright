"""Shrinking: find a smaller set of decisions that still causes the failure."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .strategy import ReplayStrategy, count_decisions, flatten, unflatten
from .target import Target
from .trace import RunResult

Item = tuple[str, int, int]


@dataclass
class ShrinkResult:
    """The smallest failing run found and what it cost."""

    run: RunResult
    original: int
    attempts: int
    minimal: bool

    @property
    def decisions(self) -> int:
        return count_decisions(self.run.decisions)


def shrink(target: Target, failing: RunResult, max_runs: int = 2000) -> ShrinkResult:
    """Minimise ``failing`` while keeping the same failure kind.

    Four passes repeat until none helps: drop whole streams, delta-debug the
    remaining decisions, lower their values, and drop single decisions. The
    result is *1-minimal* when the budget sufficed: removing any one decision
    no longer reproduces the failure.
    """
    if failing.failure is None:
        raise ValueError("only a failing run can be shrunk")
    kind = failing.failure.kind
    attempts = 0

    def attempt(items: list[Item]) -> RunResult | None:
        nonlocal attempts
        if attempts >= max_runs:
            return None
        attempts += 1
        run = target.run(ReplayStrategy(unflatten(items)), failing.seed)
        return run if run.failure is not None and run.failure.kind == kind else None

    best = attempt(flatten(failing.decisions))
    if best is None:
        raise ValueError("the failure does not reproduce; the program is not deterministic")
    improved = True
    while improved and attempts < max_runs:
        before = _size(best)
        for step in (_drop_streams, _ddmin, _lower_values):
            best = step(best, attempt)
        improved = _size(best) < before
    minimal = not improved and attempts < max_runs
    return ShrinkResult(best, count_decisions(failing.decisions), attempts, minimal)


Attempt = Callable[[list[Item]], RunResult | None]


def _size(run: RunResult) -> tuple[int, int]:
    items = flatten(run.decisions)
    return len(items), sum(v for _, _, v in items)


def _smaller(new: RunResult, old: RunResult) -> bool:
    return _size(new) < _size(old)


def _drop_streams(best: RunResult, attempt: Attempt) -> RunResult:
    for stream in sorted(best.decisions, key=lambda s: -len(best.decisions[s])):
        items = [it for it in flatten(best.decisions) if it[0] != stream]
        run = attempt(items)
        if run is not None and _smaller(run, best):
            best = run
    return best


def _ddmin(best: RunResult, attempt: Attempt) -> RunResult:
    """Remove ever smaller chunks, ending with single decisions."""
    size = max(1, len(flatten(best.decisions)) // 2)
    while True:
        start = 0
        removed = False
        while True:
            items = flatten(best.decisions)
            if start >= len(items):
                break
            run = attempt(items[:start] + items[start + size :])
            if run is not None and _smaller(run, best):
                best, removed = run, True
            else:
                start += size
        if size == 1 and not removed:
            return best
        if size > 1:
            size //= 2


def _lower_values(best: RunResult, attempt: Attempt) -> RunResult:
    i = 0
    while i < len(flatten(best.decisions)):
        items = flatten(best.decisions)
        stream, k, v = items[i]
        for lower in sorted({1, v // 2, v - 1}):
            if 1 <= lower < v:
                run = attempt([*items[:i], (stream, k, lower), *items[i + 1 :]])
                if run is not None and _smaller(run, best):
                    best = run
                    break
        else:
            i += 1
    return best
