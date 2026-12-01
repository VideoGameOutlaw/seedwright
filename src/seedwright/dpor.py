"""Exhaustive schedule search: brute force, and source-set DPOR with sleep sets.

The partial-order reduction follows source-DPOR (Abdulla, Aronis, Jonsson,
Sagonas, POPL 2014). After each execution the happens-before relation is rebuilt
from three kinds of edges (same strand, creation, conflicting accesses). Every
immediate race ``(i, j)`` asks for a schedule in which ``j`` comes first, unless
some strand that can start such a schedule is already planned at ``i``.

Two facts about the simulator keep this simple. A ready strand never becomes
unready, so no step disables another. And virtual time advances only when no
strand is ready, so steps in different time *epochs* never race.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .errors import RedundantExecution, SeedwrightError
from .loop import Access, Step
from .strategy import Candidate
from .trace import RunResult

EVERYTHING: Access = ("*", True)


def conflict(a: frozenset[Access], b: frozenset[Access]) -> bool:
    """Whether two steps touch the same thing and at least one writes."""
    if EVERYTHING in a or EVERYTHING in b:
        return True
    if len(b) < len(a):
        a, b = b, a
    for key, write in a:
        if (key, True) in b or (write and (key, False) in b):
            return True
    return False


@dataclass(slots=True)
class _Node:
    enabled: tuple[str, ...]
    chosen: str
    sleep: dict[str, frozenset[Access]]
    backtrack: list[str]
    done: dict[str, frozenset[Access]] = field(default_factory=dict)


class Explorer:
    """Runs a program repeatedly until every relevant schedule was executed.

    ``execute`` performs one run with this object as its controller.
    """

    def __init__(
        self, execute: Callable[[Explorer], RunResult], *, reduce: bool = True, sleep_sets: bool = True
    ) -> None:
        self._execute = execute
        self._reduce = reduce
        self._sleep_sets = sleep_sets and reduce
        self._stack: list[_Node] = []
        self._steps: list[Step] = []
        self.executions = 0
        self.redundant = 0
        self.complete = False

    # -- controller protocol ---------------------------------------------------------

    def before(self, enabled: list[Candidate]) -> int:
        i = len(self._steps)
        strands = tuple(c.strand for c in enabled)
        if i < len(self._stack):
            node = self._stack[i]
            if node.enabled != strands:
                raise SeedwrightError(
                    f"the program is not deterministic: step {i} offered {strands}, earlier {node.enabled}")
            return strands.index(node.chosen)
        sleep = self._inherited_sleep()
        for k, strand in enumerate(strands):
            if strand not in sleep:
                todo = [strand] if self._reduce else list(strands)
                self._stack.append(_Node(strands, strand, sleep, todo))
                return k
        raise RedundantExecution

    def after(self, step: Step) -> None:
        self._steps.append(step)

    def _inherited_sleep(self) -> dict[str, frozenset[Access]]:
        if not self._sleep_sets or not self._stack:
            return {}
        node, last = self._stack[-1], self._steps[-1]
        merged = {**node.sleep, **node.done}
        return {
            q: acc for q, acc in merged.items()
            if q != last.strand and q in node.enabled and not conflict(acc, last.accesses)
        }

    # -- search --------------------------------------------------------------------------

    def next(self) -> RunResult | None:
        """Perform one execution; ``None`` when the search space is exhausted."""
        while not self.complete:
            self._steps = []
            result = self._execute(self)
            self.executions += 1
            if result.leftover and self._steps and not result.redundant:
                # The run ended with work pending, so the last step is ordered
                # against everything that could have run before it.
                last = self._steps[-1]
                last.accesses = last.accesses | {EVERYTHING}
                node = self._stack[len(self._steps) - 1]
                node.backtrack += [s for s in node.enabled if s not in node.backtrack]
            for node, step in zip(self._stack, self._steps, strict=False):
                node.done[node.chosen] = step.accesses
            if self._reduce:
                self._plan_reversals()
            self.complete = not self._backtrack()
            if result.redundant:
                self.redundant += 1
                continue
            return result
        return None

    def _backtrack(self) -> bool:
        while self._stack:
            node = self._stack[-1]
            for strand in node.backtrack:
                if strand not in node.done and strand not in node.sleep:
                    node.chosen = strand
                    return True
            self._stack.pop()
        return False

    def _plan_reversals(self) -> None:
        steps = self._steps
        hb: list[int] = []  # hb[j]: bit set of earlier steps in j's epoch that precede j
        start = 0
        for j, e in enumerate(steps):
            if j and steps[j - 1].epoch != e.epoch:
                start = j
            seen = 0
            races: list[int] = []
            for i in range(j - 1, start - 1, -1):
                bit = 1 << (i - start)
                if seen & bit:
                    continue
                d = steps[i]
                if d.strand == e.strand or e.parent == i:
                    seen |= hb[i] | bit
                elif conflict(d.accesses, e.accesses):
                    races.append(i)
                    seen |= hb[i] | bit
            hb.append(seen)
            for i in races:
                self._reverse(i, j, start, hb)

    def _reverse(self, i: int, j: int, start: int, hb: list[int]) -> None:
        steps, node = self._steps, self._stack[i]
        rest = [k for k in range(i + 1, j) if not hb[k] >> (i - start) & 1] + [j]
        mask = 0
        initials: list[str] = []
        for k in rest:
            if not hb[k] & mask:
                initials.append(steps[k].strand)
            mask |= 1 << (k - start)
        if any(s in node.backtrack or s in node.sleep for s in initials):
            return
        ready = [s for s in initials if s in node.enabled]
        node.backtrack += ready[:1] or [s for s in node.enabled if s not in node.backtrack]
