"""Linearizability: Wing-Gong-Lowe search with P-compositionality.

The search keeps the history as a doubly linked list of call and return
entries. It tries to linearise the calls before the first return, depth first,
and remembers every pair (set of linearised operations, model state) it has
visited, so no configuration is explored twice (Lowe, 2017). A model may split
a history into independent parts, for example one per key (Horn and Kroening's
P-compositionality), which turns one exponential problem into many small ones.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .history import Operation

State = Hashable


class Model(Protocol):
    """A sequential specification."""

    name: str

    def init(self) -> State: ...

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        """Apply ``op``. If ``op.ret`` is ``None`` its result is unknown."""
        ...

    def key(self, op: Operation) -> Hashable:
        """Operations with different keys are checked independently."""
        ...


def freeze(value: Any) -> Any:
    """A hashable form of a JSON value; keeps ``1``, ``True`` and equal-looking lists apart."""
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if isinstance(value, dict):
        return (dict, *sorted((str(k), freeze(v)) for k, v in value.items()))
    if isinstance(value, bool):
        return (bool, value)
    return value


@dataclass
class LinearResult:
    """The verdict; ``valid`` is ``None`` when the budget ran out."""

    valid: bool | None
    configurations: int
    parts: int
    key: Hashable = None
    linearized: list[Operation] = field(default_factory=list)
    stuck: Operation | None = None

    def explain(self) -> str:
        if self.valid:
            return f"linearizable ({self.parts} part(s), {self.configurations} configurations)"
        if self.valid is None:
            return f"undecided after {self.configurations} configurations"
        where = f" for key {self.key!r}" if self.key is not None else ""
        order = "; ".join(describe(op) for op in self.linearized[-6:])
        stuck = describe(self.stuck) if self.stuck else "?"
        return f"not linearizable{where}: no place for [{stuck}] after the longest order found [{order}]"


def describe(op: Operation) -> str:
    result = f"-> {op.result!r}" if op.ret is not None else "-> ?"
    return f"{op.process}: {op.f}({op.value!r}) {result}"


class _Entry:
    __slots__ = ("index", "match", "next", "op", "prev", "time")

    def __init__(self, op: Operation, index: int, time: int) -> None:
        self.op = op
        self.index = index
        self.time = time
        self.match: _Entry | None = None  # the return entry of a call
        self.prev: _Entry = self
        self.next: _Entry | None = None


def _build(ops: list[Operation]) -> _Entry:
    entries: list[_Entry] = []
    for i, op in enumerate(ops):
        call = _Entry(op, i, op.call)
        entries.append(call)
        if op.ret is not None:
            call.match = _Entry(op, i, op.ret)
            entries.append(call.match)
    entries.sort(key=lambda e: e.time)
    head = _Entry(ops[0], -1, -1)
    last = head
    for e in entries:
        last.next, e.prev = e, last
        last = e
    return head


def _lift(call: _Entry) -> None:
    for e in (call, call.match):
        if e is not None:
            e.prev.next = e.next
            if e.next is not None:
                e.next.prev = e.prev


def _unlift(call: _Entry) -> None:
    for e in (call.match, call):
        if e is not None:
            e.prev.next = e
            if e.next is not None:
                e.next.prev = e


def check_part(model: Model, ops: list[Operation], budget: int = 5_000_000) -> LinearResult:
    """Check operations that must be explained together."""
    if not ops:
        return LinearResult(True, 0, 1)
    head = _build(ops)
    is_return = {id(e.match) for e in _walk(head) if e.match is not None}
    remaining = sum(1 for op in ops if op.ret is not None)
    state = model.init()
    done = 0
    visited: set[tuple[int, State]] = set()
    stack: list[tuple[_Entry, State]] = []
    best: list[Operation] = []
    stuck: Operation | None = None
    entry = head.next
    while remaining:
        # The list ends only after the return of every completed operation.
        assert entry is not None
        if id(entry) not in is_return:
            ok, new_state = model.step(state, entry.op)
            if ok:
                config = (done | 1 << entry.index, new_state)
                if config not in visited:
                    if len(visited) >= budget:
                        return LinearResult(None, len(visited), 1)
                    visited.add(config)
                    stack.append((entry, state))
                    state, done = new_state, config[0]
                    remaining -= entry.match is not None
                    _lift(entry)
                    entry = head.next
                    continue
            entry = entry.next
            continue
        if stuck is None or len(stack) > len(best):
            best = [e.op for e, _ in stack]
            stuck = entry.op
        if not stack:
            return LinearResult(False, len(visited), 1, None, best, stuck)
        call, state = stack.pop()
        done &= ~(1 << call.index)
        remaining += call.match is not None
        _unlift(call)
        entry = call.next
    return LinearResult(True, len(visited), 1)


def _walk(head: _Entry) -> Iterable[_Entry]:
    e = head.next
    while e is not None:
        yield e
        e = e.next


def check_linearizable(model: Model, ops: Iterable[Operation], budget: int = 5_000_000) -> LinearResult:
    """Check a whole history, part by part."""
    parts: dict[Hashable, list[Operation]] = {}
    for op in ops:
        if op.failed:
            continue
        parts.setdefault(model.key(op), []).append(op)
    total, undecided = 0, False
    for key in sorted(parts, key=repr):
        result = check_part(model, parts[key], budget)
        total += result.configurations
        if result.valid is False:
            result.key, result.parts, result.configurations = key, len(parts), total
            return result
        undecided = undecided or result.valid is None
    return LinearResult(None if undecided else True, total, len(parts))
