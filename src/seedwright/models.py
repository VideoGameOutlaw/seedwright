"""Sequential specifications for the linearizability checker.

``value`` is the operation's argument and ``result`` its answer. Operations with
an unknown outcome (``op.ret is None``) may always take effect; their result is
ignored.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

from .history import Operation
from .linear import Model, State, freeze


def _pair(op: Operation) -> tuple[Hashable, Any]:
    value = op.value
    if not isinstance(value, (list, tuple)) or len(value) < 1:
        raise ValueError(f"{op.f}: value must be a list [key, ...], got {value!r}")
    return freeze(value[0]), value[1] if len(value) > 1 else None


def _unknown(model: Model, op: Operation) -> ValueError:
    return ValueError(f"model {model.name!r} has no operation {op.f!r}")


class Register:
    """read -> v, write v, cas [old, new] -> bool (``False`` means not swapped)."""

    name = "register"

    def init(self) -> State:
        return None

    def key(self, op: Operation) -> Hashable:
        return None

    def apply(self, state: State, f: str, arg: Any, op: Operation) -> tuple[bool, State]:
        known = op.ret is not None
        if f == "read":
            return not known or freeze(op.result) == state, state
        if f == "write":
            return True, freeze(arg)
        if f == "cas":
            if not isinstance(arg, (list, tuple)) or len(arg) != 2:
                raise ValueError("cas needs [old, new]")
            swap = freeze(arg[0]) == state
            if known and bool(op.result) != swap:
                return False, state
            return True, freeze(arg[1]) if swap else state
        raise _unknown(self, op)

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        return self.apply(state, op.f, op.value, op)


class KV(Register):
    """Keyed register: get [k] -> v, put [k, v], delete [k], cas [k, [old, new]] -> bool."""

    name = "kv"

    def key(self, op: Operation) -> Hashable:
        return _pair(op)[0]

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        arg = _pair(op)[1]
        table = {"get": "read", "put": "write", "cas": "cas"}
        if op.f == "delete":
            return True, None
        if op.f not in table:
            raise _unknown(self, op)
        return self.apply(state, table[op.f], arg, op)


class Counter:
    """add n, read -> total."""

    name = "counter"

    def init(self) -> State:
        return 0

    def key(self, op: Operation) -> Hashable:
        return None

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        assert isinstance(state, int)
        if op.f == "add":
            return True, state + int(op.value)
        if op.f == "read":
            return op.ret is None or op.result == state, state
        raise _unknown(self, op)


class SetModel:
    """add x, remove x, contains x -> bool; every element is independent."""

    name = "set"

    def init(self) -> State:
        return False

    def key(self, op: Operation) -> Hashable:
        return freeze(op.value)  # type: ignore[no-any-return]

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        if op.f == "add":
            return True, True
        if op.f == "remove":
            return True, False
        if op.f == "contains":
            return op.ret is None or op.result is state, state
        raise _unknown(self, op)


class Queue:
    """enqueue v, dequeue -> v (``None`` when empty)."""

    name = "queue"

    def init(self) -> State:
        return ()

    def key(self, op: Operation) -> Hashable:
        return None

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        assert isinstance(state, tuple)
        if op.f == "enqueue":
            return True, (*state, freeze(op.value))
        if op.f == "dequeue":
            head = state[0] if state else None
            if op.ret is not None and freeze(op.result) != head:
                return False, state
            return True, state[1:]
        raise _unknown(self, op)


class Mutex:
    """acquire / release by process; several locks with value [name]."""

    name = "mutex"

    def init(self) -> State:
        return None

    def key(self, op: Operation) -> Hashable:
        return freeze(op.value)  # type: ignore[no-any-return]

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        if op.f == "acquire":
            return state is None, op.process
        if op.f == "release":
            return state == op.process, None
        raise _unknown(self, op)


class Fenced:
    """acquire -> token. Every granted token must exceed all earlier ones."""

    name = "fenced"

    def init(self) -> State:
        return -1

    def key(self, op: Operation) -> Hashable:
        return freeze(op.value)  # type: ignore[no-any-return]

    def step(self, state: State, op: Operation) -> tuple[bool, State]:
        assert isinstance(state, int)
        if op.f != "acquire":
            raise _unknown(self, op)
        if op.ret is None:
            return True, state
        return op.result > state, op.result


MODELS: dict[str, Model] = {
    m.name: m for m in (Register(), KV(), Counter(), SetModel(), Queue(), Mutex(), Fenced())
}
