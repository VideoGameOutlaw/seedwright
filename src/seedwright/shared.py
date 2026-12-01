"""Shared state whose accesses DPOR can see, and trace observations.

With ``independence="host"`` (the default) DPOR treats any two steps on one host
as dependent and needs nothing from this module. With ``"tracked"`` it relies on
accesses recorded here, by ``asyncio`` primitives and by the simulated network
and disk, so all other state shared between tasks must be a :class:`Cell`,
a :class:`SharedDict` or a :class:`Tracked` object.

Outside a simulation all of this behaves like ordinary Python.
"""

from __future__ import annotations

import asyncio
import itertools
import types
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar

if TYPE_CHECKING:
    from .sim import Simulation

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V")


class _Current:
    sim: Simulation | None = None


current = _Current()


_serial = itertools.count()


def _creation_name() -> str:
    """A name that is the same in every execution of a deterministic program."""
    sim = current.sim
    if sim is not None and sim.loop.recording:
        return sim.loop.stable_name("o")
    return f"built{next(_serial)}"


def next_serial() -> int:
    """Where a simulation starts numbering objects created while it is built."""
    return next(_serial)


def _name(obj: object, base: int) -> str:
    name = getattr(obj, "_seedwright_name", None)
    if name is None:
        # Created before tracking started: one name per class is coarse but sound.
        return f"any:{type(obj).__qualname__}"
    if isinstance(name, str) and name.startswith("built"):
        number = int(name[5:])
        return f"built{number - base}" if number > base else f"global{number}"
    return str(name)


def _touch(obj: object, part: object, write: bool) -> None:
    sim = current.sim
    if sim is not None and sim.loop.recording:
        sim.loop.touch(f"{_name(obj, sim.serial)}.{part}", write)


def observe(**state: Any) -> None:
    """Record this host's state for traces and temporal properties.

    A no-op outside a simulation, so production code may keep the calls.
    """
    sim = current.sim
    if sim is not None and sim.loop.alive():
        sim.loop.touch("observe", True)
        sim.loop.emit("state", **state)


class Cell(Generic[T]):
    """A single shared variable."""

    def __init__(self, value: T) -> None:
        self._seedwright_name = _creation_name()
        self._value = value

    def get(self) -> T:
        _touch(self, "v", False)
        return self._value

    def set(self, value: T) -> None:
        _touch(self, "v", True)
        self._value = value


class SharedDict(Generic[K, V]):
    """A dictionary tracked per key; iteration and length conflict with all writes."""

    def __init__(self) -> None:
        self._seedwright_name = _creation_name()
        self._data: dict[K, V] = {}

    def __getitem__(self, key: K) -> V:
        _touch(self, repr(key), False)
        return self._data[key]

    def get(self, key: K, default: V | None = None) -> V | None:
        _touch(self, repr(key), False)
        return self._data.get(key, default)

    def __setitem__(self, key: K, value: V) -> None:
        _touch(self, repr(key), True)
        if key not in self._data:
            _touch(self, "len", True)
        self._data[key] = value

    def __delitem__(self, key: K) -> None:
        _touch(self, repr(key), True)
        _touch(self, "len", True)
        del self._data[key]

    def __contains__(self, key: K) -> bool:
        _touch(self, repr(key), False)
        return key in self._data

    def __len__(self) -> int:
        _touch(self, "len", False)
        return len(self._data)

    def __iter__(self) -> Iterator[K]:
        _touch(self, "len", False)
        return iter(list(self._data))

    def snapshot(self) -> dict[K, V]:
        _touch(self, "len", False)
        for key in self._data:
            _touch(self, repr(key), False)
        return dict(self._data)


class Tracked:
    """Base class whose attribute reads and writes are recorded.

    Mutable attribute values (lists, dicts) must be replaced, not mutated.
    """

    def __new__(cls, *args: Any, **kw: Any) -> Self:
        obj = super().__new__(cls)
        object.__setattr__(obj, "_seedwright_name", _creation_name())
        return obj

    def __getattribute__(self, name: str) -> Any:
        value = object.__getattribute__(self, name)
        if not name.startswith(("__", "_seedwright")) and not callable(value):
            _touch(self, name, False)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        _touch(self, name, True)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        _touch(self, name, True)
        object.__delattr__(self, name)


@types.coroutine
def _touching(obj: object, coro: Any) -> Any:
    """Drive ``coro`` and record an access to ``obj`` in every step it runs in."""
    _touch(obj, "*", True)
    send: Any = None
    error: BaseException | None = None
    while True:
        try:
            yielded = coro.send(send) if error is None else coro.throw(error)
        except StopIteration as stop:
            return stop.value
        send, error = None, None
        try:
            send = yield yielded
        except GeneratorExit:
            coro.close()
            raise
        except BaseException as exc:
            error = exc
        _touch(obj, "*", True)


_ASYNC = {"acquire", "wait", "put", "get", "join"}
_PRIMITIVES: dict[Any, tuple[str, ...]] = {
    asyncio.Lock: ("acquire", "release", "locked"),
    asyncio.Event: ("wait", "set", "clear", "is_set"),
    asyncio.Condition: ("wait", "notify"),
    asyncio.Semaphore: ("acquire", "release", "locked"),
    asyncio.BoundedSemaphore: ("release",),
    asyncio.Queue: ("put", "get", "put_nowait", "get_nowait", "qsize", "empty", "full", "task_done", "join"),
}


def _wrap(original: Any, is_async: bool) -> Any:
    if is_async:

        async def async_method(self: Any, *args: Any, **kw: Any) -> Any:
            return await _touching(self, original(self, *args, **kw))

        return async_method

    def method(self: Any, *args: Any, **kw: Any) -> Any:
        _touch(self, "*", True)
        return original(self, *args, **kw)

    return method


def _wrap_init(original: Any) -> Any:
    def init(self: Any, *args: Any, **kw: Any) -> None:
        self._seedwright_name = _creation_name()
        original(self, *args, **kw)

    return init


def instrument_asyncio() -> list[tuple[Any, str, Any]]:
    """Record accesses made through asyncio's primitives; returns the originals."""
    saved = []
    for cls, methods in _PRIMITIVES.items():
        if "__init__" in cls.__dict__:
            saved.append((cls, "__init__", cls.__dict__["__init__"]))
            setattr(cls, "__init__", _wrap_init(cls.__dict__["__init__"]))
        for name in methods:
            original = cls.__dict__.get(name)
            if original is not None:
                saved.append((cls, name, original))
                setattr(cls, name, _wrap(original, name in _ASYNC))
    return saved


def restore_asyncio(saved: list[tuple[Any, str, Any]]) -> None:
    for cls, name, original in saved:
        setattr(cls, name, original)
