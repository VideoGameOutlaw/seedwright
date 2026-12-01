"""Detects real time, randomness, threads, sockets, processes and file access.

Three layers, because each has holes the others cover:

* module attributes (``time.time``, ``random.random``, ``os.urandom``...) are
  replaced while a simulation runs;
* ``sys.monitoring`` CALL events catch references captured earlier with
  ``from time import time`` and methods such as ``datetime.now``;
* an audit hook catches sockets, processes, threads and file opens however the
  call is spelled.

``open`` and the ``os`` file functions are not violations: they are routed to the
simulated disk of the running host.
"""

from __future__ import annotations

import builtins
import datetime
import io
import os
import random
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from .errors import NondeterminismError
from .fs import FD_BASE, SimFS

_TIME = ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns",
         "process_time", "process_time_ns", "thread_time", "thread_time_ns")
_RANDOM = tuple(n for n in random.__all__ if callable(getattr(random, n)) and n[0].islower())
_AUDIT = {"socket.__new__", "subprocess.Popen", "_thread.start_new_thread", "_thread.start_joinable_thread",
          "time.sleep", "os.fork",
          "os.system", "os.posix_spawn", "os.remove", "os.rename", "os.mkdir", "os.listdir", "os.rmdir",
          "os.truncate", "os.scandir", "open"}
_EXEMPT_AUDIT = ("<frozen importlib", "linecache.py", "tokenize.py")
_LOGGING = os.path.join("logging", "__init__.py")
_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOL = 4

_active: Guard | None = None
_hook_installed = False


class Guard:
    """Installs the detectors for the duration of one simulation."""

    def __init__(
        self,
        current_fs: Callable[[], SimFS | None],
        now: Callable[[bool], int],
        rng: Callable[[], random.Random],
        report: Callable[[str], None],
        *,
        virtual_time: bool = False,
        virtual_random: bool = False,
        monitor: bool = True,
    ) -> None:
        self._current_fs = current_fs
        self._now = now
        self._rng = rng
        self._report = report
        self._virtual_time = virtual_time
        self._virtual_random = virtual_random
        self._monitor = monitor and hasattr(sys, "monitoring")
        self._thread = threading.get_ident()
        self._saved: list[tuple[Any, str, Any]] = []
        self._forbidden: dict[int, str] = {}
        self._monitoring = False

    # -- reporting ------------------------------------------------------------------

    def on(self) -> bool:
        """Whether the code calling us is simulated code."""
        return threading.get_ident() == self._thread and self._current_fs() is not None

    def violation(self, what: str, depth: int = 2) -> NondeterminismError:
        frame: Any = sys._getframe(depth)
        while frame is not None and frame.f_code.co_filename.startswith((_HERE, os.path.dirname(random.__file__))):
            if frame.f_code.co_filename.startswith(_HERE) and os.sep + "cases" + os.sep in frame.f_code.co_filename:
                break
            frame = frame.f_back
        where = ""
        if frame is not None:
            where = f" at {os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"
        message = f"{what}{where}"
        self._report(message)
        return NondeterminismError(message)

    # -- installing -------------------------------------------------------------------

    def __enter__(self) -> Guard:
        global _active, _hook_installed
        if _active is not None:
            raise RuntimeError("a simulation is already running in this process")
        self._patch_time()
        self._patch_random()
        self._patch_files()
        self._patch_misc()
        _active = self
        if not _hook_installed:
            sys.addaudithook(_audit)
            _hook_installed = True
        if self._monitor:
            self._start_monitoring()
        return self

    def __exit__(self, *exc: object) -> None:
        global _active
        _active = None
        if self._monitoring:
            mon = sys.monitoring
            mon.set_events(_TOOL, 0)
            mon.register_callback(_TOOL, mon.events.CALL, None)
            mon.free_tool_id(_TOOL)
            self._monitoring = False
        for owner, name, value in reversed(self._saved):
            setattr(owner, name, value)
        self._saved.clear()

    def _set(self, owner: Any, name: str, value: Any) -> None:
        self._saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def _forbid(self, owner: Any, name: str, label: str) -> None:
        original = getattr(owner, name, None)
        if original is None:
            return
        self._forbidden[id(original)] = label

        def blocked(*args: Any, **kw: Any) -> Any:
            if self.on():
                raise self.violation(label)
            return original(*args, **kw)

        self._set(owner, name, blocked)

    def _patch_time(self) -> None:
        for name in _TIME:
            original = getattr(time, name, None)
            if original is None:
                continue
            label = f"time.{name}()"
            self._forbidden[id(original)] = label
            self._set(time, name, self._time_function(name, label, original))
        self._forbid(time, "sleep", "time.sleep()")

    def _time_function(self, name: str, label: str, original: Any) -> Any:
        wall, nanos = name.startswith("time"), name.endswith("_ns")

        def read() -> Any:
            if not self.on():
                return original()
            if not self._virtual_time and not sys._getframe(1).f_code.co_filename.endswith(_LOGGING):
                raise self.violation(label)
            value = self._now(wall)
            return value if nanos else value / 1e9

        return read

    def _patch_random(self) -> None:
        inst = getattr(random, "_inst")
        for name in _RANDOM:
            original = getattr(random, name)
            if getattr(original, "__self__", None) is inst:
                self._set(random, name, self._random_function(name, original))
        for owner, name in ((os, "urandom"), (os, "getrandom"), (random, "_urandom")):
            self._forbid(owner, name, "os.urandom()" if name == "_urandom" else f"os.{name}()")
        seed = random.Random.seed

        def checked(rng: random.Random, a: Any = None, version: int = 2) -> None:
            if a is None and self.on():
                raise self.violation("unseeded random.Random()")
            seed(rng, a, version)

        self._set(random.Random, "seed", checked)

    def _random_function(self, name: str, original: Any) -> Any:
        def draw(*args: Any, **kw: Any) -> Any:
            if not self.on():
                return original(*args, **kw)
            if self._virtual_random:
                return getattr(self._rng(), name)(*args, **kw)
            raise self.violation(f"random.{name}()")

        return draw

    def _patch_misc(self) -> None:
        import socket
        import subprocess

        self._forbid(threading.Thread, "start", "threading.Thread.start()")
        self._forbid(socket.socket, "__init__", "socket.socket()")
        self._forbid(subprocess.Popen, "__init__", "subprocess.Popen()")

    def _patch_files(self) -> None:
        table: list[tuple[Any, str, Callable[[SimFS], Any]]] = [
            (builtins, "open", lambda fs: fs.open),
            (io, "open", lambda fs: fs.open),
            (os, "open", lambda fs: _Fd(fs).open),
            (os, "rename", lambda fs: fs.rename),
            (os, "replace", lambda fs: fs.rename),
            (os, "remove", lambda fs: fs.remove),
            (os, "unlink", lambda fs: fs.remove),
            (os, "mkdir", lambda fs: lambda p, mode=0o777, **k: fs.mkdir(p)),
            (os, "makedirs", lambda fs: lambda p, mode=0o777, exist_ok=False: fs.makedirs(p, exist_ok)),
            (os, "listdir", lambda fs: fs.listdir),
            (os, "stat", lambda fs: fs.stat),
            (os.path, "exists", lambda fs: fs.exists),
            (os.path, "isfile", lambda fs: fs.isfile),
            (os.path, "isdir", lambda fs: fs.isdir),
            (os.path, "getsize", lambda fs: fs.getsize),
        ]
        for owner, name, pick in table:
            self._set(owner, name, self._route(getattr(owner, name), pick))
        for name in ("read", "write", "close", "fsync", "fdatasync", "ftruncate"):
            if hasattr(os, name):
                self._set(os, name, self._route_fd(name, getattr(os, name)))

    def _route(self, original: Any, pick: Callable[[SimFS], Any]) -> Any:
        def routed(*args: Any, **kw: Any) -> Any:
            fs = self._current_fs() if threading.get_ident() == self._thread else None
            if fs is None:
                return original(*args, **kw)
            return pick(fs)(*args, **kw)

        return routed

    def _route_fd(self, name: str, original: Any) -> Any:
        def routed(fd: Any, *args: Any) -> Any:
            fs = self._current_fs() if threading.get_ident() == self._thread else None
            number = fd if isinstance(fd, int) else fd.fileno()
            if fs is None or number < FD_BASE:
                return original(fd, *args)
            return getattr(_Fd(fs), name)(number, *args)

        return routed

    # -- sys.monitoring -----------------------------------------------------------------

    def _start_monitoring(self) -> None:
        mon = sys.monitoring
        if mon.get_tool(_TOOL) is not None:
            return
        mon.use_tool_id(_TOOL, "seedwright")
        mon.register_callback(_TOOL, mon.events.CALL, self._on_call)
        mon.restart_events()
        mon.set_events(_TOOL, mon.events.CALL)
        self._monitoring = True

    def _on_call(self, code: Any, offset: int, func: Any, arg0: Any) -> Any:
        if code.co_filename == __file__ or not self.on():
            # Code outside the simulation may run again inside it, so only our own
            # wrappers are switched off for good.
            return sys.monitoring.DISABLE if code.co_filename == __file__ else None
        label = self._forbidden.get(id(func))
        if label is not None:
            raise self.violation(label)
        owner = getattr(func, "__self__", None)
        if owner is _INST or arg0 is _INST:
            raise self.violation(f"random.{getattr(func, '__name__', '?')}()")
        if isinstance(owner, type) and issubclass(owner, datetime.date):
            name = getattr(func, "__name__", "")
            if name in ("now", "utcnow", "today"):
                raise self.violation(f"datetime.{name}()")
        return sys.monitoring.DISABLE


_INST = getattr(random, "_inst")


class _Fd:
    """The ``os`` functions that work on descriptors."""

    def __init__(self, fs: SimFS) -> None:
        self._fs = fs

    def open(self, path: Any, flags: int, mode: int = 0o777, **_: Any) -> int:
        target = self._fs.open_raw(path, flags)
        return self._fs.new_fd(target) if isinstance(target, str) else target.fileno()

    def _file(self, fd: int) -> Any:
        target = self._fs.fd(fd)
        if isinstance(target, str):
            raise IsADirectoryError(21, "Is a directory", target)
        return target

    def read(self, fd: int, n: int) -> bytes:
        data = self._file(fd).read(n)
        return bytes(data)

    def write(self, fd: int, data: bytes) -> int:
        return int(self._file(fd).write(data))

    def close(self, fd: int) -> None:
        self._fs.close_fd(fd)

    def fsync(self, fd: int) -> None:
        self._fs.fsync(fd)

    fdatasync = fsync

    def ftruncate(self, fd: int, size: int) -> None:
        self._file(fd).truncate(size)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    guard = _active
    if guard is None or event not in _AUDIT or not guard.on():
        return
    frame: Any = sys._getframe(1)
    if event == "open" and frame.f_code.co_filename.endswith(_EXEMPT_AUDIT):
        return
    while frame is not None:
        if frame.f_code.co_filename.startswith("<frozen importlib"):
            return
        frame = frame.f_back
    raise guard.violation(f"real {event}")
