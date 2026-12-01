"""A simulation: hosts, faults, checks, and one deterministic run."""

from __future__ import annotations

import asyncio
import gc
import random
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from .errors import RedundantExecution, SeedwrightError, SimCrash, classify
from .fs import FsConfig, SimFS
from .guard import Guard
from .history import History
from .loop import NS, Controller, HostClock, SimLoop, spawn
from .net import MS, NetConfig, Network
from .rng import derive
from .shared import current, instrument_asyncio, next_serial, restore_asyncio
from .strategy import Decider, FifoStrategy, Strategy
from .trace import RunResult

EPOCH = 1_700_000_000 * NS
Check = Callable[[], str | None]


@dataclass
class SimConfig:
    """Parameters of a run; part of every trace file."""

    granularity: str = "task"
    independence: str = "host"
    max_steps: int = 50_000
    max_time_s: float = 600.0
    strict_exceptions: bool = False
    virtual_time: bool = False
    virtual_random: bool = False
    monitor: bool = True
    net: NetConfig = field(default_factory=NetConfig)
    fs: FsConfig = field(default_factory=FsConfig)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> SimConfig:
        data = dict(raw)
        net = NetConfig(**data.pop("net", {}))
        fs = FsConfig(**data.pop("fs", {}))
        return cls(net=net, fs=fs, **data)

    def with_options(self, **options: Any) -> SimConfig:
        return replace(self, **options)


@dataclass
class Host:
    """A simulated machine running one process."""

    name: str
    main: Callable[..., Awaitable[Any]] | None
    args: tuple[Any, ...]
    client: bool
    fs: SimFS
    up: bool = False
    task: asyncio.Task[Any] | None = None
    result: Any = None
    finished: bool = False


@dataclass
class Nemesis:
    """Draws a fault (usually none) at regular virtual intervals."""

    every_ms: float = 100.0
    until_ms: float = 2000.0
    bias: float = 0.3
    max_faults: int = 3
    crash: Sequence[str] = ()
    kill: Sequence[str] = ()
    pause: Sequence[str] = ()
    partition: Sequence[str] = ()
    duration_ms: float = 200.0
    disk_crash: Sequence[str] = ()
    disk_crash_bias: float = 0.05


class Simulation:
    """Builds and executes one run.

    ``scenario`` functions receive a simulation, declare hosts, faults and checks,
    and return. :meth:`run` then executes it.
    """

    def __init__(
        self,
        strategy: Strategy | None = None,
        seed: int = 0,
        config: SimConfig | None = None,
        controller: Controller | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.seed = seed
        self.config = config or SimConfig()
        self.params = params or {}
        self.serial = next_serial()
        if self.config.independence not in ("host", "tracked"):
            raise ValueError("independence must be 'host' or 'tracked'")
        self.decider = Decider(strategy or FifoStrategy())
        loop_class: Any = SimLoop  # the unsupported abstract methods are added at import
        self.loop: SimLoop = loop_class(self.decider, self.config.granularity, self.config.max_steps)
        self.loop.strict_exceptions = self.config.strict_exceptions
        self.loop.max_ns = int(self.config.max_time_s * NS)
        self.loop.controller = controller
        self.loop.recording = controller is not None
        self.loop.tracked = self.config.independence == "tracked"
        self.loop.on_violation = self._violation
        self.net = Network(self.loop, self.config.net)
        self.hosts: dict[str, Host] = {}
        self.history = History(self._history_hook)
        self.outcome: Any = None
        self._checks: list[tuple[str, Check]] = []
        self._invariants: list[tuple[str, Check]] = []
        self._rngs: dict[str, random.Random] = {}
        self._faults = 0
        self._nemesis: Nemesis | None = None
        self._groups: list[str] = []
        self._restart_ms = 200.0

    # -- building -------------------------------------------------------------------

    def host(
        self,
        name: str,
        main: Callable[..., Awaitable[Any]] | None = None,
        *args: Any,
        client: bool = False,
        files: dict[str, bytes] | None = None,
        clock_offset_ms: float = 0.0,
        drift_ppm: int = 0,
    ) -> Host:
        """Declare a machine. ``main(*args)`` runs at start and after every restart.

        The run ends when every ``client`` host's main has returned (or, without
        clients, when every host's main has).
        """
        if name in self.hosts or name in ("sim",):
            raise SeedwrightError(f"host name {name!r} is taken")
        self.net.add_host(name)
        fs = SimFS(self.loop, name, self.config.fs)
        for path, data in (files or {}).items():
            fs.preload(path, data)
        fs.before_op = self._before_disk_op
        if clock_offset_ms or drift_ppm:
            self.loop.clocks[name] = HostClock(int(clock_offset_ms * MS), drift_ppm)
        host = Host(name, main, args, client, fs)
        self.hosts[name] = host
        self.loop.gens.setdefault(name, 0)
        return host

    def check(self, name: str, fn: Check) -> None:
        """Run ``fn`` at the end; a returned string (or AssertionError) is a failure."""
        self._checks.append((name, fn))

    def invariant(self, name: str, fn: Check) -> None:
        """Run ``fn`` after every step."""
        self._invariants.append((name, fn))

    def nemesis(self, **options: Any) -> None:
        self._nemesis = Nemesis(**options)
        self.loop.at(int(self._nemesis.every_ms * MS), "sim", "sim", self._nemesis_tick)

    def choose(self, stream: str, n: int, bias: float = 0.5) -> int:
        """A recorded, shrinkable choice in ``[0, n)``; zero should be the simple one."""
        self.loop.touch(f"stream:user:{stream}", True)
        return self.decider.choose(f"user:{stream}", n, bias)

    def option(self, name: str, allowed: Iterable[str]) -> str:
        """A string parameter that must be empty or one of ``allowed``."""
        value = str(self.params.get(name, ""))
        names = list(allowed)
        if value and value not in names:
            raise SeedwrightError(f"unknown {name} {value!r}; choose from {', '.join(names)}")
        return value

    # -- faults ---------------------------------------------------------------------

    def crash(self, name: str, restart_after_ms: float | None = None) -> None:
        """Power loss: tasks vanish, unsynced disk state may too, peers see silence."""
        self._stop_host(name, "crash", restart_after_ms)

    def kill(self, name: str, restart_after_ms: float | None = None) -> None:
        """Process kill: tasks vanish, the page cache survives, peers get resets."""
        self._stop_host(name, "kill", restart_after_ms)

    def _stop_host(self, name: str, kind: str, restart_after_ms: float | None) -> None:
        host = self.hosts[name]
        if not host.up:
            return
        host.up = False
        self.loop.emit(kind, name)
        self.net.host_gone(name, reset_peers=kind == "kill")
        self.loop.drop_host(name)
        if kind == "crash":
            self.net.down.add(name)
            for note in host.fs.power_loss():
                self.loop.emit("disk", name, text=note)
        else:
            host.fs.process_killed()
        if restart_after_ms is not None:
            when = self.loop.now_ns + int(restart_after_ms * MS)
            self.loop.at(when, "sim", "sim", self.restart, name)

    def restart(self, name: str) -> None:
        host = self.hosts[name]
        if not host.up:
            self.net.down.discard(name)
            self.loop.emit("restart", name)
            self._boot(host)

    def pause(self, name: str, duration_ms: float) -> None:
        """Freeze a host (its clock keeps running)."""
        self.loop.emit("pause", name, ms=duration_ms)
        self.loop.pause_host(name, int(duration_ms * MS))

    def _nemesis_tick(self) -> None:
        n = self._nemesis
        if n is None or self.loop.now_ns > int(n.until_ms * MS) or self._faults >= n.max_faults:
            return
        self.loop.at(self.loop.now_ns + int(n.every_ms * MS), "sim", "sim", self._nemesis_tick)
        menu: list[tuple[str, str]] = [("crash", h) for h in n.crash if self.hosts[h].up]
        menu += [("kill", h) for h in n.kill if self.hosts[h].up]
        menu += [("pause", h) for h in n.pause if self.hosts[h].up and h not in self.loop.paused]
        if not self._groups:
            menu += [("partition", h) for h in n.partition]
        v = self.decider.choose("nemesis", len(menu) + 1, n.bias)
        if v == 0:
            return
        self._faults += 1
        kind, host = menu[v - 1]
        duration = n.duration_ms * (1 + self.decider.choose("nemesis-duration", 5, 0.8))
        if kind == "crash":
            self.crash(host, duration)
        elif kind == "kill":
            self.kill(host, duration)
        elif kind == "pause":
            self.pause(host, duration)
        else:
            self._groups = [host]
            self.net.partition([host], [h for h in self.hosts if h != host])
            self.loop.at(self.loop.now_ns + int(duration * MS), "sim", "sim", self._heal)

    def _heal(self) -> None:
        self._groups = []
        self.net.heal()

    def _before_disk_op(self, name: str) -> None:
        n = self._nemesis
        if n is None or name not in n.disk_crash or self._faults >= n.max_faults:
            return
        if self.loop.now_ns > int(n.until_ms * MS):
            return
        if self.decider.choose(f"disk-crash:{name}", 2, n.disk_crash_bias):
            self._faults += 1
            self.crash(name, n.duration_ms)

    # -- running --------------------------------------------------------------------

    def _violation(self, message: str) -> None:
        self.loop.fail("nondeterminism", message)

    def _history_hook(self, record: dict[str, Any]) -> None:
        self.loop.require_alive()
        self.loop.touch("history", True)
        self.loop.emit("op", **record)

    def _current_fs(self) -> SimFS | None:
        if not self.loop._running:
            return None
        host = self.hosts.get(self.loop.cur_host)
        return host.fs if host is not None else None

    def _now(self, wall: bool) -> int:
        clock = self.loop.clocks.get(self.loop.cur_host)
        local = clock.read(self.loop.now_ns) if clock else self.loop.now_ns
        return local + (EPOCH if wall else 0)

    def _rng(self) -> random.Random:
        name = self.loop.cur_host
        if name not in self._rngs:
            self._rngs[name] = random.Random(derive(self.seed, "random", name))
        self.loop.touch(f"rng:{name}", True)
        return self._rngs[name]

    def _boot(self, host: Host) -> None:
        host.up = True
        if host.main is None:
            return
        gen = self.loop.gens[host.name]
        strand = f"{host.name}/{gen}" if gen else host.name
        self.loop.emit("boot", host.name)
        host.task = spawn(self.loop, self._supervise(host), host.name, strand)

    async def _supervise(self, host: Host) -> None:
        assert host.main is not None
        try:
            host.result = await host.main(*host.args)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.loop.require_alive()
            kind, text = classify(exc)
            self.loop.fail(kind, f"{host.name}: {text}")
            return
        self.loop.require_alive()
        host.finished = True
        self.loop.touch("finish", True)
        self.loop.emit("exit", host.name)
        required = [h for h in self.hosts.values() if h.client] or list(self.hosts.values())
        if all(h.finished or h.main is None for h in required):
            self.loop.stop()

    def _run_checks(self, checks: list[tuple[str, Check]]) -> None:
        for name, fn in checks:
            try:
                problem = fn()
            except AssertionError as exc:
                problem = classify(exc)[1]
            if problem:
                self.loop.fail(f"check:{name}", problem)
                return

    def run(self) -> RunResult:
        if current.sim is not None:
            raise SeedwrightError("simulations cannot be nested")
        loop = self.loop
        if self._invariants:
            loop.after_step = lambda: self._run_checks(self._invariants)
        guard = Guard(self._current_fs, self._now, self._rng, self._violation,
                      virtual_time=self.config.virtual_time, virtual_random=self.config.virtual_random,
                      monitor=self.config.monitor)
        gc_was_on = gc.isenabled()
        gc.disable()
        current.sim = self
        saved = instrument_asyncio() if loop.recording and loop.tracked else []
        try:
            with guard:
                try:
                    for host in list(self.hosts.values()):
                        self._boot(host)
                    loop._barrier = False
                    redundant = False
                    try:
                        loop.run_forever()
                    except RedundantExecution:
                        redundant = True
                    leftover = loop.has_ready()
                    if not redundant:
                        if loop.failure is None:
                            self._unretrieved()
                        if loop.failure is None:
                            self._run_checks(self._checks)
                finally:
                    self._teardown()
        finally:
            restore_asyncio(saved)
            current.sim = None
            if gc_was_on:
                gc.enable()
        if self.outcome is None and len(self.hosts) == 1:
            self.outcome = next(iter(self.hosts.values())).result
        return RunResult(self.seed, self.decider.recorded, loop.events, loop.failure, self.outcome,
                         loop.steps, loop.now_ns, self.history.records, loop.warnings,
                         redundant=redundant, leftover=leftover)

    def _unretrieved(self) -> None:
        """Task exceptions nobody looked at (asyncio would log them at exit)."""
        for task in self.loop.tasks:
            if task.done() and not task.cancelled() and getattr(task, "_log_traceback", False):
                exc = task.exception()
                if isinstance(exc, SimCrash) or exc is None:
                    continue
                self.loop.cur_host = getattr(task, "sim_host", "main")
                self.loop.default_exception_handler({"message": "task exception was never retrieved",
                                                     "exception": exc})

    def _teardown(self) -> None:
        """Dispose of suspended coroutines without letting them affect the result."""
        loop = self.loop
        loop.dead = True
        loop.recording = False
        self.net.shutdown()
        for task in loop.tasks:
            if not task.done():
                setattr(task, "_log_destroy_pending", False)
                try:
                    coro: Any = task.get_coro()
                    coro.close()
                except BaseException:
                    pass
            elif not task.cancelled():
                task.exception()
        loop.close()
