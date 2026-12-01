"""The deterministic event loop.

Work is grouped into *strands*. A strand is a FIFO queue of callbacks: one per
task, one per creator for plain ``call_soon`` callbacks, one per timer and one
per network channel (``granularity="task"``), or simply one per host
(``granularity="host"``, which keeps asyncio's exact callback order inside each
host). At every step a strategy picks which ready strand runs next. Virtual
time moves only when nothing is ready.
"""

from __future__ import annotations

import asyncio
import contextvars
import heapq
import sys
import types
import weakref
from collections import deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn, Protocol

from .errors import NondeterminismError, SeedwrightError, SimCrash, classify
from .strategy import Candidate, Decider
from .trace import Event, Failure

if TYPE_CHECKING:
    from .net import Network

NS = 1_000_000_000
Access = tuple[str, bool]


class SimFuture(asyncio.Future[Any]):
    """A future with a reproducible hash, so sets of futures iterate identically."""

    def __init__(self, *, loop: SimLoop) -> None:
        self._sim_loop = loop
        self._sim_id = loop.next_id()
        self.sim_name = loop.stable_name("f") if loop.recording else ""
        super().__init__(loop=loop)

    def __hash__(self) -> int:
        return self._sim_id

    def _touch(self, write: bool) -> None:
        if self._sim_loop.recording:
            self._sim_loop.touch(self.sim_name, write)

    def set_result(self, result: Any, /) -> None:
        self._touch(True)
        super().set_result(result)

    def set_exception(self, exception: Any, /) -> None:
        self._touch(True)
        super().set_exception(exception)

    def cancel(self, msg: Any = None) -> bool:
        self._touch(True)
        return super().cancel(msg)

    def done(self) -> bool:
        self._touch(False)
        return super().done()

    def cancelled(self) -> bool:
        self._touch(False)
        return super().cancelled()

    def result(self) -> Any:
        self._touch(False)
        return super().result()

    def exception(self) -> BaseException | None:
        self._touch(False)
        return super().exception()

    def add_done_callback(self, fn: Any, /, *, context: contextvars.Context | None = None) -> None:
        self._touch(True)
        super().add_done_callback(fn, context=context)


class SimTask(asyncio.Task[Any]):
    """A task that knows its host and strand and hashes reproducibly."""

    def __init__(self, coro: Any, *, loop: SimLoop, **kwargs: Any) -> None:
        self._sim_id = loop.next_id()
        self._sim_loop = loop
        self.sim_host = loop.cur_host
        self.sim_gen = loop.cur_gen
        self.sim_strand = loop.new_strand("t")
        super().__init__(coro, loop=loop, **kwargs)

    def __hash__(self) -> int:
        return self._sim_id

    def cancel(self, msg: Any = None) -> bool:
        if self._sim_loop.recording:
            self._sim_loop.touch(self.sim_strand, True)
        return super().cancel(msg)

    def done(self) -> bool:
        if self._sim_loop.recording:
            self._sim_loop.touch(self.sim_strand, False)
        return super().done()


class SimHandle(asyncio.TimerHandle):
    """A scheduled callback tagged with its strand, host and incarnation."""

    __slots__ = ("gen", "host", "origin", "seq", "strand", "when_ns")

    def __init__(
        self,
        when: float,
        callback: Any,
        args: Any,
        loop: SimLoop,
        context: contextvars.Context | None,
        strand: str,
        host: str,
        gen: int,
    ) -> None:
        super().__init__(when, callback, args, loop, context)
        self.strand = strand
        self.host = host
        self.gen = gen
        self.origin = -1
        self.seq = -1
        self.when_ns = 0

    def cancel(self) -> None:
        loop: Any = self._loop  # type: ignore[attr-defined]
        if loop.recording and not self.cancelled():
            loop.touch(self.strand, True)
        super().cancel()


@dataclass(slots=True)
class Step:
    """What DPOR needs to know about one executed callback."""

    strand: str
    host: str
    accesses: frozenset[Access]
    parent: int
    epoch: int
    enabled: tuple[str, ...]


class Controller(Protocol):
    """Takes over scheduling entirely (used by DPOR and brute force)."""

    def before(self, enabled: list[Candidate]) -> int: ...

    def after(self, step: Step) -> None: ...


@dataclass
class HostClock:
    """Per-host monotonic clock: ``offset + t * (1 + drift)``."""

    offset_ns: int = 0
    drift_ppm: int = 0

    def read(self, t: int) -> int:
        return self.offset_ns + t + t * self.drift_ppm // 1_000_000

    def to_global(self, local: int) -> int:
        """The earliest global time at which the clock shows at least ``local``."""
        t = (local - self.offset_ns) * 1_000_000 // (1_000_000 + self.drift_ppm)
        while self.read(t) < local:
            t += 1
        return t


class SimLoop(asyncio.AbstractEventLoop):
    """An ``asyncio`` event loop driven by virtual time and a decision source."""

    def __init__(self, decider: Decider, granularity: str = "task", max_steps: int = 200_000) -> None:
        if granularity not in ("task", "host"):
            raise ValueError("granularity must be 'task' or 'host'")
        self.decider = decider
        self.granularity = granularity
        self.max_steps = max_steps
        self.max_ns = 1 << 62
        self.now_ns = 0
        self.steps = 0
        self.events: list[Event] = []
        self.warnings: list[str] = []
        self.failure: Failure | None = None
        self.strict_exceptions = False
        self.controller: Controller | None = None
        self.tracked = False
        self.recording = False
        self.cur_host = "main"
        self.cur_gen = 0
        self.cur_strand = "main"
        self.gens: dict[str, int] = {"main": 0}
        self.clocks: dict[str, HostClock] = {}
        self.paused: dict[str, int] = {}
        self.network: Network | None = None
        self.on_violation: Callable[[str], None] | None = None
        self.tasks: list[asyncio.Task[Any]] = []
        self.after_step: Callable[[], None] | None = None
        self.dead = False
        self._acc: set[Access] = set()
        self._epoch = 0
        self._barrier = True
        self._ids = 0
        self._seq = 0
        self._children: dict[str, int] = {}
        self._queues: dict[str, deque[SimHandle]] = {}
        self._heap: list[tuple[int, int, SimHandle]] = []
        self._running = False
        self._stopping = False
        self._closed = False
        self._debug = False
        self._task_factory: Any = None
        self._exception_handler: Any = None
        self._foreign: weakref.WeakKeyDictionary[Any, tuple[str, str, int]] = weakref.WeakKeyDictionary()
        self._asyncgens: list[weakref.ref[Any]] = []

    # -- identities -------------------------------------------------------

    def next_id(self) -> int:
        self._ids += 1
        return self._ids

    def new_strand(self, tag: str) -> str:
        """Name a strand by its creator, so names do not depend on the schedule."""
        if self.granularity == "host":
            return self.cur_host
        key = f"{self.cur_strand}.{tag}"
        n = self._children.get(key, 0)
        self._children[key] = n + 1
        return f"{key}{n}"

    def stable_name(self, tag: str) -> str:
        """A name for a new object that depends only on its creator's own history.

        DPOR compares footprints across executions, so names must not depend on
        how unrelated strands were interleaved.
        """
        key = f"{self.cur_strand}!{tag}"
        n = self._children.get(key, 0)
        self._children[key] = n + 1
        return f"{key}{n}"

    def touch(self, key: str, write: bool) -> None:
        """Record a shared-state access by the current step (for DPOR)."""
        if self.recording:
            self._acc.add((key, write))

    def emit(self, kind: str, host: str | None = None, **data: Any) -> None:
        if not self.dead:
            self.events.append(Event(self.now_ns, kind, self.cur_host if host is None else host, data))

    def fail(self, kind: str, message: str) -> None:
        """Record the first failure and stop the run."""
        if self.failure is None and not self.dead:
            self.failure = Failure(kind, message)
            self.emit("failure", failure=kind, message=message)
        self._stopping = True

    def choose(self, stream: str, n: int, bias: float) -> int:
        return self.decider.choose(stream, n, bias)

    def alive(self) -> bool:
        """Whether the running code belongs to a live incarnation of its host."""
        return not self.dead and self.gens.get(self.cur_host, 0) == self.cur_gen

    def require_alive(self) -> None:
        if not self.alive():
            raise SimCrash(self.cur_host)

    # -- scheduling -------------------------------------------------------

    def _classify(self, callback: Any) -> tuple[str, str, int]:
        owner = getattr(callback, "__self__", None)
        if isinstance(owner, SimTask):
            return owner.sim_strand, owner.sim_host, owner.sim_gen
        if isinstance(owner, asyncio.Task):
            entry = self._foreign.get(owner)
            if entry is None:
                entry = (self.new_strand("t"), self.cur_host, self.cur_gen)
                self._foreign[owner] = entry
            return entry
        strand = self.cur_host if self.granularity == "host" else f"{self.cur_strand}.c"
        return strand, self.cur_host, self.cur_gen

    def _make_ready(self, handle: SimHandle) -> None:
        if self.gens.get(handle.host, 0) != handle.gen:
            return
        self._seq += 1
        handle.seq = self._seq
        handle.origin = -1 if self._barrier else self.steps
        queue = self._queues.get(handle.strand)
        if queue is None:
            queue = self._queues[handle.strand] = deque()
        queue.append(handle)

    def call_soon(  # type: ignore[override]
        self, callback: Any, *args: Any, context: contextvars.Context | None = None
    ) -> SimHandle:
        self._check_closed()
        strand, host, gen = self._classify(callback)
        handle = SimHandle(0.0, callback, args, self, context, strand, host, gen)
        self._make_ready(handle)
        return handle

    def call_soon_threadsafe(  # type: ignore[override]
        self, callback: Any, *args: Any, context: contextvars.Context | None = None
    ) -> SimHandle:
        return self.call_soon(callback, *args, context=context)

    def call_later(  # type: ignore[override]
        self, delay: float, callback: Any, *args: Any, context: contextvars.Context | None = None
    ) -> SimHandle:
        return self.call_at(self.time() + delay, callback, *args, context=context)

    def call_at(  # type: ignore[override]
        self, when: float, callback: Any, *args: Any, context: contextvars.Context | None = None
    ) -> SimHandle:
        self._check_closed()
        clock = self.clocks.get(self.cur_host)
        # Round to whole nanoseconds; float sums such as 0.1 + 0.2 stay exact enough.
        local = round(when * NS)
        target = clock.to_global(local) if clock else local
        strand = self.new_strand("w")
        handle = SimHandle(when, callback, args, self, context, strand, self.cur_host, self.cur_gen)
        self._push(target, handle)
        return handle

    def at(self, when_ns: int, strand: str, host: str, callback: Any, *args: Any) -> SimHandle:
        """Schedule framework work at a global time.

        Work for the pseudo-host ``sim`` (network, faults) runs inline while time
        advances, before any strand: it is not a scheduling choice.
        """
        key = host if self.granularity == "host" else strand
        gen = self.gens.get(host, 0)
        handle = SimHandle(when_ns / NS, callback, args, self, contextvars.Context(), key, host, gen)
        self._push(when_ns, handle)
        return handle

    def _push(self, when_ns: int, handle: SimHandle) -> None:
        handle.when_ns = when_ns
        if when_ns <= self.now_ns and handle.host != "sim":
            self._make_ready(handle)
            return
        self._seq += 1
        heapq.heappush(self._heap, (when_ns, self._seq, handle))

    def _timer_handle_cancelled(self, handle: Any) -> None:
        pass

    def pause_host(self, host: str, duration_ns: int) -> None:
        """Stop scheduling a host for a while (a long GC pause or VM freeze)."""
        until = max(self.paused.get(host, 0), self.now_ns + duration_ns)
        self.paused[host] = until
        self.at(until, "sim.resume", "sim", self._resume_host, host)

    def _resume_host(self, host: str) -> None:
        if self.paused.get(host, 0) <= self.now_ns and host in self.paused:
            del self.paused[host]
            self.emit("resume", host)

    def drop_host(self, host: str) -> None:
        """Forget every callback of a host and start a new incarnation."""
        self.gens[host] = self.gens.get(host, 0) + 1
        self.paused.pop(host, None)
        for key in list(self._queues):
            kept = deque(h for h in self._queues[key] if h.host != host)
            if kept:
                self._queues[key] = kept
            else:
                del self._queues[key]

    def _advance(self) -> bool:
        """Move virtual time to the next event. False when there is none."""
        while self._heap:
            when, _, handle = self._heap[0]
            if handle.cancelled() or self.gens.get(handle.host, 0) != handle.gen:
                heapq.heappop(self._heap)
                continue
            if when > self.max_ns:
                self.now_ns = self.max_ns
                return False
            self.now_ns = when
            self._epoch += 1
            self._barrier = True
            while self._heap and self._heap[0][0] == when:
                _, _, due = heapq.heappop(self._heap)
                if due.cancelled():
                    continue
                if due.host == "sim":
                    self.cur_host, self.cur_gen, self.cur_strand = "sim", 0, "sim"
                    due._callback(*due._args)  # type: ignore[attr-defined]
                    self.cur_host, self.cur_gen, self.cur_strand = "main", self.gens["main"], "main"
                else:
                    self._make_ready(due)
            self._barrier = False
            return True
        return False

    def _candidates(self) -> list[Candidate]:
        found = [
            Candidate(strand, q[0].host, q[0].seq)
            for strand, q in self._queues.items()
            if q[0].host not in self.paused
        ]
        if len(found) > 1:
            found.sort(key=lambda c: c.seq)
        return found

    def has_ready(self) -> bool:
        return bool(self._queues)

    def _run_step(self, options: list[Candidate]) -> None:
        if self.controller is not None:
            index = self.controller.before(options)
            if len(options) > 1:
                self.decider.choose_index(index, len(options))
        else:
            index = self.decider.schedule(options) if len(options) > 1 else 0
        strand = options[index].strand
        queue = self._queues[strand]
        handle = queue.popleft()
        if not queue:
            del self._queues[strand]
        if self.recording:
            self._acc = set()
            self._acc.add((strand, True))
            self._acc.add((f"host:{handle.host}", not self.tracked))
            self._touch_callback(handle)
        origin = handle.origin
        self._barrier = False
        if not handle.cancelled():
            self._execute(handle)
        if self.recording and self.controller is not None:
            enabled = tuple(c.strand for c in options)
            step = Step(strand, handle.host, frozenset(self._acc), origin, self._epoch, enabled)
            self.controller.after(step)
        self.steps += 1
        if self.after_step is not None:
            self.after_step()

    def _touch_callback(self, handle: SimHandle) -> None:
        """Plain callbacks may share hidden state with their siblings."""
        callback: Any = getattr(handle, "_callback")
        owner = getattr(callback, "__self__", None)
        if callback is None or isinstance(owner, asyncio.Task):
            return
        if isinstance(owner, SimFuture):
            self.touch(owner.sim_name, True)
            return
        args: Any = getattr(handle, "_args")
        if args and isinstance(args[0], SimFuture):
            self.touch(args[0].sim_name, True)
        if callback is _SET_RESULT:
            return
        # Coarse but independent of the schedule: callbacks of one class, or defined
        # inside one function (gather, shield), conflict with each other.
        if owner is not None and not isinstance(owner, types.ModuleType):
            self.touch(f"callback:{type(owner).__qualname__}", True)
        else:
            name = getattr(callback, "__qualname__", type(callback).__qualname__)
            self.touch(f"callback:{name.split('.<locals>')[0]}", True)

    def _execute(self, handle: SimHandle) -> None:
        self.cur_host, self.cur_gen = handle.host, handle.gen
        self.cur_strand = handle.strand
        self.events.append(Event(self.now_ns, "step", handle.host, {"s": handle.strand}))
        try:
            context = handle._context  # type: ignore[attr-defined]
            context.run(handle._callback, *handle._args)  # type: ignore[attr-defined]
        except SimCrash:
            pass
        except (SystemExit, KeyboardInterrupt):
            raise
        except BaseException as exc:
            self.call_exception_handler({"message": "callback raised", "exception": exc})
        finally:
            self.cur_host, self.cur_gen, self.cur_strand = "main", self.gens.get("main", 0), "main"

    # -- running ----------------------------------------------------------

    def run_forever(self) -> None:
        self._check_closed()
        if self._running or asyncio._get_running_loop() is not None:
            raise RuntimeError("this event loop, or another one in this thread, is already running")
        old_hooks = sys.get_asyncgen_hooks()
        sys.set_asyncgen_hooks(firstiter=self._agen_first, finalizer=self._agen_final)
        asyncio._set_running_loop(self)
        self._running = True
        try:
            while not self._stopping:
                options = self._candidates()
                if not options:
                    if not self._advance():
                        self._idle()
                        break
                    continue
                if self.steps >= self.max_steps:
                    self.fail("step-limit", f"no end after {self.steps} steps (livelock?)")
                    break
                self._run_step(options)
        finally:
            self._stopping = False
            self._running = False
            asyncio._set_running_loop(None)
            sys.set_asyncgen_hooks(*old_hooks)

    def _idle(self) -> None:
        """Nothing is ready and no event is left within the time limit."""
        if self.now_ns >= self.max_ns:
            self.fail("time-limit", f"still running at virtual time {self.now_ns / NS:g}s")
            return
        stuck = [t for t in self.tasks if not t.done() and self._task_alive(t)]
        names = ", ".join(sorted(f"{getattr(t, 'sim_host', '?')}:{t.get_name()}" for t in stuck))
        self.fail("deadlock", f"nothing can run; waiting tasks: {names or 'none'}")

    def _task_alive(self, task: asyncio.Task[Any]) -> bool:
        return not isinstance(task, SimTask) or self.gens.get(task.sim_host, 0) == task.sim_gen

    def run_until_complete(self, future: Any) -> Any:
        self._check_closed()
        fut = asyncio.ensure_future(future, loop=self)
        fut.add_done_callback(self._stop_on_done)
        self.run_forever()
        fut.remove_done_callback(self._stop_on_done)
        if not fut.done():
            why = self.failure.message if self.failure else "the loop was stopped"
            raise RuntimeError(f"simulation ended before the future completed: {why}")
        return fut.result()

    def _stop_on_done(self, _fut: Any) -> None:
        self.stop()

    def stop(self) -> None:
        self._stopping = True

    def is_running(self) -> bool:
        return self._running

    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._running:
            raise RuntimeError("cannot close a running event loop")
        self._closed = True
        self._queues.clear()
        self._heap.clear()

    def _check_closed(self) -> None:
        if self._closed:
            raise RuntimeError("Event loop is closed")

    def _agen_first(self, agen: Any) -> None:
        self._asyncgens.append(weakref.ref(agen))

    def _agen_final(self, agen: Any) -> None:
        if not self._closed and not self.dead:
            self.call_soon(self.create_task, agen.aclose())

    async def shutdown_asyncgens(self) -> None:
        agens = [a for a in (ref() for ref in self._asyncgens) if a is not None]
        self._asyncgens.clear()
        await asyncio.gather(*(a.aclose() for a in agens), return_exceptions=True)

    async def shutdown_default_executor(self, timeout: float | None = None) -> None:
        return None

    # -- tasks, futures, clock ---------------------------------------------

    def time(self) -> float:
        clock = self.clocks.get(self.cur_host)
        return (clock.read(self.now_ns) if clock else self.now_ns) / NS

    def create_future(self) -> SimFuture:
        return SimFuture(loop=self)

    def create_task(self, coro: Any, **kwargs: Any) -> Any:
        self._check_closed()
        name = kwargs.pop("name", None)
        task: asyncio.Task[Any]
        if self._task_factory is not None:
            task = self._task_factory(self, coro, **kwargs)
        else:
            task = SimTask(coro, loop=self, **kwargs)
        default = getattr(task, "sim_strand", f"task{len(self.tasks)}")
        task.set_name(str(name) if name is not None else default)
        self.tasks.append(task)
        return task

    def set_task_factory(self, factory: Any) -> None:
        self._task_factory = factory

    def get_task_factory(self) -> Any:
        return self._task_factory

    def get_debug(self) -> bool:
        return self._debug

    def set_debug(self, enabled: bool) -> None:
        self._debug = enabled

    # -- exceptions ---------------------------------------------------------

    def set_exception_handler(self, handler: Any) -> None:
        self._exception_handler = handler

    def get_exception_handler(self) -> Any:
        return self._exception_handler

    def default_exception_handler(self, context: Any) -> None:
        exc = context.get("exception")
        kind, what = classify(exc) if exc is not None else ("", "")
        text = str(context.get("message", "error")).split("\n")[0] + (f": {what}" if what else "")
        self.warnings.append(f"{self.cur_host}: {text}")
        self.emit("exception", message=text)
        if kind == "assertion" or (exc is not None and self.strict_exceptions):
            self.fail(kind, text)

    def call_exception_handler(self, context: Any) -> None:
        if self.dead or isinstance(context.get("exception"), SimCrash):
            return
        if self._exception_handler is None:
            self.default_exception_handler(context)
        else:
            self._exception_handler(self, context)

    # -- network (delegated) -------------------------------------------------

    def _net(self) -> Network:
        if self.network is None:
            raise SeedwrightError("this loop has no simulated network")
        return self.network

    async def create_connection(self, protocol_factory: Any, host: Any = None, port: Any = None,
                                **kw: Any) -> Any:
        return await self._net().connect(protocol_factory, host, port, kw)

    async def create_server(self, protocol_factory: Any, host: Any = None, port: Any = None,
                            **kw: Any) -> Any:
        return await self._net().listen(protocol_factory, host, port, kw)

    async def create_datagram_endpoint(self, protocol_factory: Any, local_addr: Any = None,
                                       remote_addr: Any = None, **kw: Any) -> Any:
        return await self._net().datagram(protocol_factory, local_addr, remote_addr, kw)

    async def getaddrinfo(self, host: Any, port: Any, **kw: Any) -> Any:
        return self._net().getaddrinfo(host, port)

    # -- things that would break determinism ----------------------------------

    def _forbid(self, what: str) -> NoReturn:
        message = f"{what} is not available inside a simulation"
        if self.on_violation is not None:
            self.on_violation(message)
        raise NondeterminismError(message)

    def run_in_executor(self, executor: Any, func: Any, *args: Any) -> Any:  # type: ignore[override]
        self._forbid("run_in_executor (threads)")

    def set_default_executor(self, executor: Any) -> None:
        self._forbid("set_default_executor (threads)")

    def add_signal_handler(self, sig: int, callback: Any, *args: Any) -> None:  # type: ignore[override]
        self._forbid("add_signal_handler")

    def add_reader(self, fd: Any, callback: Any, *args: Any) -> None:  # type: ignore[override]
        self._forbid("add_reader (real file descriptors)")

    def add_writer(self, fd: Any, callback: Any, *args: Any) -> None:  # type: ignore[override]
        self._forbid("add_writer (real file descriptors)")


def _forbidden_method(name: str) -> Callable[..., Any]:
    def method(self: SimLoop, *args: Any, **kw: Any) -> Any:
        self._forbid(name)

    return method


_REAL_IO = """
    subprocess_exec subprocess_shell start_tls sendfile connect_accepted_socket
    connect_read_pipe connect_write_pipe create_unix_connection create_unix_server
    sock_accept sock_connect sock_recv sock_recv_into sock_recvfrom sock_recvfrom_into
    sock_sendall sock_sendfile sock_sendto remove_reader remove_writer
    remove_signal_handler getnameinfo
""".split()
for _name in _REAL_IO:
    setattr(SimLoop, _name, _forbidden_method(_name))

_SET_RESULT = getattr(sys.modules["asyncio.futures"], "_set_result_unless_cancelled")


def spawn(loop: SimLoop, coro: Coroutine[Any, Any, Any], host: str, strand: str) -> asyncio.Task[Any]:
    """Create a task as if it had been created by ``strand`` on ``host``."""
    saved = loop.cur_host, loop.cur_gen, loop.cur_strand
    loop.cur_host, loop.cur_gen, loop.cur_strand = host, loop.gens.setdefault(host, 0), strand
    try:
        task: asyncio.Task[Any] = loop.create_task(coro)
    finally:
        loop.cur_host, loop.cur_gen, loop.cur_strand = saved
    return task

