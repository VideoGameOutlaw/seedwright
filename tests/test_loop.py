"""The virtual loop against the real asyncio loop, and its own guarantees."""

from __future__ import annotations

import asyncio
import contextvars
import random
import selectors
from typing import Any

import pytest

from seedwright import FifoStrategy, RandomStrategy, SimConfig, Simulation, Target
from seedwright.sim import HostClock


class _JumpSelector(selectors.SelectSelector):
    """Never blocks: the loop's clock jumps over the wait instead."""

    clock = 0.0

    def select(self, timeout: float | None = None) -> Any:
        if timeout:
            self.clock += timeout
        return super().select(0)


class JumpLoop(asyncio.SelectorEventLoop):
    """The real asyncio loop (its scheduling code untouched) on a jumping clock."""

    def __init__(self) -> None:
        self.jump = _JumpSelector()
        super().__init__(self.jump)
        self._clock_resolution = 1e-9

    def time(self) -> float:
        return self.jump.clock


def program(seed: int, log: list[Any]) -> Any:
    """A random program over most of asyncio's surface, logging every action."""
    rng = random.Random(seed)
    workers = rng.randint(2, 4)
    actions = ["sleep", "yield", "put", "get", "lock", "event", "wait", "gather", "cancel", "timeout",
               "shield", "sem", "cond", "soon", "future", "wait_for"]
    plans = [[(rng.choice(actions), rng.randint(1, 40)) for _ in range(rng.randint(2, 6))]
             for _ in range(workers)]

    async def main() -> None:
        loop = asyncio.get_running_loop()
        lock, event, queue, sem = asyncio.Lock(), asyncio.Event(), asyncio.Queue(2), asyncio.Semaphore(2)
        cond = asyncio.Condition()

        def note(who: int, *what: Any) -> None:
            log.append((round(loop.time(), 8), who, *what))

        noise = random.Random(seed + 1)

        def apart() -> float:
            """Keeps timers at distinct times: asyncio does not specify their order in a tie."""
            return noise.randrange(100_000) * 1e-8

        async def nap(who: int, ms: int) -> int:
            await asyncio.sleep(ms / 1000 + apart())
            note(who, "napped", ms)
            return ms

        async def worker(i: int) -> None:
            for k, (what, n) in enumerate(plans[i]):
                note(i, k, what)
                try:
                    async with asyncio.timeout(0.5 + i / 100 + apart()):
                        await act(i, what, n)
                except (TimeoutError, asyncio.CancelledError) as exc:
                    note(i, k, type(exc).__name__)

        async def act(i: int, what: str, n: int) -> None:
            if what == "sleep":
                await nap(i, n)
            elif what == "yield":
                await asyncio.sleep(0)
            elif what == "put":
                await queue.put(n)
            elif what == "get":
                note(i, "got", await queue.get())
            elif what == "lock":
                async with lock:
                    await nap(i, n)
            elif what == "sem":
                async with sem:
                    await asyncio.sleep(0)
            elif what == "event":
                event.set()
                await asyncio.sleep(0)
                event.clear()
            elif what == "wait":
                await event.wait()
            elif what == "gather":
                note(i, "gathered", await asyncio.gather(nap(i, n), nap(i, 41 - n)))
            elif what == "cancel":
                task = asyncio.create_task(nap(i, n))
                await asyncio.sleep(0.02 + apart())
                note(i, "cancel", task.cancel())
                await asyncio.gather(task, return_exceptions=True)
            elif what == "timeout":
                async with asyncio.timeout(0.02 + apart()):
                    await nap(i, n)
            elif what == "wait_for":
                await asyncio.wait_for(nap(i, n), 0.015 + apart())
            elif what == "shield":
                await asyncio.shield(nap(i, n))
            elif what == "cond":
                async with cond:
                    if n % 2:
                        cond.notify_all()
                    else:
                        await cond.wait()
            elif what == "soon":
                loop.call_soon(note, i, "soon")
                await asyncio.sleep(0)
            elif what == "future":
                future = loop.create_future()
                loop.call_later(n / 1000 + apart(), future.set_result, n)
                note(i, "future", await future)

        async with asyncio.TaskGroup() as group:
            for i in range(workers):
                group.create_task(worker(i))

    return main


def on_real(seed: int) -> list[Any]:
    log: list[Any] = []
    with asyncio.Runner(loop_factory=JumpLoop) as runner:
        runner.run(program(seed, log)())
    return log


def on_sim(seed: int) -> list[Any]:
    log: list[Any] = []
    target = Target.of(program(seed, log), config=SimConfig(granularity="host"))
    run = target.run(FifoStrategy())
    assert run.failure is None, run.failure
    return log


@pytest.mark.parametrize("block", range(5))
def test_fifo_order_equals_real_asyncio(block: int) -> None:
    for seed in range(block * 80, block * 80 + 80):
        assert on_sim(seed) == on_real(seed), seed


def test_outcome_of_order_independent_programs_never_changes() -> None:
    """A pipeline of queues is deterministic whatever the schedule (Kahn network)."""

    async def pipeline() -> list[int]:
        a: asyncio.Queue[int | None] = asyncio.Queue(2)
        b: asyncio.Queue[int | None] = asyncio.Queue(1)
        out: list[int] = []

        async def source() -> None:
            for i in range(10):
                await a.put(i)
            await a.put(None)

        async def square() -> None:
            while (x := await a.get()) is not None:
                await b.put(x * x)
            await b.put(None)

        async def sink() -> None:
            while (x := await b.get()) is not None:
                out.append(x)

        await asyncio.gather(source(), square(), sink())
        return out

    target = Target.of(pipeline)
    hashes = set()
    for seed in range(60):
        run = target.run(RandomStrategy(seed), seed)
        assert run.outcome == [i * i for i in range(10)]
        hashes.add(run.hash)
    assert len(hashes) > 30  # many schedules, one outcome


def test_real_time_agrees_for_distinct_delays() -> None:
    async def race() -> list[str]:
        out: list[str] = []

        async def after(ms: int) -> None:
            await asyncio.sleep(ms / 1000)
            out.append(str(ms))

        await asyncio.gather(*(after(ms) for ms in (60, 15, 45, 30)))
        return out

    assert asyncio.run(race()) == Target.of(race).run(RandomStrategy(5)).outcome == ["15", "30", "45", "60"]


def test_virtual_time_is_free_and_exact() -> None:
    async def main() -> float:
        loop = asyncio.get_running_loop()
        await asyncio.sleep(3600)
        async with asyncio.timeout(7200):
            await asyncio.sleep(60)
        return loop.time()

    run = Target.of(main, config=SimConfig(max_time_s=10000)).run()
    assert run.outcome == 3660.0 and run.end_ns == 3660 * 10**9


def test_call_soon_order_within_a_task_is_kept() -> None:
    async def main() -> list[int]:
        out: list[int] = []
        loop = asyncio.get_running_loop()
        for i in range(5):
            loop.call_soon(out.append, i)
        while len(out) < 5:
            await asyncio.sleep(0)
        return out

    for seed in range(20):
        assert Target.of(main).run(RandomStrategy(seed), seed).outcome == [0, 1, 2, 3, 4]


def test_failures_are_named() -> None:
    async def deadlock() -> None:
        await asyncio.get_running_loop().create_future()

    async def livelock() -> None:
        while True:
            await asyncio.sleep(0)

    async def wrong() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(check())

    async def check() -> None:
        assert 1 + 1 == 3, "arithmetic"

    async def forgotten() -> None:
        async def boom() -> None:
            assert False, "nobody looked"

        asyncio.create_task(boom())
        await asyncio.sleep(1)

    async def forever() -> None:
        while True:
            await asyncio.sleep(100)

    def kind(fn: Any, **config: Any) -> tuple[str, str]:
        failure = Target.of(fn, config=SimConfig(**config)).run().failure
        assert failure is not None
        return failure.kind, failure.message

    assert kind(deadlock)[0] == "deadlock" and "main:main" in kind(deadlock)[1]
    assert kind(livelock, max_steps=100)[0] == "step-limit"
    assert kind(forever)[0] == "time-limit"
    assert kind(wrong)[0] == "assertion" and "arithmetic" in kind(wrong)[1]
    assert kind(forgotten)[0] == "assertion" and "nobody looked" in kind(forgotten)[1]


def test_asyncio_run_with_the_simulated_loop() -> None:
    """The loop also works as a plain ``loop_factory``."""

    async def agen() -> Any:
        try:
            for i in range(10):
                yield i
        finally:
            await asyncio.sleep(0)

    async def main() -> int:
        async for x in agen():
            if x == 3:
                break
        await asyncio.sleep(10)
        return x

    with asyncio.Runner(loop_factory=lambda: Simulation().loop) as runner:
        assert runner.run(main()) == 3


def test_context_variables_and_eager_tasks() -> None:
    var: contextvars.ContextVar[int] = contextvars.ContextVar("var", default=0)

    async def main() -> list[int]:
        asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)

        async def child(n: int) -> int:
            var.set(n)
            await asyncio.sleep(0)
            return var.get()

        return [*await asyncio.gather(child(1), child(2)), var.get()]

    for seed in range(10):
        run = Target.of(main).run(RandomStrategy(seed), seed)
        assert run.failure is None and run.outcome == [1, 2, 0]


def test_clock_conversion_round_trips() -> None:
    rng = random.Random(0)
    for _ in range(500):
        clock = HostClock(rng.randrange(-(10**9), 10**9), rng.randrange(-500, 500))
        local = rng.randrange(10**9, 10**12)
        t = clock.to_global(local)
        assert clock.read(t) >= local > clock.read(t - 1)


def test_timers_at_one_instant_run_in_creation_order() -> None:
    async def main() -> list[int]:
        out: list[int] = []
        loop = asyncio.get_running_loop()
        for i in range(6):
            loop.call_at(1.0, out.append, i)
        await asyncio.sleep(2)
        return out

    assert Target.of(main).run(FifoStrategy()).outcome == list(range(6))
