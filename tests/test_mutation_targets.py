"""Focused tests for properties that broad tests could miss."""

from __future__ import annotations

import asyncio
from typing import Any

from seedwright import Cell, PCTStrategy, RandomStrategy, SimConfig, Simulation, Target, explore, shrink
from seedwright.explore import dpor_explorer


def final_states(fn: Any, **options: Any) -> set[str]:
    explorer = dpor_explorer(Target.of(fn, config=SimConfig(independence="tracked", monitor=False)), **options)
    states = set()
    while (run := explorer.next()) is not None:
        states.add(repr((run.outcome, run.failure)))
    return states


def test_sets_of_futures_iterate_in_creation_order() -> None:
    async def main() -> list[int]:
        loop = asyncio.get_running_loop()
        futures = [loop.create_future() for _ in range(40)]
        number = {f: i for i, f in enumerate(futures)}
        return [number[f] for f in set(futures)]

    target = Target.of(main)
    ballast, seen = [], set()
    for i in range(6):
        ballast.append([object() for _ in range(101 * i)])
        seen.add(tuple(target.run().outcome))
    assert len(seen) == 1


def test_an_early_end_does_not_hide_other_orders() -> None:
    """The first task to run ends the program; every task must get to be first."""

    async def main() -> Any:
        done: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        cells = [Cell(0) for _ in range(3)]

        async def work(i: int) -> None:
            cells[i].set(1)
            if i == 0:
                assert False, f"first saw {cells[1]._value}{cells[2]._value}"

        tasks = [asyncio.create_task(work(i)) for i in range(3)]
        for t in tasks:
            t.add_done_callback(lambda t: t.exception() and asyncio.get_running_loop().fail("early", "stop"))  # type: ignore[attr-defined]
        return await done

    states = final_states(main)
    assert states == final_states(main, reduce=False)


def test_failures_in_the_middle_are_all_found() -> None:
    async def main() -> Any:
        x = Cell(0)

        async def set_x() -> None:
            x.set(1)

        async def check() -> None:
            if x.get() == 1:
                asyncio.get_running_loop().fail("seen", "x was set")  # type: ignore[attr-defined]

        async def stop() -> None:
            asyncio.get_running_loop().fail("stopped", "early exit")  # type: ignore[attr-defined]

        await asyncio.gather(stop(), check(), set_x())

    states = final_states(main)
    assert states == final_states(main, reduce=False)
    assert any("x was set" in s for s in states) and any("early exit" in s for s in states)


def test_a_task_created_by_a_racing_step_is_not_reversed_with_its_creator() -> None:
    async def main() -> Any:
        x, log = Cell(0), Cell(())

        async def child() -> None:
            x.set(x.get() + 1)
            log.set((*log.get(), "child"))

        async def parent(n: int) -> None:
            x.set(x.get() * 2)
            asyncio.create_task(child())
            log.set((*log.get(), f"parent{n}"))

        tasks = [asyncio.create_task(parent(n)) for n in range(2)]
        await asyncio.sleep(1)
        return x.get(), log.get(), len(tasks)

    assert final_states(main) == final_states(main, reduce=False)


def test_lock_handover_is_tracked_when_the_waiter_resumes() -> None:
    """Between release and the waiter's next step the lock is free; afterwards it is not."""

    async def main() -> Any:
        lock = asyncio.Lock()
        released, queued, seen = Cell(0), Cell(False), Cell(())

        async def holder() -> None:
            async with lock:
                await asyncio.sleep(0)
            released.set(released.get() + 1)

        async def waiter() -> None:
            queued.set(lock.locked())
            async with lock:
                await asyncio.sleep(0)
            released.set(released.get() + 1)

        async def peek() -> None:
            seen.set((released.get(), lock.locked()))

        tasks = [asyncio.create_task(c) for c in (holder(), waiter(), peek())]
        await asyncio.sleep(1)
        return queued.get(), seen.get(), len(tasks)

    states = final_states(main)
    assert states == final_states(main, reduce=False)
    assert {"((True, (1, False), 3), None)", "((True, (1, True), 3), None)"} <= states


class Sink(asyncio.DatagramProtocol):
    def __init__(self, got: list[bytes]) -> None:
        self.got = got

    def datagram_received(self, data: bytes, addr: Any) -> None:
        self.got.append(data)


def test_partitions_stop_datagrams_in_both_directions() -> None:
    got: dict[str, list[bytes]] = {"a": [], "b": []}

    async def node(me: str, peer: str) -> None:
        transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: Sink(got[me]), local_addr=("0.0.0.0", 9))
        for i in range(10):
            transport.sendto(b"%d" % i, (peer, 9))
            await asyncio.sleep(0.1)

    def build(sim: Simulation) -> None:
        sim.host("a", node, "a", "b")
        sim.host("b", node, "b", "a")
        sim.loop.at(350 * 10**6, "sim", "sim", sim.net.partition, ["a"], ["b"])
        sim.loop.at(750 * 10**6, "sim", "sim", sim.net.heal)

    assert Target.of(build).run().failure is None
    expected = [b"%d" % i for i in (0, 1, 2, 3, 8, 9)]
    # The very first datagram can arrive before the other socket exists.
    assert got["a"][-5:] == got["b"][-5:] == expected[-5:]
    assert len(got["a"]) <= 6 and len(got["b"]) <= 6


def test_shrinking_keeps_the_kind_of_failure() -> None:
    def build(sim: Simulation) -> None:
        async def main() -> None:
            a, b = sim.choose("a", 4), sim.choose("b", 4)
            if a and b:
                raise RuntimeError("both")
            assert not a and not b, "only one"

        sim.host("h", main, client=True)

    target = Target.of(build)
    run = next(r for s in range(200) if (r := target.run(RandomStrategy(s), s)).failure
               and r.failure.kind == "exception")
    small = shrink(target, run)
    assert small.run.failure is not None and small.run.failure.kind == "exception"
    assert small.run.decisions == {"user:a": {0: 1}, "user:b": {0: 1}}


def test_pct_change_points_are_needed_for_deeper_bugs() -> None:
    """The bug needs one forced preemption: depth 1 can never find it, depth 2 can."""

    async def main() -> None:
        state = {"a": 0, "b": 0}

        async def first() -> None:
            state["a"] = 1
            await asyncio.sleep(0)
            assert state["b"] == 0, "preempted in the middle"
            state["a"] = 2

        async def second() -> None:
            if state["a"] == 1:
                state["b"] = 1

        tasks = [asyncio.create_task(first()), asyncio.create_task(second())]
        await asyncio.sleep(1)
        await asyncio.gather(*tasks)

    target = Target.of(main)
    failing = [sum(target.run(PCTStrategy(s, depth, 12), s).failure is not None for s in range(300))
               for depth in (1, 2)]
    assert failing[0] == 0 and failing[1] > 5


def test_explore_counts_and_stops() -> None:
    async def main() -> None:
        assert False, "always"

    target = Target.of(main)
    assert explore(target, "random", 5).runs == 1
    kept = explore(target, "random", 5, stop_on_failure=False)
    assert (kept.runs, len(kept.failures), kept.first_failure) == (5, 5, 1)


def test_a_cancelled_callback_takes_its_turn_silently() -> None:
    async def main() -> list[str]:
        out: list[str] = []
        loop = asyncio.get_running_loop()
        loop.call_soon(out.append, "ready").cancel()
        loop.call_later(0.5, out.append, "timer").cancel()
        await asyncio.sleep(1)
        return out

    run = Target.of(main).run()
    assert run.outcome == [] and run.warnings == []


def test_the_state_at_an_early_end_is_explored_too() -> None:
    """What had happened when the program stopped is part of its final state."""

    def build(sim: Simulation) -> None:
        x = Cell(0)

        async def main() -> None:
            async def set_x() -> None:
                x.set(1)

            async def stop() -> None:
                sim.loop.stop()

            await asyncio.gather(stop(), set_x())

        sim.host("h", main)
        sim.check("state", lambda: setattr(sim, "outcome", f"x={x._value}"))

    states = final_states(build)
    assert {s[:6] for s in states} == {"('x=0'", "('x=1'"}


def test_a_chain_of_creations_is_not_a_race() -> None:
    async def main() -> Any:
        x, y = Cell(0), Cell(0)

        async def grow(depth: int) -> None:
            x.set(x.get() + 1)
            if depth:
                asyncio.create_task(grow(depth - 1))

        async def bystander() -> None:
            y.set(1)

        tasks = [asyncio.create_task(grow(2)), asyncio.create_task(bystander())]
        await asyncio.sleep(1)
        return x.get(), y.get(), len(tasks)

    explorer = dpor_explorer(Target.of(main, config=SimConfig(independence="tracked", monitor=False)))
    while explorer.next() is not None:
        pass
    assert explorer.executions == 1


def test_killing_a_process_resets_idle_connections_at_once() -> None:
    async def server() -> None:
        async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await asyncio.sleep(100)

        async with await asyncio.start_server(handler, "0.0.0.0", 80) as s:
            await s.serve_forever()

    async def client() -> str:
        await asyncio.sleep(0.01)
        reader, _ = await asyncio.open_connection("s", 80)
        try:
            async with asyncio.timeout(5):
                await reader.read()
        except ConnectionResetError:
            return f"reset at {asyncio.get_running_loop().time():.3f}"
        return "end of file"

    def build(sim: Simulation) -> None:
        sim.host("s", server)
        host = sim.host("c", client, client=True)
        sim.loop.at(500 * 10**6, "sim", "sim", sim.kill, "s")
        sim.check("reset", lambda: None if host.result == "reset at 0.501" else repr(host.result))

    failure = Target.of(build).run().failure
    assert failure is None, failure
