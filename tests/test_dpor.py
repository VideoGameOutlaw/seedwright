"""Partial-order reduction against brute-force enumeration."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest

from oracles import random_program
from seedwright import Cell, SeedwrightError, SimConfig, Simulation, Target, explore
from seedwright.dpor import conflict
from seedwright.explore import dpor_explorer


def search(target: Target, cap: int = 4000, **options: Any) -> tuple[set[str], Any]:
    explorer = dpor_explorer(target, **options)
    outcomes = set()
    while explorer.executions < cap and (run := explorer.next()) is not None:
        outcomes.add(repr((run.outcome, run.failure)))
    return outcomes, explorer


def test_same_final_states_as_brute_force_with_fewer_executions() -> None:
    compared = brute_total = dpor_total = 0
    for seed in range(1000, 1030):
        fn = random_program(random.Random(seed))
        target = Target.of(fn, config=SimConfig(independence="tracked", monitor=False))
        want, brute = search(target, 200, reduce=False)
        if not brute.complete:
            continue
        got, reduced = search(target)
        no_sleep, _ = search(target, sleep_sets=False)
        assert reduced.complete and got == want == no_sleep, seed
        compared += 1
        brute_total += brute.executions
        dpor_total += reduced.executions
    assert compared >= 8
    assert dpor_total * 5 < brute_total, (dpor_total, brute_total)


def two_hosts(seed: int) -> Any:
    """Independent work on several hosts, then messages to a collector."""
    rng = random.Random(seed)
    work = {f"h{i}": [rng.choice(["step", "task", "none"]) for _ in range(rng.randint(1, 2))]
            for i in range(2)}

    def build(sim: Simulation) -> None:
        got: list[str] = []

        async def collector() -> None:
            class P(asyncio.DatagramProtocol):
                def datagram_received(self, data: bytes, addr: Any) -> None:
                    got.append(data.decode())

            await asyncio.get_running_loop().create_datagram_endpoint(P, local_addr=("0.0.0.0", 9))
            await asyncio.sleep(1)

        async def worker(name: str) -> None:
            transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                asyncio.DatagramProtocol, remote_addr=("collector", 9))
            total = 0

            async def bump(k: int) -> None:
                nonlocal total
                total = total * 3 + k

            for k, what in enumerate(work[name]):
                if what == "task":
                    await asyncio.gather(bump(k), bump(k + 1))
                elif what == "step":
                    await asyncio.sleep(0)
            transport.sendto(f"{name}:{total}".encode())

        sim.host("collector", collector, client=True)
        for name in work:
            sim.host(name, worker, name)
        sim.check("outcome", lambda: setattr(sim, "outcome", tuple(got)))

    return build


def test_steps_on_different_hosts_commute() -> None:
    saved = compared = 0
    for seed in range(24):
        target = Target.of(two_hosts(seed), config=SimConfig(monitor=False))
        want, brute = search(target, 700, reduce=False)
        if not brute.complete:
            continue
        got, reduced = search(target)
        assert got == want, seed
        compared += 1
        saved += brute.executions - reduced.executions
    assert compared >= 6 and saved > 500


def test_independent_tasks_need_one_execution() -> None:
    async def main() -> Any:
        cells = [Cell(0) for _ in range(4)]

        async def work(i: int) -> None:
            for _ in range(3):
                cells[i].set(cells[i].get() + 1)
                await asyncio.sleep(0)

        tasks = [asyncio.create_task(work(i)) for i in range(4)]
        await asyncio.sleep(1)
        return [c.get() for c in cells], len(tasks)

    target = Target.of(main, config=SimConfig(independence="tracked"))
    outcomes, explorer = search(target)
    assert len(outcomes) == 1 and explorer.complete and explorer.executions == 1


def test_n_conflicting_writers_need_n_factorial() -> None:
    async def main() -> Any:
        cell = Cell(())

        async def work(i: int) -> None:
            cell.set((*cell.get(), i))

        tasks = [asyncio.create_task(work(i)) for i in range(4)]
        await asyncio.sleep(1)
        return cell.get(), len(tasks)

    target = Target.of(main, config=SimConfig(independence="tracked"))
    outcomes, explorer = search(target)
    assert len(outcomes) == 24 and explorer.executions - explorer.redundant == 24


def test_readers_commute() -> None:
    async def main() -> Any:
        cell = Cell(7)
        seen: list[Cell[int]] = [Cell(0) for _ in range(3)]

        async def read(i: int) -> None:
            seen[i].set(cell.get())

        tasks = [asyncio.create_task(read(i)) for i in range(3)]
        await asyncio.sleep(1)
        return [s.get() for s in seen], len(tasks)

    _, explorer = search(Target.of(main, config=SimConfig(independence="tracked")))
    assert explorer.executions == 1


def test_finds_the_rare_schedule_and_proves_its_absence() -> None:
    def program(fixed: bool) -> Any:
        async def main() -> int:
            count, lock = Cell(0), asyncio.Lock()

            async def add() -> None:
                if fixed:
                    async with lock:
                        before = count.get()
                        await asyncio.sleep(0)
                        count.set(before + 1)
                else:
                    before = count.get()
                    await asyncio.sleep(0)
                    count.set(before + 1)

            async with asyncio.TaskGroup() as group:
                group.create_task(add())
                group.create_task(add())
            assert count.get() == 2, count.get()
            return count.get()

        return main

    config = SimConfig(independence="tracked")
    bad = explore(Target.of(program(False), config=config), "dpor", 1000)
    assert bad.failures and not bad.complete
    good = explore(Target.of(program(True), config=config), "dpor", 1000)
    assert not good.failures and good.complete


def test_nondeterminism_between_executions_is_an_error() -> None:
    calls = []

    async def main() -> None:
        calls.append(1)

        async def child() -> None:
            await asyncio.sleep(0)

        await asyncio.gather(*(child() for _ in range(1 + len(calls))))

    with pytest.raises(SeedwrightError, match="not deterministic"):
        search(Target.of(main))


def test_conflict_relation() -> None:
    r, w, o = frozenset({("x", False)}), frozenset({("x", True)}), frozenset({("y", True)})
    assert conflict(r, w) and conflict(w, r) and conflict(w, w)
    assert not conflict(r, r) and not conflict(w, o)
    assert conflict(frozenset({("*", True)}), o)
