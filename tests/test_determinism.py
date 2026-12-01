"""Same seed, same bytes: across runs, processes and hash seeds."""

from __future__ import annotations

import asyncio
import gc
import inspect
import os
import subprocess
import sys
from typing import Any

import pytest

from seedwright import RandomStrategy, ReplayStrategy, Simulation, trace_hash
from seedwright.cases import CASES, case_target
from seedwright.explore import make_strategy
from seedwright.trace import canonical

PROGRAM = """
import sys
from seedwright.cases import CASES, case_target
from seedwright.explore import make_strategy
for name in CASES:
    for strategy in ("random", "pct", "fifo"):
        for seed in range(4):
            print(name, strategy, seed, case_target(name).run(make_strategy(strategy, seed), seed).hash)
"""


def in_process(hash_seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed,
           "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, "-c", PROGRAM], env=env, capture_output=True, text=True, check=True)
    return done.stdout


def test_hashes_are_identical_across_processes_and_hash_seeds() -> None:
    outputs = {in_process(s) for s in ("0", "1", "2", "31337")}
    assert len(outputs) == 1
    here = "".join(
        f"{name} {strategy} {seed} {case_target(name).run(make_strategy(strategy, seed), seed).hash}\n"
        for name in CASES for strategy in ("random", "pct", "fifo") for seed in range(4))
    assert outputs == {here}


@pytest.mark.parametrize("name", CASES)
def test_replay_of_recorded_decisions_is_byte_identical(name: str) -> None:
    target = case_target(name)
    for seed in range(5):
        run = target.run(RandomStrategy(seed), seed)
        again = target.run(ReplayStrategy(run.decisions), seed)
        assert [canonical(e) for e in run.events] == [canonical(e) for e in again.events]
        assert run.hash == again.hash == trace_hash(run.events)
        assert run.decisions == again.decisions


def test_an_aborted_run_leaves_nothing_behind() -> None:
    """An exception out of the scheduler must still dispose of every coroutine.

    Leaked coroutines are collected at some later, unrelated moment.
    """

    class Abort:
        def before(self, enabled: list[Any]) -> int:
            if len(enabled) > 1:
                raise RuntimeError("stop")
            return 0

        def after(self, step: Any) -> None:
            pass

    async def child() -> None:
        await asyncio.sleep(0)

    async def main() -> None:
        await asyncio.gather(child(), child(), child())

    simulation = Simulation(controller=Abort())
    simulation.host("h", main)
    with pytest.raises(RuntimeError, match="stop"):
        simulation.run()
    assert len(simulation.loop.tasks) == 4
    coroutines = [t.get_coro() for t in simulation.loop.tasks]
    assert all(c is not None and inspect.getcoroutinestate(c) == "CORO_CLOSED" for c in coroutines)


def test_hashes_survive_garbage_collection_and_moving_addresses() -> None:
    target, hashes, ballast = case_target("replog"), set(), []
    for i in range(12):
        ballast.append([object() for _ in range(997 * i)])  # shifts later addresses
        hashes.add(target.run(RandomStrategy(7), 7).hash)
        if i % 3 == 0:
            gc.collect()
    assert len(hashes) == 1 and ballast


def test_different_seeds_differ() -> None:
    assert len({case_target("taskq").run(RandomStrategy(s), s).hash for s in range(20)}) == 20


def test_golden_hashes() -> None:
    """Pinned: a change here means recorded traces of older versions stop replaying."""
    got = {name: case_target(name).run(RandomStrategy(1), 1).hash for name in CASES}
    assert got == GOLDEN


GOLDEN = {
    "walkv": "4fdad7b04b079f7910ce3061bc445a14",
    "lockd": "cffd958349b9025693b7cc94b2108102",
    "taskq": "30882c3dd30dd7151084bf4b5da67156",
    "replog": "37144b0f3a9ef351ed7dbfc203222a62",
}
