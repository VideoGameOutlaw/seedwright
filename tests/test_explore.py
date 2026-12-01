"""Strategies, shrinking, traces and the case studies."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from seedwright import (
    FifoStrategy,
    PCTStrategy,
    RandomStrategy,
    ReplayStrategy,
    SimConfig,
    Simulation,
    Target,
    TraceFile,
    explore,
    shrink,
)
from seedwright.cases import CASES, case_target
from seedwright.rng import SplitMix
from seedwright.strategy import Candidate, count_decisions, decisions_from_json, flatten, unflatten

ALL_BUGS = [(case, bug) for case, module in CASES.items() for bug in module.BUGS]


def test_splitmix_reference_values() -> None:
    """The published SplitMix64 outputs for seed 1234567."""
    rng = SplitMix(1234567)
    assert [rng.next64() for _ in range(3)] == [6457827717110365317, 3203168211198807973, 9817491932198370423]
    counts = [0] * 7
    for _ in range(7000):
        counts[rng.below(7)] += 1
    assert all(850 < c < 1150 for c in counts)


@pytest.mark.parametrize("case", CASES)
def test_correct_case_studies_pass(case: str) -> None:
    result = explore(case_target(case), "random", 60, seed=5000)
    assert not result.failures, result.failures[0].failure


@pytest.mark.parametrize("case, bug", ALL_BUGS)
def test_planted_bug_is_found(case: str, bug: str) -> None:
    result = explore(case_target(case, bug).with_config(monitor=False), "random", 600)
    assert result.failures, f"{case}/{bug} not found in 600 schedules"
    again = case_target(case, bug).run(ReplayStrategy(result.failures[0].decisions), result.failures[0].seed)
    assert again.hash == result.failures[0].hash


def test_every_bug_is_marked_in_the_source() -> None:
    for module in CASES.values():
        text = Path(str(module.__file__)).read_text()
        for bug in module.BUGS:
            assert f"PLANTED BUG {bug}" in text


@pytest.mark.parametrize("case, bug", [("walkv", "keep-torn-tail"), ("taskq", "stale-ack"),
                                       ("lockd", "token-not-persisted")])
def test_shrinking_is_one_minimal_and_replays(case: str, bug: str, tmp_path: Path) -> None:
    target = case_target(case, bug).with_config(monitor=False)
    failing = explore(target, "random", 200).failures[0]
    small = shrink(target, failing)
    assert small.minimal and small.decisions <= 6 < small.original
    items = flatten(small.run.decisions)
    for i in range(len(items)):
        run = target.run(ReplayStrategy(unflatten(items[:i] + items[i + 1 :])), failing.seed)
        assert run.failure is None or run.failure.kind != failing.failure.kind  # type: ignore[union-attr]
    path = tmp_path / "t.json"
    TraceFile.from_run(small.run, target.spec, target.params, target.config.to_json()).save(path)
    trace = TraceFile.load(path)
    replayed = Target.load(trace.target, trace.params, SimConfig.from_json(trace.config)).run(
        ReplayStrategy(trace.decisions), trace.seed)
    assert replayed.hash == trace.hash and replayed.failure == trace.failure


def test_shrink_refuses_passing_runs() -> None:
    target = case_target("taskq")
    with pytest.raises(ValueError):
        shrink(target, target.run())


def test_pct_runs_the_highest_priority_strand_and_changes_at_most_depth_times() -> None:
    options = [Candidate(f"s{i}", "h", i) for i in range(5)]
    for seed in range(50):
        pct = PCTStrategy(seed, depth=3, horizon=100)
        chosen = [pct.schedule(k, options) for k in range(100)]
        assert sum(a != b for a, b in zip(chosen, chosen[1:], strict=False)) <= 2


def test_pct_bound_holds_on_an_ordering_bug_of_depth_one() -> None:
    """Two strands, one wrong order: PCT must find it about half of the time."""

    async def main() -> None:
        ready: list[int] = []

        async def first() -> None:
            ready.append(1)

        async def second() -> None:
            assert ready

        async with asyncio.TaskGroup() as group:
            group.create_task(first())
            group.create_task(second())

    target = Target.of(main)
    found = sum(target.run(PCTStrategy(s, 1), s).failure is not None for s in range(200))
    assert 70 < found < 130
    assert target.run(FifoStrategy()).failure is None


def test_coverage_guidance_beats_random_on_a_staged_state_space() -> None:
    """Reaching the last of many stages needs a lucky choice at each; a corpus keeps progress."""

    def build(sim: Simulation) -> None:
        async def main() -> None:
            from seedwright import observe

            for stage in range(7):
                if sim.choose("stage", 6, 0.6) != 3:
                    return
                observe(stage=stage)
                await asyncio.sleep(0.01)
            assert False, "reached the last stage"

        sim.host("main", main, client=True)

    target = Target.of(build, config=SimConfig(monitor=False))
    guided = explore(target, "coverage", 4000)
    assert guided.failures
    assert explore(target, "random", guided.runs).failures == []


@pytest.mark.parametrize("strategy", ["random", "pct", "coverage", "fifo", "dpor"])
def test_exploration_is_reproducible(strategy: str) -> None:
    target = case_target("taskq", "lost-wakeup").with_config(monitor=False)
    hashes: list[list[str]] = []
    for _ in range(2):
        seen: list[str] = []
        explore(target, strategy, 12, seed=3, stop_on_failure=False, env_seeds=True, per_env=4,
                on_run=lambda r: seen.append(r.hash))
        hashes.append(seen)
    assert hashes[0] == hashes[1] and len(hashes[0]) == 12


def test_replay_tolerates_out_of_range_and_missing_decisions() -> None:
    replay = ReplayStrategy({"sched": {0: 9, 1: 1}})
    options = [Candidate("a", "h", 1), Candidate("b", "h", 2)]
    assert [replay.schedule(k, options) for k in range(3)] == [0, 1, 0]


@pytest.mark.parametrize("raw", [[], {"s": 1}, {"s": [[1]]}, {"s": [[0, -1]]}, {"s": [[True, 1]]}])
def test_bad_decisions_are_rejected(raw: Any) -> None:
    with pytest.raises(ValueError):
        decisions_from_json(raw)


def test_clock_skew_and_drift_are_visible_to_programs() -> None:
    async def read() -> float:
        loop = asyncio.get_running_loop()
        before = loop.time()
        await asyncio.sleep(10)
        return round(loop.time() - before, 6)

    def build(sim: Simulation) -> None:
        sim.host("fast", read, clock_offset_ms=5000, drift_ppm=100_000)
        sim.host("true", read, client=False)
        sim.check("end", lambda: setattr(sim, "outcome", sim.loop.now_ns))

    run = Target.of(build).run()
    assert run.failure is None and run.outcome == 10 * 10**9
    ends = {e.host: e.t for e in run.events if e.kind == "exit"}
    assert ends["true"] == 10 * 10**9 and abs(ends["fast"] - 10 * 10**9 / 1.1) < 10


def test_pause_freezes_a_host_but_not_its_clock() -> None:
    async def ticks() -> list[float]:
        out = []
        for _ in range(4):
            await asyncio.sleep(0.1)
            out.append(round(asyncio.get_running_loop().time(), 3))
        return out

    def build(sim: Simulation) -> None:
        host = sim.host("h", ticks)
        sim.loop.at(150 * 10**6, "sim", "sim", sim.pause, "h", 300.0)
        sim.check("ticks", lambda: None if host.result == [0.1, 0.45, 0.55, 0.65] else repr(host.result))

    assert Target.of(build).run().failure is None


def test_invariants_run_after_every_step() -> None:
    state = {"x": 0}

    async def main() -> None:
        state["x"] = 0
        await asyncio.sleep(1)
        state["x"] = 1
        await asyncio.sleep(1)
        state["x"] = 0

    def build(sim: Simulation) -> None:
        sim.host("h", main)
        sim.invariant("small", lambda: f"x = {state['x']}" if state["x"] > 0 else None)

    failure = Target.of(build).run().failure
    assert failure is not None and (failure.kind, failure.message) == ("check:small", "x = 1")


def test_crash_drops_tasks_without_running_their_cleanup() -> None:
    log: list[str] = []

    async def victim() -> None:
        log.append("start")
        try:
            await asyncio.sleep(100)
        finally:
            log.append("cleanup")

    async def observer() -> int:
        await asyncio.sleep(5)
        return len(log)

    def build(sim: Simulation) -> None:
        sim.host("v", victim)
        seen = sim.host("o", observer, client=True)
        sim.loop.at(10**9, "sim", "sim", sim.crash, "v", 1000.0)
        sim.check("log", lambda: None if seen.result == 2 else repr(log))

    assert Target.of(build).run(RandomStrategy(0)).failure is None
    assert log[:2] == ["start", "start"]


def test_decision_count() -> None:
    assert count_decisions({"a": {1: 2, 5: 1}, "b": {}}) == 2
