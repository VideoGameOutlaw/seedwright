"""Tracked shared state: ordinary behaviour, and what DPOR sees of it."""

from __future__ import annotations

import asyncio
import random
from typing import Any

from seedwright import Cell, SharedDict, SimConfig, Target, Tracked, observe
from seedwright.explore import dpor_explorer


class Account(Tracked):
    def __init__(self, balance: int) -> None:
        self.balance = balance
        self.notes = 0


def test_outside_a_simulation_these_are_plain_objects() -> None:
    d: SharedDict[str, int] = SharedDict()
    d["a"] = 1
    d["b"] = 2
    del d["a"]
    assert "b" in d and "a" not in d and len(d) == 1 and list(d) == ["b"]
    assert d.get("a", 7) == 7 and d["b"] == 2 and d.snapshot() == {"b": 2}
    account = Account(5)
    account.balance += 1
    del account.notes
    assert account.balance == 6 and not hasattr(account, "notes")
    cell = Cell("x")
    cell.set(cell.get() + "y")
    assert cell.get() == "xy"
    observe(anything=1)


def program(seed: int) -> Any:
    rng = random.Random(seed)
    plans = [[(rng.choice(["put", "read", "del", "len", "add", "note"]), rng.choice("ab"))
              for _ in range(rng.randint(1, 3))] for _ in range(2)]

    async def main() -> Any:
        d: SharedDict[str, int] = SharedDict()
        account = Account(1)
        seen: list[list[Any]] = [[], []]

        async def worker(i: int) -> None:
            for what, key in plans[i]:
                if what == "put":
                    d[key] = i + 1
                elif what == "read":
                    seen[i].append(d.get(key))
                elif what == "del" and key in d:
                    del d[key]
                elif what == "len":
                    seen[i].append(len(d))
                elif what == "add":
                    account.balance = account.balance * 2 + i
                elif what == "note":
                    account.notes += 1
                await asyncio.sleep(0)

        tasks = [asyncio.create_task(worker(i)) for i in range(2)]
        await asyncio.sleep(1)
        return d.snapshot(), account.balance, account.notes, seen, len(tasks)

    return main


def test_dpor_matches_brute_force_on_tracked_objects() -> None:
    brute_total = dpor_total = 0
    for seed in range(40):
        target = Target.of(program(seed), config=SimConfig(independence="tracked", monitor=False))
        found = []
        for reduce in (False, True):
            explorer = dpor_explorer(target, reduce=reduce)
            states = set()
            while (run := explorer.next()) is not None:
                assert run.failure is None, run.failure
                states.add(repr(run.outcome))
            found.append((states, explorer.executions))
        assert found[0][0] == found[1][0], seed
        brute_total += found[0][1]
        dpor_total += found[1][1]
    assert dpor_total * 3 < brute_total, (dpor_total, brute_total)
