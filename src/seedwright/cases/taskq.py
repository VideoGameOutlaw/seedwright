"""A task queue with long polling, visibility timeouts and acknowledgements."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

from ..ltl import holds, parse, trace_points
from ..net import NetConfig
from ..shared import observe
from ..sim import Simulation
from ..target import scenario as configure
from .wire import Message, call, serve

BUGS = {
    "claim-race": "awaits between choosing a task and marking it claimed",
    "stale-ack": "accepts an acknowledgement whose claim has expired",
    "lost-wakeup": "checks the queue, awaits, and only then starts listening for work",
    "if-not-while": "does not re-check the queue after being woken",
}
PORT = 7200
VISIBILITY = 0.15


class QueueServer:
    """Pending tasks, active claims and finished tasks."""

    def __init__(self, bug: str, goal: int, log: list[tuple[str, int, str]]) -> None:
        self.bug = bug
        self.goal = goal
        self.log = log
        self.pending: deque[int] = deque()
        self.claims: dict[int, tuple[str, float]] = {}
        self.done: set[int] = set()
        self.changed = asyncio.Condition()
        self.waiting = 0

    def observe(self) -> None:
        observe(pending=list(self.pending), claims={str(t): c[0] for t, c in self.claims.items()},
                done=sorted(self.done), waiting=self.waiting,
                stuck=bool(self.pending) and self.waiting > 0)

    async def handle(self, m: Message) -> Message:
        if m["f"] == "submit":
            async with self.changed:
                self.pending.append(m["task"])
                self.changed.notify_all()
            self.observe()
            return {"ok": True}
        if m["f"] == "claim":
            return await self.claim(m["who"])
        return await self.ack(m["task"], m["claim"])

    def finished(self) -> bool:
        return len(self.done) == self.goal

    async def wait_for_work(self) -> None:
        if self.bug == "lost-wakeup":  # PLANTED BUG lost-wakeup
            async with self.changed:
                empty = not self.pending and not self.finished()
            await asyncio.sleep(0.002)  # a submission here is announced to nobody
            if empty:
                async with self.changed:
                    await self.changed.wait()
            return
        async with self.changed:
            if self.bug == "if-not-while":  # PLANTED BUG if-not-while
                if not self.pending and not self.finished():
                    await self.changed.wait()
                return
            while not self.pending and not self.finished():
                await self.changed.wait()

    async def claim(self, who: str) -> Message:
        self.waiting += 1
        self.observe()
        while True:
            await self.wait_for_work()
            if self.finished():
                self.waiting -= 1
                self.observe()
                return {"stop": True}
            if self.pending or self.bug == "if-not-while":
                break
        if self.bug == "claim-race":  # PLANTED BUG claim-race
            task = self.pending[0]
            await asyncio.sleep(0)  # e.g. appending to an audit log
            if task in self.pending:
                self.pending.remove(task)
        else:
            task = self.pending.popleft()
        self.waiting -= 1
        claim = f"{who}/{len(self.log)}"
        now = asyncio.get_running_loop().time()
        self.claims[task] = (claim, now + VISIBILITY)
        self.log.append(("claim", task, claim))
        asyncio.get_running_loop().call_later(VISIBILITY, self.expire, task, claim)
        self.observe()
        return {"task": task, "claim": claim}

    def expire(self, task: int, claim: str) -> None:
        held = self.claims.get(task)
        if held is not None and held[0] == claim and task not in self.done:
            del self.claims[task]
            self.log.append(("expire", task, claim))
            self.pending.append(task)
            self.wake = asyncio.ensure_future(self.notify())
            self.observe()

    async def notify(self) -> None:
        async with self.changed:
            self.changed.notify_all()

    async def ack(self, task: int, claim: str) -> Message:
        held = self.claims.get(task)
        # PLANTED BUG stale-ack: an expired worker's result counts as well.
        if self.bug != "stale-ack" and (held is None or held[0] != claim):
            return {"ok": False}
        self.claims.pop(task, None)
        self.done.add(task)
        self.log.append(("ack", task, claim))
        self.observe()
        await self.notify()
        return {"ok": True}


async def queue_server(bug: str, goal: int, log: list[tuple[str, int, str]]) -> None:
    await serve(PORT, QueueServer(bug, goal, log).handle)


async def producer(tasks: int) -> None:
    """Submit tasks with pauses, so that workers sometimes have to wait."""
    for task in range(tasks):
        await call("queue", PORT, {"f": "submit", "task": task})
        await asyncio.sleep(0.02 if task % 2 else 0)


async def worker(name: str) -> None:
    while True:
        try:
            got = await call("queue", PORT, {"f": "claim", "who": name}, timeout=1.0)
            if "stop" in got:
                return
            await asyncio.sleep(0.03)
            await call("queue", PORT, {"f": "ack", "task": got["task"], "claim": got["claim"]}, timeout=0.4)
        except (OSError, TimeoutError):
            continue


@configure(net=NetConfig(jitter_ms=3), max_time_s=20.0, max_steps=8000, strict_exceptions=True)
def scenario(sim: Simulation) -> None:
    bug = sim.option("bug", BUGS)
    tasks, workers = int(sim.params.get("tasks", 4)), int(sim.params.get("workers", 2))
    log: list[tuple[str, int, str]] = []
    sim.host("queue", queue_server, bug, tasks, log)
    sim.host("producer", producer, tasks, client=True)
    names = [f"w{i + 1}" for i in range(workers)]
    for name in names:
        sim.host(name, worker, name, client=True)
    sim.nemesis(every_ms=30, until_ms=400, bias=0.15, pause=names, max_faults=2, duration_ms=60)

    def single_claim() -> str | None:
        active: dict[int, Any] = {}
        for kind, task, claim in log:
            if kind == "claim":
                if task in active:
                    return f"task {task} claimed by {claim} while {active[task]} still held it"
                active[task] = claim
            elif kind in ("expire", "ack") and active.get(task) == claim:
                del active[task]
        return None

    def acked_once() -> str | None:
        acks = [task for kind, task, _ in log if kind == "ack"]
        twice = sorted({t for t in acks if acks.count(t) > 1})
        return f"task(s) {twice} acknowledged more than once" if twice else None

    def served_promptly() -> str | None:
        rule = parse("G (queue.stuck -> F[0,10ms] !queue.stuck)")
        if holds(rule, trace_points(sim.loop.events)):
            return None
        return "a task stayed pending for over 10 ms while a worker was waiting"

    sim.check("served-promptly", served_promptly)
    sim.check("single-claim", single_claim)
    sim.check("acked-once", acked_once)
