"""A replicated log in the style of Raft: three nodes, UDP, state on disk."""

from __future__ import annotations

import asyncio
import json
import os
import random
from typing import Any

from ..history import History
from ..linear import check_linearizable
from ..models import KV
from ..net import NetConfig
from ..shared import observe
from ..sim import Simulation
from ..target import scenario as configure
from .wire import Message, call, serve

BUGS = {
    "vote-not-persisted": "a restarted node forgets whom it voted for and can vote twice",
    "commit-no-quorum": "the leader commits an entry before a majority stores it",
    "append-not-persisted": "a follower acknowledges entries it has not written to disk",
    "vote-any-log": "grants votes to candidates with a shorter log",
    "stale-read": "a leader answers reads without confirming it still leads",
}
NODES = ("n1", "n2", "n3")
PEERS = 7300
CLIENTS = 7301
HEARTBEAT = 0.03
ELECTION = (0.10, 0.20)


class Node:
    """One replica. ``log`` holds ``[term, command]`` pairs; indices start at 1."""

    def __init__(self, name: str, bug: str) -> None:
        self.name, self.bug = name, bug
        self.loop = asyncio.get_running_loop()
        self.term, self.voted = 0, ""
        self.log: list[list[Any]] = [[0, None]]
        self.role, self.leader = "follower", ""
        self.commit, self.applied = 0, 0
        self.votes: set[str] = set()
        self.next: dict[str, int] = {}
        self.match: dict[str, int] = {}
        self.data: dict[str, Any] = {}
        self.waiters: dict[int, tuple[int, asyncio.Future[Any]]] = {}
        self.deadline = 0.0
        self.transport: Any = None
        if os.path.exists("/state"):
            with open("/state") as f:
                saved = json.load(f)
            self.term, self.voted, self.log = saved["term"], saved["voted"], saved["log"]
            if bug == "vote-not-persisted":  # PLANTED BUG vote-not-persisted
                self.voted = ""
        self.reset_timer()
        self.observe()

    def observe(self) -> None:
        observe(role=self.role, term=self.term, log=[t for t, _ in self.log[1:]], commit=self.commit)

    def persist(self) -> None:
        with open("/state.tmp", "w") as f:
            f.write(json.dumps({"term": self.term, "voted": self.voted, "log": self.log}))
            f.flush()
            os.fsync(f.fileno())
        os.replace("/state.tmp", "/state")
        fd = os.open("/", os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)

    def reset_timer(self) -> None:
        self.deadline = self.loop.time() + random.uniform(*ELECTION)

    def send(self, to: str, **message: Any) -> None:
        message.update({"from": self.name, "term": self.term})
        self.transport.sendto(json.dumps(message).encode(), (to, PEERS))

    # -- roles ---------------------------------------------------------------------

    def step_down(self, term: int) -> None:
        if term > self.term:
            self.term, self.voted = term, ""
            self.persist()
        self.role = "follower"
        for _, fut in self.waiters.values():
            if not fut.done():
                fut.set_exception(ConnectionError("lost leadership"))
        self.waiters.clear()

    def campaign(self) -> None:
        self.term += 1
        self.role, self.voted, self.votes = "candidate", self.name, {self.name}
        self.persist()
        self.reset_timer()
        self.observe()
        for peer in NODES:
            if peer != self.name:
                self.send(peer, t="vote", last=len(self.log) - 1, last_term=self.log[-1][0])

    def lead(self) -> None:
        self.role, self.leader = "leader", self.name
        self.next = {p: len(self.log) for p in NODES}
        self.match = {p: 0 for p in NODES}
        self.log.append([self.term, None])  # commits entries of earlier terms
        self.persist()
        self.observe()
        self.replicate()

    def replicate(self) -> None:
        for peer in NODES:
            if peer != self.name:
                prev = self.next[peer] - 1
                self.send(peer, t="append", prev=prev, prev_term=self.log[prev][0],
                          entries=self.log[prev + 1 :], commit=self.commit)

    async def ticker(self) -> None:
        while True:
            await asyncio.sleep(HEARTBEAT)
            if self.role == "leader":
                self.replicate()
            elif self.loop.time() >= self.deadline:
                self.campaign()

    # -- messages --------------------------------------------------------------------

    def receive(self, m: Message) -> None:
        if m["term"] > self.term:
            self.step_down(m["term"])
        getattr(self, "on_" + m["t"])(m)
        self.observe()

    def on_vote(self, m: Message) -> None:
        mine = (self.log[-1][0], len(self.log) - 1)
        # PLANTED BUG vote-any-log: a short log can win and erase committed entries.
        current = self.bug == "vote-any-log" or (m["last_term"], m["last"]) >= mine
        grant = m["term"] == self.term and self.voted in ("", m["from"]) and current
        if grant:
            self.voted = m["from"]
            self.persist()
            self.reset_timer()
        self.send(m["from"], t="voted", ok=grant)

    def on_voted(self, m: Message) -> None:
        if self.role == "candidate" and m["term"] == self.term and m["ok"]:
            self.votes.add(m["from"])
            if len(self.votes) * 2 > len(NODES):
                self.lead()

    def on_append(self, m: Message) -> None:
        if m["term"] < self.term:
            self.send(m["from"], t="appended", ok=False, match=0)
            return
        self.role, self.leader = "follower", m["from"]
        self.reset_timer()
        prev = m["prev"]
        fits = prev < len(self.log) and self.log[prev][0] == m["prev_term"]
        if not fits:
            self.send(m["from"], t="appended", ok=False, match=0)
            return
        for i, entry in enumerate(m["entries"], prev + 1):
            if i < len(self.log) and self.log[i][0] != entry[0]:
                del self.log[i:]
            if i >= len(self.log):
                self.log.append(entry)
        # PLANTED BUG append-not-persisted: a crash forgets acknowledged entries.
        if m["entries"] and self.bug != "append-not-persisted":
            self.persist()
        match = prev + len(m["entries"])
        self.advance(min(m["commit"], match))
        self.send(m["from"], t="appended", ok=True, match=match)

    def on_appended(self, m: Message) -> None:
        if self.role != "leader" or m["term"] != self.term:
            return
        peer = m["from"]
        if not m["ok"]:
            self.next[peer] = max(1, self.next[peer] - 1)
            return
        self.match[peer] = max(self.match[peer], m["match"])
        self.next[peer] = self.match[peer] + 1
        self.match[self.name] = len(self.log) - 1
        majority = sorted(self.match.values())[len(NODES) // 2]
        if self.log[majority][0] == self.term:
            self.advance(majority)

    def advance(self, to: int) -> None:
        self.commit = max(self.commit, to)
        while self.applied < self.commit:
            self.applied += 1
            term, command = self.log[self.applied]
            result = None
            if command is not None:
                if command["f"] == "put":
                    self.data[command["key"]] = command["value"]
                else:
                    result = self.data.get(command["key"])
            waiting = self.waiters.pop(self.applied, None)
            if waiting is not None and not waiting[1].done():
                if waiting[0] == term:
                    waiting[1].set_result(result)
                else:
                    waiting[1].set_exception(ConnectionError("entry replaced"))

    async def handle(self, m: Message) -> Message:
        if self.role != "leader":
            return {"leader": self.leader}
        if m["f"] == "get" and self.bug == "stale-read":  # PLANTED BUG stale-read
            return {"ok": True, "value": self.data.get(m["key"])}
        # Reads go through the log, which proves leadership.
        self.log.append([self.term, m])
        self.persist()
        index = len(self.log) - 1
        future: asyncio.Future[Any] = self.loop.create_future()
        self.waiters[index] = (self.term, future)
        self.observe()
        self.replicate()
        if self.bug == "commit-no-quorum":  # PLANTED BUG commit-no-quorum
            self.advance(index)
        try:
            return {"ok": True, "value": await future}
        except ConnectionError:
            return {"error": "unknown outcome"}


class Peer(asyncio.DatagramProtocol):
    def __init__(self, node: Node) -> None:
        self.node = node

    def connection_made(self, transport: Any) -> None:
        self.node.transport = transport

    def datagram_received(self, data: bytes, addr: Any) -> None:
        self.node.receive(json.loads(data))


async def server(name: str, bug: str) -> None:
    node = Node(name, bug)
    await asyncio.get_running_loop().create_datagram_endpoint(
        lambda: Peer(node), local_addr=("0.0.0.0", PEERS))
    async with asyncio.TaskGroup() as group:
        group.create_task(node.ticker())
        group.create_task(serve(CLIENTS, node.handle))


async def client(history: History, name: str, ops: int) -> None:
    """Write and read one key, following leader hints."""
    session, target = 0, NODES[int(name[-1]) % 3]
    for i in range(ops):
        write = (i + int(name[-1])) % 2 == 0
        message: Message = {"f": "put" if write else "get", "key": "x"}
        if write:
            message["value"] = f"{name}-{i}"
        op = history.invoke(f"{name}.{session}", message["f"], ["x", message["value"]] if write else ["x"])
        for _ in range(40):
            try:
                reply = await call(target, CLIENTS, message, timeout=0.3)
            except ConnectionRefusedError:
                target = NODES[(NODES.index(target) + 1) % 3]
                await asyncio.sleep(0.03)
                continue
            except (OSError, TimeoutError):
                reply = {"error": "timeout"}
            if "leader" in reply:
                target = reply["leader"] or NODES[(NODES.index(target) + 1) % 3]
                await asyncio.sleep(0.03)
                continue
            break
        if "ok" in reply:
            op.ok(None if write else reply["value"])
        else:
            op.info()
            session += 1
            target = NODES[(NODES.index(target) + 1) % 3]
        await asyncio.sleep(0.02)


@configure(net=NetConfig(latency_ms=1, jitter_ms=12, loss=0.02), virtual_random=True, max_time_s=60.0)
def scenario(sim: Simulation) -> None:
    bug = sim.option("bug", BUGS)
    for name in NODES:
        sim.host(name, server, name, bug)
    for name in ("c1", "c2"):
        sim.host(name, client, sim.history, name, int(sim.params.get("ops", 8)), client=True)
    sim.nemesis(every_ms=60, until_ms=2500, bias=0.3, crash=NODES, partition=NODES, max_faults=5,
                duration_ms=100)

    def one_leader() -> str | None:
        leaders: dict[int, str] = {}
        for e in sim.loop.events:
            if e.kind == "state" and e.data.get("role") == "leader":
                other = leaders.setdefault(e.data["term"], e.host)
                if other != e.host:
                    return f"{other} and {e.host} both lead term {e.data['term']}"
        return None

    def linearizable() -> str | None:
        result = check_linearizable(KV(), sim.history.operations())
        return None if result.valid is not False else result.explain()

    sim.check("one-leader", one_leader)
    sim.check("linearizable", linearizable)
