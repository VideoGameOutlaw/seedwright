"""A lock service with leases, and a store that checks fencing tokens."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from ..net import NetConfig
from ..shared import observe
from ..sim import Simulation
from ..target import scenario as configure
from .wire import Message, call, serve

BUGS = {
    "no-fencing": "the store accepts writes with an old token",
    "token-not-persisted": "a restarted lock server issues tokens it already used",
    "release-any": "release frees the lock without checking who holds it",
    "ttl-from-reply": "the client counts its lease from the reply instead of the request",
}
PORT = 7100
TTL = 0.12


class LockServer:
    """Grants one lease at a time, with a strictly increasing token."""

    def __init__(self, bug: str) -> None:
        self.bug = bug
        self.holder = ""
        self.expires = 0.0
        self.token = 0
        if os.path.exists("/token"):
            with open("/token") as f:
                self.token = json.load(f)
        # A lease granted before a crash may still be running.
        self.expires = asyncio.get_running_loop().time() + TTL
        self.observe()

    def observe(self) -> None:
        observe(holder=self.holder, token=self.token)

    def persist(self) -> None:
        if self.bug == "token-not-persisted":  # PLANTED BUG token-not-persisted
            return
        with open("/token.tmp", "w") as f:
            json.dump(self.token, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace("/token.tmp", "/token")
        fd = os.open("/", os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)

    async def handle(self, m: Message) -> Message:
        now = asyncio.get_running_loop().time()
        if m["f"] == "acquire":
            if now < self.expires:
                return {"ok": False}
            self.token += 1
            self.persist()
            self.holder, self.expires = m["who"], now + TTL
            self.observe()
            return {"ok": True, "token": self.token}
        # PLANTED BUG release-any: an expired holder frees its successor's lease.
        if self.bug == "release-any" or (self.holder == m["who"] and m["token"] == self.token):
            self.holder, self.expires = "", now
            self.observe()
        return {"ok": True}


async def lock_server(bug: str) -> None:
    await serve(PORT, LockServer(bug).handle)


class StoreServer:
    """A counter guarded by fencing tokens."""

    def __init__(self, bug: str) -> None:
        self.bug = bug
        self.value = 0
        self.highest = 0

    async def handle(self, m: Message) -> Message:
        # PLANTED BUG no-fencing: a delayed writer overwrites its successor's work.
        if self.bug != "no-fencing" and m["token"] < self.highest:
            return {"ok": False}
        self.highest = max(self.highest, m["token"])
        if m["f"] == "write":
            self.value = m["value"]
            observe(value=self.value, highest=self.highest)
        return {"ok": True, "value": self.value}


async def store_server(bug: str) -> None:
    await serve(PORT, StoreServer(bug).handle)


async def client(name: str, rounds: int, bug: str, log: list[dict[str, Any]]) -> None:
    """Repeatedly take the lock and increment the counter under it."""
    loop = asyncio.get_running_loop()
    done = 0
    while done < rounds:
        asked = loop.time()
        try:
            grant = await call("lock", PORT, {"f": "acquire", "who": name}, timeout=0.4)
        except (OSError, TimeoutError):
            await asyncio.sleep(0.05)
            continue
        if not grant["ok"]:
            await asyncio.sleep(0.02)
            continue
        token = grant["token"]
        # PLANTED BUG ttl-from-reply: the lease may already be over at the server.
        start = loop.time() if bug == "ttl-from-reply" else asked
        claim: dict[str, Any] = {"who": name, "token": token, "from": loop.time(), "to": start + TTL}
        log.append(claim)
        observe(holding=token, until=round(start + TTL, 6))
        done += 1
        try:
            value = (await call("store", PORT, {"f": "read", "token": token}))["value"]
            if loop.time() < claim["to"]:
                reply = await call("store", PORT, {"f": "write", "token": token, "value": value + 1})
                if reply["ok"]:
                    claim["wrote"] = value + 1
            claim["to"] = min(claim["to"], loop.time())
            observe(holding=0)
            await call("lock", PORT, {"f": "release", "who": name, "token": token})
        except (OSError, TimeoutError, KeyError):
            observe(holding=0)
        await asyncio.sleep(0.01)


@configure(net=NetConfig(jitter_ms=12))
def scenario(sim: Simulation) -> None:
    bug = sim.option("bug", BUGS)
    log: list[dict[str, Any]] = []
    sim.host("lock", lock_server, bug)
    sim.host("store", store_server, bug)
    for name in ("c1", "c2", "c3"):
        sim.host(name, client, name, int(sim.params.get("rounds", 3)), bug, log, client=True)
    sim.nemesis(every_ms=40, until_ms=1000, bias=0.2, crash=["lock"], pause=["c1", "c2", "c3"],
                max_faults=3, duration_ms=40)

    def no_lost_update() -> str | None:
        wrote = sorted(c["wrote"] for c in log if "wrote" in c)
        if wrote != list(range(1, len(wrote) + 1)):
            return f"increments overwrote each other: {wrote}"
        return None

    def one_holder() -> str | None:
        ordered = sorted((c for c in log if c["to"] > c["from"]), key=lambda c: c["from"])
        for a, b in zip(ordered, ordered[1:], strict=False):
            if b["from"] < a["to"]:
                return f"{a['who']} (token {a['token']}) and {b['who']} (token {b['token']}) overlap"
        return None

    def tokens_grow() -> str | None:
        tokens = [c["token"] for c in log]
        if len(set(tokens)) != len(tokens):
            return f"a token was issued twice: {tokens}"
        return None

    sim.check("unique-tokens", tokens_grow)
    sim.check("lost-update", no_lost_update)
    sim.check("one-holder", one_holder)
