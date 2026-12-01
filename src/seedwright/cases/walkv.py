"""A key-value store with a write-ahead log, group commit and compaction."""

from __future__ import annotations

import asyncio
import json
import os
import zlib
from typing import Any

from ..fs import FsConfig
from ..history import History
from ..linear import check_linearizable
from ..models import KV
from ..net import NetConfig
from ..shared import observe
from ..sim import Simulation
from ..target import scenario as configure
from .wire import Message, call, serve

BUGS = {
    "ack-before-fsync": "replies after write() without fsync()",
    "early-apply": "makes a write visible to readers before it is durable",
    "keep-torn-tail": "recovery appends after a torn record instead of cutting it off",
    "snapshot-no-fsync": "renames the snapshot into place without syncing its contents",
    "no-dir-fsync": "deletes the old log before the snapshot's name is durable",
}
PORT = 7000
COMPACT_AFTER = 4


def sync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


def encode(record: Any) -> bytes:
    body = json.dumps(record).encode()
    return b"%08x %s\n" % (zlib.crc32(body), body)


def decode(line: bytes) -> Any:
    """The record on a line, or ``None`` if it is torn or corrupt."""
    body = line[9:-1]
    if not line.endswith(b"\n") or line[:8] != b"%08x" % zlib.crc32(body):
        return None
    return json.loads(body)


class Store:
    """The server's state: a dictionary, a log file and a commit queue."""

    def __init__(self, bug: str) -> None:
        self.bug = bug
        self.data: dict[str, Any] = {}
        self.generation = 0
        self.records = 0
        self.queue: asyncio.Queue[tuple[str, Any, asyncio.Future[None]]] = asyncio.Queue()
        self.recover()

    def log_name(self) -> str:
        return f"/wal.{self.generation}"

    def recover(self) -> None:
        if os.path.exists("/snapshot"):
            with open("/snapshot", "rb") as f:
                image = decode(f.read())
            if image is not None:
                self.generation, self.data = image["generation"], image["data"]
        good = 0
        if os.path.exists(self.log_name()):
            with open(self.log_name(), "rb") as f:
                for line in f.read().splitlines(keepends=True):
                    record = decode(line)
                    if record is None:
                        break
                    good += len(line)
                    self.data[record[0]] = record[1]
                    self.records += 1
        self.log = open(self.log_name(), "ab")
        # PLANTED BUG keep-torn-tail: the torn bytes stay and swallow the next record.
        if self.bug != "keep-torn-tail":
            self.log.truncate(good)
        os.fsync(self.log.fileno())
        sync_dir("/")
        observe(data=dict(self.data), log=self.records, generation=self.generation)

    async def committer(self) -> None:
        """Write queued records together, sync once, then apply and acknowledge."""
        while True:
            batch = [await self.queue.get()]
            while not self.queue.empty():
                batch.append(self.queue.get_nowait())
            for key, value, _ in batch:
                self.log.write(encode([key, value]))
                if self.bug == "early-apply":  # PLANTED BUG early-apply
                    self.data[key] = value
            self.log.flush()
            if self.bug == "early-apply":
                await asyncio.sleep(0.02)  # waiting for more writers to join the batch
            # PLANTED BUG ack-before-fsync: only the page cache has the record.
            if self.bug != "ack-before-fsync":
                os.fsync(self.log.fileno())
            for key, value, done in batch:
                self.data[key] = value
                if not done.done():
                    done.set_result(None)
            self.records += len(batch)
            observe(data=dict(self.data), log=self.records, generation=self.generation)
            if self.records >= COMPACT_AFTER:
                self.compact()

    def compact(self) -> None:
        """Replace snapshot + log by a new snapshot and an empty log."""
        old = self.log_name()
        image = {"generation": self.generation + 1, "data": self.data}
        with open("/snapshot.tmp", "wb") as f:
            f.write(encode(image))
            f.flush()
            # PLANTED BUG snapshot-no-fsync: the name may survive without the bytes.
            if self.bug != "snapshot-no-fsync":
                os.fsync(f.fileno())
        os.replace("/snapshot.tmp", "/snapshot")
        # PLANTED BUG no-dir-fsync: the unlink below may survive without the rename.
        if self.bug != "no-dir-fsync":
            sync_dir("/")
        self.log.close()
        os.remove(old)
        self.generation += 1
        self.records = 0
        self.log = open(self.log_name(), "ab")
        sync_dir("/")
        observe(data=dict(self.data), log=0, generation=self.generation)

    async def handle(self, m: Message) -> Message:
        if m["f"] == "get":
            return {"value": self.data.get(m["key"])}
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((m["key"], m["value"], done))
        await done
        return {"ok": True}


async def server(bug: str) -> None:
    store = Store(bug)
    async with asyncio.TaskGroup() as group:
        group.create_task(store.committer())
        group.create_task(serve(PORT, store.handle))


async def client(history: History, name: str, ops: int) -> None:
    """Alternate writes and reads of two keys, recording everything."""
    session = 0
    for i in range(ops):
        key = "xy"[(i // 2 + len(name)) % 2]
        process = f"{name}.{session}"
        write = (i + int(name[-1])) % 2 == 0
        message = {"f": "put", "key": key, "value": f"{name}-{i}"} if write else {"f": "get", "key": key}
        op = history.invoke(process, message["f"], [key, message["value"]] if write else [key])
        try:
            reply = await call("kv", PORT, message, timeout=0.5)
        except (OSError, TimeoutError):
            op.info()
            session += 1
            await asyncio.sleep(0.15)
        else:
            op.ok(None if write else reply["value"])
        await asyncio.sleep(0.01)


@configure(fs=FsConfig(lose=0.5), net=NetConfig(jitter_ms=6))
def scenario(sim: Simulation) -> None:
    bug = sim.option("bug", BUGS)
    sim.host("kv", server, bug)
    for name in ("c1", "c2"):
        sim.host(name, client, sim.history, name, int(sim.params.get("ops", 14)), client=True)
    sim.nemesis(every_ms=60, until_ms=900, bias=0.25, crash=["kv"], disk_crash=["kv"],
                disk_crash_bias=0.06, max_faults=4, duration_ms=60)

    def linearizable() -> str | None:
        result = check_linearizable(KV(), sim.history.operations())
        return None if result.valid is not False else result.explain()

    sim.check("linearizable", linearizable)
