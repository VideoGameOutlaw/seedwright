"""The simulated disk: POSIX behaviour while up, honest loss after a crash."""

from __future__ import annotations

import asyncio
import io
import os
import random
from pathlib import Path
from typing import Any

import pytest

from seedwright import FifoStrategy, FsConfig, RandomStrategy, SimConfig, Simulation, Target
from seedwright.fs import MetaOp


def in_sim(fn: Any, seed: int | None = None, **fs: Any) -> Any:
    async def main() -> Any:
        return fn()

    target = Target.of(main, config=SimConfig(fs=FsConfig(**fs)))
    run = target.run(FifoStrategy() if seed is None else RandomStrategy(seed), seed or 0)
    assert run.failure is None, run.failure
    return run.outcome


def script(seed: int, root: str) -> list[Any]:
    """Random file operations; the log must not depend on which disk is underneath."""
    rng = random.Random(seed)
    out: list[Any] = []
    os.makedirs(root, exist_ok=True)
    names = [os.path.join(root, n) for n in "abc"]
    for _ in range(40):
        path, other = rng.choice(names), rng.choice(names)
        what = rng.randrange(13)
        data = rng.randbytes(rng.randrange(1, 60))
        try:
            if what == 0:
                with open(path, "wb") as f:
                    out.append(f.write(data))
            elif what == 1:
                with open(path, "ab") as f:
                    f.write(data)
                    f.flush()
                    out.append(f.tell())
            elif what == 2:
                with open(path, "rb") as f:
                    out.append(f.read())
            elif what == 3:
                with open(path, "r+b") as f:
                    f.seek(rng.randrange(30))
                    f.write(data)
                    f.seek(0)
                    out.append(f.read(20))
            elif what == 4:
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write("line\nänother\n")
                with open(path, encoding="utf-8") as f:
                    out.append(f.readlines())
            elif what == 5:
                os.replace(path, other)
            elif what == 6:
                os.remove(path)
            elif what == 7:
                out.append((os.path.exists(path), os.path.isfile(path), os.path.isdir(root)))
            elif what == 8:
                out.append(os.path.getsize(path))
            elif what == 9:
                fd = os.open(path, os.O_RDWR | os.O_CREAT)
                out.append(os.write(fd, data))
                os.ftruncate(fd, rng.randrange(50))
                os.fsync(fd)
                os.close(fd)
            elif what == 10:
                with open(path, "x") as f:
                    f.write("new")
            elif what == 11:
                out.append(os.stat(path).st_size)
            else:
                with open(path, "r+b", buffering=0) as raw:
                    raw.seek(0, io.SEEK_END)
                    out.append((raw.tell(), raw.truncate(rng.randrange(80))))
        except OSError as exc:
            out.append(type(exc).__name__)
        out.append(sorted(os.listdir(root)))
    return out


def test_matches_the_real_file_system(tmp_path: Path) -> None:
    for seed in range(60):
        real = script(seed, str(tmp_path / str(seed)))
        assert in_sim(lambda seed=seed: script(seed, "/data")) == real, seed


def crash_after(write: Any, seed: int, **fs: Any) -> dict[str, bytes]:
    """Run ``write`` on a host, cut its power, and return what is on the disk."""

    async def writer() -> None:
        write()
        await asyncio.sleep(10)

    async def other() -> None:
        await asyncio.sleep(1)

    def build(sim: Simulation) -> None:
        sim.host("disk", writer, files={"/old": b"original"})
        sim.host("client", other, client=True)
        sim.loop.at(5 * 10**8, "sim", "sim", sim.crash, "disk")

        def collect() -> None:
            sim.outcome = {p: bytes(i.data) for p, i in sim.hosts["disk"].fs.files.items()}

        sim.check("collect", collect)

    run = Target.of(build, config=SimConfig(fs=FsConfig(**fs))).run(RandomStrategy(seed), seed)
    assert run.failure is None, run.failure
    result: dict[str, bytes] = run.outcome
    return result


def results(write: Any, n: int = 200, **fs: Any) -> list[dict[str, bytes]]:
    return [crash_after(write, seed, **fs) for seed in range(n)]


def sync_dir() -> None:
    fd = os.open("/", os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


def put(path: str, data: bytes, sync: bool) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        if sync:
            os.fsync(f.fileno())


def test_synced_file_and_directory_survive() -> None:
    def write() -> None:
        put("/new", b"abcdef", True)
        sync_dir()

    assert all(r == {"/old": b"original", "/new": b"abcdef"} for r in results(write))


def test_unsynced_bytes_are_kept_lost_or_torn() -> None:
    def write() -> None:
        put("/new", b"abcdef", False)
        sync_dir()

    seen = {r["/new"] for r in results(write)}
    assert seen == {b"abcdef"[:n] for n in range(7)}


def test_writes_can_reach_the_disk_out_of_order() -> None:
    def write() -> None:
        put("/new", b"..", True)
        sync_dir()
        with open("/new", "r+b", buffering=0) as f:
            f.write(b"A")
            f.write(b"B")

    assert {r["/new"] for r in results(write)} == {b"..", b"A.", b".B", b"AB"}


def test_name_needs_the_directory_sync() -> None:
    seen = {"/new" in r for r in results(lambda: put("/new", b"x", True))}
    assert seen == {True, False}


def test_rename_is_atomic_but_not_durable() -> None:
    def write() -> None:
        put("/tmp", b"replacement", True)
        sync_dir()
        os.replace("/tmp", "/old")

    seen = {tuple(sorted(r.items())) for r in results(write)}
    assert seen == {(("/old", b"original"), ("/tmp", b"replacement")), (("/old", b"replacement"),)}


def test_metadata_reordering_can_be_turned_off() -> None:
    def write() -> None:
        for name in "ab":
            put(f"/{name}", b"", True)

    def names(**fs: Any) -> set[frozenset[str]]:
        return {frozenset(r) - {"/old"} for r in results(write, **fs)}

    assert names() == {frozenset(), frozenset({"/a"}), frozenset({"/b"}), frozenset({"/a", "/b"})}
    assert names(ordered_metadata=True) == {frozenset(), frozenset({"/a"}), frozenset({"/a", "/b"})}


def test_failed_fsync_drops_the_data() -> None:
    def write() -> list[bytes]:
        put("/f", b"first", True)
        with open("/f", "r+b", buffering=0) as f:
            f.write(b"FIRST")
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        with open("/f", "rb") as f:
            return [f.read()]

    async def main() -> list[bytes]:
        return write()

    target = Target.of(main, config=SimConfig(fs=FsConfig(fsync_error=0.5)))
    outcomes = set()
    for seed in range(60):
        run = target.run(RandomStrategy(seed), seed)
        outcomes.add(run.outcome[0] if run.failure is None else run.failure.kind)
    assert outcomes == {b"first", b"FIRST", "exception"}


def test_process_kill_keeps_unsynced_data() -> None:
    got: list[str] = []

    async def writer() -> None:
        if os.path.exists("/f"):
            with open("/f") as f:
                got.append(f.read())
        else:
            put("/f", b"cached", False)
        await asyncio.sleep(10)

    async def other() -> None:
        await asyncio.sleep(1)

    def build(sim: Simulation) -> None:
        sim.host("disk", writer)
        sim.host("client", other, client=True)
        sim.loop.at(10**8, "sim", "sim", sim.kill, "disk", 10.0)

    assert Target.of(build).run(RandomStrategy(1), 1).failure is None
    assert got == ["cached"]


def test_crash_in_the_middle_of_a_step_stops_the_code_there() -> None:
    progress: list[str] = []

    async def writer() -> None:
        try:
            for i in range(30):
                put("/f", b"%d" % i, True)
                progress.append("wrote")
        except Exception:
            progress.append("caught")  # a power failure is not an Exception
        await asyncio.sleep(100)

    async def other() -> None:
        await asyncio.sleep(1)

    def build(sim: Simulation) -> None:
        progress.clear()
        sim.host("disk", writer)
        sim.host("client", other, client=True)
        sim.nemesis(disk_crash=["disk"], disk_crash_bias=0.05, max_faults=1, duration_ms=5000)

    counts = set()
    for seed in range(40):
        assert Target.of(build).run(RandomStrategy(seed), seed).failure is None
        assert "caught" not in progress
        counts.add(len(progress))
    assert len(counts) > 10


@pytest.mark.parametrize("mode", ["rw", "", "q", "rbt", "rr"])
def test_bad_modes(mode: str) -> None:
    async def main() -> str:
        try:
            open("/f", mode)
        except ValueError:
            return "ValueError"
        return "opened"

    assert Target.of(main).run().outcome == "ValueError"


def test_equal_directory_changes_are_lost_one_by_one() -> None:
    assert MetaOp("unlink", "/a") != MetaOp("unlink", "/a")


def test_a_file_does_not_replace_a_directory() -> None:
    def script() -> list[str]:
        os.mkdir("/d")
        put("/f", b"x", False)
        with pytest.raises(IsADirectoryError):
            os.replace("/f", "/d")
        return sorted(os.listdir("/"))

    assert in_sim(script) == ["d", "f"]
