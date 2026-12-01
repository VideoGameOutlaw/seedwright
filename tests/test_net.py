"""The simulated network."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from seedwright import FifoStrategy, NetConfig, RandomStrategy, SimConfig, Simulation, Target


def run(build: Any, seed: int | None = None, **net: Any) -> Any:
    target = Target.of(build, config=SimConfig(net=NetConfig(**net)))
    return target.run(FifoStrategy() if seed is None else RandomStrategy(seed), seed or 0)


async def bulk(host: str, port: int) -> list[Any]:
    """Echo a megabyte with backpressure, half-close, then observe EOF."""

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        total = 0
        while chunk := await reader.read(10_000):
            total += len(chunk)
            await asyncio.sleep(0)
        writer.write(b"%d\n" % total)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handler, host, port)
    number = server.sockets[0].getsockname()[1]
    reader, writer = await asyncio.open_connection(host, number)
    for _ in range(64):
        writer.write(b"x" * 16_384)
        await writer.drain()
    writer.write_eof()
    line = await reader.readline()
    rest = await reader.read()
    writer.close()
    await writer.wait_closed()
    server.close()
    await server.wait_closed()
    return [line, rest, reader.at_eof(), writer.is_closing()]


def test_streams_behave_like_real_sockets() -> None:
    async def main() -> Any:
        return await bulk("127.0.0.1", 0)

    real = asyncio.run(main())
    assert real == [b"1048576\n", b"", True, True]
    for seed in range(10):
        result = run(main, seed, split=0.3, loss=0.1)
        assert result.failure is None and result.outcome == real


def test_backpressure_pauses_the_writer() -> None:
    async def main() -> Any:
        async def never_reads(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await asyncio.sleep(1000)

        await asyncio.start_server(never_reads, "localhost", 5000)
        _, writer = await asyncio.open_connection("localhost", 5000)
        writer.write(b"x" * 1_000_000)
        try:
            async with asyncio.timeout(5):
                await writer.drain()
        except TimeoutError:
            return "paused"
        return "not paused"

    assert run(main).outcome == "paused"


def test_connect_errors() -> None:
    async def attempt(host: str) -> str:
        started = asyncio.get_running_loop().time()
        try:
            await asyncio.open_connection(host, 1)
        except OSError as exc:
            return f"{type(exc).__name__} after {asyncio.get_running_loop().time() - started:.3f}"
        return "connected"

    out: dict[str, str] = {}

    async def client() -> None:
        for host in ("up", "down", "nowhere"):
            out[host] = await attempt(host)

    def build(sim: Simulation) -> None:
        sim.host("up")
        sim.host("down")
        sim.host("client", client, client=True)
        sim.loop.at(1, "sim", "sim", sim.net.down.add, "down")

    assert run(build).failure is None
    assert out == {"up": "ConnectionRefusedError after 0.002", "down": "TimeoutError after 3.000",
                   "nowhere": "gaierror after 0.000"}


class Collect(asyncio.DatagramProtocol):
    def __init__(self, into: list[bytes]) -> None:
        self.into = into

    def datagram_received(self, data: bytes, addr: Any) -> None:
        self.into.append(data)


def udp(seed: int | None, **net: Any) -> list[bytes]:
    got: list[bytes] = []

    async def receiver() -> None:
        await asyncio.get_running_loop().create_datagram_endpoint(lambda: Collect(got), local_addr=("0.0.0.0", 9))
        await asyncio.sleep(5)

    async def sender() -> None:
        await asyncio.sleep(0.1)
        transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            asyncio.DatagramProtocol, remote_addr=("receiver", 9))
        for i in range(100):
            transport.sendto(b"%d" % i)
            await asyncio.sleep(0.001)
        await asyncio.sleep(1)
        transport.close()

    def build(sim: Simulation) -> None:
        sim.host("receiver", receiver)
        sim.host("sender", sender, client=True)

    result = run(build, seed, **net)
    assert result.failure is None
    return got


def test_udp_loss_duplication_and_reordering() -> None:
    everything = [b"%d" % i for i in range(100)]
    assert udp(None) == everything
    lossy = udp(1, loss=0.3, jitter_ms=0)
    assert 50 < len(lossy) < 90 and lossy == sorted(lossy, key=int)
    double = udp(2, duplicate=0.5, jitter_ms=0)
    assert len(double) > 120 and set(double) == set(everything)
    shuffled = udp(3, jitter_ms=20)
    assert shuffled != everything and sorted(shuffled, key=int) == everything


def test_tcp_survives_loss_and_stays_in_order() -> None:
    async def server(out: list[bytes]) -> None:
        async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            while line := await reader.readline():
                out.append(line)
            writer.close()

        async with await asyncio.start_server(handler, "0.0.0.0", 80) as s:
            await s.serve_forever()

    async def client() -> None:
        await asyncio.sleep(0.01)
        _, writer = await asyncio.open_connection("s", 80)
        for i in range(50):
            writer.write(b"%d\n" % i)
        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(20)

    for seed in range(20):
        out: list[bytes] = []

        def build(sim: Simulation) -> None:
            sim.host("s", server, out)
            sim.host("c", client, client=True)

        assert run(build, seed, loss=0.4, split=0.5).failure is None
        assert out == [b"%d\n" % i for i in range(50)]


async def ping_server() -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while line := await reader.readline():
            writer.write(line)

    async with await asyncio.start_server(handler, "0.0.0.0", 80) as s:
        await s.serve_forever()


@pytest.mark.parametrize("how, expected", [
    ("partition", "1:ok 2:ok@ 3:ok"),          # held back, delivered after the heal
    ("kill", "1:ok 2:ConnectionResetError"),    # the kernel of the killed process resets
    ("crash", "1:ok 2:timeout"),                # half-open: silence until the peer is back
    ("crash-restart", "1:ok 2:ConnectionResetError"),  # the new incarnation resets
])
def test_faults_on_an_open_connection(how: str, expected: str) -> None:
    log: list[str] = []

    async def client() -> None:
        loop = asyncio.get_running_loop()
        await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("s", 80)
        for i in (1, 2, 3):
            writer.write(b"hi\n")
            began = loop.time()
            try:
                async with asyncio.timeout(2):
                    reply = await reader.readline()
                log.append(f"{i}:{'ok' if reply else 'eof'}{'@' if loop.time() - began > 0.5 else ''}")
            except (OSError, TimeoutError) as exc:
                log.append(f"{i}:{'timeout' if type(exc) is TimeoutError else type(exc).__name__}")
                return
            await asyncio.sleep(1)

    def build(sim: Simulation) -> None:
        sim.host("s", ping_server)
        sim.host("c", client, client=True)

        def at(ms: int, fn: Any, *args: Any) -> None:
            sim.loop.at(ms * 10**6, "sim", "sim", fn, *args)

        if how == "partition":
            at(500, sim.net.partition, ["s"], ["c"])
            at(1600, sim.net.heal)
        elif how == "kill":
            at(500, sim.kill, "s")
        else:
            at(500, sim.crash, "s", 100.0 if how == "crash-restart" else None)

    result = run(build)
    assert result.failure is None, result.failure
    assert " ".join(log) == expected


def test_one_way_partition() -> None:
    seen: list[str] = []

    async def server() -> None:
        async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            seen.append((await reader.readline()).decode())
            writer.write(b"reply\n")

        async with await asyncio.start_server(handler, "0.0.0.0", 80) as s:
            await s.serve_forever()

    async def client() -> str:
        await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("s", 80)
        await asyncio.sleep(0.1)
        writer.write(b"request\n")
        try:
            async with asyncio.timeout(3):
                await reader.readline()
        except TimeoutError:
            return "no reply"
        return "reply"

    def build(sim: Simulation) -> None:
        sim.host("s", server)
        client_host = sim.host("c", client, client=True)
        sim.loop.at(50 * 10**6, "sim", "sim", lambda: sim.net.partition(["s"], ["c"], both_ways=False))
        sim.check("outcome", lambda: None if client_host.result == "no reply" else "got a reply")

    assert run(build).failure is None
    assert seen == ["request\n"]


def test_unsupported_options_are_errors() -> None:
    async def main() -> None:
        await asyncio.open_connection("localhost", 1, ssl=True)

    failure = run(main).failure
    assert failure is not None and "not supported" in failure.message
