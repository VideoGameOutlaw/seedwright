"""Simulated TCP and UDP.

Every message crosses a link ``src>dst`` with a latency drawn from that link's
own decision stream. TCP segments arrive in order, can be split, and are
retransmitted through loss and partitions until the connection times out. A
crashed host leaves half-open connections behind; a restarted one answers old
segments with a reset. UDP datagrams can be lost, duplicated and reordered.
"""

from __future__ import annotations

import asyncio
import socket
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .errors import SeedwrightError
from .loop import NS, SimLoop

MS = NS // 1000
HIGH_WATER = 64 * 1024
LOW_WATER = 16 * 1024
SEGMENT = 16 * 1024
Addr = tuple[str, int]


@dataclass
class NetConfig:
    """Link behaviour. Probabilities are biases of the matching decisions."""

    latency_ms: float = 1.0
    jitter_ms: float = 9.0
    jitter_bias: float = 0.5
    levels: int = 8
    loss: float = 0.0
    duplicate: float = 0.0
    split: float = 0.0
    connect_timeout_ms: float = 3000.0
    rto_ms: float = 200.0
    tcp_timeout_ms: float = 10000.0

    def __post_init__(self) -> None:
        for name in ("jitter_bias", "loss", "duplicate", "split"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"net.{name} must be between 0 and 1")
        for name in ("latency_ms", "jitter_ms", "connect_timeout_ms", "tcp_timeout_ms"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"net.{name} must not be negative")
        if not self.rto_ms > 0 or self.levels < 1:
            raise ValueError("net.rto_ms must be positive and net.levels at least 1")


def preview(data: bytes) -> str:
    text = data[:72].decode("utf-8", "backslashreplace").rstrip("\n")
    return text + ("..." if len(data) > 72 else "")


@dataclass(eq=False)
class _Segment:
    kind: str  # data, fin or rst
    data: bytes
    ready_ns: int
    ident: int
    first_try_ns: int = -1


class SimTransport(asyncio.Transport):
    """One endpoint of a simulated TCP connection."""

    def __init__(self, net: Network, conn: str, host: str, local: Addr, remote: Addr, peer_host: str) -> None:
        super().__init__()
        self.net = net
        self.conn = conn
        self.host = host
        self.gen = net.loop.gens.get(host, 0)
        self.local = local
        self.remote = remote
        self.peer_host = peer_host
        self.peer: SimTransport | None = None
        self.protocol: Any = None
        self.established = False
        self.lost = False
        self._closing = False
        self._eof_sent = False
        self._read_paused = False
        self._write_paused = False
        self._rx: deque[_Segment] = deque()
        self._queue: deque[_Segment] = deque()
        self._pumping = False
        self._inflight = 0
        self._last_ready = 0
        self._high, self._low = HIGH_WATER, LOW_WATER

    # -- asyncio.Transport ---------------------------------------------------

    def get_extra_info(self, name: str, default: Any = None) -> Any:
        return {"peername": self.remote, "sockname": self.local}.get(name, default)

    def is_closing(self) -> bool:
        return self._closing or self.lost

    def set_protocol(self, protocol: Any) -> None:
        self.protocol = protocol

    def get_protocol(self) -> Any:
        return self.protocol

    def is_reading(self) -> bool:
        return not self._read_paused and not self.is_closing()

    def pause_reading(self) -> None:
        self._read_paused = True

    def resume_reading(self) -> None:
        if self._read_paused:
            self._read_paused = False
            if self._rx:
                self.net.loop.call_soon(self._drain_rx)

    def set_write_buffer_limits(self, high: int | None = None, low: int | None = None) -> None:
        if high is None:
            high = HIGH_WATER if low is None else 4 * low
        low = high // 4 if low is None else low
        if not high >= low >= 0:
            raise ValueError("high must be >= low must be >= 0")
        self._high, self._low = high, low

    def get_write_buffer_size(self) -> int:
        return self._inflight

    def get_write_buffer_limits(self) -> tuple[int, int]:
        return self._low, self._high

    def can_write_eof(self) -> bool:
        return True

    def write(self, data: bytes | bytearray | memoryview) -> None:
        self.net.loop.require_alive()
        if self._eof_sent:
            raise RuntimeError("Cannot call write() after write_eof()")
        raw = bytes(data)
        if not raw or self.lost or self._closing:
            return
        cfg = self.net.config
        stream = f"split:{self.host}>{self.peer_host}"
        if cfg.split > 0 and len(raw) > 1 and self.net.draw(stream, 2, cfg.split):
            cut = 1 + self.net.draw(stream, len(raw) - 1, 1.0)
            self._send("data", raw[:cut])
            self._send("data", raw[cut:])
        else:
            for start in range(0, len(raw), SEGMENT):
                self._send("data", raw[start : start + SEGMENT], more=start > 0)
        if self._inflight > self._high and not self._write_paused:
            self._write_paused = True
            self.protocol.pause_writing()

    def writelines(self, list_of_data: Iterable[Any]) -> None:
        self.write(b"".join(list_of_data))

    def write_eof(self) -> None:
        self.net.loop.require_alive()
        if not self._eof_sent and not self.lost:
            self._eof_sent = True
            self._send("fin", b"")

    def close(self) -> None:
        if self._closing or self.lost:
            return
        self._closing = True
        if not self._eof_sent:
            self._eof_sent = True
            self._send("fin", b"")
        self.net.loop.call_soon(self._lose, None)

    def abort(self) -> None:
        if self.lost:
            return
        self._closing = True
        self._queue.clear()
        self._send("rst", b"")
        self.net.loop.call_soon(self._lose, None)

    # -- internals -----------------------------------------------------------

    def _send(self, kind: str, data: bytes, more: bool = False) -> None:
        """Queue a segment. ``more``: it follows the previous one without a gap."""
        net = self.net
        now = net.loop.now_ns
        ready = self._last_ready if more else max(
            self._last_ready, now + net.latency(self.host, self.peer_host))
        if not more and net.config.loss > 0 and net.draw(f"loss:{self.host}>{self.peer_host}", 2, net.config.loss):
            ready = max(self._last_ready, now + int(net.config.rto_ms * MS))
        self._last_ready = ready
        ident = net.note_send(self.host, self.peer_host, "tcp", data if kind == "data" else kind.encode())
        self._queue.append(_Segment(kind, data, ready, ident))
        self._inflight += len(data)
        self._schedule(ready)

    def _schedule(self, when: int) -> None:
        if not self._pumping:
            self._pumping = True
            self.net.loop.at(max(when, self.net.loop.now_ns + 1), "sim", "sim", self._pump)

    def _pump(self) -> None:
        """Move due segments to the peer (runs while time advances)."""
        net, loop = self.net, self.net.loop
        self._pumping = False
        while self._queue and self._queue[0].ready_ns <= loop.now_ns:
            seg = self._queue[0]
            if seg.first_try_ns < 0:
                seg.first_try_ns = loop.now_ns
            peer = self.peer
            if net.blocked(self.host, self.peer_host) or self.peer_host in net.down:
                if loop.now_ns - seg.first_try_ns >= int(net.config.tcp_timeout_ms * MS):
                    net.note_drop(seg.ident, self.host, "timeout")
                    self._queue.clear()
                    self._reset_here(TimeoutError("connection timed out"))
                    return
                self._schedule(loop.now_ns + int(net.config.rto_ms * MS))
                return
            self._queue.popleft()
            if peer is None or peer.lost or loop.gens.get(peer.host, 0) != peer.gen:
                net.note_drop(seg.ident, self.host, "reset by peer")
                if seg.kind == "data" and not self.lost:
                    self._queue.clear()
                    delay = int(net.config.latency_ms * MS)
                    loop.at(loop.now_ns + delay, "sim", "sim", self._reset_here, ConnectionResetError(
                        "Connection reset by peer"))
                    return
                continue
            loop.at(loop.now_ns, f"net.{self.conn}>{peer.host}", peer.host, peer._arrive, seg)
        if self._queue:
            self._schedule(self._queue[0].ready_ns)

    def _reset_here(self, exc: OSError) -> None:
        """Fail this endpoint with an error, on its own host."""
        if not self.lost and self.net.loop.gens.get(self.host, 0) == self.gen:
            self.net.loop.at(self.net.loop.now_ns, f"net.{self.conn}>{self.host}", self.host, self._lose, exc)

    def _arrive(self, seg: _Segment) -> None:
        self.net.loop.touch(f"conn:{self.conn}", True)
        if self.lost:
            self.net.note_drop(seg.ident, self.host, "closed")
            return
        self.net.note_recv(seg.ident, self.peer_host, self.host)
        if seg.kind == "rst":
            self._lose(ConnectionResetError("Connection reset by peer"))
        else:
            self._rx.append(seg)
            self._drain_rx()

    def _drain_rx(self) -> None:
        while self._rx and not self._read_paused and not self.lost:
            seg = self._rx.popleft()
            if self.peer is not None:
                self.peer._acked(len(seg.data))
            if self._closing:
                continue
            if seg.kind == "fin":
                if not self.protocol.eof_received():
                    self.close()
            else:
                self.protocol.data_received(seg.data)

    def _acked(self, n: int) -> None:
        self._inflight -= n
        if self._write_paused and self._inflight <= self._low and not self.lost:
            self._write_paused = False
            loop = self.net.loop
            if loop.gens.get(self.host, 0) == self.gen:
                loop.at(loop.now_ns, f"net.{self.conn}>{self.host}", self.host, self._resume_writing)

    def _resume_writing(self) -> None:
        if not self.lost:
            self.protocol.resume_writing()

    def _lose(self, exc: Exception | None) -> None:
        if self.lost:
            return
        self.lost = True
        self._closing = True
        self._rx.clear()
        self.net.forget(self)
        if self.protocol is not None and self.established:
            if exc is not None:
                self.net.loop.emit("conn-lost", self.host, conn=self.conn, error=str(exc))
            self.protocol.connection_lost(exc)


class SimServer(asyncio.AbstractServer):
    """A listening socket on a simulated host."""

    def __init__(self, net: Network, factory: Any, host: str, port: int) -> None:
        self.net = net
        self.factory = factory
        self.host = host
        self.port = port
        self.gen = net.loop.gens.get(host, 0)
        self._serving = False
        self._waiter: asyncio.Future[Any] | None = None

    @property
    def sockets(self) -> tuple[_FakeSocket, ...]:
        return (_FakeSocket((self.net.ip(self.host), self.port)),) if self._serving else ()

    def get_loop(self) -> Any:
        return self.net.loop

    def is_serving(self) -> bool:
        return self._serving

    async def start_serving(self) -> None:
        self._serving = True

    async def serve_forever(self) -> None:
        self._serving = True
        self._waiter = self.net.loop.create_future()
        try:
            await self._waiter
        except asyncio.CancelledError:
            self.close()
            raise

    def close(self) -> None:
        self._serving = False
        self.net.unlisten(self)
        if self._waiter is not None and not self._waiter.done():
            self._waiter.cancel()

    async def wait_closed(self) -> None:
        return None

    async def __aenter__(self) -> SimServer:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.close()


class _FakeSocket:
    def __init__(self, name: Addr) -> None:
        self._name = name

    def getsockname(self) -> Addr:
        return self._name


class SimDatagramTransport(asyncio.DatagramTransport):
    """A bound UDP socket."""

    def __init__(self, net: Network, host: str, port: int, remote: Addr | None) -> None:
        super().__init__()
        self.net = net
        self.host = host
        self.port = port
        self.remote = remote
        self.gen = net.loop.gens.get(host, 0)
        self.protocol: Any = None
        self._closing = False

    def get_extra_info(self, name: str, default: Any = None) -> Any:
        info = {"sockname": (self.net.ip(self.host), self.port), "peername": self.remote}
        return info.get(name, default)

    def is_closing(self) -> bool:
        return self._closing

    def sendto(self, data: Any, addr: Any = None) -> None:
        self.net.loop.require_alive()
        target = addr if addr is not None else self.remote
        if target is None:
            raise ValueError("sendto() needs an address")
        if not self._closing:
            self.net.send_datagram(self, bytes(data), (str(target[0]), int(target[1])))

    def close(self) -> None:
        if not self._closing:
            self._closing = True
            self.net.unbind(self)
            self.net.loop.call_soon(self.protocol.connection_lost, None)

    def abort(self) -> None:
        self.close()

    def deliver(self, data: bytes, source: Addr, ident: int, src_host: str) -> None:
        if self._closing:
            self.net.note_drop(ident, self.host, "closed")
            return
        self.net.note_recv(ident, src_host, self.host)
        self.protocol.datagram_received(data, source)


class Network:
    """All links, listeners and sockets of one simulation."""

    def __init__(self, loop: SimLoop, config: NetConfig) -> None:
        self.loop = loop
        self.config = config
        self.down: set[str] = set()
        self._ips: dict[str, str] = {}
        self._names: dict[str, str] = {}
        self._listeners: dict[tuple[str, int], SimServer] = {}
        self._udp: dict[tuple[str, int], SimDatagramTransport] = {}
        self._ports: dict[str, int] = {}
        self._links: dict[str, int] = {}
        self._cut: set[tuple[str, str]] = set()
        self._conns: list[SimTransport] = []
        self._msg = 0
        loop.network = self

    # -- addressing ------------------------------------------------------------

    def add_host(self, name: str) -> None:
        ip = f"10.0.0.{len(self._ips) + 1}"
        self._ips[name] = ip
        self._names[ip] = name

    def ip(self, host: str) -> str:
        return self._ips[host]

    def resolve(self, address: Any) -> str:
        if address in (None, "", "localhost", "127.0.0.1", "0.0.0.0", "::", "::1"):
            return self.loop.cur_host
        name = str(address)
        if name in self._ips:
            return name
        if name in self._names:
            return self._names[name]
        raise socket.gaierror(socket.EAI_NONAME, f"unknown simulated host {name!r}")

    def getaddrinfo(self, host: Any, port: Any) -> list[Any]:
        ip = self.ip(self.resolve(host))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port or 0)))]

    def _ephemeral(self, host: str) -> int:
        port = self._ports.get(host, 40000)
        self._ports[host] = port + 1
        self.loop.touch(f"ports:{host}", True)
        return port

    # -- faults ------------------------------------------------------------------

    def blocked(self, src: str, dst: str) -> bool:
        return (src, dst) in self._cut

    def partition(self, left: Iterable[str], right: Iterable[str], *, both_ways: bool = True) -> None:
        """Cut links from ``left`` to ``right`` (and back, unless one-way)."""
        a, b = list(left), list(right)
        for x in a:
            for y in b:
                if x != y:
                    self._cut.add((x, y))
                    if both_ways:
                        self._cut.add((y, x))
        self.loop.emit("partition", "sim", left=a, right=b, both_ways=both_ways)

    def heal(self) -> None:
        if self._cut:
            self._cut.clear()
            self.loop.emit("heal", "sim")

    def host_gone(self, host: str, *, reset_peers: bool) -> None:
        """A host stopped: silently (power loss) or with resets (process killed)."""
        self._listeners = {k: v for k, v in self._listeners.items() if k[0] != host}
        self._udp = {k: v for k, v in self._udp.items() if k[0] != host}
        for conn in [c for c in self._conns if c.host == host]:
            conn.lost = True
            self._conns.remove(conn)
            if not reset_peers:
                # A dead machine stops retransmitting what it had not delivered.
                conn._queue = deque(s for s in conn._queue if s.first_try_ns < 0 and s.kind == "data")
            elif conn.peer is not None and not conn.peer.lost:
                conn._queue.clear()
                conn._send("rst", b"")

    def forget(self, conn: SimTransport) -> None:
        if conn in self._conns:
            self._conns.remove(conn)

    def shutdown(self) -> None:
        """The simulation is over: every transport counts as closed."""
        for conn in self._conns:
            conn.lost = True
        for sock in self._udp.values():
            sock._closing = True

    # -- decisions and bookkeeping ------------------------------------------------

    def draw(self, stream: str, n: int, bias: float) -> int:
        self.loop.touch(f"stream:{stream}", True)
        return self.loop.choose(stream, n, bias)

    def latency(self, src: str, dst: str) -> int:
        cfg = self.config
        if src == dst:
            return MS // 100
        v = 0
        if cfg.jitter_ms > 0 and cfg.levels > 1:
            v = self.draw(f"net:{src}>{dst}", cfg.levels, cfg.jitter_bias)
        return int(cfg.latency_ms * MS) + int(cfg.jitter_ms * MS) * v // max(1, cfg.levels - 1)

    def note_send(self, src: str, dst: str, proto: str, data: bytes) -> int:
        self._msg += 1
        self.loop.emit("send", src, id=self._msg, to=dst, proto=proto, n=len(data), text=preview(data))
        return self._msg

    def note_recv(self, ident: int, src: str, dst: str) -> None:
        self.loop.emit("recv", dst, id=ident, src=src)

    def note_drop(self, ident: int, host: str, why: str) -> None:
        self.loop.emit("drop", host, id=ident, why=why)

    # -- TCP ------------------------------------------------------------------------

    async def listen(self, factory: Any, host: Any, port: Any, options: dict[str, Any]) -> SimServer:
        self.loop.require_alive()
        if options.get("ssl") is not None or options.get("sock") is not None:
            raise SeedwrightError("ssl= and sock= are not supported by the simulated network")
        here = self.loop.cur_host
        number = int(port or 0) or self._ephemeral(here)
        if (here, number) in self._listeners:
            raise OSError(98, f"address already in use: {here}:{number}")
        server = SimServer(self, factory, here, number)
        self._listeners[(here, number)] = server
        if options.get("start_serving", True):
            await server.start_serving()
        return server

    def unlisten(self, server: SimServer) -> None:
        if self._listeners.get((server.host, server.port)) is server:
            del self._listeners[(server.host, server.port)]

    async def connect(self, factory: Any, host: Any, port: Any, options: dict[str, Any]) -> tuple[Any, Any]:
        loop = self.loop
        loop.require_alive()
        if options.get("ssl") is not None or options.get("sock") is not None:
            raise SeedwrightError("ssl= and sock= are not supported by the simulated network")
        src, dst = loop.cur_host, self.resolve(host)
        link = f"{src}>{dst}"
        loop.touch(f"link:{link}", True)
        n = self._links.get(link, 0)
        self._links[link] = n + 1
        conn = f"{link}#{n}"
        local = (self.ip(src), self._ephemeral(src))
        client = SimTransport(self, conn, src, local, (self.ip(dst), int(port)), dst)
        done: asyncio.Future[Any] = loop.create_future()
        loop.emit("connect", src, conn=conn, to=dst, port=int(port))
        strand = f"net.{conn}>{src}"
        timeout = loop.at(loop.now_ns + int(self.config.connect_timeout_ms * MS), strand + "!", src,
                          _set_exception, done, TimeoutError("connect timed out"))
        arrival = loop.now_ns + self.latency(src, dst)
        loop.at(arrival, "sim", "sim", self._syn, client, factory, done, strand)
        try:
            pair: tuple[Any, Any] = await done
            return pair
        except BaseException:
            client.lost = True
            if client.peer is not None and not client.peer.lost:
                client._send("rst", b"")
            raise
        finally:
            timeout.cancel()

    def _syn(self, client: SimTransport, factory: Any, done: Any, strand: str) -> None:
        """SYN arrives (inline, while time advances)."""
        src, dst = client.host, client.peer_host
        if self.blocked(src, dst) or dst in self.down:
            return
        server = self._listeners.get((dst, client.remote[1]))
        back = self.loop.now_ns + self.latency(dst, src)
        if server is None or not server.is_serving() or self.loop.gens.get(dst, 0) != server.gen:
            if not self.blocked(dst, src):
                error = ConnectionRefusedError(61, f"Connection refused: {dst}:{client.remote[1]}")
                self.loop.at(back, strand, src, _set_exception, done, error)
            return
        peer = SimTransport(self, client.conn, dst, client.remote, client.local, src)
        client.peer, peer.peer = peer, client
        peer._last_ready = back
        self._conns += [client, peer]
        self.loop.at(self.loop.now_ns, f"net.{client.conn}>{dst}", dst, self._accept, peer, server)
        self.loop.at(back, strand, src, self._syn_ack, client, factory, done)

    def _accept(self, peer: SimTransport, server: SimServer) -> None:
        peer.protocol = server.factory()
        peer.established = True
        peer.protocol.connection_made(peer)

    def _syn_ack(self, client: SimTransport, factory: Any, done: Any) -> None:
        if done.done() or client.lost or self.blocked(client.peer_host, client.host):
            return
        client.protocol = factory()
        client.established = True
        client.protocol.connection_made(client)
        done.set_result((client, client.protocol))

    # -- UDP ------------------------------------------------------------------------

    async def datagram(self, factory: Any, local_addr: Any, remote_addr: Any,
                       options: dict[str, Any]) -> tuple[Any, Any]:
        self.loop.require_alive()
        here = self.loop.cur_host
        port = int(local_addr[1]) if local_addr and local_addr[1] else self._ephemeral(here)
        if (here, port) in self._udp:
            raise OSError(98, f"address already in use: {here}:{port}")
        remote = (str(remote_addr[0]), int(remote_addr[1])) if remote_addr else None
        transport = SimDatagramTransport(self, here, port, remote)
        self._udp[(here, port)] = transport
        transport.protocol = factory()
        transport.protocol.connection_made(transport)
        return transport, transport.protocol

    def unbind(self, transport: SimDatagramTransport) -> None:
        if self._udp.get((transport.host, transport.port)) is transport:
            del self._udp[(transport.host, transport.port)]

    def send_datagram(self, sock: SimDatagramTransport, data: bytes, addr: Addr) -> None:
        src, dst = sock.host, self.resolve(addr[0])
        link = f"{src}>{dst}"
        ident = self.note_send(src, dst, "udp", data)
        self.loop.touch(f"link:{link}", True)
        if self.config.loss > 0 and self.draw(f"loss:{link}", 2, self.config.loss):
            self.note_drop(ident, src, "loss")
            return
        copies = 1
        if self.config.duplicate > 0:
            copies += self.draw(f"dup:{link}", 2, self.config.duplicate)
        for _ in range(copies):
            n = self._links.get(link, 0)
            self._links[link] = n + 1
            when = self.loop.now_ns + self.latency(src, dst)
            self.loop.at(when, "sim", "sim", self._datagram_arrives, data, sock, dst, addr[1], ident, n)

    def _datagram_arrives(
        self, data: bytes, sock: SimDatagramTransport, dst: str, port: int, ident: int, n: int
    ) -> None:
        target = self._udp.get((dst, port))
        if self.blocked(sock.host, dst):
            self.note_drop(ident, dst, "partition")
        elif target is None or dst in self.down or self.loop.gens.get(dst, 0) != target.gen:
            self.note_drop(ident, dst, "no socket")
        else:
            source = (self.ip(sock.host), sock.port)
            strand = f"net.udp.{sock.host}>{dst}#{n}"
            self.loop.at(self.loop.now_ns, strand, dst, target.deliver, data, source, ident, sock.host)


def _set_exception(future: asyncio.Future[Any], exc: BaseException) -> None:
    if not future.done():
        future.set_exception(exc)
