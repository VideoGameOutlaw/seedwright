"""Transaction isolation anomalies, in the style of Elle (Kingsbury and Alvaro).

Histories are lists of transactions over append-only lists
(``["append", key, value]``, ``["r", key, [values]]``) or registers
(``["w", key, value]``, ``["r", key, value]``). Values written to one key are
unique, so every read names its writers. From the reads follow version orders,
from those the dependency graph (ww, wr, rw edges), and a cycle in that graph
is a proof that no serial order explains the history.

For lists the version order of a key is the longest list read. For registers
only what a single transaction witnesses (it read ``v`` and then wrote ``w``) is
used, plus the initial state coming first, so fewer cycles can be proven.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .linear import freeze

WW, WR, RW, RT = "ww", "wr", "rw", "rt"


@dataclass
class Txn:
    """One transaction. ``status`` is ``ok``, ``fail`` (aborted) or ``info`` (unknown)."""

    ident: int
    ops: list[tuple[str, Any, Any]]
    status: str = "ok"
    process: str = ""
    call: int = 0
    ret: int | None = None


@dataclass
class Anomaly:
    """A named anomaly with the transactions involved and the reason."""

    kind: str
    txns: list[int]
    detail: str


@dataclass
class TxnReport:
    """Anomalies found, and the strongest isolation level they leave possible."""

    anomalies: list[Anomaly]
    edges: dict[tuple[int, int], set[str]] = field(default_factory=dict)

    @property
    def kinds(self) -> set[str]:
        return {a.kind for a in self.anomalies}

    @property
    def strongest(self) -> str:
        k = self.kinds
        if k & {"G0", "duplicate-elements", "incompatible-order"}:
            return "none"
        if k & {"G1a", "G1b", "G1c"}:
            return "read-uncommitted"
        if k & {"G-single", "internal"}:
            return "read-committed"
        if "G2" in k:
            return "snapshot-isolation (possibly)"
        return "strict-serializable" if not k & {"realtime"} else "serializable"


Graph = dict[int, dict[int, set[str]]]


def _key(k: Any) -> Any:
    return freeze(k)


class _Analysis:
    def __init__(self, txns: list[Txn], kind: str) -> None:
        self.txns = {t.ident: t for t in txns}
        self.kind = kind
        self.write = "append" if kind == "list" else "w"
        self.anomalies: list[Anomaly] = []
        self.writer: dict[tuple[Any, Any], tuple[int, bool]] = {}  # -> (txn, is last write of key)
        self.graph: Graph = {}

    def add(self, kind: str, txns: Iterable[int], detail: str) -> None:
        self.anomalies.append(Anomaly(kind, list(txns), detail))

    def edge(self, a: int, b: int, label: str) -> None:
        if a != b:
            self.graph.setdefault(a, {}).setdefault(b, set()).add(label)

    def index_writes(self) -> None:
        for t in self.txns.values():
            last: dict[Any, Any] = {}
            for f, k, v in t.ops:
                if f == self.write:
                    last[_key(k)] = freeze(v)
            for f, k, v in t.ops:
                if f != self.write:
                    continue
                slot = (_key(k), freeze(v))
                if slot in self.writer:
                    raise ValueError(f"value {v!r} is written twice to key {k!r}; writes must be unique")
                self.writer[slot] = (t.ident, last[slot[0]] == slot[1])

    def internal(self, t: Txn) -> None:
        """A transaction must see its own earlier reads and writes."""
        state: dict[Any, Any] = {}  # list: (base or None, appended); register: value
        for f, k, v in t.ops:
            key = _key(k)
            if self.kind == "list":
                base, tail = state.get(key, (None, ()))
                if f == self.write:
                    state[key] = (base, (*tail, freeze(v)))
                    continue
                got = tuple(freeze(x) for x in v)
                bad = (got != base + tail) if base is not None else (got[len(got) - len(tail):] != tail)
                if bad:
                    self.add("internal", [t.ident], f"T{t.ident} read {k!r} = {list(got)!r}, "
                             f"which contradicts its own earlier operations")
                state[key] = (got, ())
            else:
                value = freeze(v)
                if f != self.write and key in state and state[key] != value:
                    self.add("internal", [t.ident], f"T{t.ident} read {k!r} = {v!r}, expected {state[key]!r}")
                state[key] = value

    def external_reads(self, t: Txn) -> list[tuple[Any, Any]]:
        """Reads that show other transactions' state: first read per key, no own write before."""
        seen: set[Any] = set()
        out = []
        for f, k, v in t.ops:
            key = _key(k)
            if f == "r" and key not in seen:
                out.append((key, v))
            seen.add(key)
        return out

    def observed(self) -> set[int]:
        """Unknown transactions whose writes were read: they did commit."""
        seen: set[int] = set()
        for t in self.txns.values():
            if t.status != "ok":
                continue
            for f, k, v in t.ops:
                if f != "r":
                    continue
                for x in v if self.kind == "list" else [v]:
                    w = self.writer.get((_key(k), freeze(x)))
                    if w is not None:
                        seen.add(w[0])
        return seen

    def run(self, realtime: bool) -> TxnReport:
        self.index_writes()
        seen = self.observed()
        live = [t for t in self.txns.values() if t.status == "ok" or (t.status == "info" and t.ident in seen)]
        self.live = {t.ident for t in live}
        for t in live:
            if t.status == "ok":
                self.internal(t)
                self.dirty_reads(t)
        if self.kind == "list":
            self.list_edges(live)
        else:
            self.register_edges(live)
        self.cycles(self.graph)
        if realtime and not self.anomalies:
            self.realtime(live)
        edges = {(a, b): set(ls) for a, m in self.graph.items() for b, ls in m.items()}
        return TxnReport(self.anomalies, edges)

    def dirty_reads(self, t: Txn) -> None:
        for f, k, v in t.ops:
            if f != "r":
                continue
            key = _key(k)
            values = [freeze(x) for x in v] if self.kind == "list" else ([] if v is None else [freeze(v)])
            if len(set(values)) != len(values):
                self.add("duplicate-elements", [t.ident], f"T{t.ident} read {k!r} = {values!r}")
            for i, x in enumerate(values):
                w = self.writer.get((key, x))
                if w is None:
                    self.add("G1a", [t.ident], f"T{t.ident} read {x!r} from {k!r}, which nobody wrote")
                    continue
                if self.txns[w[0]].status == "fail":
                    self.add("G1a", [t.ident, w[0]], f"T{t.ident} read {x!r} from {k!r}, "
                             f"written by aborted T{w[0]}")
                if i == len(values) - 1 and not w[1] and w[0] != t.ident:
                    self.add("G1b", [t.ident, w[0]], f"T{t.ident} read {x!r} from {k!r}, "
                             f"an intermediate version of T{w[0]}")

    def list_edges(self, live: list[Txn]) -> None:
        order: dict[Any, tuple[Any, ...]] = {}
        reads: dict[Any, list[tuple[int, tuple[Any, ...]]]] = {}
        for t in live:
            if t.status != "ok":
                continue
            for f, k, v in t.ops:
                if f == "r":
                    got = tuple(freeze(x) for x in v)
                    reads.setdefault(_key(k), []).append((t.ident, got))
                    if len(got) > len(order.get(_key(k), ())):
                        order[_key(k)] = got
        for key, items in reads.items():
            for ident, got in items:
                if order.get(key, ())[: len(got)] != got:
                    self.add("incompatible-order", [ident], f"reads of {key!r} disagree: "
                             f"{list(got)!r} is not a prefix of {list(order[key])!r}")
        for t in live:
            if t.status == "ok":
                for key, v in self.external_reads(t):
                    self.list_read_edges(t.ident, key, tuple(freeze(x) for x in v), order.get(key, ()))
        for key, values in order.items():
            chain = [self.writer[(key, x)][0] for x in values if (key, x) in self.writer]
            chain = [w for w in chain if w in self.live]
            for a, b in zip(chain, chain[1:], strict=False):
                self.edge(a, b, WW)
        self.unread_appends(order)

    def unread_appends(self, order: dict[Any, tuple[Any, ...]]) -> None:
        """A committed append absent from the longest read comes after everything in it."""
        full: dict[Any, list[int]] = {}  # readers that saw the longest list
        for t in self.txns.values():
            if t.status == "ok":
                for key, v in self.external_reads(t):
                    if tuple(freeze(y) for y in v) == order.get(key, ()):
                        full.setdefault(key, []).append(t.ident)
        present = {(key, x) for key, values in order.items() for x in values}
        for (key, x), (w, _) in self.writer.items():
            if w not in self.live or (key, x) in present:
                continue
            if order.get(key):
                last = self.writer.get((key, order[key][-1]))
                if last is not None and last[0] in self.live:
                    self.edge(last[0], w, WW)
            for reader in full.get(key, ()):
                self.edge(reader, w, RW)

    def list_read_edges(self, ident: int, key: Any, got: tuple[Any, ...], order: tuple[Any, ...]) -> None:
        if order[: len(got)] != got:
            return
        if got:
            w = self.writer.get((key, got[-1]))
            if w is not None and w[0] in self.live:
                self.edge(w[0], ident, WR)
        for x in order[len(got) :]:
            w = self.writer.get((key, x))
            if w is not None and w[0] in self.live:
                # The next version. When the reader itself installed it, the version
                # after its own last one is already reached through ww.
                self.edge(ident, w[0], RW)
                break

    def register_edges(self, live: list[Txn]) -> None:
        readers: dict[tuple[Any, Any], list[int]] = {}
        follows: dict[tuple[Any, Any], set[Any]] = {}
        for t in live:
            if t.status != "ok":
                continue
            for key, v in self.external_reads(t):
                value = freeze(v)
                readers.setdefault((key, value), []).append(t.ident)
                writes = [freeze(x) for f, k, x in t.ops if f == "w" and _key(k) == key]
                if writes:
                    follows.setdefault((key, value), set()).add(writes[-1])
        for (key, x), (w, final) in self.writer.items():
            if w in self.live and final:
                # Every write replaces the initial state.
                follows.setdefault((key, None), set()).add(x)
        for (key, value), idents in readers.items():
            source = self.writer.get((key, value))
            for r in idents:
                if source is not None and source[0] in self.live:
                    self.edge(source[0], r, WR)
                for nxt in follows.get((key, value), ()):
                    self.edge(r, self.writer[(key, nxt)][0], RW)
        for (key, value), nexts in follows.items():
            source = self.writer.get((key, value))
            if source is not None and source[0] in self.live:
                for nxt in nexts:
                    self.edge(source[0], self.writer[(key, nxt)][0], WW)

    # -- cycles ---------------------------------------------------------------------

    def cycles(self, graph: Graph) -> None:
        for component in sccs(graph, {WW, WR, RW}):
            inside = set(component)
            self.component_cycle(graph, inside, "G0", {WW}, WW)
            self.component_cycle(graph, inside, "G1c", {WW, WR}, WR)
            self.component_cycle(graph, inside, "G-single", {WW, WR}, RW)
            self.component_cycle(graph, inside, "G2", {WW, WR, RW}, RW)

    def component_cycle(self, graph: Graph, inside: set[int], kind: str, labels: set[str], first: str) -> None:
        """A shortest cycle: one ``first`` edge, then a path over ``labels``.

        G2 is reported for an rw edge that lies on a cycle but on none whose
        other edges are all ww or wr, so each such cycle has two or more rw edges.
        """
        best: list[int] | None = None
        for a in sorted(inside):
            for b, have in sorted(graph.get(a, {}).items()):
                if first not in have or b not in inside:
                    continue
                if kind == "G2" and path(graph, b, a, {WW, WR}, inside) is not None:
                    continue
                back = path(graph, b, a, labels, inside)
                if back is not None and (best is None or len(back) + 1 < len(best)):
                    best = [a, *back]
        if best is not None:
            self.add(kind, best[:-1], describe_cycle(graph, best, first, labels))

    def realtime(self, live: list[Txn]) -> None:
        """Serializable so far: does real time add a cycle (a stale read)?"""
        graph: Graph = {a: {b: set(ls) for b, ls in m.items()} for a, m in self.graph.items()}
        done = [t for t in live if t.ret is not None]
        for a in done:
            for b in live:
                if a.ret is not None and a.ret < b.call:
                    graph.setdefault(a.ident, {}).setdefault(b.ident, set()).add(RT)
        for component in sccs(graph, {WW, WR, RW, RT}):
            inside = set(component)
            for u in sorted(inside):
                for v, have in sorted(graph.get(u, {}).items()):
                    if v in inside and have & {WW, WR, RW}:
                        back = path(graph, v, u, {WW, WR, RW, RT}, inside)
                        if back is not None:
                            cycle = [u, *back]
                            self.add("realtime", cycle[:-1],
                                     describe_cycle(graph, cycle, "", {WW, WR, RW, RT}))
                            return


def describe_cycle(graph: Graph, cycle: list[int], first: str, labels: set[str]) -> str:
    parts = [f"T{cycle[0]}"]
    for i, (a, b) in enumerate(zip(cycle, cycle[1:], strict=False)):
        have = graph[a][b]
        label = first if i == 0 and first else min(have & labels)
        parts.append(f" -{label}-> T{b}")
    return "".join(parts)


def path(graph: Graph, src: int, dst: int, labels: set[str], inside: set[int]) -> list[int] | None:
    """Shortest path from ``src`` to ``dst`` over edges with one of ``labels``."""
    prev: dict[int, int] = {src: src}
    queue = deque([src])
    while queue:
        a = queue.popleft()
        if a == dst:
            out = [a]
            while out[-1] != src:
                out.append(prev[out[-1]])
            return out[::-1]
        for b, have in sorted(graph.get(a, {}).items()):
            if b not in prev and b in inside and have & labels:
                prev[b] = a
                queue.append(b)
    return None


def sccs(graph: Graph, labels: set[str]) -> list[list[int]]:
    """Strongly connected components with at least two nodes (iterative Tarjan)."""
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    on: set[int] = set()
    stack: list[int] = []
    out: list[list[int]] = []
    for root in sorted(graph):
        if root in index:
            continue
        index[root] = low[root] = len(index)
        stack.append(root)
        on.add(root)
        work = [(root, iter(sorted(graph.get(root, {}))))]
        while work:
            a, it = work[-1]
            for b in it:
                if not graph[a][b] & labels:
                    continue
                if b not in index:
                    index[b] = low[b] = len(index)
                    stack.append(b)
                    on.add(b)
                    work.append((b, iter(sorted(graph.get(b, {})))))
                    break
                if b in on:
                    low[a] = min(low[a], index[b])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[a])
                if low[a] == index[a]:
                    component = []
                    while True:
                        b = stack.pop()
                        on.discard(b)
                        component.append(b)
                        if b == a:
                            break
                    if len(component) > 1:
                        out.append(component)
    return out


def check_transactions(txns: list[Txn], kind: str = "list", realtime: bool = False) -> TxnReport:
    """Find anomalies; ``kind`` is ``list`` (append) or ``register``."""
    if kind not in ("list", "register"):
        raise ValueError("kind must be 'list' or 'register'")
    return _Analysis(txns, kind).run(realtime)


def txns_from_records(records: list[dict[str, Any]]) -> list[Txn]:
    """Pair ``invoke`` records with ``ok``/``fail``/``info`` ones (f is ``txn``)."""
    open_txns: dict[str, Txn] = {}
    out: list[Txn] = []
    for i, r in enumerate(records):
        kind, process = r.get("type"), str(r.get("process"))
        value = r.get("value")
        if kind not in ("invoke", "ok", "fail", "info"):
            raise ValueError(f"record {i + 1}: unknown type {kind!r}")
        if not isinstance(value, list):
            raise ValueError(f"record {i + 1}: value must be a list of micro-operations")
        for op in value:
            if not isinstance(op, list) or len(op) != 3 or op[0] not in ("r", "w", "append"):
                raise ValueError(f"record {i + 1}: bad micro-operation {op!r}")
        ops = [(str(f), k, v) for f, k, v in value]
        if kind == "invoke":
            if process in open_txns:
                raise ValueError(f"record {i + 1}: process {process} already has an open transaction")
            txn = Txn(len(out), ops, "info", process, i)
            open_txns[process] = txn
            out.append(txn)
            continue
        done = open_txns.pop(process, None)
        if done is None:
            raise ValueError(f"record {i + 1}: {kind} for process {process} without an invoke")
        done.status = str(kind)
        if kind == "ok":
            done.ret = i
            done.ops = ops
    for t in out:
        if t.status != "ok":
            # The results of unfinished reads are unknown.
            t.ops = [op for op in t.ops if op[0] != "r"]
    return out
