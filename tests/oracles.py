"""Slow, obviously correct reference checkers and random input generators."""

from __future__ import annotations

import asyncio
import itertools
import random
from typing import Any

from seedwright import Cell, Operation, Point, Txn
from seedwright.linear import Model
from seedwright.ltl import INF, Formula

# -- linearizability ---------------------------------------------------------------


def brute_linearizable(model: Model, ops: list[Operation]) -> bool:
    """Try every order of every subset that keeps all completed operations."""
    completed = [op for op in ops if op.ret is not None]
    pending = [op for op in ops if op.ret is None]
    for r in range(len(pending) + 1):
        for extra in itertools.combinations(pending, r):
            for order in itertools.permutations(completed + list(extra)):
                if _respects_time(order) and _legal(model, order):
                    return True
    return False


def _respects_time(order: tuple[Operation, ...]) -> bool:
    for i, a in enumerate(order):
        for b in order[i + 1 :]:
            if b.ret is not None and b.ret < a.call:
                return False
    return True


def _legal(model: Model, order: tuple[Operation, ...]) -> bool:
    state = model.init()
    for op in order:
        ok, state = model.step(state, op)
        if not ok:
            return False
    return True


def random_history(rng: random.Random, kind: str, n: int) -> list[Operation]:
    """Overlapping operations; results come from a hidden run and are sometimes wrong."""
    times = list(range(2 * n))
    rng.shuffle(times)
    ops: list[Operation] = []
    state: Any = {"register": None, "counter": 0, "queue": []}[kind]
    for i in range(n):
        a, b = sorted(times[2 * i : 2 * i + 2])
        if rng.random() < 0.6:  # short intervals make more order
            b = min(b, a + rng.randint(1, 4)) if a + 1 not in times else b
        ops.append(Operation(str(i), "", None, a, b))
    used: set[int] = set()
    for op in ops:  # keep times unique
        while op.call in used:
            op.call += 2 * n
        used.add(op.call)
        while op.ret in used or op.ret <= op.call:
            op.ret += 1
        used.add(op.ret)
    for op in sorted(ops, key=lambda o: rng.uniform(o.call, o.ret)):
        if kind == "register":
            op.f = rng.choice(["read", "write", "cas"])
            if op.f == "read":
                op.result = state
            elif op.f == "write":
                op.value = state = rng.randrange(3)
            else:
                op.value = [rng.randrange(3), rng.randrange(3)]
                op.result = state == op.value[0]
                state = op.value[1] if op.result else state
        elif kind == "counter":
            op.f = rng.choice(["add", "read"])
            if op.f == "add":
                op.value = rng.choice([1, 2])
                state += op.value
            else:
                op.result = state
        else:
            op.f = rng.choice(["enqueue", "dequeue"])
            if op.f == "enqueue":
                op.value = rng.randrange(3)
                state = [*state, op.value]
            else:
                op.result = state[0] if state else None
                state = state[1:]
        if rng.random() < 0.15 and op.f in ("read", "dequeue"):
            op.result = rng.choice([None, 0, 1, 2]) if kind != "counter" else rng.randrange(6)
        if rng.random() < 0.15 and op.f == "cas":
            op.result = not op.result
        if rng.random() < 0.12:
            op.ret = None
    return ops


# -- transactions --------------------------------------------------------------------


def random_txns(rng: random.Random, n: int, keys: int, final_reads: bool) -> list[Txn]:
    """List-append transactions whose reads are prefixes of hidden version orders."""
    plans: list[list[tuple[str, int]]] = []
    value = itertools.count(1)
    appends: dict[int, list[tuple[int, int]]] = {k: [] for k in range(keys)}
    for t in range(n):
        plan = []
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(keys)
            plan.append(("append" if rng.random() < 0.5 else "r", k))
        plans.append(plan)
    ids: list[list[int]] = [[next(value) if f == "append" else 0 for f, _ in plan] for plan in plans]
    for t, plan in enumerate(plans):
        for (f, k), v in zip(plan, ids[t], strict=True):
            if f == "append":
                appends[k].append((t, v))
    order: dict[int, list[int]] = {}
    for k, items in appends.items():
        ts = sorted({t for t, _ in items}, key=lambda _: rng.random())
        order[k] = [v for t in ts for u, v in items if u == t]
    owner = {v: t for items in appends.values() for t, v in items}
    txns = []
    for t, plan in enumerate(plans):
        ops: list[tuple[str, Any, Any]] = []
        view: dict[int, list[int]] = {}
        for (f, k), v in zip(plan, ids[t], strict=True):
            if k not in view:
                foreign = [x for x in order[k] if owner[x] != t]
                first_own = next((i for i, x in enumerate(order[k]) if owner[x] == t), len(order[k]))
                writes_k = any(g == "append" and q == k for g, q in plan)
                cut = min(first_own, len(foreign)) if writes_k and rng.random() < 0.6 else rng.randint(
                    0, len(foreign))
                if writes_k and f == "append":
                    cut = first_own  # what it appends to is settled by the version order
                view[k] = foreign[:cut]
            if f == "append":
                view[k] = [*view[k], v]
                ops.append((f, k, v))
            else:
                ops.append((f, k, list(view[k])))
        txns.append(Txn(t, ops))
    if final_reads:
        txns += [Txn(n + k, [("r", k, list(order[k]))]) for k in range(keys)]
    return txns


def serializable(txns: list[Txn], kind: str = "list") -> bool:
    """Try every serial order."""
    for order in itertools.permutations(txns):
        state: dict[Any, Any] = {}
        if all(_apply(state, op, kind) for t in order for op in t.ops):
            return True
    return False


def _apply(state: dict[Any, Any], op: tuple[str, Any, Any], kind: str) -> bool:
    f, k, v = op
    if f == "append":
        state[k] = [*state.get(k, []), v]
        return True
    if f == "w":
        state[k] = v
        return True
    return bool(state.get(k, [] if kind == "list" else None) == v)


def dsg_kinds(txns: list[Txn], order: dict[Any, list[int]]) -> set[str]:
    """Adya's definitions, literally: build the graph, enumerate all simple cycles."""
    writer = {(k, v): t.ident for t in txns for f, k, v in t.ops if f == "append"}
    edges: dict[tuple[int, int], set[str]] = {}

    def add(a: int, b: int, label: str) -> None:
        if a != b:
            edges.setdefault((a, b), set()).add(label)

    for k, values in order.items():
        for x, y in itertools.pairwise(values):
            add(writer[(k, x)], writer[(k, y)], "ww")
    for t in txns:
        touched: set[Any] = set()
        for f, k, v in t.ops:
            if f == "r" and k not in touched:
                if v:
                    add(writer[(k, v[-1])], t.ident, "wr")
                if len(v) < len(order.get(k, [])):
                    add(t.ident, writer[(k, order[k][len(v)])], "rw")
            touched.add(k)
    kinds: set[str] = set()
    all_rw: set[tuple[int, int]] = set()
    single: set[tuple[int, int]] = set()
    for cycle in _simple_cycles(sorted({x for e in edges for x in e}), set(edges)):
        for labels in itertools.product(*(sorted(edges[e]) for e in cycle)):
            rw = [e for e, label in zip(cycle, labels, strict=True) if label == "rw"]
            if not rw:
                kinds.add("G1c" if "wr" in labels else "G0")
            elif len(rw) == 1:
                kinds.add("G-single")
                single.add(rw[0])
            all_rw.update(rw)
    if all_rw - single:
        kinds.add("G2")
    return kinds


def _simple_cycles(nodes: list[int], edges: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = []

    def grow(path: list[int]) -> None:
        for b in nodes:
            if (path[-1], b) not in edges:
                continue
            if b == path[0]:
                out.append(list(itertools.pairwise([*path, b])))
            elif b > path[0] and b not in path:
                grow([*path, b])

    for a in nodes:
        grow([a])
    return out


# -- temporal logic ---------------------------------------------------------------------


def naive(f: Formula, trace: list[Point], i: int) -> bool:
    """The textbook definition, quantifier by quantifier."""
    n = len(trace)
    sub = f.args

    def ahead(j: int) -> bool:
        return f.lo <= trace[j].t - trace[i].t <= f.hi

    def behind(j: int) -> bool:
        return f.lo <= trace[i].t - trace[j].t <= f.hi

    match f.op:
        case "true":
            return True
        case "false":
            return False
        case "atom":
            return bool(trace[i].state.get(f.atom[0], False))
        case "!":
            return not naive(sub[0], trace, i)
        case "&":
            return naive(sub[0], trace, i) and naive(sub[1], trace, i)
        case "|":
            return naive(sub[0], trace, i) or naive(sub[1], trace, i)
        case "->":
            return not naive(sub[0], trace, i) or naive(sub[1], trace, i)
        case "<->":
            return naive(sub[0], trace, i) == naive(sub[1], trace, i)
        case "X":
            return i + 1 < n and naive(sub[0], trace, i + 1)
        case "WX":
            return i + 1 >= n or naive(sub[0], trace, i + 1)
        case "Y":
            return i > 0 and naive(sub[0], trace, i - 1)
        case "F":
            return any(ahead(j) and naive(sub[0], trace, j) for j in range(i, n))
        case "G":
            return all(not ahead(j) or naive(sub[0], trace, j) for j in range(i, n))
        case "O":
            return any(behind(j) and naive(sub[0], trace, j) for j in range(i + 1))
        case "H":
            return all(not behind(j) or naive(sub[0], trace, j) for j in range(i + 1))
        case "U":
            return any(ahead(j) and naive(sub[1], trace, j)
                       and all(naive(sub[0], trace, k) for k in range(i, j)) for j in range(i, n))
        case "R":
            return all(not ahead(j) or naive(sub[1], trace, j)
                       or any(naive(sub[0], trace, k) for k in range(i, j)) for j in range(i, n))
        case "W":
            until = Formula("U", sub)
            return naive(until, trace, i) or all(naive(sub[0], trace, j) for j in range(i, n))
        case "S":
            return any(behind(j) and naive(sub[1], trace, j)
                       and all(naive(sub[0], trace, k) for k in range(j + 1, i + 1)) for j in range(i + 1))
    raise AssertionError(f.op)


def random_formula(rng: random.Random, depth: int) -> Formula:
    if depth == 0 or rng.random() < 0.15:
        return Formula("atom", atom=(rng.choice("pqr"), "", None))
    op = rng.choice(["!", "&", "|", "->", "<->", "X", "WX", "Y", "F", "G", "O", "H", "U", "R", "W", "S"])
    lo, hi = 0, INF
    if op in ("F", "G", "O", "H", "U", "R", "S") and rng.random() < 0.6:
        lo = rng.randrange(4)
        hi = INF if rng.random() < 0.2 else lo + rng.randrange(5)
    arity = 2 if op in ("&", "|", "->", "<->", "U", "R", "W", "S") else 1
    return Formula(op, tuple(random_formula(rng, depth - 1) for _ in range(arity)), lo, hi)


def random_trace(rng: random.Random, n: int) -> list[Point]:
    t, out = 0, []
    for _ in range(n):
        t += rng.choice([0, 1, 1, 2, 3])
        out.append(Point(t, {v: rng.random() < 0.5 for v in "pqr"}))
    return out


# -- concurrent programs ----------------------------------------------------------------


def random_program(rng: random.Random) -> Any:
    """A small program over cells, a lock, a queue and an event; returns its final state."""
    tasks = rng.randint(2, 3)
    cells = rng.randint(1, 3)
    kinds = ["r", "w", "y", "inc", "lock", "put", "get", "set", "wait"]
    plans = [[(rng.choice(kinds), rng.randrange(cells)) for _ in range(rng.randint(1, 3 if tasks == 3 else 4))]
             for _ in range(tasks)]

    async def main() -> Any:
        state = [Cell(0) for _ in range(cells)]
        lock, queue, event = asyncio.Lock(), asyncio.Queue(), asyncio.Event()
        seen: list[list[Any]] = [[] for _ in range(tasks)]

        async def worker(i: int) -> None:
            for op, c in plans[i]:
                if op == "r":
                    seen[i].append(state[c].get())
                elif op == "w":
                    state[c].set(i * 10 + len(seen[i]) + 1)
                elif op == "inc":
                    v = state[c].get()
                    await asyncio.sleep(0)
                    state[c].set(v + 1)
                elif op == "lock":
                    async with lock:
                        v = state[c].get()
                        await asyncio.sleep(0)
                        state[c].set(v + 1)
                elif op == "put":
                    queue.put_nowait(i)
                elif op == "get":
                    seen[i].append(queue.get_nowait() if not queue.empty() else None)
                elif op == "set":
                    event.set()
                elif op == "wait":
                    try:
                        async with asyncio.timeout(0.5):
                            await event.wait()
                        seen[i].append("woken")
                    except TimeoutError:
                        seen[i].append("timeout")
                if op in ("r", "w", "y", "put", "get", "set"):
                    await asyncio.sleep(0)

        async with asyncio.TaskGroup() as group:
            for i in range(tasks):
                group.create_task(worker(i))
        return tuple(c.get() for c in state), tuple(map(tuple, seen)), queue.qsize()

    return main
