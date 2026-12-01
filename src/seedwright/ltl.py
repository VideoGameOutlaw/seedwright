"""Temporal logic over finite timed traces (LTLf with past, MTL intervals).

Grammar, loosest binding first::

    f ::= f <-> f | f -> f | f '|' f | f & f | f U[I] f | f R[I] f | f W f | f S[I] f
        | ! f | X f | WX f | Y f | F[I] f | G[I] f | O[I] f | H[I] f | ( f ) | atom
    I ::= [a,b]   times with a unit (ms, s); b may be inf
    atom ::= true | false | path | path (== | != | < | <= | > | >=) literal

``X`` needs a next position, ``WX`` ("weak next") does not. ``O``/``H``/``S``/``Y``
are the past mirrors of ``F``/``G``/``U``/``X``. A path such as ``node1.role`` reads
nested dictionaries; a missing value makes every comparison false.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

INF = 1 << 62


class Point(NamedTuple):
    """One position of a trace: a time in nanoseconds and the state there."""

    t: int
    state: dict[str, Any]


@dataclass(frozen=True)
class Formula:
    """A syntax-tree node. ``op`` is the operator, ``lo``/``hi`` its time window."""

    op: str
    args: tuple[Formula, ...] = ()
    lo: int = 0
    hi: int = INF
    atom: tuple[str, str, Any] = ("", "", None)

    def __str__(self) -> str:
        if self.op == "atom":
            path, rel, value = self.atom
            return f"{path} {rel} {value!r}" if rel else path
        if self.op in ("true", "false"):
            return self.op
        window = "" if (self.lo, self.hi) == (0, INF) else (
            f"[{self.lo}ns,{'inf' if self.hi >= INF else f'{self.hi}ns'}]")
        if len(self.args) == 1:
            return f"{self.op}{window} ({self.args[0]})"
        return f"({self.args[0]}) {self.op}{window} ({self.args[1]})"


_TOKEN = re.compile(
    r"\s*(?:(?P<num>-?\d+(?:\.\d+)?)(?P<unit>ms|us|ns|s)?(?![A-Za-z_])"
    r"|(?P<str>'[^']*'|\"[^\"]*\")"
    r"|(?P<op><->|->|==|!=|<=|>=|[!&|()\[\],<>])"
    r"|(?P<name>[A-Za-z_](?:\w|-(?=\w))*(?:\.\w(?:\w|-(?=\w))*)*))"
)
_UNITS = {"ns": 1, "us": 1000, "ms": 1_000_000, "s": 1_000_000_000, "": 1_000_000_000}
_UNARY = ("X", "WX", "Y", "F", "G", "O", "H")
_BINARY = ("U", "R", "W", "S")
_TIMED = ("F", "G", "O", "H", "U", "R", "S")


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str, str]] = []
        pos = 0
        text = text.rstrip()
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if m is None:
                raise ValueError(f"cannot read formula at {text[pos:pos + 12]!r}")
            kind = str(m.lastgroup if m.lastgroup != "unit" else "num")
            self.tokens.append((kind, str(m.group(kind)), m.group("unit") or ""))
            pos = m.end()
        self.i = 0

    def peek(self) -> tuple[str, str]:
        return self.tokens[self.i][:2] if self.i < len(self.tokens) else ("end", "end of formula")

    def take(self, value: str | None = None) -> tuple[str, str, str]:
        kind, text = self.peek()
        if kind == "end" or (value is not None and text != value):
            raise ValueError(f"expected {value or 'more'}, found {text}")
        self.i += 1
        return self.tokens[self.i - 1]

    def accept(self, *values: str) -> str | None:
        kind, text = self.peek()
        if kind in ("op", "name") and text in values:
            self.i += 1
            return text
        return None

    def iff(self) -> Formula:
        left = self.implies()
        while self.accept("<->"):
            right = self.implies()
            left = Formula("<->", (left, right))
        return left

    def implies(self) -> Formula:
        left = self.either()
        if self.accept("->"):
            return Formula("->", (left, self.implies()))
        return left

    def either(self) -> Formula:
        left = self.both()
        while self.accept("|"):
            left = Formula("|", (left, self.both()))
        return left

    def both(self) -> Formula:
        left = self.until()
        while self.accept("&"):
            left = Formula("&", (left, self.until()))
        return left

    def until(self) -> Formula:
        left = self.unary()
        op = self.accept(*_BINARY)
        if op is None:
            return left
        lo, hi = self.window(op)
        return Formula(op, (left, self.until()), lo, hi)

    def window(self, op: str) -> tuple[int, int]:
        if op not in _TIMED or not self.accept("["):
            return 0, INF
        lo = self.duration()
        self.take(",")
        hi = self.duration()
        self.take("]")
        if lo > hi:
            raise ValueError(f"empty interval after {op}")
        return lo, hi

    def duration(self) -> int:
        if self.accept("inf"):
            return INF
        kind, text, unit = self.take()
        if kind != "num" or text.startswith("-"):
            raise ValueError(f"expected a duration, found {text}")
        return round(float(text) * _UNITS[unit])

    def unary(self) -> Formula:
        if self.accept("!"):
            return Formula("!", (self.unary(),))
        op = self.accept(*_UNARY)
        if op is not None:
            lo, hi = self.window(op)
            return Formula(op, (self.unary(),), lo, hi)
        if self.accept("("):
            inner = self.iff()
            self.take(")")
            return inner
        return self.atom()

    def atom(self) -> Formula:
        kind, text, _ = self.take()
        if kind != "name" or text in _BINARY:
            raise ValueError(f"expected a proposition, found {text}")
        if text in ("true", "false"):
            return Formula(text)
        rel = self.accept("==", "!=", "<=", ">=", "<", ">")
        if rel is None:
            return Formula("atom", atom=(text, "", None))
        return Formula("atom", atom=(text, rel, self.literal()))

    def literal(self) -> Any:
        kind, text, unit = self.take()
        if kind == "num":
            if unit:
                raise ValueError("a literal has no unit")
            return float(text) if "." in text else int(text)
        if kind == "str":
            return text[1:-1]
        if kind == "name":
            return {"true": True, "false": False, "null": None}.get(text, text)
        raise ValueError(f"expected a literal, found {text}")


def parse(text: str) -> Formula:
    """Parse a formula; raises ``ValueError`` with a readable message."""
    parser = _Parser(text)
    formula = parser.iff()
    if parser.peek()[0] != "end":
        raise ValueError(f"unexpected {parser.peek()[1]}")
    return formula


def eval_atom(atom: tuple[str, str, Any], state: dict[str, Any]) -> bool:
    path, rel, want = atom
    value: Any = state.get(path) if path in state else _lookup(path, state)
    if rel == "":
        return bool(value) if value is not _MISSING else False
    if value is _MISSING:
        return False
    if rel in ("==", "!="):
        same = type(value) is type(want) and value == want if isinstance(value, bool) or isinstance(
            want, bool) else value == want
        return bool(same) is (rel == "==")
    try:
        return bool({"<": lambda: value < want, "<=": lambda: value <= want,
                     ">": lambda: value > want, ">=": lambda: value >= want}[rel]())
    except TypeError:
        return False


_MISSING = object()


def _lookup(path: str, state: dict[str, Any]) -> Any:
    value: Any = state
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def evaluate(formula: Formula, trace: Sequence[Point]) -> list[bool]:
    """Truth at every position, in O(size * n log n)."""
    if any(b.t < a.t for a, b in zip(trace, trace[1:], strict=False)):
        raise ValueError("trace times must not decrease")
    return _Evaluator(trace).eval(formula)


def holds(formula: Formula, trace: Sequence[Point]) -> bool:
    """Whether the formula holds at the first position (true on an empty trace)."""
    return evaluate(formula, trace)[0] if trace else True


class _Evaluator:
    def __init__(self, trace: Sequence[Point]) -> None:
        self.trace = trace
        self.times = [p.t for p in trace]
        self.n = len(trace)
        self.memo: dict[int, list[bool]] = {}  # by identity: the atoms x == 1 and x == true compare equal

    def eval(self, f: Formula) -> list[bool]:
        got = self.memo.get(id(f))
        if got is None:
            got = self.memo[id(f)] = self.compute(f)
        return got

    def compute(self, f: Formula) -> list[bool]:
        n = self.n
        if f.op == "true":
            return [True] * n
        if f.op == "false":
            return [False] * n
        if f.op == "atom":
            return [eval_atom(f.atom, p.state) for p in self.trace]
        a = self.eval(f.args[0])
        if f.op == "!":
            return [not x for x in a]
        if f.op in ("X", "WX"):
            return [*a[1:], f.op == "WX"] if n else []
        if f.op == "Y":
            return [False, *a[:-1]] if n else []
        yes = [True] * n
        if f.op == "F":
            return self.until(yes, a, f.lo, f.hi)
        if f.op == "G":
            return [not x for x in self.until(yes, [not x for x in a], f.lo, f.hi)]
        if f.op == "O":
            return self.since(yes, a, f.lo, f.hi)
        if f.op == "H":
            return [not x for x in self.since(yes, [not x for x in a], f.lo, f.hi)]
        b = self.eval(f.args[1])
        if f.op == "U":
            return self.until(a, b, f.lo, f.hi)
        if f.op == "S":
            return self.since(a, b, f.lo, f.hi)
        if f.op == "R":
            no = self.until([not x for x in a], [not x for x in b], f.lo, f.hi)
            return [not x for x in no]
        if f.op == "W":
            weak = self.until(a, b, 0, INF)
            always = [not x for x in self.until(yes, [not x for x in a], 0, INF)]
            return [x or y for x, y in zip(weak, always, strict=True)]
        if f.op == "&":
            return [x and y for x, y in zip(a, b, strict=True)]
        if f.op == "|":
            return [x or y for x, y in zip(a, b, strict=True)]
        if f.op == "->":
            return [not x or y for x, y in zip(a, b, strict=True)]
        if f.op == "<->":
            return [x == y for x, y in zip(a, b, strict=True)]
        raise ValueError(f"unknown operator {f.op!r}")

    def until(self, a: list[bool], b: list[bool], lo: int, hi: int) -> list[bool]:
        """b at some j >= i with t_j - t_i in [lo, hi], and a on [i, j)."""
        n = self.n
        next_b, first_not_a = [n] * (n + 1), [n] * (n + 1)
        for i in range(n - 1, -1, -1):
            next_b[i] = i if b[i] else next_b[i + 1]
            first_not_a[i] = i if not a[i] else first_not_a[i + 1]
        out = []
        for i in range(n):
            j = next_b[max(i, bisect_left(self.times, self.times[i] + lo))]
            out.append(j < n and self.times[j] - self.times[i] <= hi and first_not_a[i] >= j)
        return out

    def since(self, a: list[bool], b: list[bool], lo: int, hi: int) -> list[bool]:
        """b at some j <= i with t_i - t_j in [lo, hi], and a on (j, i]."""
        n = self.n
        prev_b, last_not_a = [-1] * n, [-1] * n
        for i in range(n):
            prev_b[i] = i if b[i] else (prev_b[i - 1] if i else -1)
            last_not_a[i] = i if not a[i] else (last_not_a[i - 1] if i else -1)
        out = []
        for i in range(n):
            k = min(i, bisect_right(self.times, self.times[i] - lo) - 1)
            j = prev_b[k] if k >= 0 else -1
            out.append(j >= 0 and self.times[i] - self.times[j] <= hi and last_not_a[i] <= j)
        return out


def trace_points(events: Sequence[Any]) -> list[Point]:
    """Turn a run's ``state`` events into a trace of cumulative per-host states.

    Each position holds ``{host: {variable: value}}``. ``crash`` and ``kill`` clear
    the host and set ``host.up`` to false until its next boot.
    """
    state: dict[str, dict[str, Any]] = {}
    out: list[Point] = []
    for e in events:
        host = state.setdefault(e.host, {}) if e.kind in ("state", "crash", "kill", "boot") else None
        if host is None:
            continue
        if e.kind == "state":
            state[e.host] = {**host, **e.data}
        else:
            state[e.host] = {"up": e.kind == "boot"}
        out.append(Point(e.t, dict(state)))
    return out
