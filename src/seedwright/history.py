"""Operation histories: recording them in a simulation and reading them from files."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class Operation:
    """One client operation. ``ret`` is ``None`` while the outcome is unknown."""

    process: str
    f: str
    value: Any
    call: int
    ret: int | None = None
    result: Any = None
    failed: bool = False


class Pending:
    """A started operation; exactly one of ``ok``, ``fail`` or ``info`` ends it."""

    def __init__(self, history: History, process: str, f: str, value: Any) -> None:
        self._history = history
        self._key = (process, f, value)
        self._done = False

    def _end(self, kind: str, value: Any) -> None:
        if self._done:
            raise RuntimeError("operation already ended")
        self._done = True
        process, f, _ = self._key
        self._history.add({"type": kind, "process": process, "f": f, "value": value})

    def ok(self, value: Any = None) -> None:
        self._end("ok", value)

    def fail(self) -> None:
        """The operation certainly did not happen."""
        self._end("fail", self._key[2])

    def info(self) -> None:
        """The outcome is unknown (timeout, lost connection)."""
        self._end("info", self._key[2])


class History:
    """An append-only list of ``invoke``/``ok``/``fail``/``info`` records."""

    def __init__(self, hook: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.records: list[dict[str, Any]] = []
        self._hook = hook

    def add(self, record: dict[str, Any]) -> None:
        if self._hook is not None:
            self._hook(record)
        self.records.append(record)

    def invoke(self, process: object, f: str, value: Any = None) -> Pending:
        pending = Pending(self, str(process), f, value)
        self.add({"type": "invoke", "process": str(process), "f": f, "value": value})
        return pending

    def operations(self) -> list[Operation]:
        return operations(self.records)

    def save(self, path: str | Path) -> None:
        Path(path).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in self.records))


def operations(records: Iterable[dict[str, Any]]) -> list[Operation]:
    """Pair invocations with completions; positions in the list are the clock."""
    open_ops: dict[str, Operation] = {}
    out: list[Operation] = []
    for i, r in enumerate(records):
        try:
            kind, process, f = r["type"], str(r["process"]), str(r["f"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"record {i + 1}: needs type, process and f") from exc
        if kind == "invoke":
            if process in open_ops:
                raise ValueError(f"record {i + 1}: process {process} already has an open operation")
            op = Operation(process, f, r.get("value"), i)
            open_ops[process] = op
            out.append(op)
        elif kind in ("ok", "fail", "info"):
            done = open_ops.pop(process, None)
            if done is None or done.f != f:
                raise ValueError(f"record {i + 1}: {kind} for process {process} matches no open {f!r}")
            if kind == "ok":
                done.ret, done.result = i, r.get("value")
            elif kind == "fail":
                done.failed = True
        else:
            raise ValueError(f"record {i + 1}: unknown type {kind!r}")
    return [op for op in out if not op.failed]


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSON Lines history."""
    out: list[dict[str, Any]] = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{n}: expected a JSON object")
        out.append(record)
    return out
