"""Run traces: the event log, its hash and the replayable file format."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .strategy import Decisions, decisions_from_json, decisions_to_json

FORMAT = 1


class Event(NamedTuple):
    """One thing that happened, at a virtual time in nanoseconds."""

    t: int
    kind: str
    host: str
    data: dict[str, Any]


@dataclass
class Failure:
    """Why a run failed. ``kind`` is stable and is what shrinking preserves."""

    kind: str
    message: str

    def to_json(self) -> dict[str, str]:
        return {"kind": self.kind, "message": self.message}


def _default(value: object) -> str:
    return f"<{type(value).__name__}>"


def canonical(event: Event) -> str:
    """A text form of an event with no addresses and no hash-ordered parts."""
    return json.dumps([event.t, event.kind, event.host, event.data], sort_keys=True, default=_default)


def trace_hash(events: list[Event]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for e in events:
        h.update(canonical(e).encode())
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class RunResult:
    """Everything one simulated run produced."""

    seed: int
    decisions: Decisions
    events: list[Event]
    failure: Failure | None
    outcome: Any
    steps: int
    end_ns: int
    history: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    redundant: bool = False
    leftover: bool = False
    _hash: str | None = None

    @property
    def hash(self) -> str:
        if self._hash is None:
            self._hash = trace_hash(self.events)
        return self._hash


@dataclass
class TraceFile:
    """A run on disk: the target, its parameters, its decisions and its hash."""

    target: str
    params: dict[str, Any]
    config: dict[str, Any]
    seed: int
    decisions: Decisions
    failure: Failure | None
    hash: str
    steps: int
    strategy: str = ""
    events: list[Event] = field(default_factory=list)

    @classmethod
    def from_run(
        cls,
        run: RunResult,
        target: str,
        params: dict[str, Any],
        config: dict[str, Any],
        strategy: str = "",
        with_events: bool = True,
    ) -> TraceFile:
        return cls(
            target=target,
            params=params,
            config=config,
            seed=run.seed,
            decisions=run.decisions,
            failure=run.failure,
            hash=run.hash,
            steps=run.steps,
            strategy=strategy,
            events=run.events if with_events else [],
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "target": self.target,
            "params": self.params,
            "config": self.config,
            "seed": self.seed,
            "strategy": self.strategy,
            "decisions": decisions_to_json(self.decisions),
            "failure": self.failure.to_json() if self.failure else None,
            "hash": self.hash,
            "steps": self.steps,
            "events": [[e.t, e.kind, e.host, e.data] for e in self.events],
        }

    def save(self, path: str | Path) -> None:
        raw = self.to_json()
        events = raw.pop("events")
        head = json.dumps(raw, indent=1, sort_keys=True, default=_default)
        rows = ",\n".join(json.dumps(e, sort_keys=True, default=_default) for e in events)
        Path(path).write_text(head[:-2] + ',\n "events": [\n' + rows + "\n ]\n}\n")

    @classmethod
    def load(cls, path: str | Path) -> TraceFile:
        raw = json.loads(Path(path).read_text())
        if not isinstance(raw, dict) or raw.get("format") != FORMAT:
            raise ValueError(f"{path}: not a seedwright trace file (format {FORMAT})")
        fail = raw.get("failure")
        return cls(
            target=str(raw["target"]),
            params=dict(raw.get("params", {})),
            config=dict(raw.get("config", {})),
            seed=int(raw["seed"]),
            decisions=decisions_from_json(raw["decisions"]),
            failure=Failure(str(fail["kind"]), str(fail["message"])) if fail else None,
            hash=str(raw["hash"]),
            steps=int(raw.get("steps", 0)),
            strategy=str(raw.get("strategy", "")),
            events=[Event(int(t), str(k), str(h), d) for t, k, h, d in raw.get("events", [])],
        )
