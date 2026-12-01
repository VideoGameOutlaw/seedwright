"""Builds the single-file HTML trace viewer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .strategy import count_decisions, decisions_to_json
from .trace import TraceFile

_TEMPLATE = Path(__file__).with_name("viewer.html")
_MARK = "/*SEEDWRIGHT-DATA*/null"


def pack(trace: TraceFile) -> dict[str, Any]:
    """The part of a trace the viewer needs, with step events merged into counts."""
    events: list[list[Any]] = []
    for e in trace.events:
        if e.kind == "step":
            if events and events[-1][1] == "steps" and events[-1][2] == e.host and events[-1][0] == e.t:
                events[-1][3]["n"] += 1
            else:
                events.append([e.t, "steps", e.host, {"n": 1}])
        else:
            events.append([e.t, e.kind, e.host, e.data])
    return {
        "failure": trace.failure.to_json() if trace.failure else None,
        "decisions": decisions_to_json(trace.decisions),
        "count": count_decisions(trace.decisions),
        "seed": trace.seed,
        "steps": trace.steps,
        "hash": trace.hash,
        "strategy": trace.strategy,
        "events": events,
    }


def entry(title: str, about: str, original: TraceFile, minimal: TraceFile | None = None) -> dict[str, Any]:
    """One exhibit: a failing run and, optionally, its shrunk form."""
    return {
        "title": title,
        "about": about,
        "target": original.target,
        "params": original.params,
        "original": pack(original),
        "minimal": pack(minimal) if minimal is not None else None,
    }


def render(entries: list[dict[str, Any]]) -> str:
    """The viewer page with its data embedded."""
    template = _TEMPLATE.read_text()
    if _MARK not in template:
        raise ValueError("the viewer template has no data marker")
    data = json.dumps(entries, separators=(",", ":"), default=str).replace("</", "<\\/")
    return template.replace(_MARK, data)
