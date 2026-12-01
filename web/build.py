"""Records the demo's failing runs; writes the viewer page and the README picture.

    python web/build.py web/index.html docs/timetable.svg
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from seedwright import ReplayStrategy, TraceFile, explore, shrink
from seedwright.cases import CASES, case_target
from seedwright.view import entry, render

from picture import timetable

EXHIBITS = [
    ("walkv", "keep-torn-tail", "Torn tail", "pct"),
    ("walkv", "no-dir-fsync", "Vanished rename", "random"),
    ("lockd", "no-fencing", "Late writer", "random"),
    ("taskq", "lost-wakeup", "Lost wakeup", "random"),
    ("replog", "vote-not-persisted", "Two leaders", "random"),
    ("replog", "commit-no-quorum", "Early commit", "random"),
]
PICTURE = 3  # the exhibit drawn for the README


def record(case: str, bug: str, title: str, strategy: str) -> dict[str, Any]:
    target = case_target(case, bug).with_config(monitor=False)
    found = explore(target, strategy, 2000)
    run = found.failures[0]
    small = shrink(target, run)
    again = target.run(ReplayStrategy(small.run.decisions), run.seed)
    assert again.hash == small.run.hash
    files = [TraceFile.from_run(r, target.spec, target.params, target.config.to_json(), strategy)
             for r in (run, small.run)]
    doc = (CASES[case].__doc__ or "").strip().splitlines()[0]
    about = (f"{doc} Planted bug: {CASES[case].BUGS[bug]}. Found at schedule "
             f"{found.first_failure} of the {strategy} strategy; shrunk from {small.original} to "
             f"{small.decisions} decisions in {small.attempts} runs.")
    return entry(title, about, files[0], files[1])


def main() -> None:
    entries = [record(*e) for e in EXHIBITS]
    Path(sys.argv[1]).write_text(render(entries))
    small = entries[PICTURE]["minimal"]
    subtitle = (f"{small['failure']['message']}: the whole failing run, {small['count']} non-default decision{"s" if small["count"] != 1 else ""}")
    title = "One delayed message, one lost wakeup"
    Path(sys.argv[2]).write_text(timetable(small, title, subtitle))


if __name__ == "__main__":
    main()
