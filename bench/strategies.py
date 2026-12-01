"""Schedules needed to find each planted bug, per strategy.

    python bench/strategies.py --trials 10 --budget 600

Every trial uses its own block of seeds. A trial that exhausts the budget counts
as "not found"; the median is taken over all trials, so it is only shown when at
least half of them succeeded. DPOR explores at most ``PER_ENV`` schedules for one
draw of latencies and faults, then draws new ones.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

from seedwright import explore
from seedwright.cases import CASES, case_target
from seedwright.rng import derive

RESULTS = Path(__file__).resolve().parent / "results" / "strategies.json"
STRATEGIES = ("random", "pct", "coverage", "dpor")
PER_ENV = 10


def measure(case: str, bug: str, strategy: str, trials: int, budget: int) -> dict[str, Any]:
    target = case_target(case, bug).with_config(monitor=False)
    found: list[int] = []
    runs = 0
    began = time.perf_counter()
    for trial in range(trials):
        seed = derive(trial, "trial") % 10**9
        result = explore(target, strategy, budget, seed, env_seeds=True, per_env=PER_ENV)
        runs += result.runs
        if result.first_failure is not None:
            found.append(result.first_failure)
    half = sorted(found + [budget + 1] * (trials - len(found)))
    median = statistics.median(half)
    return {
        "case": case, "bug": bug, "strategy": strategy, "trials": trials, "budget": budget,
        "found": len(found), "median": median if median <= budget else None,
        "runs_per_second": round(runs / (time.perf_counter() - began), 1),
    }


def table(rows: list[dict[str, Any]]) -> str:
    lines = ["| case | planted bug | " + " | ".join(STRATEGIES) + " |", "|---|---|" + "---:|" * len(STRATEGIES)]
    for case, module in CASES.items():
        for bug in module.BUGS:
            cells = []
            for strategy in STRATEGIES:
                row = next((r for r in rows if (r["case"], r["bug"], r["strategy"]) == (case, bug, strategy)), None)
                if row is None:
                    cells.append("")
                    continue
                median = f"{row['median']:g}" if row["median"] is not None else "-"
                cells.append(median if row["found"] == row["trials"] else f"{median} ({row['found']}/{row['trials']})")
            lines.append(f"| {case} | {bug} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--budget", type=int, default=600)
    parser.add_argument("--case", choices=sorted(CASES))
    args = parser.parse_args()
    stored = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": []}
    for case in [args.case] if args.case else list(CASES):
        for bug in CASES[case].BUGS:
            for strategy in STRATEGIES:
                row = measure(case, bug, strategy, args.trials, args.budget)
                print(json.dumps(row), flush=True)
                kept = [r for r in stored["rows"]
                        if (r["case"], r["bug"], r["strategy"]) != (case, bug, strategy)]
                stored = {"python": platform.python_version(), "machine": platform.machine(),
                          "rows": [*kept, row]}
                RESULTS.write_text(json.dumps(stored, indent=1) + "\n")
    print(table(stored["rows"]))


if __name__ == "__main__":
    main()
