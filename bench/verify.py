"""Large-scale runs of the comparisons in ``tests/``.

    python bench/verify.py linear --count 300000
    python bench/verify.py all

Each section prints one JSON line and stores it in ``bench/results/verify.json``.
A disagreement raises and prints the offending input.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import oracles  # noqa: E402
import test_loop  # noqa: E402
from seedwright import MODELS, SimConfig, Target, Txn, check_linearizable, check_transactions, evaluate  # noqa: E402
from seedwright.cases import CASES, case_target  # noqa: E402
from seedwright.explore import dpor_explorer, make_strategy  # noqa: E402

RESULTS = ROOT / "bench" / "results" / "verify.json"


def linear(count: int) -> dict[str, Any]:
    """Random histories of up to 6 operations, against all permutations."""
    verdicts: Counter[str] = Counter()
    for kind in ("register", "counter", "queue"):
        rng = random.Random(f"verify {kind}")
        for _ in range(count // 3):
            ops = oracles.random_history(rng, kind, rng.choice([2, 3, 4, 4, 5, 5, 6]))
            want = oracles.brute_linearizable(MODELS[kind], ops)
            if check_linearizable(MODELS[kind], ops).valid is not want:
                raise AssertionError(f"{kind}: {ops}")
            verdicts["linearizable" if want else "not linearizable"] += 1
    return {"histories": sum(verdicts.values()), **verdicts, "disagreements": 0}


def txn_known(count: int) -> dict[str, Any]:
    """List-append histories with known version orders, against Adya's definitions."""
    rng = random.Random("verify txn")
    kinds: Counter[str] = Counter()
    unreadable = 0
    for _ in range(count):
        keys = rng.randint(1, 2)
        txns = oracles.random_txns(rng, rng.randint(2, 5), keys, final_reads=True)
        order = {k: txns[len(txns) - keys + k].ops[0][2] for k in range(keys)}
        report = check_transactions(txns)
        serial = oracles.serializable(txns)
        if (not report.anomalies) != serial:
            raise AssertionError(txns)
        if any(f == "r" and order[k][: len(v)] != v for t in txns for f, k, v in t.ops):
            unreadable += 1
            continue
        if report.kinds & {"G0", "G1c", "G-single", "G2"} != oracles.dsg_kinds(txns, order):
            raise AssertionError(txns)
        kinds.update(report.kinds or {"none"})
    return {"histories": count, "anomalies_seen": dict(sorted(kinds.items())),
            "with_reads_outside_the_version_order": unreadable, "disagreements": 0}


def txn_unknown(count: int) -> dict[str, Any]:
    """Version orders only partly observed: every report must be a real violation."""
    rng = random.Random("verify partial")
    reported = violations = 0
    for _ in range(count):
        txns = oracles.random_txns(rng, rng.randint(2, 5), 2, final_reads=False)
        serial = oracles.serializable(txns)
        violations += not serial
        if check_transactions(txns).anomalies:
            reported += 1
            if serial:
                raise AssertionError(txns)
    return {"histories": count, "non_serializable": violations, "reported": reported, "false_alarms": 0}


def txn_register(count: int) -> dict[str, Any]:
    """Register histories with arbitrary reads: no false alarms, and the share found."""
    rng = random.Random("verify register")
    reported = violations = 0
    for _ in range(count):
        value, plans = 0, []
        for _ in range(rng.randint(2, 4)):
            ops: list[tuple[str, Any, Any]] = []
            for _ in range(rng.randint(1, 3)):
                value += 1
                ops.append(("w", rng.randrange(2), value) if rng.random() < 0.5 else ("r", rng.randrange(2), None))
            plans.append(ops)
        written = {k: [v for ops in plans for f, q, v in ops if f == "w" and q == k] for k in (0, 1)}
        txns = [Txn(t, [(f, k, rng.choice([None, *written[k]]) if f == "r" else v) for f, k, v in ops])
                for t, ops in enumerate(plans)]
        serial = oracles.serializable(txns, "register")
        violations += not serial
        if check_transactions(txns, "register").anomalies:
            reported += 1
            if serial:
                raise AssertionError(txns)
    return {"histories": count, "non_serializable": violations, "reported": reported, "false_alarms": 0}


def ltl(count: int) -> dict[str, Any]:
    """Random formulas on random timed traces, against the quantifier definition."""
    rng = random.Random("verify ltl")
    positions = true = 0
    for _ in range(count):
        formula = oracles.random_formula(rng, rng.randint(1, 5))
        trace = oracles.random_trace(rng, rng.randint(1, 8))
        got = evaluate(formula, trace)
        if got != [oracles.naive(formula, trace, i) for i in range(len(trace))]:
            raise AssertionError((str(formula), trace))
        positions += len(got)
        true += sum(got)
    return {"formulas": count, "positions": positions, "true": true, "disagreements": 0}


def loop(count: int) -> dict[str, Any]:
    """Random programs on asyncio's own loop and on the simulated one (FIFO)."""
    entries = 0
    for seed in range(100_000, 100_000 + count):
        ours = test_loop.on_sim(seed)
        if ours != test_loop.on_real(seed):
            raise AssertionError(seed)
        entries += len(ours)
    return {"programs": count, "log_entries_compared": entries, "disagreements": 0}


def dpor(count: int) -> dict[str, Any]:
    """Random programs: final states of brute force, of DPOR, and of DPOR without sleep sets."""
    cap = 1500
    totals: Counter[str] = Counter()
    for seed in range(count):
        fn = oracles.random_program(random.Random(seed))
        target = Target.of(fn, config=SimConfig(independence="tracked", monitor=False))
        found: list[set[str]] = []
        runs: list[int] = []
        for options in ({"reduce": False}, {"sleep_sets": False}, {}):
            explorer = dpor_explorer(target, **options)
            states = set()
            while explorer.executions < cap and (run := explorer.next()) is not None:
                states.add(repr((run.outcome, run.failure)))
            if not explorer.complete:
                break
            found.append(states)
            runs.append(explorer.executions)
        if len(found) < 3:
            totals["too_large_for_brute_force"] += 1
            continue
        if not found[0] == found[1] == found[2]:
            raise AssertionError(seed)
        totals["programs"] += 1
        totals["final_states"] += len(found[0])
        for name, n in zip(("brute_force_executions", "without_sleep_sets", "dpor_executions"), runs, strict=True):
            totals[name] += n
    return {**totals, "disagreements": 0}


_HASHES = """
from seedwright.cases import CASES, case_target
from seedwright.explore import make_strategy
for name in CASES:
    for strategy in ("random", "pct", "fifo"):
        for seed in range({count}):
            print(name, strategy, seed, case_target(name).with_config(monitor=False).run(
                make_strategy(strategy, seed), seed).hash)
"""


def hashes(count: int) -> dict[str, Any]:
    """Trace hashes in fresh processes with different hash seeds, and in one long process."""
    outputs = []
    seeds = ("0", "1", "2", "3", "random")
    for hash_seed in seeds:
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT / "src")}
        done = subprocess.run([sys.executable, "-c", _HASHES.format(count=count)], env=env,
                              capture_output=True, text=True, check=True)
        outputs.append(done.stdout)
    if len(set(outputs)) != 1:
        raise AssertionError("hashes differ between processes")
    table = outputs[0].splitlines()
    rng, ballast, repeats = random.Random(0), [], 0
    for line in table[:: max(1, len(table) // 60)]:
        name, strategy, seed, want = line.split()
        target = case_target(name).with_config(monitor=False)
        for _ in range(3):
            ballast.append([object() for _ in range(rng.randrange(5000))])
            if rng.random() < 0.3:
                gc.collect()
            if rng.random() < 0.3:
                ballast.clear()
            if target.run(make_strategy(strategy, int(seed)), int(seed)).hash != want:
                raise AssertionError(line)
            repeats += 1
    return {"runs_per_process": len(table), "processes": len(seeds), "in_process_repeats": repeats,
            "differences": 0, "cases": list(CASES)}


SECTIONS: dict[str, tuple[Callable[[int], dict[str, Any]], int]] = {
    "linear": (linear, 300_000), "txn_known": (txn_known, 30_000), "txn_unknown": (txn_unknown, 60_000),
    "txn_register": (txn_register, 60_000), "ltl": (ltl, 100_000), "loop": (loop, 10_000),
    "dpor": (dpor, 250), "hashes": (hashes, 20),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=[*SECTIONS, "all"])
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    stored = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for name in SECTIONS if args.section == "all" else [args.section]:
        fn, default = SECTIONS[name]
        began = time.perf_counter()
        result = fn(args.count or default)
        result["seconds"] = round(time.perf_counter() - began, 1)
        result["python"] = platform.python_version()
        stored[name] = result
        print(name, json.dumps(result), flush=True)
        RESULTS.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
