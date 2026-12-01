"""Command line: run, explore, replay, shrink, check-history, view, cases."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .errors import SeedwrightError
from .explore import STRATEGIES, explore, make_strategy
from .history import load_records, operations
from .linear import check_linearizable
from .ltl import Formula, Point, evaluate, parse, trace_points
from .models import MODELS
from .shrink import shrink
from .sim import SimConfig
from .strategy import ReplayStrategy, count_decisions
from .target import Target
from .trace import RunResult, TraceFile
from .txn import check_transactions, txns_from_records
from .view import entry, render

OK, FAILED, ERROR = 0, 1, 2


def _literal(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _pairs(items: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SeedwrightError(f"expected name=value, got {item!r}")
        out[key] = _literal(value)
    return out


def _configure(config: SimConfig, settings: Sequence[str]) -> SimConfig:
    raw = config.to_json()
    for key, value in _pairs(settings).items():
        table, name = raw, key
        if "." in key:
            section, name = key.split(".", 1)
            table = raw.get(section, {})
        if not isinstance(table, dict) or name not in table:
            raise SeedwrightError(f"unknown setting {key!r}")
        if isinstance(table[name], float) and type(value) is int:
            value = float(value)
        if type(value) is not type(table[name]):
            raise SeedwrightError(f"setting {key!r} needs a {type(table[name]).__name__}, got {value!r}")
        table[name] = value
    return SimConfig.from_json(raw)


def _target(args: argparse.Namespace) -> Target:
    target = Target.load(args.target, _pairs(args.param))
    target.config = _configure(target.config, args.set)
    return target


def _from_trace(trace: TraceFile) -> Target:
    return Target.load(trace.target, trace.params, SimConfig.from_json(trace.config))


def _save(run: RunResult, target: Target, path: str, strategy: str) -> None:
    TraceFile.from_run(run, target.spec, target.params, target.config.to_json(), strategy).save(path)
    print(f"trace written to {path}")


def _report(run: RunResult) -> int:
    print(f"steps {run.steps}, virtual time {run.end_ns / 1e9:.6f} s, "
          f"{count_decisions(run.decisions)} non-default decisions")
    print(f"hash {run.hash}")
    if run.outcome is not None:
        print(f"outcome {run.outcome!r}")
    for text in run.warnings[:10]:
        print(f"warning: {text}")
    if run.failure is None:
        print("ok")
        return OK
    print(f"FAILED {run.failure.kind}: {run.failure.message}")
    return FAILED


def cmd_run(args: argparse.Namespace) -> int:
    target = _target(args)
    run = target.run(make_strategy(args.strategy, args.seed), args.seed)
    if args.hash_only:
        print(run.hash)
        return OK
    code = _report(run)
    if args.trace:
        _save(run, target, args.trace, args.strategy)
    if args.history:
        Path(args.history).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in run.history))
    return _verify(args, run.hash) if args.verify and code == OK else code


def _verify(args: argparse.Namespace, expected: str) -> int:
    """Run the same seed in fresh processes with different string hashing."""
    base = [sys.executable, "-m", "seedwright", "run", args.target, "--seed", str(args.seed),
            "--strategy", args.strategy, "--hash-only"]
    for flag, values in (("--param", args.param), ("--set", args.set)):
        for value in values:
            base += [flag, value]
    # The children must import this very package, installed or not.
    path = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]))
    for hash_seed in ("0", "1", "4242"):
        done = subprocess.run(base, env={**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": path},
                              capture_output=True, text=True, check=False)
        got = done.stdout.strip()
        if not got:
            print(f"could not verify: {done.stderr.strip()[-300:]}")
            return ERROR
        if got != expected:
            print(f"NOT DETERMINISTIC: PYTHONHASHSEED={hash_seed} gave {got or done.stderr.strip()[-300:]}")
            return FAILED
    print("verified: same hash in 3 fresh processes with different PYTHONHASHSEED")
    return OK


def cmd_explore(args: argparse.Namespace) -> int:
    target = _target(args)
    result = explore(target, args.strategy, args.runs, args.seed, stop_on_failure=not args.keep_going,
                     depth=args.depth, env_seeds=args.env_seeds)
    rate = result.runs / result.seconds if result.seconds else 0.0
    print(f"{result.runs} schedules, {result.steps} steps in {result.seconds:.2f} s ({rate:.0f}/s)")
    if args.strategy == "dpor":
        state = "complete" if result.complete else "not complete"
        print(f"search {state}, {result.redundant} redundant prefixes cut by sleep sets")
    if args.strategy == "coverage":
        print(f"{result.coverage} coverage features")
    if not result.failures:
        print("no failure found")
        return OK
    print(f"{len(result.failures)} failing; first at schedule {result.first_failure}")
    run = result.failures[0]
    _report(run)
    if args.shrink:
        small = shrink(target, run)
        print(f"shrunk {small.original} -> {small.decisions} decisions in {small.attempts} runs"
              f"{' (1-minimal)' if small.minimal else ''}")
        if args.out:
            _save(small.run, target, args.out, args.strategy)
        if args.original:
            _save(run, target, args.original, args.strategy)
    elif args.out:
        _save(run, target, args.out, args.strategy)
    return FAILED


def cmd_replay(args: argparse.Namespace) -> int:
    trace = TraceFile.load(args.trace)
    target = _from_trace(trace)
    run = target.run(ReplayStrategy(trace.decisions), trace.seed)
    if args.events:
        for e in run.events:
            if e.kind != "step":
                print(f"{e.t / 1e6:10.3f} ms  {e.host:<8} {e.kind:<10} {json.dumps(e.data, sort_keys=True, default=str)}")
    _report(run)
    if run.hash != trace.hash:
        print(f"MISMATCH: the trace file has hash {trace.hash}")
        return ERROR
    print("reproduced exactly")
    return OK


def cmd_shrink(args: argparse.Namespace) -> int:
    trace = TraceFile.load(args.trace)
    if trace.failure is None:
        raise SeedwrightError("this trace did not fail; there is nothing to shrink")
    target = _from_trace(trace)
    run = target.run(ReplayStrategy(trace.decisions), trace.seed)
    if run.failure is None or run.failure.kind != trace.failure.kind:
        raise SeedwrightError("the failure does not reproduce")
    small = shrink(target, run, args.max_runs)
    print(f"shrunk {small.original} -> {small.decisions} decisions in {small.attempts} runs"
          f"{' (1-minimal)' if small.minimal else ' (budget exhausted)'}")
    for stream, table in sorted(small.run.decisions.items()):
        print(f"  {stream}: {', '.join(f'#{k}={v}' for k, v in sorted(table.items()))}")
    _report(small.run)
    _save(small.run, target, args.out, trace.strategy)
    return OK


def cmd_check_history(args: argparse.Namespace) -> int:
    chosen = [x for x in (args.model, args.txn, args.ltl) if x]
    if len(chosen) != 1:
        raise SeedwrightError("choose exactly one of --model, --txn and --ltl")
    if args.model:
        result = check_linearizable(MODELS[args.model], operations(load_records(args.history)), args.budget)
        print(result.explain())
        return OK if result.valid else ERROR if result.valid is None else FAILED
    if args.txn:
        txns = txns_from_records(load_records(args.history))
        report = check_transactions(txns, args.txn, args.realtime)
        for a in report.anomalies:
            print(f"{a.kind}: {a.detail}")
        print(f"{len(txns)} transactions, {len(report.edges)} edges, "
              f"{len(report.anomalies)} anomalies; strongest level not ruled out: {report.strongest}")
        return FAILED if report.anomalies else OK
    formula = parse(args.ltl)
    points = _points(args.history)
    return _report_ltl(formula, points)


def _points(path: str) -> list[Point]:
    try:
        whole = json.loads(Path(path).read_text())
    except json.JSONDecodeError:
        whole = None
    if isinstance(whole, dict) and "format" in whole:
        return trace_points(TraceFile.load(path).events)
    points = []
    for r in load_records(path):
        if not isinstance(r.get("t"), (int, float)):
            raise SeedwrightError("every line needs a numeric time 't' in seconds")
        points.append(Point(round(r["t"] * 1e9), {k: v for k, v in r.items() if k != "t"}))
    return points


def _report_ltl(formula: Formula, points: list[Point]) -> int:
    values = evaluate(formula, points)
    print(f"formula: {formula}")
    if not points or values[0]:
        print(f"holds on a trace of {len(points)} positions")
        return OK
    print("does not hold")
    if formula.op == "G":
        inner = evaluate(formula.args[0], points)
        bad = inner.index(False)
        print(f"first violation at position {bad}, t = {points[bad].t / 1e9:.6f} s: "
              f"{json.dumps(points[bad].state, sort_keys=True, default=str)}")
    return FAILED


def cmd_view(args: argparse.Namespace) -> int:
    original = TraceFile.load(args.trace)
    minimal = TraceFile.load(args.minimal) if args.minimal else None
    title = args.title or original.target
    about = original.failure.message if original.failure else "This run did not fail."
    Path(args.out).write_text(render([entry(title, about, original, minimal)]))
    print(f"viewer written to {args.out}")
    return OK


def cmd_cases(args: argparse.Namespace) -> int:
    from .cases import CASES

    for name, module in CASES.items():
        print(f"seedwright.cases.{name}:scenario")
        for bug, text in module.BUGS.items():
            print(f"    --param bug={bug:<22} {text}")
    return OK


def _add_target(p: argparse.ArgumentParser) -> None:
    p.add_argument("target", help="file.py:name or package.module:name")
    p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="scenario parameter")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="configuration, e.g. net.loss=0.1 or granularity=host")
    p.add_argument("--seed", type=int, default=0)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="seedwright", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="one simulated run")
    _add_target(p)
    p.add_argument("--strategy", choices=("random", "pct", "fifo"), default="random")
    p.add_argument("--trace", help="write the trace here")
    p.add_argument("--history", help="write the operation history here")
    p.add_argument("--verify", action="store_true", help="check determinism in fresh processes")
    p.add_argument("--hash-only", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("explore", help="many runs until one fails")
    _add_target(p)
    p.add_argument("--strategy", choices=STRATEGIES, default="random")
    p.add_argument("--runs", type=_positive, default=1000)
    p.add_argument("--depth", type=int, default=3, help="PCT bug depth")
    p.add_argument("--env-seeds", action="store_true", help="DPOR: also vary latencies and faults")
    p.add_argument("--keep-going", action="store_true", help="do not stop at the first failure")
    p.add_argument("--shrink", action="store_true", help="minimise the first failure")
    p.add_argument("--out", help="write the (shrunk) failing trace here")
    p.add_argument("--original", help="with --shrink: write the unshrunk trace here")
    p.set_defaults(fn=cmd_explore)

    p = sub.add_parser("replay", help="re-execute a trace and compare hashes")
    p.add_argument("trace")
    p.add_argument("--events", action="store_true", help="print the event log")
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("shrink", help="minimise a failing trace")
    p.add_argument("trace")
    p.add_argument("--out", required=True)
    p.add_argument("--max-runs", type=int, default=2000)
    p.set_defaults(fn=cmd_shrink)

    p = sub.add_parser("check-history", help="check a JSON Lines history or a trace")
    p.add_argument("history")
    p.add_argument("--model", choices=sorted(MODELS), help="linearizability against this model")
    p.add_argument("--txn", choices=("list", "register"), help="transaction isolation anomalies")
    p.add_argument("--realtime", action="store_true", help="with --txn: also strict serializability")
    p.add_argument("--ltl", help="temporal formula over a trace file or JSON Lines states")
    p.add_argument("--budget", type=int, default=5_000_000, help="configurations before giving up")
    p.set_defaults(fn=cmd_check_history)

    p = sub.add_parser("view", help="write a self-contained HTML viewer for a trace")
    p.add_argument("trace")
    p.add_argument("minimal", nargs="?")
    p.add_argument("--out", required=True)
    p.add_argument("--title")
    p.set_defaults(fn=cmd_view)

    p = sub.add_parser("cases", help="list the bundled case studies and their planted bugs")
    p.set_defaults(fn=cmd_cases)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.fn(args)
        return code
    except (SeedwrightError, ValueError, KeyError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return ERROR
