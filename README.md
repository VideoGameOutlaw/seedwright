# Seedwright

Seedwright runs unmodified asyncio programs inside a deterministic simulation, searches their schedules and faults for failures, and shrinks each failure to a small trace file that replays byte for byte.

[Open the live demo](https://videogameoutlaw.github.io/seedwright/)

![A failing run of the task-queue case study drawn as a timetable: hosts are rows, time runs to the right, messages are lines between rows.](docs/timetable.svg)

> Built by Claude Opus 5.5, published as an experiment.

Pure Python 3.12 or later, standard library only.

## Features

- **A virtual asyncio loop.** Tasks, locks, queues, timeouts, task groups, streams and datagrams run as they are. Time is virtual, and every scheduling choice comes from a seed or a trace.
- **A hostile world.** Simulated TCP and UDP with latency, loss, duplication, reordering, splits, one-way partitions, half-open connections and resets. Simulated disks with torn and reordered writes, lost unsynced data and lost directory entries. Power loss (also in the middle of a step), process kills, restarts, pauses, clock offset and drift.
- **Four searches.** Random, PCT, coverage-guided mutation, and exhaustive search with source-DPOR and sleep sets.
- **Shrinking.** A failing run becomes a 1-minimal set of scheduling and fault decisions.
- **Detection of real nondeterminism.** Real clocks, global randomness, threads, sockets, processes and stray file access stop the run with the file and line.
- **Oracles.** Linearizability (Wing-Gong-Lowe with P-compositionality), Elle-style isolation anomalies (G0, G1a-c, G-single, G2, real-time), and LTL/MTL with past operators over finite traces.
- **Four case studies** with 18 planted bugs: a write-ahead-logged key-value store, a lock service with fencing, a task queue and a Raft-style replicated log.
- **A trace viewer** in one HTML file.

## Try it

```
pip install -e .
python examples/startup.py                       # prints 5, every time
seedwright explore examples/startup.py:main --strategy dpor --shrink --out race.json
seedwright replay race.json --events             # same failure, same hash

seedwright cases                                 # the case studies and their planted bugs
seedwright explore seedwright.cases.walkv:scenario --param bug=keep-torn-tail --runs 500 \
    --shrink --out small.json --original big.json
seedwright view big.json small.json --out run.html
seedwright run examples/echo.py:main --seed 3 --verify
```

A target is `file.py:name` or `package.module:name`. An `async def` runs alone on one host. Any other function receives a `Simulation` and declares hosts, faults and checks:

```python
from seedwright import MODELS, NetConfig, Simulation, check_linearizable, scenario

@scenario(net=NetConfig(loss=0.05, jitter_ms=20))
def main(sim: Simulation) -> None:
    sim.host("db", serve)                              # ordinary async functions
    sim.host("client", client, sim.history, client=True)
    sim.nemesis(crash=["db"], partition=["client"], max_faults=3)
    sim.check("linearizable", lambda: None
              if check_linearizable(MODELS["kv"], sim.history.operations()).valid else "stale read")
```

Programs may call `seedwright.observe(role="leader", term=3)` to put state into the trace; outside a simulation it does nothing.

### Commands

| command | does | exit code |
|---|---|---|
| `run TARGET` | one run; `--trace`, `--history`, `--verify` | 1 if it failed |
| `explore TARGET` | many runs; `--strategy random\|pct\|coverage\|dpor\|fifo`, `--runs`, `--shrink`, `--out` | 1 if one failed |
| `replay TRACE` | re-executes and compares the hash; `--events` prints the log | 2 on a mismatch |
| `shrink TRACE --out FILE` | minimises a failing trace | 0 |
| `check-history FILE` | `--model kv`, `--txn list [--realtime]` or `--ltl 'G (req -> F[0,250ms] ok)'` | 1 if violated |
| `view TRACE [MINIMAL] --out FILE` | writes a viewer page | 0 |
| `cases` | lists case studies | 0 |

`--set net.loss=0.1` changes any configuration value, `--param name=value` a scenario parameter. Mistakes in the input give exit code 2.

History files are JSON Lines: `{"type": "invoke", "process": "a", "f": "put", "value": ["x", 1]}` and then a record of type `ok`, `fail` or `info` for the same process. Models: register, kv, counter, set, queue, mutex, fenced. Transactions use `f: "txn"` with lists of `["append", k, v]`, `["w", k, v]` and `["r", k, v]`. Temporal formulas read a trace file, or JSON Lines of states with a time `t` in seconds.

## How it works

Every choice in a run is an integer from a named stream, and zero is always the dull option: oldest callback first, lowest latency, nothing lost, no fault. A trace is the sparse table of non-zero decisions plus a hash of the event log. Replay feeds the table back; shrinking deletes entries and checks that the same kind of failure remains.

Callbacks are grouped into strands (one per task, timer, or network channel). A strategy picks which ready strand runs next; time jumps forward only when none is ready. DPOR rebuilds happens-before after each execution from strand order, creation edges and conflicting accesses, and plans the reversal of every immediate race that no planned schedule covers. Because ready strands never become unready and time acts as a barrier, races stay within one virtual instant.

[docs/method.md](docs/method.md) explains each part, including the exact disk model and what "independent" means.

## Measurements

All numbers were measured on one busy 16-thread Intel Mac with Python 3.14.3 and are stored in `bench/results/`.

**Schedules to find each planted bug.** Median over 7 trials of at most 300 schedules each; `(4/7)` means that only four trials found it, and `-` that the median trial did not. The same 18 bugs are also test cases: each is found from seed 0 within 600 schedules and replays to the same hash.

| case | planted bug | random | pct | coverage | dpor |
|---|---|---:|---:|---:|---:|
| walkv | ack-before-fsync | 3 | 3 | 3 | 1 |
| walkv | early-apply | 4 | 4 | 86 | 161 (4/7) |
| walkv | keep-torn-tail | 113 (6/7) | 113 (6/7) | - (3/7) | - (0/7) |
| walkv | snapshot-no-fsync | 3 | 3 | 7 | 51 |
| walkv | no-dir-fsync | 48 | 48 | 47 (6/7) | - (2/7) |
| lockd | no-fencing | 27 | 27 | 26 | - (3/7) |
| lockd | token-not-persisted | 2 | 2 | 2 | 11 |
| lockd | release-any | 4 | 4 | 21 | 61 |
| lockd | ttl-from-reply | 8 | 8 | 17 | 182 |
| taskq | claim-race | 6 | - (3/7) | 5 | 21 |
| taskq | stale-ack | 4 | 4 | 3 | 21 |
| taskq | lost-wakeup | 24 | 24 | 14 | 61 |
| taskq | if-not-while | 2 | 2 | 5 | 21 |
| replog | vote-not-persisted | - (0/7) | - (0/7) | - (1/7) | - (0/7) |
| replog | commit-no-quorum | 80 | 80 | 71 | - (2/7) |
| replog | append-not-persisted | 7 | 7 | 65 | - (3/7) |
| replog | vote-any-log | 4 | 4 | 17 | 51 |
| replog | stale-read | 56 | 56 | 130 | - (3/7) |

What this shows, including the unflattering parts:

- Most of these bugs depend on latencies and faults, not on the order of ready callbacks. Random and PCT draw the former from the same streams, so their columns are equal wherever scheduling is irrelevant. PCT is worse on `claim-race`.
- Coverage guidance helps on a few bugs and hurts on more: it spends runs near schedules that looked novel.
- DPOR enumerates schedules and takes faults as given. Here it gets 10 schedules per draw of faults, so it needs many more runs on most fault bugs and misses several. It pays off on small programs, where it proves absence.
- `vote-not-persisted` is rare: no random trial found it within 300 schedules. A longer search found it in one of four trials of up to 1,500; the demo run is seed block 0, where it turns up at schedule 94.

**Checks of Seedwright itself** (`bench/verify.py`), all without a disagreement:

| comparison | size |
|---|---|
| linearizability checker, against all permutations | 300,000 histories of 2 to 6 operations, 51,647 not linearizable |
| isolation anomalies, against enumerated cycles and all serial orders, version order known | 30,000 histories, 2,271 of them with reads outside the version order |
| same, version order partly unknown | 60,000 histories; 17,018 not serializable, all reported, no false alarm |
| register transactions | 60,000 histories; 28,645 of 32,217 violations provable, no false alarm |
| LTL/MTL evaluator, against the quantifier definition | 100,000 formulas at 451,054 positions |
| virtual loop in FIFO order, against asyncio's own loop on a jumping clock | 10,000 random programs, 222,714 log entries equal |
| DPOR, against brute force on random programs | 153 programs (97 more were too large to enumerate): same final states, 1,053 executions instead of 33,195; 2,353 without sleep sets |
| trace hashes | 240 runs in 5 processes with different `PYTHONHASHSEED`, identical; 180 repeats under garbage collection, identical |
| bugs planted in the framework (`bench/mutants.py`) | 55 of 55 detected. The first round left 7 alive; tests were added and two mutants without effect were replaced and one dropped |

**Speed.** 18 to 67 runs per second on the case studies, 12,000 to 16,000 steps per second on one core. Without `sys.monitoring` (`--set monitor=false`) 23 to 95 runs and 15,000 to 21,000 steps per second.

**Shrinking**, for the six runs in the demo: `keep-torn-tail` 83 to 3 decisions, `no-dir-fsync` 111 to 2, `no-fencing` 222 to 16, `lost-wakeup` 52 to 1, `vote-not-persisted` 182 to 10, `commit-no-quorum` 255 to 13.

## Run the tests

```
pip install -e ".[dev]"
python -m pytest              # about a minute and a half
mypy
python bench/verify.py all    # the large comparisons
python bench/strategies.py    # schedules to find each bug
python bench/mutants.py       # bugs planted in Seedwright itself
python web/build.py web/index.html docs/timetable.svg
```

## Limitations

- Code takes no virtual time. A race needs two events at one virtual instant, or an `await` that takes time; a slow computation between two statements is never interleaved. Pausing a host is the only model of slowness.
- With the default `granularity=task`, tasks may overtake each other in ways one asyncio loop would not do by itself. Use `granularity=host` for schedules that a real loop can produce as they stand.
- DPOR is exhaustive over schedules only, for one fixed draw of latencies and faults, and preserves final states, not every intermediate state: use checks rather than per-step invariants with it. With the default independence it cannot reduce interleavings inside one host. It assumes that hosts share no Python objects. `independence=tracked` trusts the program to keep shared state in tracked objects. On programs with many steps it covers a small corner of the space.
- The C extensions of third-party libraries (uvloop, database drivers) do not run on the simulated loop. TLS, Unix sockets, subprocesses, signals and executors are refused.
- A random generator created before the run and seeded from the operating system is not detected, nor is one call site that calls an allowed function first and a forbidden one later. Order that depends on string hashes or addresses shows up only with `--verify` or when a replay differs.
- The disk model follows POSIX in its strictest reading. Real file systems lose less; `fs.ordered_metadata` is closer to a journal. Directory creation is always durable. Symbolic links, permissions, locks and memory maps are not modelled.
- Register transactions prove only what a single transaction witnesses. G2 reports do not distinguish predicates, and snapshot isolation is not checked separately.
- Shrinking is 1-minimal, not globally minimal.
- The case studies are small and their bugs were planted by the same author as the tool, so the table above says nothing about finding unknown bugs in large programs.

## License

MIT
