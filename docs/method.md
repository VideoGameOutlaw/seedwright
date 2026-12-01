# How Seedwright works

## One run

A run is a function of the program, its configuration and a sparse table of
*decisions*. Every nondeterministic choice asks for an integer in `[0, n)` from a
named stream: `sched` for scheduling, `net:a>b` for the latency of a link,
`loss:a>b`, `disk:kv` for what survives a power loss, `nemesis` for faults, and so
on. Zero always means the dullest option: first come first served, lowest latency,
nothing lost, no fault. A trace file stores the non-zero decisions, the
configuration and a hash of the complete event log. Separate streams matter for
shrinking: removing one fault does not shift the latencies of unrelated links.

### The loop

`SimLoop` implements `asyncio.AbstractEventLoop`. Callbacks are grouped into
*strands*, each a FIFO queue:

| what | strand |
|---|---|
| steps and wake-ups of a task | one per task |
| plain `call_soon` callbacks | one per scheduling strand |
| `call_later` / `call_at` timers | one per timer |
| network deliveries | one per connection direction or datagram |

At each step the strategy picks one ready strand and its first callback runs.
Time moves only when no strand is ready; it jumps to the next event. Work that
belongs to the world (packets in flight, faults) runs during that jump and is not a
scheduling choice.

asyncio documents that `call_soon` callbacks run in registration order. Strands keep
that order among callbacks of one creator, but let tasks overtake each other. That
over-approximates a single real event loop: a schedule found this way may need a
change in I/O timing, or a small change in the program, to occur in production. With
`granularity=host` each host is a single strand, every host keeps asyncio's exact
order, and only the interleaving between hosts, the network and faults vary.

Strand names are derived from their creator (`kv.t0.t2` is the third task created by
the first task created on `kv`), so the same task has the same name in every
schedule.

### Network, disk, hosts

TCP segments have a drawn latency, arrive in order, may be split, and are
retransmitted through loss and partitions until `tcp_timeout_ms`. A power loss
(`crash`) leaves peers with half-open connections; the restarted host answers with a
reset. A process kill sends resets at once and keeps the page cache. UDP datagrams
can be lost, duplicated and overtaken. Partitions can be one-way.

Every file has volatile contents, synced contents and a list of writes between them.
On power loss each write is kept, lost or cut at some byte, independently of the
others. Creations, renames and removals queue until the *directory* is synced and are
kept or lost one by one (or as a prefix, with `fs.ordered_metadata`). A disk operation
can itself be the moment of the power loss: the running step stops there.

Crashed tasks do not run their `finally` blocks. Their coroutines are parked and closed
after the run, when no simulated call has any effect.

### Catching real nondeterminism

`open` and the `os` file functions are routed to the running host's disk. Real clocks,
global random numbers, threads, sockets, processes and unsupported loop methods stop
the run with a `nondeterminism` failure that names the file and line, even if the
program swallows the exception. Three layers look for them: patched module
attributes, `sys.monitoring` CALL events (for `from time import time`), and an audit
hook (for `io.FileIO`, `os.system` and the like). `virtual_time` and
`virtual_random` supply simulated values instead of failing.

What cannot be seen from inside is dependence on addresses or string hashes.
`run --verify` therefore repeats the run in fresh processes with other values of
`PYTHONHASHSEED`. Futures and tasks have sequence numbers as hashes, so sets of them
(as in `asyncio.wait` and `TaskGroup`) iterate reproducibly.

## Exploration

* **random**: uniform over ready strands; faults by their own bias.
* **pct**: random priorities, the highest ready strand runs, `depth - 1` random
  priority drops (Burckhardt et al. 2010). The horizon is the longest run so far.
* **coverage**: keeps runs that reached a new feature, where a feature is a pair
  (previous, next) of state observations or message shapes on one host, and mutates
  them by cutting decision streams and flipping single decisions.
* **dpor**: exhaustive over schedules.

### DPOR

`dpor.py` implements source-DPOR with sleep sets (Abdulla et al. 2014). After each
execution, happens-before is rebuilt from same-strand order, creation edges, and
conflicts between footprints. Each immediate race gets its reversal planned unless an
initial of the reversed sequence is already planned or asleep.

The simulator has two properties that make this short. Ready strands never become
unready (a cancelled callback still takes a turn and does nothing). Steps at different
virtual times never race, because time moves only when nothing is ready.

Footprints come in two precisions. With `independence=host` (the default) any two
steps of one host conflict, which is sound for arbitrary code provided hosts share no
Python objects. With `tracked`, steps conflict only when they touch the same `Cell`,
`SharedDict`, `Tracked` attribute, asyncio primitive, future, link, file or history,
and the program promises to share nothing else.

Footprints are compared across executions, so object names must not depend on the
schedule. An early version numbered objects in order of first use. The comparison with
brute force found the resulting unsound sleep sets on a program of two tasks and six
operations; names now derive from the creator, like strand names.

If the program ends (or fails) while other strands are ready, the last step counts as
conflicting with everything, so that the pending work also gets its turn before it.

### Shrinking

Shrinking replays subsets of the decisions and keeps those with the same failure
kind: drop whole streams, delta-debug the rest, lower values, repeat. If the budget
suffices the result is 1-minimal: no single decision can be dropped. A smaller
failure reached through a different set of decisions may exist.

## Oracles

**Linearizability.** Lowe's refinement of Wing and Gong's search over a linked list of
calls and returns, memoising (set of linearised operations, model state). Histories
are split by the model's `key` first. Operations without a known outcome may take
effect at any later point or never.

**Transactions.** For list-append histories the longest read of a key gives its
version order. The checker reports aborted reads (G1a), intermediate reads (G1b),
internal inconsistencies, incompatible orders, and cycles: G0 (ww only), G1c (ww and
wr), G-single (exactly one rw), G2 (an rw edge all of whose cycles have two or more rw
edges). `--realtime` adds real-time edges when nothing else was found. Register
histories use only version orders that a transaction itself witnesses, so many
violations cannot be proven from them.

**Temporal logic.** LTL with past operators and MTL intervals over finite timed
traces, evaluated backwards in O(formula x n log n). `X` is strong, `WX` weak, `W` has
no interval.
