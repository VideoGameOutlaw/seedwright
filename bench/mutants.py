"""Plants bugs in the framework itself and checks that the tests notice.

    python bench/mutants.py [part of a description]

Each mutant is one textual replacement in a temporary copy of ``src``; the listed
test files run against that copy. A surviving mutant is a hole in the tests.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results" / "mutants.json"

# (file, original text, replacement, what breaks, test files)
MUTANTS: list[tuple[str, str, str, str, str]] = [
    ("loop.py", "found.sort(key=lambda c: c.seq)", "found.sort(key=lambda c: -c.seq)",
     "ready strands offered newest first", "test_loop"),
    ("loop.py", "self.now_ns = when\n", "self.now_ns = when + 1\n", "timers fire late", "test_loop"),
    ("loop.py", "        if not handle.cancelled():\n            self._execute(handle)",
     "        if True:\n            self._execute(handle)", "cancelled callbacks run", "test_mutation_targets"),
    ("loop.py", "handle = queue.popleft()", "handle = queue.pop()", "strands lose FIFO order", "test_loop"),
    ("loop.py", "self.gens[host] = self.gens.get(host, 0) + 1", "pass", "crashed hosts keep running", "test_explore"),
    ("loop.py", "if q[0].host not in self.paused", "if True", "paused hosts run", "test_explore"),
    ("loop.py", "        return self._sim_id\n\n    def _touch", "        return id(self)\n\n    def _touch",
     "futures hash by address", "test_mutation_targets"),
    ("loop.py", 'return f"{key}{n}"\n\n    def stable_name', 'return f"{key}{self.next_id()}"\n\n    def stable_name',
     "strand names depend on the schedule", "test_dpor test_determinism"),
    ("dpor.py", "if (key, True) in b or (write and (key, False) in b):", "if (key, True) in b and write:",
     "read-write conflicts missed", "test_dpor"),
    ("dpor.py", "if q != last.strand and q in node.enabled and not conflict(acc, last.accesses)",
     "if q != last.strand and q in node.enabled", "sleep sets never wake", "test_dpor"),
    ("dpor.py", "        node.backtrack += ready[:1]", "        ready[:0]", "races never reversed", "test_dpor"),
    ("dpor.py", "if any(s in node.backtrack or s in node.sleep for s in initials):", "if node.backtrack[1:]:",
     "only one reversal per state", "test_dpor"),
    ("dpor.py", "if d.strand == e.strand or e.parent == i:", "if d.strand == e.strand:",
     "creation edges ignored", "test_mutation_targets test_dpor"),
    ("dpor.py", "                last.accesses = last.accesses | {EVERYTHING}", "                pass",
     "early termination hides alternatives", "test_mutation_targets"),
    ("shared.py", "        _touch(obj, \"*\", True)\n\n\n_ASYNC", "\n\n_ASYNC",
     "resumed lock waiters are not tracked", "test_mutation_targets test_dpor"),
    ("shared.py", "        _touch(self, \"v\", False)", "        pass", "cell reads are not tracked", "test_dpor"),
    ("net.py", "self._queue.append(_Segment(", "self._queue.appendleft(_Segment(", "TCP segments overtake", "test_net"),
    ("net.py", "if net.blocked(self.host, self.peer_host) or self.peer_host in net.down:", "if False:",
     "partitions do not hold TCP back", "test_net"),
    ("net.py", "if self.blocked(sock.host, dst):", "if False:", "partitions pass UDP", "test_mutation_targets"),
    ("net.py", "elif conn.peer is not None and not conn.peer.lost:", "elif False:", "killed processes send no reset",
     "test_mutation_targets"),
    ("net.py", "self._cut.add((y, x))", "pass", "partitions are always one-way", "test_mutation_targets"),
    ("net.py", "if self._inflight > self._high", "if False", "no backpressure", "test_net"),
    ("net.py", "copies += self.draw", "copies += 0 * self.draw", "no duplication", "test_net"),
    ("fs.py", "inode.pending.append((\"write\", offset, data))", "inode.durable = bytes(inode.data)",
     "writes are durable without fsync", "test_fs"),
    ("fs.py", "        inode.durable = bytes(inode.data)\n        inode.pending.clear()\n\n    # -- names",
     "        inode.pending.clear()\n\n    # -- names", "fsync keeps nothing", "test_fs"),
    ("fs.py", "if op.touches(target):", "if False:", "directory fsync does nothing", "test_fs"),
    ("fs.py", "payload = payload[:cut]", "pass", "no torn writes", "test_fs"),
    ("fs.py", "            table.pop(self.path, None)\n            table[self.target]", "            table[self.target]",
     "rename leaves the old name", "test_fs"),
    ("fs.py", "keep = len(self._meta) - self._lost(len(self._meta) + 1)", "keep = len(self._meta)",
     "ordered metadata is never lost", "test_fs"),
    ("guard.py", "        if label is not None:\n            raise", "        if False:\n            raise",
     "aliased time functions pass", "test_guard"),
    ("guard.py", "if owner is _INST or arg0 is _INST:", "if False:", "aliased random functions pass", "test_guard"),
    ("guard.py", "        self._report(message)\n", "", "violations can be swallowed", "test_guard"),
    ("guard.py", "        for owner, name, value in reversed(self._saved):\n            setattr(owner, name, value)",
     "        pass", "patches stay installed", "test_guard"),
    ("linear.py", "config = (done | 1 << entry.index, new_state)", "config = (0, new_state)",
     "memo forgets which operations were linearised", "test_oracles"),
    ("linear.py", "config = (done | 1 << entry.index, new_state)", "config = (done | 1 << entry.index, 0)",
     "memo forgets the state", "test_oracles"),
    ("linear.py", "                    entry = head.next\n                    continue\n            entry = entry.next",
     "                    entry = entry.next\n                    continue\n            entry = entry.next",
     "search skips earlier candidates", "test_oracles"),
    ("linear.py", "if op.ret is not None:\n            call.match", "if True:\n            call.match",
     "pending operations must return", "test_oracles"),
    ("txn.py", "            self.component_cycle(graph, inside, \"G-single\", {WW, WR}, RW)",
     "            self.component_cycle(graph, inside, \"G-single\", {WW}, RW)", "wr edges ignored in G-single",
     "test_oracles"),
    ("txn.py", "                self.edge(ident, w[0], RW)\n", "                pass\n", "no anti-dependencies", "test_oracles"),
    ("txn.py", "                if i == len(values) - 1 and not w[1]", "                if False and not w[1]",
     "intermediate reads missed", "test_oracles"),
    ("txn.py", "for key, values in order.items():\n            chain", "for key, values in list(order.items())[:1]:\n            chain",
     "version order used for one key only", "test_oracles"),
    ("txn.py", "low[work[-1][0]] = min(low[work[-1][0]], low[a])", "pass", "Tarjan does not propagate lowlinks",
     "test_oracles"),
    ("ltl.py", "bisect_left(self.times, self.times[i] + lo)", "bisect_right(self.times, self.times[i] + lo)",
     "open lower bound", "test_oracles"),
    ("ltl.py", "first_not_a[i] >= j)", "first_not_a[i] > j)", "until needs its left side at the end", "test_oracles"),
    ("ltl.py", "last_not_a[i] <= j)", "last_not_a[i] < j)", "since needs its left side at the start", "test_oracles"),
    ("ltl.py", "return [*a[1:], f.op == \"WX\"]", "return [*a[1:], True]", "strong next is weak", "test_oracles"),
    ("shrink.py", "run.failure.kind == kind", "True", "shrinking changes the failure", "test_mutation_targets"),
    ("shrink.py", "            size //= 2", "            return best", "delta debugging stops early", "test_explore"),
    ("strategy.py", "return v if 0 <= v < n else 0", "return v % n", "replay wraps out-of-range values", "test_explore"),
    ("strategy.py", "self._prio[options[best].strand] = self._low", "pass", "PCT change points do nothing", "test_mutation_targets"),
    ("strategy.py", "if rng.unit() >= bias:", "if rng.unit() < bias:", "fault bias inverted", "test_net test_fs"),
    ("rng.py", "0x94D049BB133111EB", "0x94D049BB133111EA", "wrong generator constant", "test_explore"),
    ("sim.py", "host.fs.power_loss()", "[]", "power loss spares the disk", "test_fs"),
    ("sim.py", "                finally:\n                    self._teardown()",
     "                except KeyError:\n                    raise", "coroutines leak", "test_determinism"),
    ("explore.py", "if not features <= self.seen:", "if False:", "coverage learns nothing", "test_explore"),
]


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    rows: list[dict[str, Any]] = []
    for file, old, new, what, tests in MUTANTS:
        if only not in what:
            continue
        text = (ROOT / "src" / "seedwright" / file).read_text()
        if text.count(old) != 1:
            print(f"STALE ({text.count(old)} matches) {file}: {what}", flush=True)
            rows.append({"file": file, "what": what, "result": "stale"})
            continue
        began = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            shutil.copytree(ROOT / "src" / "seedwright", src / "seedwright",
                            ignore=shutil.ignore_patterns("__pycache__"))
            (src / "seedwright" / file).write_text(text.replace(old, new))
            files = [str(ROOT / "tests" / f"{t}.py") for t in tests.split()]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]),
                   "PYTHONDONTWRITEBYTECODE": "1"}
            command = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                       "-o", f"pythonpath={src}", *files]
            try:
                done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                      check=False, timeout=180)
                result = {0: "SURVIVED", 1: "killed"}.get(done.returncode, "killed (did not load)")
            except subprocess.TimeoutExpired:
                result = "killed (timeout)"
        rows.append({"file": file, "what": what, "result": result,
                     "seconds": round(time.perf_counter() - began, 1)})
        print(f"{result:<22} {file}: {what}", flush=True)
        if not only:
            RESULTS.write_text(json.dumps(rows, indent=1) + "\n")
    killed = sum(r["result"].startswith("killed") for r in rows)
    print(f"{killed} of {len(rows)} mutants killed")
    return 0 if killed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
