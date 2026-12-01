"""The command line, driven as a user would."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from seedwright.cli import main

ROOT = Path(__file__).resolve().parent.parent
STARTUP = str(ROOT / "examples" / "startup.py") + ":main"
ECHO = str(ROOT / "examples" / "echo.py") + ":main"


def test_explore_shrink_replay_view(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    small, big, smaller = (str(tmp_path / n) for n in ("small.json", "big.json", "smaller.json"))
    assert main(["run", STARTUP, "--strategy", "fifo"]) == 0
    assert "outcome 5" in capsys.readouterr().out
    assert main(["explore", STARTUP, "--strategy", "dpor", "--shrink", "--out", small, "--original", big]) == 1
    out = capsys.readouterr().out
    assert "FAILED assertion: main: served a request before the settings were loaded" in out
    assert main(["replay", small, "--events"]) == 0
    assert "reproduced exactly" in capsys.readouterr().out
    assert main(["shrink", big, "--out", smaller]) == 0
    assert json.loads(Path(smaller).read_text())["hash"] == json.loads(Path(small).read_text())["hash"]
    page = tmp_path / "view.html"
    assert main(["view", big, small, "--out", str(page)]) == 0
    assert "served a request" in page.read_text()


def test_replay_detects_a_changed_program(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    program = tmp_path / "prog_changed.py"
    program.write_text("import asyncio\nasync def main():\n    await asyncio.sleep(1)\n")
    trace = str(tmp_path / "t.json")
    assert main(["run", f"{program}:main", "--trace", trace]) == 0
    program.write_text("import asyncio\nasync def main():\n    await asyncio.sleep(2)\n")
    assert main(["replay", trace]) == 2
    assert "MISMATCH" in capsys.readouterr().out


def test_verify_and_settings(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", ECHO, "--seed", "3", "--set", "net.loss=0.2", "--verify"]) == 0
    assert "verified" in capsys.readouterr().out


def test_verify_catches_hash_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    program = tmp_path / "prog_hash.py"
    program.write_text("import asyncio\nasync def main():\n    return None\n"
                       "def go(sim):\n    async def m():\n"
                       "        for x in {'a','b','c','d','e','f'}:\n"
                       "            asyncio.create_task(asyncio.sleep(ord(x)/10))\n"
                       "        await asyncio.sleep(99)\n"
                       "    sim.host('h', m)\n")
    assert main(["run", f"{program}:go", "--verify"]) == 1
    assert "NOT DETERMINISTIC" in capsys.readouterr().out


def lines(path: Path, *records: dict[str, object]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


def rec(kind: str, process: str, f: str, value: object) -> dict[str, object]:
    return {"type": kind, "process": process, "f": f, "value": value}


def test_check_history_linearizability(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = [rec("invoke", "a", "write", 1), rec("invoke", "b", "read", None), rec("ok", "b", "read", 1),
            rec("ok", "a", "write", None)]
    path = lines(tmp_path / "h.jsonl", *good)
    assert main(["check-history", path, "--model", "register"]) == 0
    bad = [*good, rec("invoke", "b", "read", None), rec("ok", "b", "read", None)]
    assert main(["check-history", lines(tmp_path / "b.jsonl", *bad), "--model", "register"]) == 1
    assert "not linearizable" in capsys.readouterr().out
    failed = [rec("invoke", "a", "write", 1), rec("fail", "a", "write", 1), rec("invoke", "b", "read", None),
              rec("ok", "b", "read", 1)]
    assert main(["check-history", lines(tmp_path / "f.jsonl", *failed), "--model", "register"]) == 1


def test_check_history_transactions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    skew = [rec("invoke", "a", "txn", [["r", "x", None], ["append", "y", 1]]),
            rec("invoke", "b", "txn", [["r", "y", None], ["append", "x", 1]]),
            rec("ok", "a", "txn", [["r", "x", []], ["append", "y", 1]]),
            rec("ok", "b", "txn", [["r", "y", []], ["append", "x", 1]])]
    path = lines(tmp_path / "t.jsonl", *skew)
    assert main(["check-history", path, "--txn", "list"]) == 1
    assert "G2: T0 -rw-> T1 -rw-> T0" in capsys.readouterr().out


def test_check_history_ltl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = lines(tmp_path / "s.jsonl", {"t": 0, "req": True, "ok": False}, {"t": 0.3, "req": False, "ok": True})
    assert main(["check-history", path, "--ltl", "G (req -> F[0,500ms] ok)"]) == 0
    assert main(["check-history", path, "--ltl", "G (req -> F[0,200ms] ok)"]) == 1
    assert "first violation at position 0" in capsys.readouterr().out
    trace = str(tmp_path / "t.json")
    main(["run", "seedwright.cases.lockd:scenario", "--trace", trace])
    assert main(["check-history", trace, "--ltl", "G (lock.token >= 0)"]) in (0, 1)
    assert main(["check-history", trace, "--ltl", "F (c1.holding > 0)"]) == 0


@pytest.mark.parametrize("argv", [
    ["run", "missing.py:main"], ["run", "nocolon"], ["run", "no.such.module:x"], ["run", STARTUP + "x"],
    ["run", STARTUP, "--set", "net.nope=1"], ["run", STARTUP, "--set", "max_steps=abc"],
    ["run", STARTUP, "--set", "net.loss=2"], ["run", STARTUP, "--set", "net.latency_ms=-5"],
    ["run", STARTUP, "--set", "fs.lose=-1"], ["run", STARTUP, "--param", "oops"], ["explore", "seedwright.cases.walkv:scenario", "--param", "bug=x"],
    ["check-history", "missing.jsonl", "--model", "kv"], ["replay", str(ROOT / "pyproject.toml")],
])
def test_mistakes_give_exit_code_two(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 2
    assert capsys.readouterr().err.startswith("error: ")


def test_bad_histories(tmp_path: Path) -> None:
    for i, records in enumerate((
        [rec("ok", "a", "read", 1)],
        [rec("invoke", "a", "read", 1), rec("invoke", "a", "read", 1)],
        [rec("sideways", "a", "read", 1)],
        [rec("invoke", "a", "dance", 1), rec("ok", "a", "dance", 1)],
        [{"type": "invoke"}],
    )):
        assert main(["check-history", lines(tmp_path / f"{i}.jsonl", *records), "--model", "register"]) == 2
    (tmp_path / "x.jsonl").write_text("{nope\n")
    assert main(["check-history", str(tmp_path / "x.jsonl"), "--model", "register"]) == 2


def test_cases_lists_every_bug(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["cases"]) == 0
    assert "vote-not-persisted" in capsys.readouterr().out
