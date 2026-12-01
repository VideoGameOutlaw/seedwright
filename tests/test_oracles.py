"""The fast checkers against brute force, on random small inputs.

The counts here keep CI quick; ``bench/verify.py`` runs the same comparisons at scale.
"""

from __future__ import annotations

import random

import pytest

from oracles import (
    brute_linearizable,
    dsg_kinds,
    naive,
    random_formula,
    random_history,
    random_trace,
    random_txns,
    serializable,
)
from seedwright import MODELS, Operation, Txn, check_linearizable, check_transactions, evaluate, parse
from seedwright.ltl import Point, holds


@pytest.mark.parametrize("kind", ["register", "counter", "queue"])
def test_linearizability_matches_brute_force(kind: str) -> None:
    rng = random.Random(kind)
    verdicts = [0, 0]
    for _ in range(3000):
        ops = random_history(rng, kind, rng.randint(1, 5))
        want = brute_linearizable(MODELS[kind], ops)
        assert check_linearizable(MODELS[kind], ops).valid is want, ops
        verdicts[want] += 1
    assert min(verdicts) > 300, verdicts


def op(process: str, f: str, value: object, call: int, ret: int | None, result: object = None) -> Operation:
    return Operation(process, f, value, call, ret, result)


def test_known_histories() -> None:
    reg, kv = MODELS["register"], MODELS["kv"]
    stale = [op("a", "write", 1, 0, 1), op("a", "write", 2, 2, 3), op("b", "read", None, 4, 5, 1)]
    result = check_linearizable(reg, stale)
    assert result.valid is False and result.stuck is stale[2]
    assert "read(None) -> 1" in result.explain()
    concurrent = [op("a", "write", 1, 0, 10), op("b", "read", None, 2, 3, 1), op("c", "read", None, 4, 5, 1)]
    assert check_linearizable(reg, concurrent).valid
    flip = [op("a", "write", 1, 0, 10), op("b", "read", None, 2, 3, 1), op("c", "read", None, 4, 5, None)]
    assert check_linearizable(reg, flip).valid is False
    # An operation with unknown outcome may take effect late, or never.
    lost = [op("a", "write", 1, 0, None), op("b", "read", None, 2, 3, None), op("b", "read", None, 4, 5, 1)]
    assert check_linearizable(reg, lost).valid
    back = [*lost, op("b", "read", None, 6, 7, None)]
    assert check_linearizable(reg, back).valid is False
    two_keys = [op("a", "put", ["x", 1], 0, 1), op("b", "get", ["y"], 2, 3, None)]
    assert check_linearizable(kv, two_keys).parts == 2
    # JSON true and 1 are different values.
    assert check_linearizable(reg, [op("a", "write", 1, 0, 1), op("a", "read", None, 2, 3, True)]).valid is False


def test_other_models() -> None:
    mutex, fenced, sets = MODELS["mutex"], MODELS["fenced"], MODELS["set"]
    both = [op("a", "acquire", "l", 0, 1), op("b", "acquire", "l", 2, 3)]
    assert check_linearizable(mutex, both).valid is False
    released = [both[0], op("a", "release", "l", 2, 3), op("b", "acquire", "l", 4, 5)]
    assert check_linearizable(mutex, released).valid
    assert check_linearizable(fenced, [op("a", "acquire", "l", 0, 1, 5), op("b", "acquire", "l", 2, 3, 5)]).valid is False
    assert check_linearizable(sets, [op("a", "add", 1, 0, 1), op("b", "contains", 1, 2, 3, False)]).valid is False
    assert check_linearizable(sets, [op("a", "add", 1, 0, 1), op("b", "contains", 2, 2, 3, False)]).valid


def test_budget_is_reported_as_undecided() -> None:
    ops = [op(str(i), "enqueue", i, i, 100 + i) for i in range(12)]
    ops.append(op("z", "dequeue", None, 200, 201, 99))
    result = check_linearizable(MODELS["queue"], ops, budget=500)
    assert result.valid is None and "undecided" in result.explain()


def test_transactions_match_definitions_when_order_is_known() -> None:
    rng = random.Random(1)
    seen: dict[str, int] = {}
    for _ in range(2500):
        keys = rng.randint(1, 2)
        txns = random_txns(rng, rng.randint(2, 4), keys, final_reads=True)
        order = {k: txns[len(txns) - keys + k].ops[0][2] for k in range(keys)}
        report = check_transactions(txns)
        if any(f == "r" and order[k][: len(v)] != v for t in txns for f, k, v in t.ops):
            assert report.kinds & {"incompatible-order", "internal"}, txns
            assert not serializable(txns), txns
            continue
        cycles = report.kinds & {"G0", "G1c", "G-single", "G2"}
        assert cycles == dsg_kinds(txns, order), txns
        assert (not report.anomalies) == serializable(txns), txns
        for k in report.kinds or {"none"}:
            seen[k] = seen.get(k, 0) + 1
    assert {"none", "G1c", "G-single", "G2", "G0", "G1b"} <= set(seen), seen


def test_transactions_are_sound_when_order_is_unknown() -> None:
    rng = random.Random(2)
    found = 0
    for _ in range(2500):
        txns = random_txns(rng, rng.randint(2, 5), 2, final_reads=False)
        if check_transactions(txns).anomalies:
            found += 1
            assert not serializable(txns), txns
    assert found > 200


def test_registers_are_sound() -> None:
    rng = random.Random(3)
    found = 0
    for _ in range(3000):
        n, value = rng.randint(2, 4), 0
        plans = []
        for t in range(n):
            ops = []
            for _ in range(rng.randint(1, 3)):
                value += 1
                ops.append(("w", rng.randrange(2), value) if rng.random() < 0.5 else ("r", rng.randrange(2), None))
            plans.append(ops)
        written = {k: [v for ops in plans for f, q, v in ops if f == "w" and q == k] for k in (0, 1)}
        txns = [Txn(t, [(f, k, rng.choice([None, *written[k]]) if f == "r" else v) for f, k, v in ops])
                for t, ops in enumerate(plans)]
        if check_transactions(txns, "register").anomalies:
            found += 1
            assert not serializable(txns, "register"), txns
    assert found > 300


def test_named_anomalies() -> None:
    def kinds(*txns: list[tuple[str, object, object]], **status: str) -> set[str]:
        return check_transactions([Txn(i, t, status.get(f"t{i}", "ok")) for i, t in enumerate(txns)]).kinds

    assert kinds([("append", "x", 1), ("append", "y", 1)], [("append", "x", 2), ("append", "y", 2)],
                 [("r", "x", [1, 2]), ("r", "y", [2, 1])]) >= {"G0"}
    assert kinds([("append", "x", 1)], [("r", "x", [1])], t0="fail") == {"G1a"}
    assert kinds([("append", "x", 1), ("append", "x", 2)], [("r", "x", [1])]) >= {"G1b"}
    assert kinds([("append", "x", 1), ("r", "y", [1])], [("append", "y", 1), ("r", "x", [1])]) == {"G1c"}
    lost_update = kinds([("r", "x", []), ("append", "x", 1)], [("r", "x", []), ("append", "x", 2)],
                        [("r", "x", [1, 2])])
    assert lost_update == {"G-single"}
    skew = kinds([("r", "x", []), ("append", "y", 1)], [("r", "y", []), ("append", "x", 1)])
    assert skew == {"G2"}
    assert kinds([("r", "x", [1])]) == {"G1a"}
    assert kinds([("append", "x", 1), ("r", "x", [])]) == {"internal"}
    assert kinds([("append", "x", 1)], [("r", "x", [1])], t0="info") == set()
    assert kinds([("append", "x", 1)], [("append", "x", 2)], [("r", "x", [1])], [("r", "x", [2])]) >= {
        "incompatible-order"}


def test_realtime_catches_stale_reads() -> None:
    txns = [Txn(0, [("append", "x", 1)], call=0, ret=1), Txn(1, [("r", "x", [])], call=2, ret=3)]
    assert check_transactions(txns).kinds == set()
    assert check_transactions(txns, realtime=True).kinds == {"realtime"}


def test_ltl_matches_the_definition() -> None:
    rng = random.Random(4)
    verdicts = [0, 0]
    for _ in range(4000):
        formula = random_formula(rng, rng.randint(1, 4))
        trace = random_trace(rng, rng.randint(1, 7))
        got = evaluate(formula, trace)
        assert got == [naive(formula, trace, i) for i in range(len(trace))], (str(formula), trace)
        verdicts[got[0]] += 1
    assert min(verdicts) > 1000


def test_ltl_syntax() -> None:
    trace = random_trace(random.Random(0), 3)
    assert holds(parse("true & (!false | p)"), trace)
    f = parse("G (a.b == 3 -> F[0,250ms] !c)")
    assert (f.op, f.args[0].args[1].hi) == ("G", 250_000_000)
    assert parse("p->q").op == "->"
    assert parse("a -> b -> c") == parse("a -> (b -> c)")
    assert parse("a U b U c") == parse("a U (b U c)")
    assert parse("!a & b | c") == parse("((!a) & b) | c")
    for bad in ("", "G", "p &", "F[2s,1s] p", "p)", "(p", "p == ", "X[0,1s] p", "p $ q"):
        with pytest.raises(ValueError):
            parse(bad)


def test_equal_looking_values_are_kept_apart() -> None:
    trace = [Point(0, {"x": True}), Point(1, {"x": 1})]
    assert evaluate(parse("x == 1 | x == 1"), trace) == [False, True]
    assert evaluate(parse("!(x == 1) & x == true"), trace) == [True, False]
    assert evaluate(parse("x == true & x == 1"), trace) == [False, False]
    for a, b in ((True, 1), (True, ["bool", 1]), ({"a": 1}, ["dict", ["a", 1]])):
        ops = [Operation("p", "write", a, 0, 1), Operation("p", "read", None, 2, 3, b)]
        assert check_linearizable(MODELS["register"], ops).valid is False
