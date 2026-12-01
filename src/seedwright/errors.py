"""Exception types raised by the framework."""

from __future__ import annotations


class SeedwrightError(Exception):
    """Base class for errors caused by incorrect use of the framework."""


class NondeterminismError(SeedwrightError):
    """Simulated code touched real time, randomness, threads, sockets or processes."""


class SimCrash(BaseException):
    """Unwinds simulated code whose host lost power in the middle of a step.

    It derives from ``BaseException`` so ``except Exception`` in simulated code
    does not swallow a power failure.
    """


class RedundantExecution(BaseException):
    """Every enabled strand is asleep: DPOR already covered this execution."""


def leaves(exc: BaseException) -> list[BaseException]:
    """The exceptions inside nested exception groups."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for inner in exc.exceptions for leaf in leaves(inner)]
    return [exc]


def classify(exc: BaseException) -> tuple[str, str]:
    """``(kind, message)`` of an exception; assertions win inside groups."""
    found = leaves(exc)
    for leaf in found:
        if isinstance(leaf, AssertionError):
            return "assertion", str(leaf).splitlines()[0] if str(leaf) else "assert failed"
    return "exception", "; ".join(f"{type(e).__name__}: {e}" for e in found)
