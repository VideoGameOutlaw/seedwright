"""Case studies: ordinary asyncio programs with planted bugs.

Each module has a ``scenario`` function and a ``BUGS`` table. The parameter
``bug`` selects one planted bug; without it the program is meant to be correct.
"""

from __future__ import annotations

from ..target import Target
from . import lockd, replog, taskq, walkv

CASES = {"walkv": walkv, "lockd": lockd, "taskq": taskq, "replog": replog}


def case_target(name: str, bug: str = "") -> Target:
    """The scenario of a case study, optionally with one planted bug."""
    module = CASES[name]
    if bug and bug not in module.BUGS:
        raise ValueError(f"case {name!r} has no bug {bug!r}; choose from {', '.join(module.BUGS)}")
    params = {"bug": bug} if bug else {}
    return Target.of(module.scenario, f"seedwright.cases.{name}:scenario", params)
