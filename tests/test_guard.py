"""Real time, randomness, threads, sockets and processes are caught."""

from __future__ import annotations

import asyncio
import datetime
import io
import os
import random
import secrets
import socket
import subprocess
import threading
import time
import uuid
from _thread import start_new_thread
from collections.abc import Callable
from datetime import datetime as aliased_datetime
from pathlib import Path
from random import randint as aliased_randint
from random import random as aliased_random
from time import monotonic as aliased_monotonic
from time import sleep as aliased_sleep
from time import time as aliased_time
from typing import Any

import pytest

from seedwright import RandomStrategy, SimConfig, Target

RAW_OPEN = io.FileIO

FORBIDDEN: dict[str, Callable[[], Any]] = {
    "time.time()": lambda: time.time(),
    "time.monotonic()": lambda: time.monotonic(),
    "time.perf_counter()": lambda: time.perf_counter(),
    "time.sleep()": lambda: time.sleep(0),
    "random.random()": lambda: random.random(),
    "random.choice()": lambda: random.choice([1]),
    "random.Random()": lambda: random.Random(),
    "os.urandom()": lambda: os.urandom(1),
    "secrets": lambda: secrets.token_hex(),
    "uuid4": lambda: uuid.uuid4(),
    "datetime.now()": lambda: datetime.datetime.now(),
    "Thread": lambda: threading.Thread(target=print).start(),
    "start_new_thread": lambda: start_new_thread(print, ()),
    "socket": lambda: socket.socket(),
    "Popen": lambda: subprocess.Popen(["true"]),
    "os.system": lambda: os.system("true"),
    "FileIO": lambda: RAW_OPEN("/etc/hosts"),
    "scandir": lambda: list(os.scandir("/")),
    "from time import time": lambda: aliased_time(),
    "from time import monotonic": lambda: aliased_monotonic(),
    "from time import sleep": lambda: aliased_sleep(0),
    "from random import random": lambda: aliased_random(),
    "from random import randint": lambda: aliased_randint(1, 2),
    "from datetime import datetime": lambda: aliased_datetime.today(),
    "executor": lambda: asyncio.get_running_loop().run_in_executor(None, print),
    "to_thread": lambda: asyncio.create_task(asyncio.to_thread(print)),
    "add_reader": lambda: asyncio.get_running_loop().add_reader(0, print),
    "signals": lambda: asyncio.get_running_loop().add_signal_handler(2, print),
    "subprocess": lambda: asyncio.create_task(asyncio.create_subprocess_exec("true")),
}


@pytest.mark.parametrize("name", FORBIDDEN)
def test_violation_is_reported_with_its_place(name: str) -> None:
    async def main() -> None:
        await asyncio.sleep(0.1)
        try:
            FORBIDDEN[name]()
            await asyncio.sleep(0.1)
        except Exception:
            pass  # swallowing the error does not hide the violation

    failure = Target.of(main).run().failure
    assert failure is not None and failure.kind == "nondeterminism", failure
    if "simulation" not in failure.message:
        assert "test_guard.py:" in failure.message or name in ("uuid4", "secrets"), failure


def test_everything_is_restored_afterwards() -> None:
    before = [time.time, random.random, os.urandom, open, os.replace, random.Random.seed, socket.socket.__init__]

    async def main() -> None:
        await asyncio.sleep(1)

    Target.of(main).run()
    after = [time.time, random.random, os.urandom, open, os.replace, random.Random.seed, socket.socket.__init__]
    assert before == after
    assert time.time() > 1e9 and 0 <= aliased_random() < 1 and random.Random()


def test_allowed_things_are_left_alone(tmp_path: Path) -> None:
    async def main() -> Any:
        rng = random.Random(7)
        import colorsys  # a real import inside a simulation

        moment = datetime.datetime(2020, 1, 1) + datetime.timedelta(seconds=1)
        return rng.randrange(100), colorsys.rgb_to_hsv(0, 0, 0), moment.isoformat()

    run = Target.of(main).run()
    assert run.failure is None and run.outcome[0] == random.Random(7).randrange(100)


def test_virtual_time_and_randomness_can_be_supplied() -> None:
    async def main() -> Any:
        a, b = time.time(), time.monotonic()
        await asyncio.sleep(5)
        return time.time() - a, time.monotonic_ns() / 1e9 - b, random.randrange(10**9), random.choice("abc")

    target = Target.of(main, config=SimConfig(virtual_time=True, virtual_random=True))
    runs = [target.run(RandomStrategy(s), s) for s in (1, 1, 2)]
    assert runs[0].failure is None
    assert runs[0].outcome[:2] == (5.0, 5.0)
    assert runs[0].outcome == runs[1].outcome
    assert runs[0].outcome[2] != runs[2].outcome[2]


def test_the_monitor_is_what_catches_aliases() -> None:
    async def main() -> float:
        return aliased_time()

    assert Target.of(main).run().failure is not None
    assert Target.of(main, config=SimConfig(monitor=False)).run().failure is None
