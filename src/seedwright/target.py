"""Targets: what to run, loaded from ``file.py:name`` or ``package.module:name``."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .errors import SeedwrightError
from .loop import Controller
from .sim import SimConfig, Simulation
from .strategy import Strategy
from .trace import RunResult

Build = Callable[[Simulation], None]


def scenario(**config: Any) -> Callable[[Build], Build]:
    """Attach a default :class:`SimConfig` to a scenario function."""

    def mark(fn: Build) -> Build:
        setattr(fn, "__seedwright_config__", SimConfig(**config))
        return fn

    return mark


@dataclass
class Target:
    """A program under test plus its parameters and configuration."""

    spec: str
    fn: Callable[..., Any]
    params: dict[str, Any] = field(default_factory=dict)
    config: SimConfig = field(default_factory=SimConfig)

    @classmethod
    def of(cls, fn: Callable[..., Any], spec: str = "", params: dict[str, Any] | None = None,
           config: SimConfig | None = None) -> Target:
        chosen = config or getattr(fn, "__seedwright_config__", None) or SimConfig()
        return cls(spec or getattr(fn, "__name__", "target"), fn, dict(params or {}), chosen)

    @classmethod
    def load(cls, spec: str, params: dict[str, Any] | None = None, config: SimConfig | None = None) -> Target:
        where, sep, name = spec.rpartition(":")
        if not sep or not where or not name:
            raise SeedwrightError(f"target {spec!r} is not of the form file.py:name or module:name")
        if where.endswith(".py"):
            path = Path(where).resolve()
            if not path.is_file():
                raise SeedwrightError(f"no such file: {where}")
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
            loaded = importlib.util.spec_from_file_location(path.stem, path)
            if loaded is None or loaded.loader is None:
                raise SeedwrightError(f"cannot import {where}")
            module = importlib.util.module_from_spec(loaded)
            sys.modules[path.stem] = module
            # Not exec_module: its bytecode cache trusts size and time, and a quick edit can keep both.
            exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), module.__dict__)
        else:
            try:
                module = importlib.import_module(where)
            except ModuleNotFoundError as exc:
                raise SeedwrightError(f"cannot import {where}: {exc}") from exc
        fn = getattr(module, name, None)
        if not callable(fn):
            raise SeedwrightError(f"{where} has no callable {name!r}")
        return cls.of(fn, spec, params, config)

    def with_config(self, **options: Any) -> Target:
        return replace(self, config=self.config.with_options(**options))

    def run(self, strategy: Strategy | None = None, seed: int = 0,
            controller: Controller | None = None) -> RunResult:
        """One simulation. ``async def`` targets run alone on a host named ``main``."""
        sim = Simulation(strategy, seed, self.config, controller, self.params)
        if inspect.iscoroutinefunction(self.fn):
            params = self.params

            async def main() -> Any:
                return await self.fn(**params)

            sim.host("main", main, client=True)
        else:
            self.fn(sim)
            if not sim.hosts:
                raise SeedwrightError(f"{self.spec}: the scenario declared no hosts")
        return sim.run()
