"""A small, version-independent pseudo-random generator (SplitMix64).

``random.Random`` does not promise that every method yields the same numbers on
every Python release, so recorded seeds would not be portable. SplitMix64 is
fully specified in a dozen lines.
"""

from __future__ import annotations

import hashlib

_MASK = (1 << 64) - 1


def derive(seed: int, *labels: object) -> int:
    """Hash a seed and a list of labels to an independent 64-bit seed."""
    text = "\x1f".join([str(seed), *map(str, labels)])
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


class SplitMix:
    """SplitMix64 with the few drawing helpers the framework needs."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state = seed & _MASK

    def next64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        """Uniform integer in ``[0, n)``, rejecting the biased tail."""
        if n <= 0:
            raise ValueError("below() needs a positive bound")
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            v = self.next64()
            if v < limit:
                return v % n

    def unit(self) -> float:
        """Uniform float in ``[0, 1)`` with 53 bits."""
        return (self.next64() >> 11) / (1 << 53)
