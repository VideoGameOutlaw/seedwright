"""A plain asyncio program that works on the real loop and is wrong anyway.

``serve`` assumes that ``load`` has finished after two turns of the event loop.
asyncio's first-come-first-served order makes that true every time; nothing
guarantees it once ``load`` needs one more turn.

    python examples/startup.py                       # always prints 5
    seedwright explore examples/startup.py:main --strategy dpor --shrink --out race.json
"""

import asyncio


async def main() -> int:
    settings: dict[str, int] = {}

    async def load() -> None:
        await asyncio.sleep(0)
        settings["limit"] = 5

    async def serve() -> int:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert "limit" in settings, "served a request before the settings were loaded"
        return settings["limit"]

    async with asyncio.TaskGroup() as group:
        group.create_task(load())
        task = group.create_task(serve())
    return task.result()


if __name__ == "__main__":
    print(asyncio.run(main()))
