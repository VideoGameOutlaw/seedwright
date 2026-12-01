"""A scenario with two hosts, a flaky network and a crash, using ordinary streams.

    seedwright explore examples/echo.py:main --runs 200
"""

import asyncio

from seedwright import NetConfig, Simulation, scenario


async def server() -> None:
    async def connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while line := await reader.readline():
            writer.write(line.upper())
            await writer.drain()
        writer.close()

    async with await asyncio.start_server(connection, "0.0.0.0", 9000) as listener:
        await listener.serve_forever()


async def client(count: int) -> None:
    for i in range(count):
        for attempt in range(10):
            try:
                async with asyncio.timeout(1.0):
                    reader, writer = await asyncio.open_connection("server", 9000)
                    writer.write(f"hello {i}\n".encode())
                    reply = await reader.readline()
                    writer.close()
                if reply:
                    assert reply == f"HELLO {i}\n".encode()
                    break
            except (OSError, TimeoutError):
                await asyncio.sleep(0.1)
        else:
            raise RuntimeError("the server never answered")


@scenario(net=NetConfig(loss=0.05, split=0.3))
def main(sim: Simulation) -> None:
    sim.host("server", server)
    sim.host("client", client, 5, client=True)
    sim.nemesis(crash=["server"], every_ms=20, until_ms=300)
