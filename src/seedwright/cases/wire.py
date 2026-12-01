"""A one-line JSON request/response protocol over TCP, shared by the case studies."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

Message = dict[str, Any]


async def call(host: str, port: int, message: Message, timeout: float = 1.0) -> Message:
    """Send one request on a fresh connection; raises ``OSError`` or ``TimeoutError``."""
    async with asyncio.timeout(timeout):
        reader, writer = await asyncio.open_connection(host, port)
        try:
            writer.write(json.dumps(message).encode() + b"\n")
            await writer.drain()
            line = await reader.readline()
            if not line.endswith(b"\n"):
                raise ConnectionResetError("connection closed before the reply")
            reply: Message = json.loads(line)
            return reply
        finally:
            writer.close()


async def serve(port: int, handler: Callable[[Message], Awaitable[Message]]) -> None:
    """Answer requests forever."""

    async def connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while line := await reader.readline():
                if not line.endswith(b"\n"):
                    break
                reply = await handler(json.loads(line))
                writer.write(json.dumps(reply).encode() + b"\n")
                await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(connection, "0.0.0.0", port)
    async with server:
        await server.serve_forever()
