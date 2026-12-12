"""A private asyncio event loop on its own thread, driven from synchronous code.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import asyncio
import threading


class LoopThread:
    """Owns one event loop thread; `run` blocks the caller until a coroutine finishes."""

    def __init__(self, name: str):
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._serve, name=name, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coro, timeout: float = 15.0):
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout)
        except TimeoutError:
            future.cancel()
            raise

    async def _drain(self) -> None:
        await self.loop.shutdown_asyncgens()
        await self.loop.shutdown_default_executor()

    def close(self) -> None:
        """Drain helpers, stop the loop and join the thread."""
        self.run(self._drain())
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5.0)
        self.loop.close()
