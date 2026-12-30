import asyncio
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from src.root.composition import shutdown_composition_root


class TestShutdownCancellation(IsolatedAsyncioTestCase):
    async def test_cancel_during_audit_flush_finishes_teardown(self):
        started = asyncio.Event()

        async def flush():
            started.set()
            await asyncio.Event().wait()

        audit = SimpleNamespace(flush=flush, close=AsyncMock())
        external = SimpleNamespace(close=AsyncMock())
        confidence = SimpleNamespace(persist_state=AsyncMock())
        budget = SimpleNamespace(force_persist=AsyncMock())
        components = {
            "reporting": SimpleNamespace(audit_logger=audit),
            "external_interfaces": external,
            "confidence_engine": confidence,
            "budget_manager": budget,
        }
        stack = AsyncExitStack()
        lock = asyncio.Lock()
        await stack.enter_async_context(lock)

        task = asyncio.create_task(shutdown_composition_root(components, stack))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertFalse(lock.locked())
        audit.close.assert_awaited_once_with()
        external.close.assert_awaited_once_with()
        confidence.persist_state.assert_awaited_once_with()
        budget.force_persist.assert_awaited_once_with()
