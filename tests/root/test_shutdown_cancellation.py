import asyncio
from contextlib import AsyncExitStack
from contextvars import ContextVar
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from src.root.composition import shutdown_composition_root


class TestShutdownCancellation(IsolatedAsyncioTestCase):
    async def test_noncallable_stack_close_reports_failure(self):
        lock = asyncio.Lock()
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(lock)
            stack.aclose = None

            result = await shutdown_composition_root({}, stack)

            self.assertTrue(lock.locked())
            self.assertEqual(
                result.component_errors, {"exit_stack": "'NoneType' object is not callable"}
            )
        self.assertFalse(lock.locked())

    async def test_ordinary_shutdown_resets_caller_context(self):
        state = ContextVar("state", default="idle")
        stack = AsyncExitStack()
        stack.callback(state.reset, state.set("active"))

        result = await shutdown_composition_root({}, stack)

        self.assertEqual(result.component_errors, {})
        self.assertEqual(state.get(), "idle")

    async def test_cancel_during_audit_flush_finishes_teardown(self):
        await self.check_shutdown(cancel_again=False)

    async def test_repeat_cancellation_waits_for_exit_stack(self):
        await self.check_shutdown(cancel_again=True)

    async def test_eager_shutdown_finishes_teardown(self):
        loop = asyncio.get_running_loop()
        previous = loop.get_task_factory()
        loop.set_task_factory(asyncio.eager_task_factory)
        try:
            await self.check_shutdown(cancel_again=False)
        finally:
            loop.set_task_factory(previous)

    async def test_audit_close_failure_preserves_cancellation(self):
        await self.check_shutdown(cancel_again=False, close_error=OSError("close failed"))

    async def test_normal_shutdown_finishes_teardown(self):
        audit = SimpleNamespace(flush=AsyncMock(), close=AsyncMock())
        external = SimpleNamespace(close=AsyncMock())
        confidence = SimpleNamespace(persist_state=AsyncMock())
        budget = SimpleNamespace(force_persist=AsyncMock())
        stack = AsyncExitStack()
        lock = asyncio.Lock()
        await stack.enter_async_context(lock)
        result = await shutdown_composition_root(
            {
                "reporting": SimpleNamespace(audit_logger=audit),
                "external_interfaces": external,
                "confidence_engine": confidence,
                "budget_manager": budget,
            },
            stack,
        )
        self.assertEqual(result.component_errors, {})
        self.assertFalse(lock.locked())
        audit.flush.assert_awaited_once_with()
        audit.close.assert_awaited_once_with()
        external.close.assert_awaited_once_with()
        confidence.persist_state.assert_awaited_once_with()
        budget.force_persist.assert_awaited_once_with()

    async def check_shutdown(self, *, cancel_again, close_error=None):
        started = asyncio.Event()
        closing = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def gated_cleanup():
            closing.set()
            await release.wait()
            finished.set()

        original = None

        async def flush():
            nonlocal original
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                original = exc
                raise

        audit = SimpleNamespace(flush=flush, close=AsyncMock(side_effect=close_error))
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

        stack.push_async_callback(gated_cleanup)

        async def shutdown():
            state = ContextVar("state", default="idle")
            stack.callback(state.reset, state.set("active"))
            try:
                await shutdown_composition_root(components, stack)
            except asyncio.CancelledError as exc:
                self.assertIs(exc, original)
                self.assertEqual(state.get(), "idle")
                self.assertTrue(finished.is_set())
                self.assertFalse(lock.locked())
                raise

        with self.assertLogs("apprentice.root", level="DEBUG") as logs:
            task = asyncio.create_task(shutdown())
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                task.cancel("flush interrupted")
                await asyncio.wait_for(closing.wait(), timeout=2)
                if cancel_again:
                    task.cancel("second cancellation")
                done, _ = await asyncio.wait({task}, timeout=0.05)
                self.assertFalse(done)
                self.assertTrue(lock.locked())
            finally:
                release.set()

            done, _ = await asyncio.wait({task}, timeout=2)
            self.assertIn(task, done)
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertTrue(finished.is_set())
        self.assertTrue(any("Audit flush cancelled" in line for line in logs.output))
        self.assertFalse(any("Component reporting shut down" in line for line in logs.output))
        self.assertFalse(lock.locked())
        audit.close.assert_awaited_once_with()
        external.close.assert_awaited_once_with()
        confidence.persist_state.assert_awaited_once_with()
        budget.force_persist.assert_awaited_once_with()
