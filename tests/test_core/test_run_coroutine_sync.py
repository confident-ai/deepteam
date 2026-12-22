"""Regression tests for calling the sync entry points from async code.

`RedTeamer.red_team()` used to drive `a_red_team()` through
`loop.run_until_complete()` on whatever loop `get_or_create_event_loop()`
returned. Inside an already-running loop (a FastAPI handler, Jupyter) that
either re-enters the loop or, for uvloop - which uvicorn uses by default on
Linux - raises `ValueError: Can't patch loop of type <class 'uvloop.Loop'>`
because `nest_asyncio` cannot patch it. See issue #9.
"""

import asyncio
import threading

from deepteam.utils import run_coroutine_sync


async def _double(value: int) -> int:
    await asyncio.sleep(0)
    return value * 2


def test_run_coroutine_sync_without_a_running_loop():
    assert run_coroutine_sync(_double(21)) == 42


def test_run_coroutine_sync_inside_a_running_loop():
    async def outer() -> int:
        # The calling loop is running here; the sync helper must not try to
        # re-enter it.
        return run_coroutine_sync(_double(21))

    assert asyncio.run(outer()) == 42


def test_run_coroutine_sync_inside_a_running_loop_on_another_thread():
    """The outer loop keeps running while the coroutine is driven elsewhere."""
    main_thread = threading.current_thread()
    seen_on = []

    async def record_thread() -> str:
        seen_on.append(threading.current_thread())
        return "done"

    async def outer() -> str:
        return run_coroutine_sync(record_thread())

    assert asyncio.run(outer()) == "done"
    assert seen_on and seen_on[0] is not main_thread


def test_run_coroutine_sync_propagates_exceptions():
    async def boom():
        raise ValueError("boom")

    try:
        run_coroutine_sync(boom())
    except ValueError as e:
        assert str(e) == "boom"
    else:
        raise AssertionError("expected ValueError")
