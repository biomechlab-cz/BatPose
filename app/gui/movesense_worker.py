"""Run Movesense coroutines on a background asyncio loop; report back on the GUI thread.

BLE (``bleak``) is asyncio-based and, on Windows, must not run on the Qt main
thread (COM apartment).  One daemon thread owns an event loop for the whole
session so a held BLE connection outlives individual commands.
"""

from __future__ import annotations

import asyncio
import itertools
import threading
from collections.abc import Callable, Coroutine
from typing import Any

from PySide6.QtCore import QObject, Signal

Done = Callable[[Any], None] | None
Failed = Callable[[BaseException], None] | None


class MovesenseRunner(QObject):
    """``submit(coro, on_done, on_error)``; callbacks run on the GUI thread."""

    _finished = Signal(int, object)
    _failed = Signal(int, object)
    #: emitted (on the GUI thread) for callbacks scheduled from the loop thread
    _call = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._jobs: dict[int, tuple[Done, Failed]] = {}
        self._ids = itertools.count(1)
        self._finished.connect(self._on_finished)
        self._failed.connect(self._on_failed)
        self._call.connect(lambda fn: fn())

    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever, name="movesense-ble", daemon=True
            )
            self._thread.start()
        return self._loop

    def submit(self, coro: Coroutine, on_done: Done = None, on_error: Failed = None) -> None:
        job = next(self._ids)
        self._jobs[job] = (on_done, on_error)
        fut = asyncio.run_coroutine_threadsafe(coro, self._ensure_loop())

        def _done(f) -> None:  # loop thread → queued signal → GUI thread
            exc = f.exception()
            if exc is not None:
                self._failed.emit(job, exc)
            else:
                self._finished.emit(job, f.result())

        fut.add_done_callback(_done)

    def call_in_gui(self, fn: Callable[[], None]) -> None:
        """Thread-safe: run *fn* on the GUI thread (e.g. from a BLE callback)."""
        self._call.emit(fn)

    def _on_finished(self, job: int, result) -> None:
        on_done, _ = self._jobs.pop(job, (None, None))
        if on_done is not None:
            on_done(result)

    def _on_failed(self, job: int, exc) -> None:
        _, on_error = self._jobs.pop(job, (None, None))
        if on_error is not None:
            on_error(exc)

    def run_blocking(self, coro: Coroutine, timeout: float = 3.0):
        """Run *coro* on the loop and wait for it (used at shutdown only)."""
        fut = asyncio.run_coroutine_threadsafe(coro, self._ensure_loop())
        return fut.result(timeout=timeout)

    def shutdown(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            self._loop = None
            self._thread = None


class SyncRunner:
    """Test double: runs each coroutine to completion immediately."""

    busy = False

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._deferred: list[Callable[[], None]] = []

    def submit(self, coro: Coroutine, on_done: Done = None, on_error: Failed = None) -> None:
        try:
            result = self._loop.run_until_complete(coro)
        except Exception as exc:
            if on_error is not None:
                on_error(exc)
            self._flush()
            return
        if on_done is not None:
            on_done(result)
        self._flush()

    def call_in_gui(self, fn: Callable[[], None]) -> None:
        # Like the real runner: never run GUI code inside the loop's callbacks.
        if self._loop.is_running():
            self._deferred.append(fn)
        else:
            fn()

    def _flush(self) -> None:
        while self._deferred:
            self._deferred.pop(0)()

    def run_blocking(self, coro: Coroutine, timeout: float = 3.0):
        result = self._loop.run_until_complete(coro)
        self._flush()
        return result

    def shutdown(self) -> None:
        if not self._loop.is_closed():
            self._loop.close()
