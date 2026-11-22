"""Async GSP command client for one Movesense sensor.

The client is transport-agnostic: :class:`BleakTransport` talks BLE through the
optional ``bleak`` package; :mod:`app.movesense.simulator` provides an
in-process fake used by tests and by the GUI's "SIM" serial.

Every command gets its own ``ref`` byte, so command replies, log-fetch chunks
and subscription data are routed by ref rather than by arrival order.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable
from typing import Protocol

from app.movesense import gsp
from app.movesense.timesync import Anchor, anchor_between, clock_pair


class ConnectionLost(RuntimeError):
    """The BLE link dropped while a command was outstanding."""


class Transport(Protocol):
    name: str | None

    async def connect(
        self, on_notify: Callable[[bytes], None], on_disconnect: Callable[[], None]
    ) -> None: ...

    async def write(self, data: bytes) -> None: ...

    async def disconnect(self) -> None: ...


def bleak_available() -> bool:
    try:
        import bleak  # noqa: F401
    except ImportError:
        return False
    return True


async def scan_sensors(timeout: float = 5.0) -> list[tuple[str, str, int | None]]:
    """``[(name, address, rssi)]`` of advertising Movesense sensors."""
    from bleak import BleakScanner

    found: dict[str, tuple[str, str, int | None]] = {}

    def _cb(device, adv) -> None:
        if device.name and device.name.startswith(gsp.NAME_PREFIX):
            found[device.address] = (device.name, device.address, getattr(adv, "rssi", None))

    async with BleakScanner(detection_callback=_cb):
        await asyncio.sleep(timeout)
    return sorted(found.values())


class BleakTransport:
    """BLE transport: find ``Movesense …<serial>`` by name suffix and open GSP."""

    def __init__(self, serial: str, scan_timeout: float = 10.0):
        self.serial = serial.strip()
        self.scan_timeout = scan_timeout
        self.name: str | None = None
        self._client = None

    async def connect(self, on_notify, on_disconnect) -> None:
        from bleak import BleakClient, BleakScanner

        found = asyncio.Event()
        target = None

        def _cb(device, _adv) -> None:
            nonlocal target
            name = device.name or ""
            if name.startswith(gsp.NAME_PREFIX) and name.endswith(self.serial):
                target = device
                found.set()

        scanner = BleakScanner(detection_callback=_cb)
        await scanner.start()
        try:
            await asyncio.wait_for(found.wait(), timeout=self.scan_timeout)
        except asyncio.TimeoutError:
            raise ConnectionLost(
                f"Movesense sensor ending in '{self.serial}' not found "
                f"(is it awake, in range and not connected to another app?)"
            ) from None
        finally:
            await scanner.stop()

        self.name = target.name
        self._client = BleakClient(target, disconnected_callback=lambda _c: on_disconnect())
        await self._client.connect()
        await self._client.start_notify(gsp.NOTIFY_UUID, lambda _s, data: on_notify(bytes(data)))

    async def write(self, data: bytes) -> None:
        await self._client.write_gatt_char(gsp.WRITE_UUID, data, response=True)

    async def disconnect(self) -> None:
        if self._client is None:
            return
        try:
            if self._client.is_connected:
                try:
                    await self._client.stop_notify(gsp.NOTIFY_UUID)
                except Exception:
                    pass
                await self._client.disconnect()
        finally:
            self._client = None


class MovesenseDevice:
    """GSP commands over a connected transport.  Use as ``async with``."""

    def __init__(self, transport: Transport, timeout: float = 10.0):
        self.transport = transport
        self.timeout = timeout
        self.connected = False
        self.on_disconnect: Callable[[], None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._data: dict[int, Callable[[bytes], None]] = {}
        self._no_status: set[int] = set()
        self._subs: set[int] = set()
        from app.movesense.stream import Reassembler

        self._reasm = Reassembler()  # DATA + DATA_PART2 for subscriptions
        self._ref = 0

    # ── connection ──────────────────────────────────────────────────────────

    async def __aenter__(self) -> MovesenseDevice:
        await self.connect()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.disconnect()

    @property
    def name(self) -> str | None:
        return self.transport.name

    async def connect(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self.transport.connect(self._notify_threadsafe, self._disconnect_threadsafe)
        self.connected = True

    async def disconnect(self) -> None:
        if self.connected:
            self.connected = False
            try:
                await self.transport.disconnect()
            finally:
                self._fail_pending(ConnectionLost("disconnected"))

    def _notify_threadsafe(self, data: bytes) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._on_notify, data)

    def _disconnect_threadsafe(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._on_link_lost)

    def _on_link_lost(self) -> None:
        was = self.connected
        self.connected = False
        self._fail_pending(ConnectionLost("Bluetooth link to the sensor was lost"))
        if was and self.on_disconnect is not None:
            self.on_disconnect()

    def _fail_pending(self, exc: Exception) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    def _on_notify(self, data: bytes) -> None:
        if len(data) < 2:
            return
        ref = data[1]
        try:
            note = gsp.parse_notification(data, no_status=ref in self._no_status)
        except ValueError:
            return
        if note.is_command:
            self._no_status.discard(ref)
            fut = self._pending.pop(ref, None)
            if fut is not None and not fut.done():
                fut.set_result(note)
        elif note.is_data:
            handler = self._data.get(ref)
            if handler is None:
                return
            if ref in self._subs:  # subscription: join split packets first
                for payload in self._reasm.feed(data[0], ref, note.payload):
                    handler(payload)
            else:  # log fetch: chunks carry their own offset
                handler(note.payload)

    # ── request plumbing ────────────────────────────────────────────────────

    def _next_ref(self) -> int:
        for _ in range(255):
            self._ref = self._ref % 254 + 1  # 1..254
            if self._ref not in self._pending and self._ref not in self._subs:
                return self._ref
        raise RuntimeError("no free GSP reference")

    async def _request(self, build: Callable[[int], bytes], *, no_status: bool = False):
        if not self.connected:
            raise ConnectionLost("not connected")
        ref = self._next_ref()
        return await self._request_ref(ref, build(ref), no_status=no_status)

    async def _request_ref(self, ref: int, frame: bytes, *, no_status: bool = False):
        fut = self._loop.create_future()
        self._pending[ref] = fut
        if no_status:
            self._no_status.add(ref)
        try:
            await self.transport.write(frame)
            return await asyncio.wait_for(fut, self.timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"sensor did not answer within {self.timeout:.0f} s") from None
        finally:
            self._pending.pop(ref, None)
            self._no_status.discard(ref)

    async def _ok(self, build: Callable[[int], bytes], what: str, ok=(gsp.STATUS_OK,)) -> bytes:
        note = await self._request(build)
        if note.status not in ok:
            raise gsp.GspError(what, note.status)
        return note.payload

    # ── commands ────────────────────────────────────────────────────────────

    async def hello(self) -> gsp.DeviceInfo:
        note = await self._request(gsp.cmd_hello, no_status=True)
        return gsp.parse_hello(note.payload)

    async def get(self, path: str) -> bytes:
        return await self._ok(lambda r: gsp.cmd_get(r, path), f"GET {path}")

    async def dl_state(self) -> gsp.DLState:
        v = gsp.parse_u8(await self.get(gsp.PATH_DL_STATE))
        try:
            return gsp.DLState(v)
        except ValueError:
            return gsp.DLState.UNKNOWN

    async def energy(self) -> gsp.Energy | None:
        try:
            return gsp.parse_energy(await self.get(gsp.PATH_ENERGY))
        except (gsp.GspError, ValueError):
            return None

    async def set_utc(self, label: str = "set_utc") -> Anchor:
        """Set the sensor clock from the host wall clock; returns the anchor."""
        before = clock_pair()
        utc_us = before.unix_ns // 1000
        await self._ok(lambda r: gsp.cmd_utc_time(r, utc_us), "set UTC time")
        return anchor_between(label, before, clock_pair(), sensor_utc_us=utc_us)

    async def read_utc(self, label: str) -> Anchor:
        """``GET /Time`` bracketed by host clock reads."""
        before = clock_pair()
        payload = await self.get(gsp.PATH_TIME)
        after = clock_pair()
        return anchor_between(label, before, after, sensor_utc_us=gsp.parse_utc_time(payload))

    async def time_detailed_raw(self) -> bytes | None:
        try:
            return await self.get(gsp.PATH_TIME_DETAILED)
        except gsp.GspError:
            return None

    async def configure(self, paths: list[str]) -> list[str]:
        paths = list(dict.fromkeys(paths))  # de-duplicate, keep order
        if gsp.PATH_TIME_DETAILED not in paths:
            paths.append(gsp.PATH_TIME_DETAILED)
        await self._ok(lambda r: gsp.cmd_datalogger_config(r, paths), "configure DataLogger")
        return paths

    async def _set_dl_state(self, state: gsp.DLState, label: str) -> Anchor:
        before = clock_pair()
        await self._ok(lambda r: gsp.cmd_datalogger_state(r, state), label)
        return anchor_between(label, before, clock_pair())

    async def start_logging(self) -> Anchor:
        return await self._set_dl_state(gsp.DLState.LOGGING, "log_start")

    async def stop_logging(self) -> Anchor:
        return await self._set_dl_state(gsp.DLState.READY, "log_stop")

    async def reboot(self) -> None:
        """Reboot the sensor.  The link drops; that is expected and not an error."""
        try:
            await self._ok(
                lambda r: gsp.cmd_system_mode(r, gsp.SYSTEM_MODE_REBOOT),
                "reboot",
                ok=(gsp.STATUS_OK, gsp.STATUS_ACCEPTED),
            )
        except (ConnectionLost, TimeoutError):
            pass
        await self.disconnect()

    async def list_logs(self) -> tuple[list[gsp.LogEntry], bool]:
        """``(entries, more)``: one reply holds a few entries; *more* if truncated."""
        note = await self._request(lambda r: gsp.cmd_get(r, gsp.PATH_LOGBOOK_ENTRIES))
        if note.status not in (gsp.STATUS_OK, gsp.STATUS_CONTINUE):
            raise gsp.GspError("list logbook", note.status)
        return gsp.parse_logbook_entries(note.payload), note.status == gsp.STATUS_CONTINUE

    async def erase_logs(self) -> None:
        await self._ok(gsp.cmd_clear_logbook, "erase logbook")

    async def fetch_log(
        self,
        log_id: int,
        out_path: str | os.PathLike,
        progress: Callable[[int], None] | None = None,
        idle_timeout: float = 30.0,
    ) -> int:
        """Download one log to *out_path*; returns its size.

        Raises :class:`gsp.GspError` with status 404 when the log does not exist
        (nothing is written then).
        """
        if not self.connected:
            raise ConnectionLost("not connected")
        queue: asyncio.Queue[bytes] = asyncio.Queue()
        ref = self._next_ref()
        self._data[ref] = queue.put_nowait
        tmp = f"{os.fspath(out_path)}.part"
        try:
            note = await self._request_ref(ref, gsp.cmd_fetch_log(ref, log_id))
            if note.status != gsp.STATUS_OK:
                raise gsp.GspError(f"fetch log {log_id}", note.status)
            size = 0
            last_seen = time.monotonic()
            with open(tmp, "wb") as fh:
                while True:
                    if not self.connected:
                        raise ConnectionLost("link lost during log download")
                    try:
                        payload = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        if time.monotonic() - last_seen > idle_timeout:
                            raise TimeoutError(f"log {log_id} download stalled") from None
                        continue
                    last_seen = time.monotonic()
                    offset, chunk = gsp.parse_fetch_chunk(payload)
                    if not chunk:
                        break
                    fh.seek(offset)
                    fh.write(chunk)
                    size = max(size, offset + len(chunk))
                    if progress is not None:
                        progress(size)
            os.replace(tmp, out_path)
            return size
        finally:
            self._data.pop(ref, None)
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    async def subscribe(self, path: str, callback: Callable[[bytes], None]) -> int:
        """Stream *path*; *callback* gets raw data payloads.  Returns the ref."""
        if not self.connected:
            raise ConnectionLost("not connected")
        ref = self._next_ref()
        self._data[ref] = callback
        self._subs.add(ref)
        try:
            note = await self._request_ref(ref, gsp.cmd_subscribe(ref, path))
            if note.status != gsp.STATUS_OK:
                raise gsp.GspError(f"subscribe {path}", note.status)
        except BaseException:
            self._data.pop(ref, None)
            self._subs.discard(ref)
            raise
        return ref

    async def unsubscribe(self, ref: int) -> None:
        try:
            if self.connected:  # the reply carries the subscription's own ref
                note = await self._request_ref(ref, gsp.cmd_unsubscribe(ref))
                if note.status != gsp.STATUS_OK:
                    raise gsp.GspError("unsubscribe", note.status)
        finally:
            self._data.pop(ref, None)
            self._subs.discard(ref)
