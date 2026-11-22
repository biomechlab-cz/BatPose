"""GATT SensorData Protocol (GSP) wire format — pure, no I/O.

Every command written to the write characteristic is ``[cmd, ref, *payload]``.
Every notification starts with ``[response_code, ref]``:

* ``COMMAND`` (1): ``status:u16`` then data — except the HELLO reply, which has
  no status field.
* ``DATA`` / ``DATA_PART2`` (2/3): data for a running subscription or log fetch.
  For FETCH_LOG the data is ``offset:u32`` + bytes; an empty chunk ends the log.

All integers are little-endian.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

SERVICE_UUID = "34802252-7185-4d5d-b431-630e7050e8f0"
WRITE_UUID = "34800001-7185-4d5d-b431-630e7050e8f0"
NOTIFY_UUID = "34800002-7185-4d5d-b431-630e7050e8f0"

#: Advertised BLE name prefix; the name ends with the sensor serial.
NAME_PREFIX = "Movesense"


class Cmd(IntEnum):
    HELLO = 0
    SUBSCRIBE = 1
    UNSUBSCRIBE = 2
    FETCH_LOG = 3
    GET = 4
    CLEAR_LOGBOOK = 5
    PUT_DATALOGGER_CONFIG = 6
    PUT_SYSTEMMODE = 7
    PUT_UTCTIME = 8
    PUT_DATALOGGER_STATE = 9


class Resp(IntEnum):
    COMMAND = 1
    DATA = 2
    DATA_PART2 = 3


class DLState(IntEnum):
    UNKNOWN = 1
    READY = 2
    LOGGING = 3


#: PUT_SYSTEMMODE value that reboots the sensor.  Required after stopping a log
#: so the next start opens a new logbook entry (and on fw <= 2.3.1 to avoid 409
#: on subsequent fetches).
SYSTEM_MODE_REBOOT = 5

STATUS_OK = 200
STATUS_ACCEPTED = 202
STATUS_CONTINUE = 100  # logbook listing: more entries exist than fit one reply
STATUS_NOT_FOUND = 404

#: Resource paths
PATH_DL_STATE = "/Mem/DataLogger/State"
PATH_LOGBOOK_ENTRIES = "/Mem/Logbook/entries"
PATH_ENERGY = "/System/Energy"
PATH_TIME = "/Time"
PATH_TIME_DETAILED = "/Time/Detailed"


class GspError(RuntimeError):
    """A command returned a non-success status."""

    def __init__(self, what: str, status: int | None):
        super().__init__(f"{what} failed (status {status})")
        self.status = status


# ── command frames ──────────────────────────────────────────────────────────


def _path(path: str) -> bytes:
    return path.encode("utf-8") + b"\x00"


def frame(cmd: Cmd, ref: int, payload: bytes = b"") -> bytes:
    if not 0 <= ref <= 255:
        raise ValueError(f"ref out of range: {ref}")
    return bytes([int(cmd), ref]) + payload


def cmd_hello(ref: int) -> bytes:
    return frame(Cmd.HELLO, ref)


def cmd_get(ref: int, path: str) -> bytes:
    return frame(Cmd.GET, ref, _path(path))


def cmd_subscribe(ref: int, path: str) -> bytes:
    return frame(Cmd.SUBSCRIBE, ref, _path(path))


def cmd_unsubscribe(ref: int) -> bytes:
    return frame(Cmd.UNSUBSCRIBE, ref)


def cmd_fetch_log(ref: int, log_id: int) -> bytes:
    return frame(Cmd.FETCH_LOG, ref, struct.pack("<I", log_id))


def cmd_clear_logbook(ref: int) -> bytes:
    return frame(Cmd.CLEAR_LOGBOOK, ref)


def cmd_datalogger_config(ref: int, paths: list[str]) -> bytes:
    return frame(Cmd.PUT_DATALOGGER_CONFIG, ref, b"".join(_path(p) for p in paths))


def cmd_system_mode(ref: int, mode: int) -> bytes:
    return frame(Cmd.PUT_SYSTEMMODE, ref, bytes([mode]))


def cmd_utc_time(ref: int, utc_us: int) -> bytes:
    return frame(Cmd.PUT_UTCTIME, ref, struct.pack("<Q", utc_us))


def cmd_datalogger_state(ref: int, state: DLState) -> bytes:
    return frame(Cmd.PUT_DATALOGGER_STATE, ref, bytes([int(state)]))


# ── notifications ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Notification:
    code: int
    ref: int
    status: int | None  # None for DATA notifications and the HELLO reply
    payload: bytes

    @property
    def is_command(self) -> bool:
        return self.code == Resp.COMMAND

    @property
    def is_data(self) -> bool:
        return self.code in (Resp.DATA, Resp.DATA_PART2)


def parse_notification(data: bytes, *, no_status: bool = False) -> Notification:
    """Split a raw notification.  *no_status*: it answers a HELLO (no status field)."""
    data = bytes(data)
    if len(data) < 2:
        raise ValueError(f"notification too short: {data.hex()}")
    code, ref = data[0], data[1]
    if code == Resp.COMMAND and not no_status:
        if len(data) < 4:
            raise ValueError(f"command response too short: {data.hex()}")
        return Notification(code, ref, struct.unpack_from("<H", data, 2)[0], data[4:])
    return Notification(code, ref, None, data[2:])


def parse_fetch_chunk(payload: bytes) -> tuple[int, bytes]:
    """FETCH_LOG data → ``(offset, bytes)``; empty bytes = end of log."""
    if len(payload) < 4:
        raise ValueError(f"fetch chunk too short: {payload.hex()}")
    return struct.unpack_from("<I", payload, 0)[0], payload[4:]


@dataclass(frozen=True)
class DeviceInfo:
    protocol_version: int
    serial: str
    product: str = ""
    dfu_mac: str = ""
    app_name: str = ""
    app_version: str = ""
    sdk_version: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def parse_hello(payload: bytes) -> DeviceInfo:
    """HELLO reply: ``protocol_version:u8`` + NUL-separated strings."""
    if not payload:
        raise ValueError("empty HELLO reply")
    parts = payload[1:].decode("utf-8", errors="replace").split("\x00")
    parts += [""] * (6 - len(parts))
    return DeviceInfo(payload[0], *parts[:6])


@dataclass(frozen=True)
class LogEntry:
    id: int
    last_modified: int
    size: int


_LOG_ENTRY = struct.Struct("<IIQ")  # id, last_modified, size → 16 bytes
_LOGBOOK_HEADER = 1  # one byte precedes the entry array in the GET reply


def parse_logbook_entries(payload: bytes) -> list[LogEntry]:
    body = payload[_LOGBOOK_HEADER:]
    n = len(body) // _LOG_ENTRY.size
    return [LogEntry(*_LOG_ENTRY.unpack_from(body, i * _LOG_ENTRY.size)) for i in range(n)]


@dataclass(frozen=True)
class Energy:
    level_pct: int
    millivolts: int
    internal_resistance: int


def parse_energy(payload: bytes) -> Energy:
    if len(payload) < 4:
        raise ValueError(f"energy reply too short: {payload.hex()}")
    level, mv, res = struct.unpack_from("<BHB", payload, 0)
    return Energy(level, mv, res)


def parse_utc_time(payload: bytes) -> int:
    """GET /Time → sensor UTC in microseconds (int64)."""
    if len(payload) < 8:
        raise ValueError(f"time reply too short: {payload.hex()}")
    return struct.unpack_from("<q", payload, 0)[0]


def parse_u8(payload: bytes) -> int:
    if not payload:
        raise ValueError("empty reply")
    return payload[0]
