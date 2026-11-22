"""One recording's Movesense log: start → (out of range) → stop → download.

The session is persisted to ``<prefix>_movesense.json`` after every step, so a
sensor that is still logging can be stopped and downloaded later — even after
BatPose was restarted (:func:`find_pending`).

Typical use (from a worker thread's event loop)::

    s = MovesenseSession.new(prefix, serial, LogConfig())
    await s.start()               # video recording starts at the same time
    ...                           # subject may leave BLE range
    await s.check()               # optional: is it still logging?
    await s.stop_and_download()   # reconnect, stop, fetch, (erase)
"""

from __future__ import annotations

import asyncio
import contextlib
import glob
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum

from app.movesense import gsp
from app.movesense.device import MovesenseDevice
from app.movesense.timesync import Anchor, SensorClock

SIDECAR_SUFFIX = "_movesense.json"

ECG_RATES = (125, 128, 200, 250, 256, 500, 512)
IMU_RATES = (13, 26, 52, 104, 208, 416, 833)
#: Rates above these may drop samples when several channels log at once
#: (warning carried over from Movesense's own datalogger tool).
ECG_SAFE_MAX = 200
IMU_SAFE_MAX = 104
#: Seconds to wait for the sensor to come back after the post-stop reboot.
REBOOT_WAIT_S = 4.0


def sidecar_path(prefix: str) -> str:
    return f"{prefix}{SIDECAR_SUFFIX}"


def default_device(serial: str) -> MovesenseDevice:
    """Serial ``SIM…`` → in-process simulator; anything else → BLE."""
    if serial.strip().upper().startswith("SIM"):
        from app.movesense.simulator import SimulatedTransport

        return MovesenseDevice(SimulatedTransport(serial.strip()))
    from app.movesense.device import BleakTransport

    return MovesenseDevice(BleakTransport(serial))


@dataclass
class LogConfig:
    """What to log.  ``None`` disables a channel."""

    ecg_hz: int | None = 250
    acc_hz: int | None = 52
    gyro_hz: int | None = 52
    magn_hz: int | None = None
    hr: bool = True

    def paths(self) -> list[str]:
        paths: list[str] = []
        if self.ecg_hz:
            paths.append(f"/Meas/ECG/{self.ecg_hz}/mV")
        imu = {"Acc": self.acc_hz, "Gyro": self.gyro_hz, "Magn": self.magn_hz}
        on = {k: v for k, v in imu.items() if v}
        rates = set(on.values())
        if len(rates) == 1 and set(on) == {"Acc", "Gyro"}:
            paths.append(f"/Meas/IMU6/{rates.pop()}")
        elif len(rates) == 1 and set(on) == {"Acc", "Gyro", "Magn"}:
            paths.append(f"/Meas/IMU9/{rates.pop()}")
        else:
            paths += [f"/Meas/{k}/{v}" for k, v in on.items()]
        if self.hr:
            paths.append("/Meas/HR")
        return paths

    def warnings(self) -> list[str]:
        out = []
        if self.ecg_hz and self.ecg_hz not in ECG_RATES:
            out.append(f"ECG {self.ecg_hz} Hz is not a supported rate {ECG_RATES}")
        elif self.ecg_hz and self.ecg_hz > ECG_SAFE_MAX:
            out.append(f"ECG {self.ecg_hz} Hz > {ECG_SAFE_MAX} Hz may drop samples")
        for name, hz in (("Acc", self.acc_hz), ("Gyro", self.gyro_hz), ("Magn", self.magn_hz)):
            if hz and hz not in IMU_RATES:
                out.append(f"{name} {hz} Hz is not a supported rate {IMU_RATES}")
            elif hz and hz > IMU_SAFE_MAX:
                out.append(f"{name} {hz} Hz > {IMU_SAFE_MAX} Hz may drop samples")
        if not self.paths():
            out.append("no channel selected")
        return out


class State(str, Enum):
    NEW = "new"
    LOGGING = "logging"
    STOPPED = "stopped"
    DOWNLOADED = "downloaded"


@dataclass
class SessionRecord:
    """JSON-serialisable session state (``<prefix>_movesense.json``)."""

    serial: str
    prefix: str  # basename; files are stored next to the sidecar
    state: str = State.NEW.value
    config: dict = field(default_factory=dict)
    paths: list[str] = field(default_factory=list)
    device_info: dict = field(default_factory=dict)
    logs_before: list[int] = field(default_factory=list)
    log_ids: list[int] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    anchors: list[dict] = field(default_factory=list)
    time_detailed_stop_hex: str | None = None
    offset_ms: float = 0.0
    events: list[dict] = field(default_factory=list)
    version: int = 1

    @classmethod
    def from_dict(cls, d: dict) -> SessionRecord:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class MovesenseSession:
    def __init__(
        self,
        sidecar: str,
        record: SessionRecord,
        connect: Callable[[str], MovesenseDevice] = default_device,
        log: Callable[[str], None] | None = None,
    ):
        self.sidecar = os.path.abspath(sidecar)
        self.record = record
        self._connect = connect
        self._log = log or (lambda _m: None)

    # ── construction / persistence ──────────────────────────────────────────

    @classmethod
    def new(cls, prefix: str, serial: str, config: LogConfig, **kw) -> MovesenseSession:
        rec = SessionRecord(
            serial=serial.strip(),
            prefix=os.path.basename(prefix),
            config=asdict(config),
            paths=config.paths(),
        )
        return cls(sidecar_path(prefix), rec, **kw)

    @classmethod
    def load(cls, sidecar: str, **kw) -> MovesenseSession:
        with open(sidecar, encoding="utf-8") as fh:
            return cls(sidecar, SessionRecord.from_dict(json.load(fh)), **kw)

    @property
    def folder(self) -> str:
        return os.path.dirname(self.sidecar)

    @property
    def state(self) -> State:
        return State(self.record.state)

    @property
    def anchors(self) -> list[Anchor]:
        return [Anchor.from_dict(a) for a in self.record.anchors]

    def file_paths(self) -> list[str]:
        return [os.path.join(self.folder, f) for f in self.record.files]

    def sensor_clock(self) -> SensorClock:
        return SensorClock.fit(self.anchors)

    def save(self) -> None:
        tmp = f"{self.sidecar}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(asdict(self.record), fh, indent=2)
        os.replace(tmp, self.sidecar)

    def _event(self, msg: str) -> None:
        self.record.events.append({"unix_ns": time.time_ns(), "msg": msg})
        self._log(msg)

    def _anchor(self, a: Anchor) -> None:
        self.record.anchors.append(a.to_dict())

    def _set_state(self, s: State) -> None:
        self.record.state = s.value
        self.save()

    # ── operations ──────────────────────────────────────────────────────────

    @contextlib.asynccontextmanager
    async def _open(self, dev: MovesenseDevice | None):
        """Use *dev* if it is already connected (kept open); else connect anew."""
        if dev is not None and dev.connected:
            yield dev
            return
        async with self._connect(self.record.serial) as fresh:
            yield fresh

    async def start(self, dev: MovesenseDevice | None = None) -> None:
        """Set the clock, configure and start logging.

        Pass an already-connected *dev* to start without the BLE scan/connect
        delay (it stays connected); otherwise a connection is opened and closed.
        """
        if self.state != State.NEW:
            raise RuntimeError(f"session already {self.state.value}")
        async with self._open(dev) as dev:
            info = await dev.hello()
            self.record.device_info = info.as_dict()
            self._event(f"connected to {dev.name or info.serial} (app {info.app_version})")
            if await dev.dl_state() == gsp.DLState.LOGGING:
                raise RuntimeError(
                    "the sensor is already logging (another session?) - stop and download "
                    "that log first"
                )
            self._anchor(await dev.set_utc())
            self.record.paths = await dev.configure(self.record.paths)
            entries, more = await dev.list_logs()
            if more:
                # The listing is truncated, so the new log could not be told
                # apart from old ones later.
                raise RuntimeError(
                    "the sensor memory holds too many old logs - download or erase them "
                    "first (Erase sensor memory)"
                )
            self.record.logs_before = sorted(e.id for e in entries)
            self._anchor(await dev.start_logging())
            if await dev.dl_state() != gsp.DLState.LOGGING:
                raise RuntimeError("the sensor did not enter the logging state")
            self._event(f"logging started: {', '.join(self.record.paths)}")
            self._set_state(State.LOGGING)

    async def check(self, dev: MovesenseDevice | None = None) -> dict:
        """Logging state, battery and a clock anchor (drift); reconnects if needed."""
        async with self._open(dev) as dev:
            state = await dev.dl_state()
            energy = await dev.energy()
            anchor = await dev.read_utc("check")
        self._anchor(anchor)
        self.save()
        clock = self.sensor_clock()
        out = {
            "logging": state == gsp.DLState.LOGGING,
            "battery_pct": energy.level_pct if energy else None,
            "drift_ppm": clock.drift_ppm,
        }
        self._event(f"check: {out}")
        return out

    async def stop_and_download(
        self,
        erase: bool = False,
        progress: Callable[[int, int], None] | None = None,
        reboot_wait_s: float | None = None,
        dev: MovesenseDevice | None = None,
    ) -> list[str]:
        """Stop logging (if still running), then download every new log.

        *progress(bytes_so_far, log_id)*.  Returns the downloaded file paths.
        Safe to call again after a failure (e.g. the link dropped mid-download).
        """
        if self.state == State.LOGGING:
            async with self._open(dev) as dev:
                # Read the clock BEFORE stopping/rebooting: this anchor measures
                # drift over the whole session.
                self._anchor(await dev.read_utc("stop"))
                raw = await dev.time_detailed_raw()
                self.record.time_detailed_stop_hex = raw.hex() if raw else None
                if await dev.dl_state() == gsp.DLState.LOGGING:
                    self._anchor(await dev.stop_logging())
                    self._event("logging stopped")
                else:
                    self._event("sensor was no longer logging")
                self._set_state(State.STOPPED)
                await dev.reboot()
            await asyncio.sleep(REBOOT_WAIT_S if reboot_wait_s is None else reboot_wait_s)

        if self.state not in (State.STOPPED, State.DOWNLOADED):
            raise RuntimeError(f"cannot download in state {self.state.value}")

        async with self._open(dev) as dev:
            probe_from = None
            if self.record.log_ids:  # retry after a partial download
                candidates = list(self.record.log_ids)
            else:
                entries, _more = await dev.list_logs()
                before = max(self.record.logs_before, default=0)
                known = {e.id for e in entries}
                candidates = sorted(i for i in known if i > before)
                # The listing holds only a few entries; probe the ids after it.
                probe_from = max(known | {before}) + 1

            files: list[str] = []
            ids: list[int] = []

            async def _fetch(log_id: int) -> bool:
                path = os.path.join(self.folder, f"{self.record.prefix}_movesense_log{log_id}.sbem")
                cb = (lambda n: progress(n, log_id)) if progress else None
                try:
                    size = await dev.fetch_log(log_id, path, progress=cb)
                except gsp.GspError as exc:
                    if exc.status == gsp.STATUS_NOT_FOUND:
                        return False
                    raise
                files.append(os.path.basename(_fix_extension(path)))
                ids.append(log_id)
                self._event(f"downloaded log {log_id} ({size / 1024:.1f} kB)")
                return True

            for log_id in candidates:
                await _fetch(log_id)
            if probe_from is not None:
                while await _fetch(probe_from):
                    probe_from += 1
            if not ids:
                raise RuntimeError("no new log found on the sensor")
            self.record.log_ids = ids
            self.record.files = files
            self._set_state(State.DOWNLOADED)
            if erase:
                await dev.erase_logs()
                self._event("sensor memory erased")
                self.save()
        return self.file_paths()


def _fix_extension(path: str) -> str:
    """The simulator serves JSON; name it accordingly so converters pick it up."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(1)
    except OSError:
        return path
    if head == b"{":
        new = os.path.splitext(path)[0] + ".json"
        os.replace(path, new)
        return new
    return path


def find_pending(folder: str) -> list[str]:
    """Sidecars in *folder* whose sensor log was not downloaded yet."""
    out = []
    for p in sorted(glob.glob(os.path.join(folder, f"*{SIDECAR_SUFFIX}"))):
        try:
            with open(p, encoding="utf-8") as fh:
                if json.load(fh).get("state") in (State.LOGGING.value, State.STOPPED.value):
                    out.append(p)
        except (OSError, ValueError):
            continue
    return out
