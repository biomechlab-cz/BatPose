"""One recording's Movesense log: start → (out of range) → stop → download.

The session is persisted to ``<prefix>_movesense.json`` after every step, so a
sensor that is still logging can be stopped and downloaded later — even after
BatPose was restarted (:func:`find_pending`).

Typical use (from a worker thread's event loop)::

    s = MovesenseSession.new(prefix, serial, LogConfig())
    await s.start()               # video recording starts at the same time
    ...                           # subject may leave BLE range
    await s.check()               # optional: is it still logging?
    await s.stop()                # reconnect, stop logging (log stays on the sensor)
    await s.download()            # reconnect, fetch next to the sidecar
"""

from __future__ import annotations

import asyncio
import contextlib
import glob
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum

from app.movesense import gsp
from app.movesense.device import MovesenseDevice
from app.movesense.timesync import Anchor, SensorClock

_trace = logging.getLogger("app.movesense.session")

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


async def scan(timeout: float = 5.0, simulated: bool = False) -> list[tuple[str, str, int | None]]:
    """Advertising Movesense sensors ``[(name, address, rssi)]``, strongest first.

    *simulated* returns the simulator's fake sensors (serials ``SIM…``).
    """
    if simulated:
        from app.movesense.simulator import fake_scan

        found = fake_scan()
    else:
        from app.movesense.device import scan_sensors

        found = await scan_sensors(timeout)
    return sorted(found, key=lambda f: -(f[2] if f[2] is not None else -999))


def serial_from_name(name: str) -> str:
    """``"Movesense 233830000123"`` → ``"233830000123"``."""
    return name.strip().split()[-1] if name.strip() else ""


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

    def stream_paths(self) -> list[str]:
        """Subscription paths for live streaming: as :meth:`paths`, but raw ECG
        (``/Meas/ECG/<hz>``, int32 samples) whose payload layout is known."""
        return [p[: -len("/mV")] if p.endswith("/mV") else p for p in self.paths()]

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
    #: "onboard" (sensor log, downloaded later) or "stream" (live BLE, saved npz)
    mode: str = "onboard"
    #: True when no video was recorded with this session
    sensor_only: bool = False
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
    def new(
        cls,
        prefix: str,
        serial: str,
        config: LogConfig,
        sensor_only: bool = False,
        mode: str = "onboard",
        **kw,
    ) -> MovesenseSession:
        rec = SessionRecord(
            serial=serial.strip(),
            prefix=os.path.basename(prefix),
            config=asdict(config),
            paths=config.paths() if mode == "onboard" else config.stream_paths(),
            sensor_only=sensor_only,
            mode=mode,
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
        _trace.info("%s: %s", self.record.prefix, msg)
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
        """:meth:`stop` (if still logging), then :meth:`download`."""
        if self.state == State.LOGGING:
            await self.stop(reboot_wait_s=reboot_wait_s, dev=dev)
            dev = None  # the sensor rebooted: the old link is gone
        return await self.download(erase=erase, progress=progress, dev=dev)

    async def stop(
        self, reboot_wait_s: float | None = None, dev: MovesenseDevice | None = None
    ) -> None:
        """Stop logging (the log stays on the sensor until :meth:`download`).

        The sensor is rebooted afterwards (its logbook needs it before a
        download); returns once it should be back.
        """
        if self.state != State.LOGGING:
            raise RuntimeError(f"cannot stop in state {self.state.value}")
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

    def relocate(self, prefix: str) -> None:
        """Save the session as *prefix* (folder + name) instead; before download only."""
        if self.state == State.DOWNLOADED:
            raise RuntimeError("already downloaded")
        new = os.path.abspath(sidecar_path(prefix))
        if new == self.sidecar:
            return
        old = self.sidecar
        os.makedirs(os.path.dirname(new), exist_ok=True)
        self.sidecar = new
        self.record.prefix = os.path.basename(prefix)
        self._event(f"saved as {prefix}")
        self.save()
        if os.path.exists(old):
            os.remove(old)

    async def download(
        self,
        erase: bool = False,
        progress: Callable[[int, int], None] | None = None,
        dev: MovesenseDevice | None = None,
    ) -> list[str]:
        """Download every new log next to the sidecar; returns the file paths.

        *progress(bytes_so_far, log_id)*.  Safe to call again after a failure
        (e.g. the link dropped mid-download).
        """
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

    # ── live streaming ──────────────────────────────────────────────────────

    async def start_stream(self, recorder, dev: MovesenseDevice | None) -> None:
        """Subscribe the session's paths on a connected *dev*; samples go to *recorder*
        (:class:`app.movesense.stream.StreamRecorder`)."""
        if self.state != State.NEW:
            raise RuntimeError(f"session already {self.state.value}")
        if dev is None or not dev.connected:
            raise RuntimeError("streaming needs a connected sensor - press Connect first")
        info = await dev.hello()
        self.record.device_info = info.as_dict()
        self._stream_dev, self._recorder, self._refs = dev, recorder, []
        try:
            for path in self.record.paths:
                ref = await dev.subscribe(
                    path, lambda payload, p=path: recorder.on_packet(p, payload)
                )
                self._refs.append(ref)
        except Exception:
            await self._unsubscribe_all()
            raise
        self._event(f"streaming started: {', '.join(self.record.paths)}")
        self._set_state(State.LOGGING)

    async def _unsubscribe_all(self) -> None:
        dev = getattr(self, "_stream_dev", None)
        for ref in getattr(self, "_refs", []):
            if dev is not None and dev.connected:
                with contextlib.suppress(Exception):
                    await dev.unsubscribe(ref)
        self._refs = []

    async def stop_stream(self):
        """Unsubscribe (if still connected) and save what was received to the npz."""
        from app.movesense.data import npz_path, save_npz

        if self.state != State.LOGGING or getattr(self, "_recorder", None) is None:
            raise RuntimeError("no stream running")
        await self._unsubscribe_all()
        rec = self._recorder
        rec.close()
        data = rec.to_data(
            meta={
                "serial": self.record.serial,
                "device_info": self.record.device_info,
                "files": [],
            }
        )
        stats = data.meta.get("stream_stats", {})
        lost = ", ".join(f"{k} {v['lost_pct']:.1f}% lost" for k, v in stats.items())
        self._event(f"streaming stopped ({lost or 'no data'})")
        self._set_state(State.DOWNLOADED)
        # after the sidecar, so the npz is never older than it
        save_npz(npz_path(os.path.join(self.folder, self.record.prefix)), data)
        self._recorder = None
        return data

    @classmethod
    async def download_existing(
        cls,
        prefix: str,
        serial: str,
        log_id: int,
        connect: Callable[[str], MovesenseDevice] = default_device,
        dev: MovesenseDevice | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> MovesenseSession:
        """Save a log already on the sensor as a sensor-only recording.

        No clock anchors exist for it, so its timing is the sensor's UTC clock.
        """
        rec = SessionRecord(serial=serial.strip(), prefix=os.path.basename(prefix))
        rec.sensor_only = True
        session = cls(sidecar_path(prefix), rec, connect=connect)
        os.makedirs(session.folder, exist_ok=True)
        path = os.path.join(session.folder, f"{rec.prefix}_movesense_log{log_id}.sbem")
        cb = (lambda n: progress(n, log_id)) if progress else None
        async with session._open(dev) as dev:
            info = await dev.hello()
            rec.device_info = info.as_dict()
            size = await dev.fetch_log(log_id, path, progress=cb)
        rec.log_ids = [log_id]
        rec.files = [os.path.basename(_fix_extension(path))]
        session._event(f"downloaded existing log {log_id} ({size / 1024:.1f} kB)")
        session._set_state(State.DOWNLOADED)
        return session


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
                rec = json.load(fh)
            # an interrupted live stream has nothing on the sensor to download
            if rec.get("mode", "onboard") != "onboard":
                continue
            if rec.get("state") in (State.LOGGING.value, State.STOPPED.value):
                out.append(p)
        except (OSError, ValueError):
            continue
    return out
