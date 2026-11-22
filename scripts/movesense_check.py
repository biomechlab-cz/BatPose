"""Hardware check for the Movesense integration (no GUI).

Validates the onboard-logging cycle BatPose uses, on a real sensor:

    uv run python scripts/movesense_check.py status   -s 123456
    uv run python scripts/movesense_check.py start    -s 123456 --out data/ms_test
    #   ... walk out of BLE range and back ...
    uv run python scripts/movesense_check.py download --out data/ms_test [--erase]
    uv run python scripts/movesense_check.py erase    -s 123456
    uv run python scripts/movesense_check.py stream   -s 123456 --seconds 10 [--out data/ms_s]
    uv run python scripts/movesense_check.py scan

Add ``-v`` to print the GSP trace (every request / reply) on the console; it is
always written to ``~/.config/BatPose/movesense.log``.

``stream`` subscribes live and prints rates / packet loss / decode errors and
the first decoded values (checks the payload layouts; ``--out`` also saves the
npz and a raw dump of every notification).  ``start`` writes ``<out>_movesense.json``; ``download`` reads it back, so the
two can run in separate processes (as after a BatPose restart).  Use serial
``SIM…`` to exercise the flow without hardware (single process only).
Requires ``uv pip install bleak`` (or the ``movesense`` extra).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from app.console import console_safe
from app.movesense.device import setup_log
from app.movesense.session import (
    LogConfig,
    MovesenseSession,
    default_device,
    scan,
    sidecar_path,
)


def say(msg: object) -> None:
    print(console_safe(msg, sys.stdout))


async def status(serial: str) -> None:
    async with default_device(serial) as dev:
        info = await dev.hello()
        say(f"name        : {dev.name}")
        for k, v in info.as_dict().items():
            say(f"{k:12s}: {v}")
        say(f"dl_state    : {(await dev.dl_state()).name}")
        e = await dev.energy()
        say(f"battery     : {e.level_pct}% {e.millivolts} mV" if e else "battery     : n/a")
        a = await dev.read_utc("status")
        say(f"sensor-host : {(a.sensor_utc_us * 1000 - a.host_unix_ns) / 1e6:+.1f} ms")
        raw = await dev.time_detailed_raw()
        say(f"/Time/Detailed raw: {raw.hex() if raw else 'n/a'}")
        entries, more = await dev.list_logs()
        say(f"logs        : {[(x.id, x.size) for x in entries]}{' (+more)' if more else ''}")


def parse_config(args) -> LogConfig:
    def hz(v: str) -> int | None:
        return None if v in ("0", "off", "none") else int(v)

    return LogConfig(
        ecg_hz=hz(args.ecg), acc_hz=hz(args.acc), gyro_hz=hz(args.gyro), hr=not args.no_hr
    )


async def stream(serial: str, cfg: LogConfig, seconds: float, out: str | None) -> None:
    from app.movesense.stream import StreamRecorder

    paths = cfg.stream_paths()
    async with default_device(serial) as dev:
        await dev.hello()
        if out:
            s = MovesenseSession.new(out, serial, cfg, sensor_only=True, mode="stream", log=say)
            rec = StreamRecorder(s.record.paths, raw_path=f"{out}_movesense_stream_raw.bin")
            await s.start_stream(rec, dev)
        else:
            rec = StreamRecorder(paths)
            for path in paths:
                await dev.subscribe(path, lambda b, p=path: rec.on_packet(p, b))
        for _ in range(int(seconds)):
            await asyncio.sleep(1.0)
            line = "  ".join(
                f"{k}: {st['hz']:.0f} Hz {st['lost_pct']:.1f}% lost"
                for k, st in rec.stats().items()
            )
            say(line)
        if out:
            await s.stop_stream()
            say(f"saved {out}_movesense.npz")
    for k, (x, v) in rec.snapshot(seconds + 1).items():
        say(f"{k}: first values {v[:3].tolist()}")
    errors = {p: n for p, n in rec.decode_errors.items() if n}
    say(f"decode errors: {errors or 'none'} {rec.last_error}")
    rec.close()


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "command", choices=["status", "start", "check", "download", "erase", "stream", "scan"]
    )
    p.add_argument("-v", "--verbose", action="store_true", help="print the GSP trace")
    p.add_argument("--seconds", type=float, default=10.0, help="stream duration")
    p.add_argument("-s", "--serial", help="sensor serial (or its last digits)")
    p.add_argument("--out", help="output prefix, e.g. data/ms_test/rec1")
    p.add_argument("--ecg", default="250")
    p.add_argument("--acc", default="52")
    p.add_argument("--gyro", default="52")
    p.add_argument("--no-hr", action="store_true")
    p.add_argument("--erase", action="store_true", help="erase sensor memory after download")
    a = p.parse_args()
    say(f"trace: {setup_log()}")
    if a.verbose:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger("app.movesense").addHandler(h)

    if a.command == "scan":
        found = await scan(simulated=bool(a.serial and a.serial.upper().startswith("SIM")))
        for name, address, rssi in found:
            say(f"{name:28s} {address}  {rssi} dBm")
        say(f"{len(found)} sensor(s)")
    elif a.command == "status":
        await status(a.serial)
    elif a.command == "stream":
        await stream(a.serial, parse_config(a), a.seconds, a.out)
    elif a.command == "erase":
        async with default_device(a.serial) as dev:
            await dev.erase_logs()
        say("sensor memory erased")
    elif a.command == "start":
        cfg = parse_config(a)
        for w in cfg.warnings():
            say(f"WARNING: {w}")
        s = MovesenseSession.new(a.out, a.serial, cfg, log=say)
        await s.start()
        say(f"session file: {s.sidecar}")
    else:
        s = MovesenseSession.load(sidecar_path(a.out), log=say)
        if a.command == "check":
            say(await s.check())
        else:
            files = await s.stop_and_download(
                erase=a.erase, progress=lambda n, i: print(f"\r  log {i}: {n} B", end="")
            )
            print()
            say(f"files: {files}")
            say(f"clock drift: {s.sensor_clock().drift_ppm:+.1f} ppm")


if __name__ == "__main__":
    asyncio.run(main())
