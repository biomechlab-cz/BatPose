"""Hardware check for the Movesense integration (no GUI).

Validates the onboard-logging cycle BatPose uses, on a real sensor:

    uv run python scripts/movesense_check.py status   -s 123456
    uv run python scripts/movesense_check.py start    -s 123456 --out data/ms_test
    #   ... walk out of BLE range and back ...
    uv run python scripts/movesense_check.py download --out data/ms_test [--erase]
    uv run python scripts/movesense_check.py erase    -s 123456

``start`` writes ``<out>_movesense.json``; ``download`` reads it back, so the
two can run in separate processes (as after a BatPose restart).  Use serial
``SIM…`` to exercise the flow without hardware (single process only).
Requires ``uv pip install bleak`` (or the ``movesense`` extra).
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from app.console import console_safe
from app.movesense.session import LogConfig, MovesenseSession, default_device, sidecar_path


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


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=["status", "start", "check", "download", "erase"])
    p.add_argument("-s", "--serial", help="sensor serial (or its last digits)")
    p.add_argument("--out", help="output prefix, e.g. data/ms_test/rec1")
    p.add_argument("--ecg", default="250")
    p.add_argument("--acc", default="52")
    p.add_argument("--gyro", default="52")
    p.add_argument("--no-hr", action="store_true")
    p.add_argument("--erase", action="store_true", help="erase sensor memory after download")
    a = p.parse_args()

    if a.command == "status":
        await status(a.serial)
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
