"""Movesense Flash support: onboard logging over BLE (GATT SensorData Protocol).

Layers (GUI-independent):

* :mod:`gsp` – pure frame building / parsing of the GSP wire protocol.
* :mod:`device` – :class:`~app.movesense.device.MovesenseDevice`, async command
  client over a pluggable transport (``bleak`` in production, a fake in tests).
* :mod:`session` – one recording's sensor log: start → (out of range) → stop →
  download, persisted to ``<prefix>_movesense.json``.
* :mod:`timesync` – clock anchors and the sensor-time → host/video-time map.

``bleak`` is optional (``batpose[movesense]``); importing this package never
requires it.
"""
