"""Write already-encoded JPEG frames into an MJPEG AVI (OpenDML, no size limit).

Why not ``cv2.VideoWriter``: it encodes one frame at a time on the calling thread
(~16 ms for 1920x1200 through its FFmpeg backend), so one writer per camera tops out
near 60 fps on a fast desktop and well below 50 fps on a laptop.  Recording then
falls behind and fills the clip with black gap frames.  Encoding with
``cv2.imencode`` (libjpeg-turbo, releases the GIL) in a thread pool scales with the
cores; this module only has to store the bytes.

Layout (as written by FFmpeg, read by FFmpeg/OpenCV, VLC, Windows players)::

    RIFF 'AVI '  hdrl(avih, strl(strh, strf, indx), odml(dmlh))  LIST movi(00dc.. ix00)  idx1
    RIFF 'AVIX'  LIST movi(00dc.. ix00)          (one per ~1 GB, as needed)

``idx1`` covers the first RIFF (legacy readers); the ``indx`` super index points at
one ``ix00`` standard index per RIFF (OpenDML readers, files of any size).
"""

from __future__ import annotations

import struct
from typing import BinaryIO

import numpy as np

#: Start a new RIFF ('AVIX') segment once the current one passes this size.
RIFF_LIMIT = 1 << 30
#: Super-index slots reserved in the header (one per RIFF segment → ~256 GB).
SUPER_INDEX_ENTRIES = 256

_AVIF_HASINDEX = 0x10
_AVIF_ISINTERLEAVED = 0x100
_AVIIF_KEYFRAME = 0x10


def encode_jpeg(bgr: np.ndarray, quality: int = 85) -> bytes:
    """Encode one BGR (or gray) frame as JPEG bytes."""
    import cv2

    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def _fps_ratio(fps: float) -> tuple[int, int]:
    """(scale, rate) with rate/scale ≈ fps (exact for integer rates)."""
    if abs(fps - round(fps)) < 1e-6:
        return 1, int(round(fps))
    return 1000, int(round(fps * 1000))


class MjpegAviWriter:
    """Append JPEG frames to an AVI file; :meth:`close` writes sizes and indexes.

    Not thread-safe: one thread writes (the encoding can happen anywhere).
    Raises ``OSError`` if the file cannot be created.
    """

    def __init__(
        self,
        path: str,
        fps: float,
        width: int,
        height: int,
        riff_limit: int = RIFF_LIMIT,
    ):
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError(f"bad video format: {width}x{height} @ {fps} fps")
        self.path = path
        self.fps = float(fps)
        self.width, self.height = int(width), int(height)
        self._riff_limit = int(riff_limit)
        self._f: BinaryIO | None = open(path, "wb")
        self.frames = 0
        self._max_chunk = 0
        self._total_bytes = 0
        # Per RIFF segment: [riff_pos, movi_list_pos, [(data_pos, size), ...]]
        self._segments: list[list] = []
        self._super: list[tuple[int, int, int]] = []  # (ix_pos, ix_size, n_frames)
        self._first_riff_frames = 0
        self._write_headers()
        self._begin_movi()

    # ── public API ────────────────────────────────────────────────────

    def isOpened(self) -> bool:  # noqa: N802 — mirrors cv2.VideoWriter
        return self._f is not None

    def write_jpeg(self, data: bytes) -> None:
        f = self._require_open()
        seg = self._segments[-1]
        if seg[2] and f.tell() - seg[0] + len(data) + 8 > self._riff_limit:
            self._end_segment()
            if len(self._segments) == 1:
                self._write_idx1()  # closes the first RIFF
            self._begin_avix()
            seg = self._segments[-1]
        size = len(data)
        f.write(b"00dc" + struct.pack("<I", size))
        seg[2].append((f.tell(), size))
        f.write(data)
        if size & 1:
            f.write(b"\0")
        self.frames += 1
        self._total_bytes += size
        self._max_chunk = max(self._max_chunk, size)

    def close(self) -> None:
        if self._f is None:
            return
        try:
            self._end_segment()
            if len(self._segments) == 1:
                self._write_idx1()
            self._patch_headers()
        finally:
            self._f.close()
            self._f = None

    release = close  # cv2.VideoWriter-style name

    def __enter__(self) -> MjpegAviWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ── layout ────────────────────────────────────────────────────────

    def _require_open(self) -> BinaryIO:
        if self._f is None:
            raise ValueError("writer is closed")
        return self._f

    def _write_headers(self) -> None:
        f = self._require_open()
        f.write(b"RIFF\0\0\0\0AVI ")
        hdrl = self._list_start(b"hdrl")
        # avih: patched in close()
        f.write(b"avih" + struct.pack("<I", 56))
        self._avih_pos = f.tell()
        f.write(b"\0" * 56)
        strl = self._list_start(b"strl")
        f.write(b"strh" + struct.pack("<I", 56))
        self._strh_pos = f.tell()
        f.write(b"\0" * 56)
        f.write(b"strf" + struct.pack("<I", 40))
        f.write(
            struct.pack(
                "<IiiHH4sIiiII",
                40,
                self.width,
                self.height,
                1,
                24,
                b"MJPG",
                self.width * self.height * 3,
                0,
                0,
                0,
                0,
            )
        )
        indx_size = 24 + 16 * SUPER_INDEX_ENTRIES
        f.write(b"indx" + struct.pack("<I", indx_size))
        self._indx_pos = f.tell()
        f.write(b"\0" * indx_size)
        self._list_end(strl)
        odml = self._list_start(b"odml")
        f.write(b"dmlh" + struct.pack("<I", 248))
        self._dmlh_pos = f.tell()
        f.write(b"\0" * 248)
        self._list_end(odml)
        self._list_end(hdrl)
        self._segments.append([0, 0, []])

    def _begin_movi(self) -> None:
        f = self._require_open()
        self._segments[-1][1] = f.tell()
        f.write(b"LIST\0\0\0\0movi")

    def _begin_avix(self) -> None:
        f = self._require_open()
        self._segments.append([f.tell(), 0, []])
        f.write(b"RIFF\0\0\0\0AVIX")  # size patched in _end_segment
        self._begin_movi()

    def _end_segment(self) -> None:
        """Write this segment's ix00 (inside movi) and patch movi/RIFF sizes."""
        f = self._require_open()
        riff_pos, movi_pos, chunks = self._segments[-1]
        if len(self._segments) == 1:
            self._first_riff_frames = len(chunks)
        if chunks:
            ix_pos = f.tell()
            n = len(chunks)
            cb = 24 + 8 * n
            f.write(b"ix00" + struct.pack("<I", cb))
            f.write(struct.pack("<HBBI4sQI", 2, 0, 1, n, b"00dc", riff_pos, 0))
            f.write(b"".join(struct.pack("<II", pos - riff_pos, size) for pos, size in chunks))
            if len(self._super) < SUPER_INDEX_ENTRIES:
                self._super.append((ix_pos, 8 + cb, n))
        end = f.tell()
        self._patch_u32(movi_pos + 4, end - movi_pos - 8)
        if len(self._segments) > 1:  # the first RIFF is closed after idx1
            self._patch_u32(riff_pos + 4, end - riff_pos - 8)
        f.seek(end)

    def _write_idx1(self) -> None:
        """Legacy index of the first RIFF, right after its movi list; closes it."""
        f = self._require_open()
        _riff_pos, movi_pos, chunks = self._segments[0]
        movi_fourcc = movi_pos + 8
        f.write(b"idx1" + struct.pack("<I", 16 * len(chunks)))
        f.write(
            b"".join(
                struct.pack("<4sIII", b"00dc", _AVIIF_KEYFRAME, pos - 8 - movi_fourcc, size)
                for pos, size in chunks
            )
        )
        self._patch_u32(4, f.tell() - 8)

    def _patch_headers(self) -> None:
        f = self._require_open()
        end = f.seek(0, 2)
        scale, rate = _fps_ratio(self.fps)
        bufsize = (self._max_chunk + 8 + 1) & ~1
        duration_s = self.frames / self.fps if self.frames else 0.0
        max_bps = int(self._total_bytes / duration_s) + 1 if duration_s else 0
        f.seek(self._avih_pos)
        f.write(
            struct.pack(
                "<IIIIIIIIII16s",
                int(round(1e6 / self.fps)),
                max_bps,
                0,
                _AVIF_HASINDEX | _AVIF_ISINTERLEAVED,
                self._first_riff_frames,
                0,
                1,
                bufsize,
                self.width,
                self.height,
                b"",
            )
        )
        f.seek(self._strh_pos)
        f.write(
            struct.pack(
                "<4s4sIHHIIIIIIIIhhhh",
                b"vids",
                b"MJPG",
                0,
                0,
                0,
                0,
                scale,
                rate,
                0,
                self.frames,
                bufsize,
                0xFFFFFFFF,
                0,
                0,
                0,
                self.width,
                self.height,
            )
        )
        f.seek(self._indx_pos)
        f.write(struct.pack("<HBBI4s12s", 4, 0, 0, len(self._super), b"00dc", b""))
        f.write(b"".join(struct.pack("<QII", pos, size, n) for pos, size, n in self._super))
        f.seek(self._dmlh_pos)
        f.write(struct.pack("<I", self.frames))
        f.seek(end)

    # ── helpers ───────────────────────────────────────────────────────

    def _list_start(self, kind: bytes) -> int:
        f = self._require_open()
        pos = f.tell()
        f.write(b"LIST\0\0\0\0" + kind)
        return pos

    def _list_end(self, pos: int) -> None:
        f = self._require_open()
        end = f.tell()
        self._patch_u32(pos + 4, end - pos - 8)
        f.seek(end)

    def _patch_u32(self, pos: int, value: int) -> None:
        f = self._require_open()
        here = f.tell()
        f.seek(pos)
        f.write(struct.pack("<I", value))
        f.seek(here)
