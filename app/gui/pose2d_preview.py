"""
Previews of the left/right videos with the 2D pose-estimation overlay.

The two frames sit side by side (``orientation="horizontal"``) or stacked
(``"vertical"``) and scale with the widget, keeping the video aspect ratio.
:class:`PoseViewsRow` places a :class:`Pose2DPreview` and the 3D viewer in one
row: the previews take the width their height allows and the 3D view fills the
rest, so dragging a splitter above / below the row resizes both together.

Used in the Reconstruction and Analysis tabs so the user can sanity-check that
the 2D detections align with the actual person.

Decoding runs on a background thread (`_PreviewDecodeWorker`).  The two source
clips are 1920×1200 and decode at ~10 ms/frame each, which is far too heavy to
do synchronously on the GUI thread during 50 fps playback — doing so stalls the
3D viewer.  Instead `show_frame(t)` just records the desired frame; the worker
decodes the latest requested frame best-effort and posts a finished QImage back
to the GUI thread.  Requests coalesce (only the most recent target matters), so
the preview naturally drops frames to keep up while the 3D view stays smooth.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QMutex, QMutexLocker, QRect, QSize, Qt, QThread, QWaitCondition, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QBoxLayout, QSizePolicy, QWidget

# COCO-17 edges (kept in sync with viewer3d.COCO17_EDGES).
COCO17_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]
_LEFT_JOINTS = {1, 3, 5, 7, 9, 11, 13, 15}
_RIGHT_JOINTS = {2, 4, 6, 8, 10, 12, 14, 16}

# BGR colours mirroring the 3D viewer's left=blue / right=red / centre=green.
_BGR_LEFT = (255, 128, 51)
_BGR_RIGHT = (76, 76, 255)
_BGR_CENTER = (76, 255, 76)
_BGR_JOINT = (0, 255, 255)  # yellow dots

# Confidence threshold below which an edge/joint is hidden.
_MIN_DRAW_CONF = 0.1

PREVIEW_W = 320
PREVIEW_H = 200
#: decoded frames are scaled to the view size, but never above this (CPU)
MAX_DECODE_W = 1280
#: aspect ratio until the first frame arrives (1920x1200)
DEFAULT_ASPECT = 1.6
#: gap between the two frames and between the previews and the 3D view
GAP = 4


def _edge_color_bgr(i: int, j: int) -> tuple[int, int, int]:
    if i in _LEFT_JOINTS or j in _LEFT_JOINTS:
        return _BGR_LEFT
    if i in _RIGHT_JOINTS or j in _RIGHT_JOINTS:
        return _BGR_RIGHT
    return _BGR_CENTER


def derive_pose2d_paths(pose3d_path: str) -> tuple[str | None, str | None]:
    """
    Given a pose3d.npz path, infer the conventional pose2d_{left,right}.npz
    paths next to it. Returns (left, right) where each is the path if it
    exists on disk, else None.
    """
    p = Path(pose3d_path).parent
    left = p / "pose2d_left.npz"
    right = p / "pose2d_right.npz"
    return (
        str(left) if left.is_file() else None,
        str(right) if right.is_file() else None,
    )


def keypoints_in_video_pixels(kps: np.ndarray, conf: np.ndarray, meta: dict) -> np.ndarray:
    """Pose2D keypoints → pixel coordinates of the (possibly camera-cropped) video.

    Pose files store full-sensor pixels; a recording made with a camera crop has
    smaller frames whose pixel (0, 0) is sensor pixel ``meta["sensor_roi"][:2]``.
    """
    roi = (meta or {}).get("sensor_roi")
    if not roi:
        return kps
    from app.capture.preprocess import to_full_sensor

    return to_full_sensor(kps, conf, (-int(roi[0]), -int(roi[1])))


def _draw_overlay(frame: np.ndarray, kps_t: np.ndarray, conf_t: np.ndarray) -> None:
    """Draw COCO-17 skeleton on *frame* in place. kps_t: [P,17,2], conf_t: [P,17]."""
    if kps_t.ndim != 3 or kps_t.shape[-1] != 2:
        return
    P = kps_t.shape[0]
    for p_idx in range(P):
        kp = kps_t[p_idx]
        cv = conf_t[p_idx]
        for i, j in COCO17_EDGES:
            if cv[i] < _MIN_DRAW_CONF or cv[j] < _MIN_DRAW_CONF:
                continue
            pt0 = (int(kp[i, 0]), int(kp[i, 1]))
            pt1 = (int(kp[j, 0]), int(kp[j, 1]))
            cv2.line(frame, pt0, pt1, _edge_color_bgr(i, j), 2, cv2.LINE_AA)
        for j_idx in range(17):
            if cv[j_idx] < _MIN_DRAW_CONF:
                continue
            pt = (int(kp[j_idx, 0]), int(kp[j_idx, 1]))
            cv2.circle(frame, pt, 3, _BGR_JOINT, -1, cv2.LINE_AA)


def _frame_to_qimage(
    frame_bgr: np.ndarray, size: tuple[int, int] = (PREVIEW_W, PREVIEW_H)
) -> QImage:
    """Convert a BGR frame to a scaled, self-owned QImage (safe to cross threads)."""
    h, w = frame_bgr.shape[:2]
    tw = max(16, min(int(size[0]), MAX_DECODE_W))
    th = max(16, int(size[1]))
    scale = min(tw / w, th / h)
    if scale < 1.0:  # shrink before the colour conversion: cheaper
        frame_bgr = cv2.resize(
            frame_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if not rgb.flags["C_CONTIGUOUS"]:
        rgb = np.ascontiguousarray(rgb)
    h2, w2 = rgb.shape[:2]
    # .copy() detaches from the local numpy buffer (freed when this returns).
    return QImage(rgb.data, w2, h2, w2 * 3, QImage.Format.Format_RGB888).copy()


class _PreviewDecodeWorker(QThread):
    """Background video decoder for the side previews.

    Owns the two VideoCaptures (opened inside run(), so they live entirely on
    this thread).  ``request(frame)`` sets the latest desired frame and wakes
    the loop; the loop decodes that frame on both clips, draws the overlay, and
    emits ``ready`` with scaled QImages for the GUI thread to display.
    """

    ready = Signal(int, object, object)  # frame_index, qimg_left|None, qimg_right|None
    #: width / height of the source video (first decoded frame)
    aspect_known = Signal(float)

    def __init__(
        self,
        video_left: str | None,
        video_right: str | None,
        kps_l: np.ndarray | None,
        conf_l: np.ndarray | None,
        kps_r: np.ndarray | None,
        conf_r: np.ndarray | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._vl = video_left
        self._vr = video_right
        self._kps_l, self._conf_l = kps_l, conf_l
        self._kps_r, self._conf_r = kps_r, conf_r
        self._mutex = QMutex()
        self._cond = QWaitCondition()
        self._target: int | None = None
        self._abort = False
        self._last_l = -2
        self._last_r = -2
        self._size = (PREVIEW_W, PREVIEW_H)
        self._aspect_sent = False

    def set_target_size(self, w: int, h: int) -> None:
        """Size of one preview frame on screen (decoded frames are scaled to it)."""
        with QMutexLocker(self._mutex):
            self._size = (int(w), int(h))

    def request(self, frame: int) -> None:
        with QMutexLocker(self._mutex):
            self._target = frame
            self._cond.wakeAll()

    def stop(self) -> None:
        with QMutexLocker(self._mutex):
            self._abort = True
            self._cond.wakeAll()
        self.wait(3000)

    # -- worker thread ------------------------------------------------------

    def run(self) -> None:
        cap_l = self._open(self._vl)
        cap_r = self._open(self._vr)
        n_l = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT)) if cap_l else 0
        n_r = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT)) if cap_r else 0
        try:
            while True:
                with QMutexLocker(self._mutex):
                    while self._target is None and not self._abort:
                        self._cond.wait(self._mutex)
                    if self._abort:
                        break
                    t = self._target
                    self._target = None
                qil = self._decode(cap_l, self._kps_l, self._conf_l, n_l, t, "l")
                qir = self._decode(cap_r, self._kps_r, self._conf_r, n_r, t, "r")
                if not self._abort:
                    self.ready.emit(t, qil, qir)
        finally:
            if cap_l is not None:
                cap_l.release()
            if cap_r is not None:
                cap_r.release()

    @staticmethod
    def _open(path: str | None):
        if not path:
            return None
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def _decode(self, cap, kps, conf, n_frames, t, side):
        if cap is None:
            return None
        if n_frames > 0:
            t = max(0, min(t, n_frames - 1))
        else:
            t = max(0, t)
        last = self._last_l if side == "l" else self._last_r
        delta = t - last
        # Reaching frame t: sequential read is ~10 ms, a random seek ~70 ms.
        #   delta == 1 → plain read; 2..7 ahead → grab()-skip; else → seek.
        if last >= 0 and delta == 1:
            pass
        elif last >= 0 and 2 <= delta <= 7:
            for _ in range(delta - 1):
                if not cap.grab():
                    break
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
        ret, frame = cap.read()
        if not ret or frame is None:
            return None
        if side == "l":
            self._last_l = t
        else:
            self._last_r = t
        if not self._aspect_sent and frame.shape[0] > 0:
            self._aspect_sent = True
            self.aspect_known.emit(frame.shape[1] / frame.shape[0])
        if kps is not None and conf is not None and t < kps.shape[0]:
            _draw_overlay(frame, kps[t], conf[t])
        with QMutexLocker(self._mutex):
            size = self._size
        return _frame_to_qimage(frame, size)


class _FrameView(QWidget):
    """One preview frame: the image scaled to fit (aspect kept), caption on top."""

    def __init__(self, caption: str, placeholder: str, parent=None) -> None:
        super().__init__(parent)
        self._caption = caption
        self._text = placeholder
        self._image: QImage | None = None
        self.setMinimumSize(80, 50)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def text(self) -> str:
        return self._text

    def setText(self, text: str) -> None:  # noqa: N802 (QLabel-like)
        self._text = text
        self.update()

    def image(self) -> QImage | None:
        return self._image

    def set_image(self, image: QImage | None) -> None:
        self._image = image if image is not None and not image.isNull() else None
        self.update()

    def image_rect(self) -> QRect:
        """Where the image is drawn (centred, aspect kept)."""
        if self._image is None:
            return self.rect()
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = (self.width() - size.width()) // 2
        y = (self.height() - size.height()) // 2
        return QRect(x, y, size.width(), size.height())

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1e1e1e"))
        if self._image is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(self.image_rect(), self._image)
        else:
            p.setPen(QColor("#888"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._text)
        p.setPen(QColor("#333"))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        # Caption in the image's top-left corner (stays with the frame).
        r = self.image_rect()
        font = p.font()
        font.setPointSize(8)
        font.setBold(True)
        p.setFont(font)
        tw = p.fontMetrics().horizontalAdvance(self._caption) + 8
        box = QRect(r.left() + 3, r.top() + 3, tw, 16)
        p.fillRect(box, QColor(0, 0, 0, 150))
        p.setPen(QColor("#ddd"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, self._caption)
        p.end()


class Pose2DPreview(QWidget):
    """
    Two video frames (left / right camera), each with the detected COCO-17
    skeleton drawn on top, side by side or stacked.  show_frame(t) requests both
    videos be shown at frame t; decoding happens on a background thread.

    set_data() takes optional video paths and pose2d NPZ paths; either side is
    independent — if e.g. pose2d_left.npz is missing, the left preview shows the
    raw frame.
    """

    PREVIEW_W = PREVIEW_W
    PREVIEW_H = PREVIEW_H
    #: the video aspect ratio became known (or changed): relayout
    aspect_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None, orientation: str = "horizontal") -> None:
        super().__init__(parent)
        self._worker: _PreviewDecodeWorker | None = None
        self._orientation = orientation
        self.aspect = DEFAULT_ASPECT
        self._setup_ui()

    def _setup_ui(self) -> None:
        direction = (
            QBoxLayout.Direction.TopToBottom
            if self._orientation == "vertical"
            else QBoxLayout.Direction.LeftToRight
        )
        box = QBoxLayout(direction, self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(GAP)
        self._left_lbl = _FrameView("Left 2D", "(no left preview yet)")
        self._right_lbl = _FrameView("Right 2D", "(no right preview yet)")
        box.addWidget(self._left_lbl, 1)
        box.addWidget(self._right_lbl, 1)

    @property
    def orientation(self) -> str:
        return self._orientation

    def width_for_height(self, h: int) -> int:
        """Width at which both frames fill height *h* exactly."""
        if self._orientation == "vertical":
            return max(0, int((h - GAP) / 2 * self.aspect))
        return max(0, int(2 * h * self.aspect + GAP))

    def frame_size(self) -> QSize:
        return self._left_lbl.size()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        if self._orientation == "vertical":
            return QSize(PREVIEW_W, 2 * PREVIEW_H + GAP)
        return QSize(2 * PREVIEW_W + GAP, PREVIEW_H)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._send_target_size()

    def _send_target_size(self) -> None:
        if self._worker is not None:
            sz = self._left_lbl.size()
            self._worker.set_target_size(sz.width(), sz.height())

    def _on_aspect(self, aspect: float) -> None:
        if aspect > 0 and abs(aspect - self.aspect) > 1e-3:
            self.aspect = float(aspect)
            self.aspect_changed.emit(self.aspect)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_data(
        self,
        video_left: str | None,
        video_right: str | None,
        pose2d_left: str | None,
        pose2d_right: str | None,
    ) -> None:
        """Load videos and pose2d arrays. Any of the four can be None."""
        self.clear()

        has_left = bool(video_left and Path(video_left).is_file())
        has_right = bool(video_right and Path(video_right).is_file())

        kps_l = conf_l = kps_r = conf_r = None
        if pose2d_left and Path(pose2d_left).is_file():
            kps_l, conf_l = self._load_pose2d(pose2d_left)
        if pose2d_right and Path(pose2d_right).is_file():
            kps_r, conf_r = self._load_pose2d(pose2d_right)

        # Placeholder text for sides without video / pose.
        if not has_left:
            self._left_lbl.setText("(no left video)")
        elif kps_l is None:
            self._left_lbl.setText("(left video, no pose2d)")
        if not has_right:
            self._right_lbl.setText("(no right video)")
        elif kps_r is None:
            self._right_lbl.setText("(right video, no pose2d)")

        # Only spin up a decode thread when there is at least one real video.
        if has_left or has_right:
            self._worker = _PreviewDecodeWorker(
                video_left if has_left else None,
                video_right if has_right else None,
                kps_l,
                conf_l,
                kps_r,
                conf_r,
                parent=self,
            )
            self._worker.ready.connect(self._on_frame_ready)
            self._worker.aspect_known.connect(self._on_aspect)
            self._send_target_size()
            self._worker.start()
            self.show_frame(0)

    @staticmethod
    def _load_pose2d(path: str):
        try:
            from app.pose2d.pipeline import load_pose2d

            kps, conf, meta = load_pose2d(path)
            return keypoints_in_video_pixels(kps, conf, meta), conf
        except Exception:
            return None, None

    def show_frame(self, t: int) -> None:
        """Request frame *t* be shown.  Non-blocking — the worker decodes it."""
        if self._worker is not None:
            self._worker.request(int(t))

    def clear(self) -> None:
        if self._worker is not None:
            try:
                self._worker.ready.disconnect(self._on_frame_ready)
            except (RuntimeError, TypeError):
                pass
            self._worker.stop()
            self._worker = None
        self._left_lbl.set_image(None)
        self._right_lbl.set_image(None)
        self._left_lbl.setText("(no left preview yet)")
        self._right_lbl.setText("(no right preview yet)")

    # ------------------------------------------------------------------
    # Worker callback (GUI thread)
    # ------------------------------------------------------------------

    def _on_frame_ready(self, _frame: int, qimg_l, qimg_r) -> None:
        if qimg_l is not None and not qimg_l.isNull():
            self._left_lbl.set_image(qimg_l)
        if qimg_r is not None and not qimg_r.isNull():
            self._right_lbl.set_image(qimg_r)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event):  # noqa: N802 (Qt API)
        self.clear()
        super().closeEvent(event)


class PoseViewsRow(QWidget):
    """The 2D previews and the 3D viewer in one row.

    The previews take the width that fills the row's height (video aspect kept,
    at most :attr:`max_preview_frac` of the row) and the 3D view fills the rest,
    flush against them.  Make the row taller (e.g. with a splitter) and the
    videos grow and push the 3D view right; shorter and it follows them back.
    """

    def __init__(self, preview: Pose2DPreview, viewer: QWidget, parent=None) -> None:
        super().__init__(parent)
        self.preview = preview
        self.viewer = viewer
        self.max_preview_frac = 0.7
        self.min_viewer_w = 200
        preview.setParent(self)
        viewer.setParent(self)
        preview.aspect_changed.connect(lambda _a: self._relayout())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 120)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        ph = self.preview.sizeHint()
        return QSize(ph.width() + 400, ph.height())

    def preview_width(self, w: int, h: int) -> int:
        cap = min(int(w * self.max_preview_frac), w - self.min_viewer_w - GAP)
        return max(0, min(self.preview.width_for_height(h), cap))

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._relayout()

    def _relayout(self) -> None:
        w, h = self.width(), self.height()
        pw = self.preview_width(w, h)
        self.preview.setGeometry(0, 0, pw, h)
        x = pw + GAP if pw else 0
        self.viewer.setGeometry(x, 0, max(0, w - x), h)
