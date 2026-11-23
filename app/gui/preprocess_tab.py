"""Preprocessing tab: draw black-out masks and a square MediaPipe ROI per camera.

Masks hide irrelevant areas from board detection (calibration) and from MediaPipe.
The square ROI is a temporary crop handed only to MediaPipe; keypoints are mapped
back to full-frame pixels (``app.pose2d.roi.ROIBackend``), so calibration,
pose2d files and triangulation keep the original pixel grid.

Settings live in ``<project>/preprocess.json`` and are pushed to the other tabs
via :attr:`PreprocessTab.settings_changed`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.capture.preprocess import (
    MEDIAPIPE_MIN_PX,
    CameraPreprocess,
    PreprocessSettings,
    Rect,
    fit_square_roi,
    load_preprocess,
    preprocess_needs_review,
    save_preprocess,
)
from app.capture.recording_paths import find_last_recording, sibling_video_path

from .project_paths import ProjectPaths
from .recording_pair import ask_load_sibling
from .viewer3d import COCO17_EDGES
from .workers import _BaseWorker

_MASK_PEN = pg.mkPen((255, 200, 0), width=2)
_MASK_SELECTED_PEN = pg.mkPen((255, 80, 80), width=3)
_ROI_PEN = pg.mkPen((0, 230, 120), width=3)
_SENSOR_PEN = pg.mkPen((80, 160, 255), width=3, style=Qt.PenStyle.DashLine)
_OUTSIDE_SENSOR_DIM = 0.35  # brightness kept outside the sensor ROI in the preview
#: Sensor-ROI size / offset snapping in the editor (the camera snaps exactly anyway).
SENSOR_SIZE_STEP = 16
SENSOR_OFFSET_STEP = 8
_MASK_DIM = 0.3  # brightness kept inside a mask in the (non-solid) preview

VideoProvider = Callable[[], tuple[str, str]]


class _TestPoseWorker(_BaseWorker):
    """Run MediaPipe once on a frame exactly as reconstruction does, and once on the
    full frame for comparison.

    *frame_bgr* is the frame as recorded (cropped when the camera was cropped) and
    *config* the masks / ROI in that frame's pixels; *offset* (x, y) maps results back
    to full-sensor pixels for drawing.  Returns ``{"roi": (kps, conf), "full": (kps,
    conf)}``; "full" is None when *config* does nothing (same input twice).
    """

    def __init__(
        self,
        frame_bgr: np.ndarray,
        config: CameraPreprocess,
        offset: tuple[int, int] = (0, 0),
        parent=None,
        backend_factory=None,
    ):
        super().__init__(parent)
        self._frame = frame_bgr
        self._config = config
        self._offset = offset
        self._factory = backend_factory

    def _make_backend(self):
        if self._factory is not None:
            return self._factory()
        from app.pose2d.mediapipe_backend import MediaPipeBackend

        return MediaPipeBackend(running_mode="image")

    def _run(self):
        from app.capture.preprocess import to_full_sensor
        from app.pose2d.roi import wrap_backend

        inner = self._make_backend()
        try:
            out = {}
            kps, conf = wrap_backend(inner, self._config).detect(self._frame)
            out["roi"] = (to_full_sensor(kps, conf, self._offset), conf)
            out["full"] = None
            if not self._config.is_noop:
                kps, conf = inner.detect(self._frame)
                out["full"] = (to_full_sensor(kps, conf, self._offset), conf)
            return out
        finally:
            inner.close()


def pose_summary(conf: np.ndarray, thresh: float = 0.5) -> tuple[int, float]:
    """(joints with conf > *thresh*, mean conf) of person 0; (0, 0.0) when nobody."""
    c = np.asarray(conf, np.float32)
    if c.ndim != 2 or not c.shape[0] or not np.any(c[0] > 0):
        return 0, 0.0
    return int(np.sum(c[0] > thresh)), float(np.mean(c[0]))


class _CameraPanel(QWidget):
    """One camera: frame viewer with mask rectangles and a square ROI."""

    changed = Signal()
    #: the user picked a video with Load video… (path)
    video_browsed = Signal(str)

    def __init__(self, side: str, parent: QWidget | None = None, still: bool = False):
        """*still*: edit a single snapshot (live setup dialog) instead of a video —
        hides the video controls and adds the camera-side **sensor ROI**."""
        super().__init__(parent)
        self.side = side
        self._still = still
        self._sensor_item: pg.RectROI | None = None
        # Camera-cropped recording: (x, y) of the video inside the full sensor and the
        # sensor size, from the recording's _sync.json.  Frames are shown on a
        # full-sensor canvas so every rectangle is stored in sensor pixels.
        self._video_crop: tuple[int, int, int, int] | None = None
        self._video_sensor: tuple[int, int] | None = None
        self._cap: cv2.VideoCapture | None = None
        self._video_path = ""
        self._frame: np.ndarray | None = None  # current BGR frame (full-sensor canvas)
        self._raw_frame: np.ndarray | None = None  # the frame as recorded (maybe cropped)
        #: () -> (masks_for_pose, roi_for_pose): the tab's "→ MediaPipe" flags
        self.pose_flags_provider: Callable[[], tuple[bool, bool]] = lambda: (True, True)
        self._config = CameraPreprocess()
        self._mask_rois: list[pg.RectROI] = []
        self._roi_item: pg.ROI | None = None
        self._roi_label: pg.TextItem | None = None
        self._pose: tuple[np.ndarray, np.ndarray] | None = None
        self._syncing = False  # suppress change signals while rebuilding ROIs
        self._test_worker: _TestPoseWorker | None = None
        self._setup_ui()

    # ── UI ───────────────────────────────────────────────────────────

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel(f"<b>{self.side.capitalize()} camera</b>"))
        self._load_btn = QPushButton("Load video…")
        self._load_btn.clicked.connect(self._on_browse)
        top.addWidget(self._load_btn)
        top.addStretch()
        layout.addLayout(top)

        self._path_label = QLabel("No video loaded")
        self._path_label.setWordWrap(True)
        layout.addWidget(self._path_label)

        self._view_widget = pg.GraphicsLayoutWidget()
        self._view = self._view_widget.addViewBox()
        self._view.setAspectLocked(True)
        self._view.invertY(True)
        self._image = pg.ImageItem(axisOrder="row-major")
        self._view.addItem(self._image)
        layout.addWidget(self._view_widget, stretch=1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setEnabled(False)
        self._slider.valueChanged.connect(self._on_seek)
        self._frame_label = QLabel("Frame –")
        slider_row = QHBoxLayout()
        slider_row.addWidget(self._slider, stretch=1)
        slider_row.addWidget(self._frame_label)
        layout.addLayout(slider_row)

        mask_group = QGroupBox("Masks (blacked out)")
        mask_layout = QVBoxLayout(mask_group)
        self._mask_list = QListWidget()
        self._mask_list.setMaximumHeight(90)
        self._mask_list.currentRowChanged.connect(self._highlight_mask)
        mask_layout.addWidget(self._mask_list)
        mask_btns = QHBoxLayout()
        self._add_mask_btn = QPushButton("Add mask")
        self._add_mask_btn.clicked.connect(self._on_add_mask)
        self._del_mask_btn = QPushButton("Delete selected")
        self._del_mask_btn.clicked.connect(self._on_delete_mask)
        self._solid_check = QCheckBox("Preview solid")
        self._solid_check.setToolTip("Show masks exactly as the detectors see them (black)")
        self._solid_check.toggled.connect(self._render)
        mask_btns.addWidget(self._add_mask_btn)
        mask_btns.addWidget(self._del_mask_btn)
        mask_btns.addWidget(self._solid_check)
        mask_layout.addLayout(mask_btns)
        layout.addWidget(mask_group)
        self._mask_group = mask_group

        if self._still:
            sensor_group = QGroupBox("Camera crop — sensor ROI (fewer pixels sent)")
            sensor_layout = QHBoxLayout(sensor_group)
            self._set_sensor_btn = QPushButton("Set crop")
            self._set_sensor_btn.clicked.connect(self._on_set_sensor_roi)
            self._clear_sensor_btn = QPushButton("Clear crop")
            self._clear_sensor_btn.clicked.connect(self._on_clear_sensor_roi)
            self._sensor_info = QLabel("Full sensor")
            sensor_layout.addWidget(self._set_sensor_btn)
            sensor_layout.addWidget(self._clear_sensor_btn)
            sensor_layout.addWidget(self._sensor_info, stretch=1)
            layout.addWidget(sensor_group)

        roi_group = QGroupBox("MediaPipe ROI (square)")
        roi_layout = QHBoxLayout(roi_group)
        self._set_roi_btn = QPushButton("Set ROI")
        self._set_roi_btn.clicked.connect(self._on_set_roi)
        self._clear_roi_btn = QPushButton("Clear ROI")
        self._clear_roi_btn.clicked.connect(self._on_clear_roi)
        self._roi_info = QLabel("No ROI — MediaPipe sees the full frame")
        roi_layout.addWidget(self._set_roi_btn)
        roi_layout.addWidget(self._clear_roi_btn)
        roi_layout.addWidget(self._roi_info, stretch=1)
        layout.addWidget(roi_group)
        self._roi_group = roi_group

        test_row = QHBoxLayout()
        self._test_btn = QPushButton("Test MediaPipe on this frame")
        self._test_btn.clicked.connect(self._on_test_pose)
        self._test_label = QLabel("")
        test_row.addWidget(self._test_btn)
        test_row.addWidget(self._test_label, stretch=1)
        layout.addLayout(test_row)

        if self._still:  # a snapshot: no video file / timeline
            for w in (self._load_btn, self._path_label, self._slider, self._frame_label):
                w.setVisible(False)
        self._update_buttons()

    def _update_buttons(self) -> None:
        has_frame = self._frame is not None
        self._add_mask_btn.setEnabled(has_frame)
        self._del_mask_btn.setEnabled(has_frame and self._mask_list.currentRow() >= 0)
        self._set_roi_btn.setEnabled(has_frame and self._config.roi is None)
        self._clear_roi_btn.setEnabled(self._config.roi is not None)
        self._test_btn.setEnabled(has_frame and self._test_worker is None)
        if self._still:
            self._set_sensor_btn.setEnabled(has_frame and self._config.sensor_roi is None)
            self._clear_sensor_btn.setEnabled(self._config.sensor_roi is not None)

    # ── Public API ───────────────────────────────────────────────────

    @property
    def config(self) -> CameraPreprocess:
        return self._config

    @property
    def video_path(self) -> str:
        return self._video_path

    def set_config(self, config: CameraPreprocess) -> None:
        """Replace masks + ROI (e.g. loaded from preprocess.json) without emitting."""
        self._config = config
        self._rebuild_items()
        self._render()

    def set_crop_only(self) -> None:
        """Show only the camera-crop controls (live crop editor)."""
        for w in (self._mask_group, self._roi_group, self._test_btn, self._test_label):
            w.setVisible(False)

    def set_image(self, bgr: np.ndarray) -> None:
        """Show a still frame (full-sensor snapshot) for editing."""
        self._frame = bgr
        self._pose = None
        h, w = bgr.shape[:2]
        self._frame_label.setText(f"{w}×{h}")
        self._rebuild_items()
        self._render()
        self._view.autoRange()
        self._update_buttons()

    def update_frame(self, bgr: np.ndarray) -> None:
        """Replace the still frame (live view) keeping the rectangles and the zoom."""
        if self._frame is None or self._frame.shape != bgr.shape:
            self.set_image(bgr)  # first frame / size changed: full rebuild
            return
        self._frame = bgr
        self._render()

    def load_video(self, path: str) -> bool:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self._path_label.setText(f"Cannot open video: {path}")
            return False
        if self._cap is not None:
            self._cap.release()
        self._cap = cap
        self._video_path = path
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._video_crop, self._video_sensor = self._crop_for_video(path)
        name = Path(path).name
        if self._video_crop is not None:
            x, y, w, h = self._video_crop
            name += f"  (camera crop {w}×{h} @ ({x},{y}) — shown on the full sensor)"
        self._path_label.setText(name)
        self._path_label.setToolTip(path)
        self._slider.blockSignals(True)
        self._slider.setRange(0, max(0, n - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)
        self._slider.setEnabled(n > 1)
        self._read_frame(0)
        self._rebuild_items()
        self._render()
        self._view.autoRange()
        return self._frame is not None

    def close_video(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ── Frame handling ───────────────────────────────────────────────

    def _read_frame(self, idx: int) -> None:
        if self._cap is None:
            return
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._cap.read()
        if ok:
            self._raw_frame = frame
            frame = self._on_sensor_canvas(frame)
            self._frame = frame
            self._pose = None
            self._test_label.setText("")
            h, w = frame.shape[:2]
            self._frame_label.setText(f"Frame {idx}  ({w}×{h})")
        self._update_buttons()

    @staticmethod
    def _crop_for_video(path: str):
        """Camera crop + sensor size of a recording (None, None when full frame / unknown)."""
        from app.capture.sync_log import recording_info_for_video, sensor_roi

        info, side = recording_info_for_video(path)
        crop = sensor_roi(info, side) if side else None
        size = (info or {}).get("sensor_size")
        if crop is None or not size:
            return None, None
        return crop, (int(size[0]), int(size[1]))

    def _on_sensor_canvas(self, frame: np.ndarray) -> np.ndarray:
        """Place a cropped frame at its sensor position on a dark full-sensor canvas."""
        if self._video_crop is None or self._video_sensor is None:
            return frame
        x, y, _w, _h = self._video_crop
        sw, sh = self._video_sensor
        canvas = np.full((sh, sw, 3), 25, dtype=np.uint8)
        fh, fw = frame.shape[:2]
        fh, fw = min(fh, sh - y), min(fw, sw - x)
        canvas[y : y + fh, x : x + fw] = frame[:fh, :fw]
        return canvas

    def _on_seek(self, idx: int) -> None:
        self._read_frame(idx)
        self._render()

    def _on_browse(self) -> None:
        start = str(Path(self._video_path).parent) if self._video_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {self.side} video",
            start,
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )
        if path and self.load_video(path):
            self.video_browsed.emit(path)

    def _frame_size(self) -> tuple[int, int] | None:
        if self._frame is None:
            return None
        h, w = self._frame.shape[:2]
        return w, h

    def _render(self) -> None:
        if self._frame is None:
            self._image.clear()
            return
        rgb = cv2.cvtColor(self._frame, cv2.COLOR_BGR2RGB)
        solid = self._solid_check.isChecked()
        h, w = rgb.shape[:2]
        for x, y, mw, mh in self._config.masks:
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x + mw), min(h, y + mh)
            if x1 <= x0 or y1 <= y0:
                continue
            region = rgb[y0:y1, x0:x1]
            region[...] = 0 if solid else (region * _MASK_DIM).astype(np.uint8)
        if self._still and self._config.sensor_roi is not None:
            x, y, w_s, h_s = self._config.sensor_roi
            keep = rgb[y : y + h_s, x : x + w_s].copy()
            rgb[...] = (rgb * _OUTSIDE_SENSOR_DIM).astype(np.uint8)
            rgb[y : y + h_s, x : x + w_s] = keep
        if self._pose is not None:
            self._draw_pose(rgb, *self._pose)
        self._image.setImage(rgb, autoLevels=False, levels=(0, 255))

    @staticmethod
    def _draw_pose(rgb: np.ndarray, kps: np.ndarray, conf: np.ndarray) -> None:
        for p in range(kps.shape[0]):
            for i, j in COCO17_EDGES:
                if conf[p, i] > 0.3 and conf[p, j] > 0.3:
                    a = tuple(int(v) for v in kps[p, i])
                    b = tuple(int(v) for v in kps[p, j])
                    cv2.line(rgb, a, b, (0, 200, 255), 3, cv2.LINE_AA)
            for k in range(kps.shape[1]):
                if conf[p, k] > 0.3:
                    c = tuple(int(v) for v in kps[p, k])
                    cv2.circle(rgb, c, 5, (255, 60, 60), -1, cv2.LINE_AA)

    # ── ROI items ────────────────────────────────────────────────────

    def _bounds(self) -> QRectF | None:
        size = self._frame_size()
        return QRectF(0, 0, size[0], size[1]) if size else None

    def _rebuild_items(self) -> None:
        """Recreate the pyqtgraph ROI items from ``self._config``."""
        self._syncing = True
        try:
            for roi in self._mask_rois:
                self._view.removeItem(roi)
            self._mask_rois.clear()
            if self._roi_item is not None:
                self._view.removeItem(self._roi_item)
                self._roi_item = None
            if self._roi_label is not None:
                self._view.removeItem(self._roi_label)
                self._roi_label = None
            if self._sensor_item is not None:
                self._view.removeItem(self._sensor_item)
                self._sensor_item = None

            bounds = self._bounds()
            if bounds is not None:
                for rect in self._config.masks:
                    self._add_mask_item(rect, bounds)
                if self._config.roi is not None:
                    self._add_roi_item(self._config.roi, bounds)
                if self._still and self._config.sensor_roi is not None:
                    self._add_sensor_item(self._config.sensor_roi, bounds)
            self._refresh_mask_list()
            self._refresh_roi_info()
        finally:
            self._syncing = False
        self._update_buttons()

    def _add_mask_item(self, rect: Rect, bounds: QRectF) -> pg.RectROI:
        x, y, w, h = rect
        roi = pg.RectROI(
            [x, y],
            [w, h],
            pen=_MASK_PEN,
            maxBounds=bounds,
            translateSnap=True,
            scaleSnap=True,
            rotatable=False,
        )
        roi.addScaleHandle([0, 0], [1, 1])
        roi.sigRegionChangeFinished.connect(self._on_items_changed)
        roi.sigClicked.connect(self._on_mask_clicked)
        roi.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self._view.addItem(roi)
        self._mask_rois.append(roi)
        return roi

    def _add_roi_item(self, rect: Rect, bounds: QRectF) -> None:
        x, y, s, _ = rect
        roi = pg.ROI(
            [x, y],
            [s, s],
            pen=_ROI_PEN,
            maxBounds=bounds,
            translateSnap=True,
            scaleSnap=True,
            rotatable=False,
            aspectLocked=True,
        )
        # Aspect-locked corner handles: dragging always keeps the ROI square.
        roi.addScaleHandle([1, 1], [0, 0], lockAspect=True)
        roi.addScaleHandle([0, 0], [1, 1], lockAspect=True)
        roi.sigRegionChangeFinished.connect(self._on_roi_changed)
        self._view.addItem(roi)
        self._roi_item = roi
        self._roi_label = pg.TextItem("MediaPipe ROI", color=(0, 230, 120), anchor=(0, 1))
        self._roi_label.setPos(x, y)
        self._view.addItem(self._roi_label)

    def _add_sensor_item(self, rect: Rect, bounds: QRectF) -> None:
        x, y, w, h = rect
        item = pg.RectROI([x, y], [w, h], pen=_SENSOR_PEN, maxBounds=bounds, rotatable=False)
        item.addScaleHandle([0, 0], [1, 1])
        item.sigRegionChangeFinished.connect(self._on_sensor_roi_changed)
        self._view.addItem(item)
        self._sensor_item = item

    @staticmethod
    def _snap_sensor(rect: Rect, width: int, height: int) -> Rect:
        """Snap to SENSOR_SIZE_STEP / SENSOR_OFFSET_STEP, keep inside the frame, and
        never below MEDIAPIPE_MIN_PX (MediaPipe's landmark input size)."""
        x, y, w, h = rect
        lo_w, lo_h = min(MEDIAPIPE_MIN_PX, width), min(MEDIAPIPE_MIN_PX, height)
        w = max(lo_w, min(width, round(w / SENSOR_SIZE_STEP) * SENSOR_SIZE_STEP))
        h = max(lo_h, min(height, round(h / SENSOR_SIZE_STEP) * SENSOR_SIZE_STEP))
        x = min(max(0, round(x / SENSOR_OFFSET_STEP) * SENSOR_OFFSET_STEP), width - w)
        y = min(max(0, round(y / SENSOR_OFFSET_STEP) * SENSOR_OFFSET_STEP), height - h)
        return (int(x), int(y), int(w), int(h))

    def _on_sensor_roi_changed(self, *_args) -> None:
        if self._syncing or self._sensor_item is None:
            return
        size = self._frame_size()
        if size is None:
            return
        snapped = self._snap_sensor(self._item_rect(self._sensor_item), *size)
        self._syncing = True
        try:
            self._sensor_item.setPos(snapped[:2], update=False, finish=False)
            self._sensor_item.setSize(snapped[2:], update=True, finish=False)
        finally:
            self._syncing = False
        self.set_sensor_roi(snapped, emit=True)

    def set_sensor_roi(self, rect: Rect | None, emit: bool = False) -> None:
        """Set the camera crop (``None`` = full sensor); rebuilds the items if needed."""
        self._config = replace(self._config, sensor_roi=rect)
        if self._sensor_item is None and rect is not None or rect is None:
            self._rebuild_items()
        if emit:
            self._after_user_edit()
        else:
            self._refresh_roi_info()
            self._update_buttons()
            self._render()

    def _on_set_sensor_roi(self) -> None:
        size = self._frame_size()
        if size is None:
            return
        w, h = size
        # Default: full width, middle half of the rows (rows set the frame rate).
        self.set_sensor_roi(self._snap_sensor((0, h // 4, w, h // 2), w, h), emit=True)

    def _on_clear_sensor_roi(self) -> None:
        self.set_sensor_roi(None, emit=True)

    @staticmethod
    def _item_rect(roi: pg.ROI) -> Rect:
        pos, size = roi.pos(), roi.size()
        return (
            int(round(pos.x())),
            int(round(pos.y())),
            int(round(size.x())),
            int(round(size.y())),
        )

    def _on_items_changed(self, *_args) -> None:
        if self._syncing:
            return
        masks = tuple(
            r for r in (self._item_rect(m) for m in self._mask_rois) if r[2] > 0 and r[3] > 0
        )
        self._config = replace(self._config, masks=masks)
        self._after_user_edit()

    def _on_roi_changed(self, *_args) -> None:
        if self._syncing or self._roi_item is None:
            return
        size = self._frame_size()
        if size is None:
            return
        x, y, w, h = self._item_rect(self._roi_item)
        fitted = fit_square_roi((x, y, max(w, h), max(w, h)), *size)
        if fitted != (x, y, w, h):
            # Snap back to an exact in-frame square without re-triggering this slot.
            self._syncing = True
            try:
                self._roi_item.setPos(fitted[:2], update=False, finish=False)
                self._roi_item.setSize(fitted[2:], update=True, finish=False)
            finally:
                self._syncing = False
        if self._roi_label is not None:
            self._roi_label.setPos(fitted[0], fitted[1])
        self._config = replace(self._config, roi=fitted)
        self._after_user_edit()

    def _after_user_edit(self) -> None:
        self._pose = None
        self._test_label.setText("")
        self._refresh_mask_list()
        self._refresh_roi_info()
        self._update_buttons()
        self._render()
        self.changed.emit()

    def _refresh_mask_list(self) -> None:
        row = self._mask_list.currentRow()
        self._mask_list.blockSignals(True)
        self._mask_list.clear()
        for i, (x, y, w, h) in enumerate(self._config.masks, start=1):
            self._mask_list.addItem(f"Mask {i}: {w}×{h} px at ({x}, {y})")
        if 0 <= row < self._mask_list.count():
            self._mask_list.setCurrentRow(row)
        self._mask_list.blockSignals(False)
        self._highlight_mask(self._mask_list.currentRow())

    def _refresh_roi_info(self) -> None:
        if self._still:
            sroi = self._config.sensor_roi
            self._sensor_info.setText(
                "Full sensor"
                if sroi is None
                else f"{sroi[2]}×{sroi[3]} px at ({sroi[0]}, {sroi[1]})"
            )
        roi = self._config.roi
        if roi is None:
            self._roi_info.setText("No ROI — MediaPipe sees the full frame")
        else:
            self._roi_info.setText(f"ROI {roi[2]}×{roi[3]} px at ({roi[0]}, {roi[1]})")

    def _highlight_mask(self, row: int) -> None:
        for i, roi in enumerate(self._mask_rois):
            roi.setPen(_MASK_SELECTED_PEN if i == row else _MASK_PEN)
        self._update_buttons()

    def _on_mask_clicked(self, roi, _ev=None) -> None:
        if roi in self._mask_rois:
            self._mask_list.setCurrentRow(self._mask_rois.index(roi))

    # ── Buttons ──────────────────────────────────────────────────────

    def _on_add_mask(self) -> None:
        size = self._frame_size()
        if size is None:
            return
        w, h = size
        rect = (w // 3, h // 3, max(1, w // 4), max(1, h // 4))
        self._config = replace(self._config, masks=(*self._config.masks, rect))
        self._rebuild_items()
        self._mask_list.setCurrentRow(len(self._config.masks) - 1)
        self._after_user_edit()

    def _on_delete_mask(self) -> None:
        row = self._mask_list.currentRow()
        if not 0 <= row < len(self._config.masks):
            return
        masks = tuple(m for i, m in enumerate(self._config.masks) if i != row)
        self._config = replace(self._config, masks=masks)
        self._rebuild_items()
        self._after_user_edit()

    def _on_set_roi(self) -> None:
        size = self._frame_size()
        if size is None:
            return
        w, h = size
        side = min(w, h)
        if self._config.roi is None:
            roi = fit_square_roi(((w - side) // 2, (h - side) // 2, side, side), w, h)
            self._config = replace(self._config, roi=roi)
            self._rebuild_items()
            self._after_user_edit()

    def _on_clear_roi(self) -> None:
        self._config = replace(self._config, roi=None)
        self._rebuild_items()
        self._after_user_edit()

    def _on_test_pose(self) -> None:
        if self._frame is None or self._test_worker is not None:
            return
        self._test_label.setText("Running MediaPipe…")
        frame, config, offset = self.pose_test_input()
        worker = _TestPoseWorker(frame.copy(), config, offset, parent=self)
        worker.finished.connect(self._on_test_done)
        worker.error.connect(self._on_test_error)
        self._test_worker = worker
        self._update_buttons()
        worker.start()

    def pose_test_input(self) -> tuple[np.ndarray, CameraPreprocess, tuple[int, int]]:
        """(frame, masks/ROI config in that frame's pixels, offset to sensor pixels):
        the same input reconstruction gives MediaPipe for this frame."""
        masks_on, roi_on = self.pose_flags_provider()
        cfg = CameraPreprocess(
            masks=self._config.masks if masks_on else (),
            roi=self._config.roi if roi_on else None,
        )
        if self._video_crop is not None and self._raw_frame is not None:
            x, y, _w, _h = self._video_crop
            fh, fw = self._raw_frame.shape[:2]
            return self._raw_frame, cfg.shifted(-x, -y, fw, fh), (x, y)
        return self._frame, cfg, (0, 0)

    def _on_test_done(self, result) -> None:
        self._test_worker = None
        if result is not None:
            kps, conf = result["roi"]
            self._pose = (kps, conf)
            self._test_label.setText(self.test_summary(result))
        self._update_buttons()
        self._render()

    @staticmethod
    def test_summary(result: dict) -> str:
        n, mean = pose_summary(result["roi"][1])
        if result.get("full") is None:
            if n == 0:
                return "No person detected (no masks / ROI applied)"
            return f"No masks / ROI applied: {n}/17 joints, mean conf {mean:.2f}"
        nf, meanf = pose_summary(result["full"][1])
        roi = f"{n}/17 joints, mean conf {mean:.2f}" if n or mean else "nobody"
        full = f"{nf}/17, {meanf:.2f}" if nf or meanf else "nobody"
        return f"With masks/ROI: {roi}  ·  full frame: {full}"

    def _on_test_error(self, msg: str) -> None:
        self._test_worker = None
        self._test_label.setText(f"MediaPipe failed: {msg.splitlines()[-1] if msg else ''}")
        self._update_buttons()


class PreprocessTab(QWidget):
    """
    Preprocessing tab widget.

    Signals:
        settings_changed(PreprocessSettings): emitted after every edit and on project load
    """

    settings_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._project_dir: str | None = None
        self._recon_videos: VideoProvider | None = None
        self._calib_videos: VideoProvider | None = None
        #: returns the folder recordings are written to (Capture tab output)
        self.capture_folder_provider: Callable[[], str] | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)

        intro = QLabel(
            "Black out areas that should be ignored, and pick a square region that "
            "MediaPipe should focus on. Frames keep their full size: masks are painted "
            "black in place, and the ROI is only a temporary crop for MediaPipe — "
            "keypoints are mapped back to full-frame pixels, so calibration and 3D "
            "reconstruction are unaffected."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        src_row = QHBoxLayout()
        self._load_last_btn = QPushButton("Load last recording")
        self._load_last_btn.clicked.connect(self._on_load_last_recording)
        src_row.addWidget(self._load_last_btn)
        self._use_recon_btn = QPushButton("Load videos from Reconstruction tab")
        self._use_recon_btn.clicked.connect(lambda: self._load_from(self._recon_videos))
        self._use_calib_btn = QPushButton("Load videos from Calibration tab")
        self._use_calib_btn.clicked.connect(lambda: self._load_from(self._calib_videos))
        src_row.addWidget(self._use_recon_btn)
        src_row.addWidget(self._use_calib_btn)
        src_row.addStretch()
        root.addLayout(src_row)

        panels = QHBoxLayout()
        self._left = _CameraPanel("left")
        self._right = _CameraPanel("right")
        self._left.changed.connect(self._on_changed)
        self._right.changed.connect(self._on_changed)
        self._left.video_browsed.connect(lambda p: self._offer_sibling("left", p))
        self._right.video_browsed.connect(lambda p: self._offer_sibling("right", p))
        panels.addWidget(self._left)
        panels.addWidget(self._right)
        root.addLayout(panels, stretch=1)

        apply_group = QGroupBox("Apply to")
        apply_row = QHBoxLayout(apply_group)
        defaults = PreprocessSettings()
        self._masks_calib_check = QCheckBox("Masks → calibration board detection")
        self._masks_calib_check.setChecked(defaults.masks_for_calibration)
        self._masks_pose_check = QCheckBox("Masks → MediaPipe")
        self._masks_pose_check.setChecked(defaults.masks_for_pose)
        self._roi_pose_check = QCheckBox("ROI → MediaPipe")
        self._roi_pose_check.setChecked(defaults.roi_for_pose)
        for cb in (self._masks_calib_check, self._masks_pose_check, self._roi_pose_check):
            cb.toggled.connect(self._on_changed)
            apply_row.addWidget(cb)
        apply_row.addStretch()
        root.addWidget(apply_group)
        for panel in (self._left, self._right):
            panel.pose_flags_provider = lambda: (
                self._masks_pose_check.isChecked(),
                self._roi_pose_check.isChecked(),
            )

        self._status = QLabel("No project open — settings are not saved.")
        root.addWidget(self._status)

    # ── Public API ───────────────────────────────────────────────────

    # ── recordings: last one, matching left/right pair ───────────────

    def _capture_folder(self) -> str:
        if self.capture_folder_provider is not None:
            folder = self.capture_folder_provider()
            if folder:
                return folder
        return ProjectPaths(self._project_dir).capture if self._project_dir else ""

    def refresh_last_recording(self) -> None:
        pair = find_last_recording(self._capture_folder())
        self._load_last_btn.setEnabled(pair is not None)
        self._load_last_btn.setToolTip(
            f"Load the most recent recording:\n{Path(pair[0]).name} / {Path(pair[1]).name}"
            if pair
            else "No recordings found in the capture folder yet."
        )

    def _on_load_last_recording(self) -> None:
        pair = find_last_recording(self._capture_folder())
        if pair is None:
            self._status.setText("No recordings found in the capture folder.")
            return
        self.load_videos(*pair)
        self._status.setText(f"Loaded {Path(pair[0]).name} / {Path(pair[1]).name}")

    def load_videos(self, left: str | None, right: str | None) -> None:
        if left:
            self._left.load_video(left)
        if right:
            self._right.load_video(right)

    def video_paths(self) -> tuple[str, str]:
        return self._left.video_path, self._right.video_path

    def _offer_sibling(self, side: str, path: str) -> None:
        """After Load video…, offer the matching video of the other camera."""
        other_side = "right" if side == "left" else "left"
        other = self._right if side == "left" else self._left
        if ask_load_sibling(self, path, side, other.video_path):
            other.load_video(sibling_video_path(path, side, other_side))

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self.refresh_last_recording()

    def set_video_providers(self, recon: VideoProvider | None, calib: VideoProvider | None) -> None:
        """Callables returning (left, right) video paths from the other tabs."""
        self._recon_videos = recon
        self._calib_videos = calib

    def settings(self) -> PreprocessSettings:
        return PreprocessSettings(
            left=self._left.config,
            right=self._right.config,
            masks_for_calibration=self._masks_calib_check.isChecked(),
            masks_for_pose=self._masks_pose_check.isChecked(),
            roi_for_pose=self._roi_pose_check.isChecked(),
        )

    def set_project_dir(self, path: str) -> None:
        self._project_dir = path
        try:
            settings = load_preprocess(path)
            self._status.setText(f"Project: {Path(path).name} — saved to preprocess.json")
            if preprocess_needs_review(path):
                self._status.setText(
                    "<span style='color:#e67e22'>⚠ These masks / MediaPipe ROI were saved by an "
                    "older version. If they were drawn on a camera-cropped recording they are "
                    "now in the wrong place — check them on a video and redraw if needed "
                    "(any edit re-saves them in sensor pixels).</span>"
                )
        except ValueError as exc:
            settings = PreprocessSettings()
            self._status.setText(f"Ignored invalid preprocess.json: {exc}")
        self._apply_settings(settings)
        self.settings_changed.emit(settings)

    def apply_settings(self, settings: PreprocessSettings) -> None:
        """Replace the settings (e.g. from the live frame-setup dialog), save and emit."""
        self._apply_settings(settings)
        self._on_changed()

    # ── Internals ────────────────────────────────────────────────────

    def _apply_settings(self, settings: PreprocessSettings) -> None:
        for cb, value in (
            (self._masks_calib_check, settings.masks_for_calibration),
            (self._masks_pose_check, settings.masks_for_pose),
            (self._roi_pose_check, settings.roi_for_pose),
        ):
            cb.blockSignals(True)
            cb.setChecked(value)
            cb.blockSignals(False)
        self._left.set_config(settings.left)
        self._right.set_config(settings.right)

    def _load_from(self, provider: VideoProvider | None) -> None:
        if provider is None:
            return
        left, right = provider()
        if not left and not right:
            self._status.setText("That tab has no videos selected yet.")
            return
        if left:
            self._left.load_video(left)
        if right:
            self._right.load_video(right)

    def _on_changed(self, *_args) -> None:
        settings = self.settings()
        if self._project_dir:
            try:
                save_preprocess(self._project_dir, settings)
                self._status.setText(
                    f"Project: {Path(self._project_dir).name} — saved to preprocess.json"
                )
            except OSError as exc:
                self._status.setText(f"Could not save preprocess.json: {exc}")
        self.settings_changed.emit(settings)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._left.close_video()
        self._right.close_video()
        super().closeEvent(event)
