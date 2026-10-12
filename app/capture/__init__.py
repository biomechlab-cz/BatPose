"""Camera capture module (FLIR cameras via PySpin, plus simulator fallback)."""

from .base import BaseCapture, CaptureFrame
from .preprocess import (
    CameraPreprocess,
    PreprocessSettings,
    apply_masks,
    fit_square_roi,
    load_preprocess,
    save_preprocess,
)
from .simulator import SimulatorCapture

__all__ = [
    "BaseCapture",
    "CaptureFrame",
    "CameraPreprocess",
    "PreprocessSettings",
    "apply_masks",
    "fit_square_roi",
    "load_preprocess",
    "save_preprocess",
    "SimulatorCapture",
]

try:
    from .flir import FlirCapture  # noqa: F401

    __all__.append("FlirCapture")
except ImportError:
    pass
