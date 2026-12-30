"""Send the live preview's swapped frames to a system virtual camera.

Other apps (TikTok LIVE Studio, Zoom, a browser) then pick that camera
like any webcam, so no OBS window capture is needed in between.

pyvirtualcam is optional. On Windows it writes to the OBS Virtual Camera
driver, which an OBS Studio install (version 30 or later) registers, so
OBS has to be installed but does not have to be running. If the package or
the driver is missing, start() returns False with a reason and the live
preview keeps working without the virtual camera.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

try:  # optional dependency
    import pyvirtualcam  # type: ignore
except Exception:  # pragma: no cover - depends on the platform
    pyvirtualcam = None  # type: ignore


class VirtualCameraOutput:
    """Lazily opens a virtual camera sized to the first frame it gets."""

    def __init__(self, fps: float) -> None:
        self._fps = max(1.0, float(fps or 30.0))
        self._cam: Optional[Any] = None
        self._size: Optional[tuple] = None
        self.error: Optional[str] = None
        self.device: Optional[str] = None

    @staticmethod
    def available() -> bool:
        return pyvirtualcam is not None

    @property
    def running(self) -> bool:
        return self._cam is not None

    def _open(self, width: int, height: int) -> bool:
        if pyvirtualcam is None:
            self.error = (
                "pyvirtualcam is not installed (pip install pyvirtualcam)"
            )
            return False
        try:
            self._cam = pyvirtualcam.Camera(
                width=width,
                height=height,
                fps=self._fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
            )
        except Exception as exc:  # driver missing, camera busy, ...
            self._cam = None
            self.error = str(exc) or exc.__class__.__name__
            return False
        self._size = (width, height)
        self.device = getattr(self._cam, "device", None)
        self.error = None
        return True

    def send(self, bgr_frame: np.ndarray) -> bool:
        """Send one BGR frame. Returns False if the camera could not open."""
        if bgr_frame is None or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            return self.running
        height, width = bgr_frame.shape[:2]
        if self._cam is not None and self._size != (width, height):
            # The camera resolution changed: a virtual camera has a fixed
            # size, so reopen it at the new one.
            self.close()
        if self._cam is None:
            if self.error is not None:
                # Already failed once: do not retry on every frame.
                return False
            if not self._open(width, height):
                return False
        try:
            self._cam.send(np.ascontiguousarray(bgr_frame, dtype=np.uint8))
        except Exception as exc:
            self.error = str(exc) or exc.__class__.__name__
            self.close()
            return False
        return True

    def close(self) -> None:
        cam, self._cam = self._cam, None
        self._size = None
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass
