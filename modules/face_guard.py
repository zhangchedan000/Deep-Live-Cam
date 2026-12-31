"""What viewers see while the live swap has no face to swap.

Without a face the swapper passes the camera frame through untouched, so a
turned head, a hand in front of the face or a bad detection would show the
streamer's real face. FaceLostGuard replaces those frames:

    freeze  the last swapped frame for up to FREEZE_S, then a covered frame
    cover   a covered frame straight away
    off     the camera frame (the old behaviour)

A covered frame is the camera frame pixelated beyond recognition and dimmed.
Short gaps (a blink, one missed detection) are bridged by the frozen frame
and are not noticeable; longer ones look like a stream hiccup rather than a
reveal.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

MODES = ("freeze", "cover", "off")
DEFAULT_MODE = "freeze"
FREEZE_S = 2.0
PIXEL_BLOCKS = 16  # the frame's short side becomes this many blocks


def cover(frame: np.ndarray) -> np.ndarray:
    """Pixelate and dim frame so no face in it can be recognised."""
    h, w = frame.shape[:2]
    scale = PIXEL_BLOCKS / max(1, min(h, w))
    small = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.convertScaleAbs(out, alpha=0.6)


class FaceLostGuard:
    def __init__(self, mode: str = DEFAULT_MODE, freeze_s: float = FREEZE_S) -> None:
        self.mode = mode if mode in MODES else DEFAULT_MODE
        self.freeze_s = freeze_s
        self._last_good: Optional[np.ndarray] = None
        self._lost_at: Optional[float] = None

    def reset(self) -> None:
        """Forget the last swapped frame (new source face, new camera, ...)."""
        self._last_good = None
        self._lost_at = None

    @property
    def hiding(self) -> bool:
        """True while frames are being replaced."""
        return self._lost_at is not None and self.mode != "off"

    def filter(self, frame: np.ndarray, swapped: bool, now: float, mode: Optional[str] = None) -> np.ndarray:
        """The frame to show for one processed frame.

        swapped: the swapper replaced a face in this frame. mode overrides
        self.mode (the setting can change while live).
        """
        if mode is not None and mode in MODES:
            self.mode = mode
        if swapped:
            self._lost_at = None
            if self.mode == "freeze":
                if self._last_good is None or self._last_good.shape != frame.shape:
                    self._last_good = frame.copy()
                else:
                    np.copyto(self._last_good, frame)
            return frame
        if self.mode == "off":
            self._lost_at = None
            return frame
        if self._lost_at is None:
            self._lost_at = now
        if (
            self.mode == "freeze"
            and self._last_good is not None
            and self._last_good.shape == frame.shape
            and now - self._lost_at <= self.freeze_s
        ):
            return self._last_good.copy()
        return cover(frame)
