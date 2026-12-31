"""FaceLostGuard and camera reconnect in the live preview."""
import os
import queue
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from modules.face_guard import FaceLostGuard, cover  # noqa: E402


def frame(value):
    return np.full((72, 128, 3), value, dtype=np.uint8)


def face_frame():
    f = frame(40)
    f[20:50, 50:80] = 230  # a bright "face"
    return f


class FaceLostGuardTest(unittest.TestCase):
    def test_swapped_frames_pass_through(self):
        g = FaceLostGuard("freeze")
        f = frame(10)
        self.assertIs(g.filter(f, True, 0.0), f)
        self.assertFalse(g.hiding)

    def test_freeze_shows_last_swapped_frame_then_covers(self):
        g = FaceLostGuard("freeze", freeze_s=2.0)
        g.filter(frame(100), True, 0.0)
        real = face_frame()
        np.testing.assert_array_equal(g.filter(real, False, 1.0), frame(100))
        np.testing.assert_array_equal(g.filter(real, False, 3.0), frame(100))  # 2 s after loss
        covered = g.filter(real, False, 3.1)
        self.assertFalse(np.array_equal(covered, real))
        self.assertTrue(g.hiding)
        # The face comes back: live again, and the next loss freezes afresh.
        g.filter(frame(120), True, 4.0)
        np.testing.assert_array_equal(g.filter(real, False, 4.5), frame(120))

    def test_never_shows_real_face_before_first_swap(self):
        g = FaceLostGuard("freeze")
        real = face_frame()
        self.assertFalse(np.array_equal(g.filter(real, False, 0.0), real))

    def test_cover_mode_and_off_mode(self):
        real = face_frame()
        self.assertFalse(np.array_equal(FaceLostGuard("cover").filter(real, False, 0.0), real))
        self.assertIs(FaceLostGuard("off").filter(real, False, 0.0), real)

    def test_mode_can_change_while_live(self):
        g = FaceLostGuard("freeze")
        real = face_frame()
        self.assertIs(g.filter(real, False, 0.0, mode="off"), real)
        self.assertEqual(g.mode, "off")

    def test_reset_forgets_last_frame(self):
        g = FaceLostGuard("freeze")
        g.filter(frame(100), True, 0.0)
        g.reset()
        out = g.filter(face_frame(), False, 0.1)
        self.assertFalse(np.array_equal(out, frame(100)))

    def test_cover_hides_detail(self):
        rng = np.random.default_rng(0)
        detailed = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        out = cover(detailed)
        self.assertEqual(out.shape, detailed.shape)
        # Pixelated: far fewer distinct rows than the input.
        self.assertLess(len(np.unique(out[:, 640, 0])), 40)


class _FakeCap:
    def __init__(self, frames, width=64, height=48):
        self.frames = list(frames)
        self.actual_width, self.actual_height = width, height
        self.released = False

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


class CameraReconnectTest(unittest.TestCase):
    def setUp(self):
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])

    def test_dropped_camera_is_reopened(self):
        import modules.ui as ui

        first = _FakeCap([frame(1)])
        second = _FakeCap([frame(2)] * 1000)
        opens = []

        def reopen():
            opens.append(1)
            return None if len(opens) == 1 else second  # first retry fails

        q = queue.Queue(maxsize=2)
        stop = threading.Event()
        with patch.object(ui, "CAMERA_RETRY_S", 0.01), patch.object(ui, "update_status"):
            worker = ui._CaptureWorker(first, q, stop, reopen)
            worker.start()
            seen = []
            deadline = time.time() + 5
            while time.time() < deadline and not any(int(f[0, 0, 0]) == 2 for f in seen):
                try:
                    seen.append(q.get(timeout=0.1))
                except queue.Empty:
                    pass
            stop.set()
            worker.wait(2000)
        self.assertTrue(first.released)
        self.assertIs(worker.cap, second)
        self.assertEqual(worker.reconnects, 1)
        self.assertEqual(len(opens), 2)
        # A placeholder went out while reconnecting.
        self.assertTrue(any(f.shape == (48, 64, 3) and int(f[0, 0, 0]) == 28 for f in seen))

    def test_without_reopen_the_preview_stops(self):
        import modules.ui as ui

        stop = threading.Event()
        worker = ui._CaptureWorker(_FakeCap([]), queue.Queue(maxsize=2), stop)
        worker.start()
        worker.wait(2000)
        self.assertTrue(stop.is_set())


if __name__ == "__main__":
    unittest.main()
