import unittest
from unittest import mock

import numpy as np

from modules import virtual_camera


class _FakeCamera:
    instances = []

    def __init__(self, width, height, fps, fmt):
        self.width, self.height, self.fps, self.fmt = width, height, fps, fmt
        self.device = "OBS Virtual Camera"
        self.frames = []
        self.closed = False
        _FakeCamera.instances.append(self)

    def send(self, frame):
        self.frames.append(frame)

    def close(self):
        self.closed = True


def _fake_module(camera_cls=_FakeCamera):
    module = mock.Mock()
    module.Camera = camera_cls
    module.PixelFormat.BGR = "BGR"
    return module


def _frame(width=64, height=48):
    return np.zeros((height, width, 3), dtype=np.uint8)


class VirtualCameraOutputTest(unittest.TestCase):
    def setUp(self):
        _FakeCamera.instances = []

    def test_opens_at_first_frame_size_and_sends(self):
        with mock.patch.object(virtual_camera, "pyvirtualcam", _fake_module()):
            out = virtual_camera.VirtualCameraOutput(30)
            self.assertTrue(out.send(_frame()))
            self.assertTrue(out.send(_frame()))
        cam = _FakeCamera.instances[0]
        self.assertEqual((cam.width, cam.height, cam.fmt), (64, 48, "BGR"))
        self.assertEqual(len(cam.frames), 2)
        self.assertEqual(out.device, "OBS Virtual Camera")

    def test_reopens_when_frame_size_changes(self):
        with mock.patch.object(virtual_camera, "pyvirtualcam", _fake_module()):
            out = virtual_camera.VirtualCameraOutput(30)
            out.send(_frame(64, 48))
            out.send(_frame(128, 96))
        first, second = _FakeCamera.instances
        self.assertTrue(first.closed)
        self.assertEqual((second.width, second.height), (128, 96))

    def test_missing_package_reports_error(self):
        with mock.patch.object(virtual_camera, "pyvirtualcam", None):
            out = virtual_camera.VirtualCameraOutput(30)
            self.assertFalse(out.send(_frame()))
        self.assertIn("pyvirtualcam", out.error)

    def test_driver_failure_is_not_retried_every_frame(self):
        calls = []

        def failing_camera(**kwargs):
            calls.append(kwargs)
            raise RuntimeError("no virtual camera driver")

        with mock.patch.object(
            virtual_camera, "pyvirtualcam", _fake_module(failing_camera)
        ):
            out = virtual_camera.VirtualCameraOutput(30)
            self.assertFalse(out.send(_frame()))
            self.assertFalse(out.send(_frame()))
        self.assertEqual(len(calls), 1)
        self.assertEqual(out.error, "no virtual camera driver")

    def test_close_releases_camera(self):
        with mock.patch.object(virtual_camera, "pyvirtualcam", _fake_module()):
            out = virtual_camera.VirtualCameraOutput(30)
            out.send(_frame())
            out.close()
        self.assertTrue(_FakeCamera.instances[0].closed)
        self.assertFalse(out.running)


if __name__ == "__main__":
    unittest.main()
