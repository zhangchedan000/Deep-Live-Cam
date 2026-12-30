import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import modules.globals
from modules import live_assist


class FaceLibraryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lib = os.path.join(self.tmp.name, "faces")
        self.src = os.path.join(self.tmp.name, "Anna.JPG")
        with open(self.src, "wb") as f:
            f.write(b"img")

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_library_lists_nothing(self):
        self.assertEqual(live_assist.list_faces(self.lib), [])

    def test_add_copies_and_lists_images_only(self):
        saved = live_assist.add_face(self.src, self.lib)
        self.assertEqual(os.path.basename(saved), "Anna.jpg")
        with open(os.path.join(self.lib, "notes.txt"), "w") as f:
            f.write("x")
        self.assertEqual(live_assist.list_faces(self.lib), [saved])

    def test_name_clash_gets_a_suffix(self):
        first = live_assist.add_face(self.src, self.lib)
        second = live_assist.add_face(self.src, self.lib)
        self.assertNotEqual(first, second)
        self.assertEqual(os.path.basename(second), "Anna-2.jpg")

    def test_adding_a_library_file_does_not_copy_it(self):
        saved = live_assist.add_face(self.src, self.lib)
        self.assertEqual(live_assist.add_face(saved, self.lib), saved)
        self.assertEqual(len(live_assist.list_faces(self.lib)), 1)


class PresetTest(unittest.TestCase):
    def test_presets_use_values_the_ui_offers(self):
        resolutions = {(640, 480), (960, 540), (1280, 720), (1920, 1080)}
        for preset in live_assist.PRESETS:
            self.assertIn(preset.resolution, resolutions)
            self.assertIn(preset.det_size, (160, 320, 640))
            self.assertIn(preset.enhancer, ("None", "GFPGAN", "GPEN-512", "GPEN-256"))
        self.assertIsNotNone(live_assist.find_preset("Smooth (recommended)"))
        self.assertIsNone(live_assist.find_preset("nope"))


class AiLabelTest(unittest.TestCase):
    def test_label_draws_in_corner_and_keeps_input(self):
        frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
        out = live_assist.draw_ai_label(frame)
        self.assertEqual(out.shape, frame.shape)
        self.assertTrue((frame == 200).all(), "input frame must not change")
        self.assertFalse((out[:60, :250] == 200).all(), "label missing")
        self.assertTrue((out[400:, 600:] == 200).all(), "label spilled")

    def test_tiny_frame_does_not_crash(self):
        out = live_assist.draw_ai_label(np.zeros((20, 30, 3), dtype=np.uint8))
        self.assertEqual(out.shape, (20, 30, 3))


class GpuCheckTest(unittest.TestCase):
    def setUp(self):
        self._providers = modules.globals.execution_providers

    def tearDown(self):
        modules.globals.execution_providers = self._providers

    def _torch(self, available):
        return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: available))

    def test_not_checked_without_cuda(self):
        modules.globals.execution_providers = ["CPUExecutionProvider"]
        self.assertIsNone(live_assist.gpu_problem())

    def test_reports_missing_device(self):
        modules.globals.execution_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        with mock.patch.dict(sys.modules, {"torch": self._torch(False)}):
            self.assertEqual(live_assist.gpu_problem(), "no-cuda-device")

    def test_ok_with_device(self):
        modules.globals.execution_providers = ["CUDAExecutionProvider"]
        with mock.patch.dict(sys.modules, {"torch": self._torch(True)}):
            self.assertIsNone(live_assist.gpu_problem())


if __name__ == "__main__":
    unittest.main()
