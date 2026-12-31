"""Tests for the HyperSwap/Ghost support with tiny stand-in ONNX models."""
import hashlib
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402
from insightface.app.common import Face  # noqa: E402

import modules.globals  # noqa: E402
import modules.processors.frame.face_swapper as face_swapper  # noqa: E402
from modules import components, swap_models  # noqa: E402

KPS = np.float32([[130, 110], [190, 110], [160, 140], [135, 170], [185, 170]])


def _identity_swapper(path, size, half=False, input_order=("source", "target")):
    """output = target, mask = ones; ``source`` is accepted and ignored."""
    elem = TensorProto.FLOAT16 if half else TensorProto.FLOAT
    inputs = {
        "source": helper.make_tensor_value_info("source", elem, [1, 512]),
        "target": helper.make_tensor_value_info("target", elem, [1, 3, size, size]),
    }
    nodes = [
        helper.make_node("Identity", ["target"], ["output"]),
        helper.make_node("ReduceMean", ["source"], ["s"], keepdims=1),
        helper.make_node("Mul", ["s", "zero"], ["z"]),
        helper.make_node("Add", ["z", "one"], ["m1"]),
        helper.make_node("Expand", ["m1", "mshape"], ["mask"]),
    ]
    zero = helper.make_tensor("zero", elem, [], [0.0])
    one = helper.make_tensor("one", elem, [], [1.0])
    mshape = helper.make_tensor("mshape", TensorProto.INT64, [4], [1, 1, size, size])
    graph = helper.make_graph(
        nodes, "fake", [inputs[n] for n in input_order],
        [helper.make_tensor_value_info("output", elem, [1, 3, size, size]),
         helper.make_tensor_value_info("mask", elem, [1, 1, size, size])],
        initializer=[zero, one, mshape],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def _scale_converter(path, factor=2.0):
    """embedding converter: output = input * factor."""
    graph = helper.make_graph(
        [helper.make_node("Mul", ["input", "k"], ["output"])], "conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 512])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 512])],
        initializer=[helper.make_tensor("k", TensorProto.FLOAT, [], [factor])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def _face(kps=KPS):
    embedding = np.zeros(512, dtype=np.float32)
    embedding[0] = 3.0
    face = Face(kps=kps, embedding=embedding)
    return face


def _gradient_frame():
    y, x = np.mgrid[0:320, 0:320]
    frame = np.stack([x % 256, y % 256, (x + y) % 256], axis=2)
    return frame.astype(np.uint8)


class _TempModels(unittest.TestCase):
    """Points swap_models' folders at a temp dir and registers fake models."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(swap_models.appdata, "DATA_DIR", self.tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        bundled = os.path.join(self.tmp.name, "bundled")
        os.makedirs(bundled)
        patcher = patch.object(swap_models, "MODELS_DIR", bundled)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.makedirs(swap_models.model_dir())

    def register(self, key, kind="hyperswap", half=False, template=swap_models.ARCFACE_128):
        swap_file = os.path.join(swap_models.model_dir(), key + ".onnx")
        _identity_swapper(swap_file, 256, half=half,
                          input_order=("source", "target") if kind == "hyperswap" else ("target", "source"))
        files = [swap_file]
        if kind == "ghost":
            conv = os.path.join(swap_models.model_dir(), key + "_conv.onnx")
            _scale_converter(conv)
            files.append(conv)
        model_files = tuple(
            swap_models.ModelFile(os.path.basename(f), "r", os.path.getsize(f),
                                  hashlib.sha256(open(f, "rb").read()).hexdigest())
            for f in files
        )
        model = swap_models.SwapModel(key, key, kind, template, 256, model_files, "test")
        patcher = patch.dict(swap_models.MODELS, {key: model})
        patcher.start()
        self.addCleanup(patcher.stop)
        return model


class OnnxSwapperTest(_TempModels):
    def test_identity_model_returns_aligned_crop(self):
        self.register("fake_hs")
        swapper = swap_models.OnnxSwapper("fake_hs", ["CPUExecutionProvider"])
        frame = _gradient_frame()
        crop, M = swapper.get(frame, _face(), _face())
        self.assertEqual(crop.shape, (256, 256, 3))
        self.assertEqual(crop.dtype, np.uint8)
        aimg, M2 = swapper.align(frame, KPS)
        np.testing.assert_allclose(M, M2)
        # Identity model: output equals the aligned input within rounding.
        self.assertLessEqual(int(np.abs(crop.astype(int) - aimg.astype(int)).max()), 1)

    def test_eyes_land_on_template(self):
        self.register("fake_hs")
        swapper = swap_models.OnnxSwapper("fake_hs", ["CPUExecutionProvider"])
        _aimg, M = swapper.align(_gradient_frame(), KPS)
        left_eye = M @ np.array([KPS[0][0], KPS[0][1], 1.0])
        np.testing.assert_allclose(left_eye, swap_models.ARCFACE_128[0] * 256, atol=3)

    def test_fp16_model(self):
        self.register("fake_half", half=True)
        swapper = swap_models.OnnxSwapper("fake_half", ["CPUExecutionProvider"])
        crop, _M = swapper.get(_gradient_frame(), _face(), _face())
        self.assertEqual(crop.shape, (256, 256, 3))

    def test_hyperswap_uses_normed_embedding(self):
        self.register("fake_hs")
        swapper = swap_models.OnnxSwapper("fake_hs", ["CPUExecutionProvider"])
        latent = swapper.latent(_face())
        self.assertAlmostEqual(float(np.linalg.norm(latent)), 1.0, places=5)

    def test_ghost_converts_raw_embedding_and_caches(self):
        self.register("fake_ghost", kind="ghost", template=swap_models.ARCFACE_112_V1)
        swapper = swap_models.OnnxSwapper("fake_ghost", ["CPUExecutionProvider"])
        source = _face()
        latent = swapper.latent(source)
        self.assertAlmostEqual(float(latent[0, 0]), 6.0, places=5)  # 3.0 * 2
        self.assertIs(swapper.latent(source), latent)
        crop, _M = swapper.get(_gradient_frame(), _face(), source)
        self.assertEqual(crop.shape, (256, 256, 3))

    def test_paste_back_is_refused(self):
        self.register("fake_hs")
        swapper = swap_models.OnnxSwapper("fake_hs", ["CPUExecutionProvider"])
        with self.assertRaises(NotImplementedError):
            swapper.get(_gradient_frame(), _face(), _face(), paste_back=True)


class DownloadTest(_TempModels):
    def setUp(self):
        super().setUp()
        self.payload = b"model-bytes" * 100
        self.file = swap_models.ModelFile(
            "dl.onnx", "models-x", len(self.payload), hashlib.sha256(self.payload).hexdigest()
        )
        model = swap_models.SwapModel("dl", "dl", "hyperswap", swap_models.ARCFACE_128, 256,
                                      (self.file,), "test")
        patcher = patch.dict(swap_models.MODELS, {"dl": model})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _fake_download(self, data):
        def download(urls, dest, progress=None):
            self.urls = list(urls)
            with open(dest, "wb") as handle:
                handle.write(data)
            if progress:
                progress(len(data), len(data))
            return dest
        return download

    def test_download_verifies_and_installs(self):
        seen = []
        self.assertFalse(swap_models.is_downloaded("dl"))
        self.assertEqual(swap_models.download_size("dl"), len(self.payload))
        with patch.object(components, "download", self._fake_download(self.payload)):
            swap_models.download("dl", lambda d, t: seen.append((d, t)))
        self.assertTrue(swap_models.is_downloaded("dl"))
        self.assertEqual(swap_models.download_size("dl"), 0)
        self.assertEqual(seen[-1], (len(self.payload), len(self.payload)))
        self.assertIn("facefusion-assets/releases/download/models-x/dl.onnx", self.urls[0])
        self.assertFalse(os.path.exists(os.path.join(swap_models.model_dir(), "dl.onnx.part")))

    def test_corrupt_download_is_rejected(self):
        bad = b"x" * len(self.payload)
        with patch.object(components, "download", self._fake_download(bad)):
            with self.assertRaises(components.InstallError):
                swap_models.download("dl")
        self.assertFalse(swap_models.is_downloaded("dl"))
        self.assertEqual(os.listdir(swap_models.model_dir()), [])

    def test_bundled_copy_is_used(self):
        with open(os.path.join(swap_models.MODELS_DIR, "dl.onnx"), "wb") as handle:
            handle.write(self.payload)
        self.assertTrue(swap_models.is_downloaded("dl"))
        self.assertTrue(swap_models.file_path(self.file).startswith(swap_models.MODELS_DIR))

    def test_inswapper_needs_no_download(self):
        self.assertTrue(swap_models.is_downloaded(swap_models.INSWAPPER))

    def test_registry(self):
        keys = [k for k, _ in swap_models.CHOICES]
        self.assertEqual(keys[0], swap_models.INSWAPPER)
        for key in ("hyperswap_1b_256", "hyperswap_1c_256", "ghost_2_256"):
            self.assertIn(key, keys)
            urls = swap_models.MODELS[key].files[0].urls()
            self.assertTrue(all(u.endswith(key + ".onnx") for u in urls))


class FaceSwapperIntegrationTest(_TempModels):
    def setUp(self):
        super().setUp()
        self.old_model = modules.globals.swap_model
        self.old_providers = modules.globals.execution_providers
        modules.globals.execution_providers = ["CPUExecutionProvider"]
        self.addCleanup(self._restore)
        face_swapper.reset_face_swapper()

    def _restore(self):
        modules.globals.swap_model = self.old_model
        modules.globals.execution_providers = self.old_providers
        face_swapper.reset_face_swapper()

    def test_selected_model_is_loaded_and_used(self):
        self.register("fake_hs")
        modules.globals.swap_model = "fake_hs"
        swapper = face_swapper.get_face_swapper()
        self.assertIsInstance(swapper, swap_models.OnnxSwapper)
        frame = _gradient_frame()
        out = face_swapper.swap_face(_face(), _face(), frame.copy())
        self.assertEqual(out.shape, frame.shape)
        # Identity model: pasting the crop back changes the frame very little.
        self.assertLess(float(np.abs(out.astype(int) - frame.astype(int)).mean()), 3.0)

    def test_missing_model_falls_back_to_inswapper(self):
        self.register("fake_hs")
        os.remove(os.path.join(swap_models.model_dir(), "fake_hs.onnx"))
        modules.globals.swap_model = "fake_hs"
        with patch.object(face_swapper, "update_status"):
            self.assertIsNone(face_swapper._load_alternative_swapper())

    def test_async_aligned_path(self):
        self.register("fake_hs")
        swapper = swap_models.OnnxSwapper("fake_hs", ["CPUExecutionProvider"])
        aimg, _M = swapper.align(_gradient_frame(), KPS)
        crop = face_swapper._swap_aligned_face(swapper, _face(), aimg)
        self.assertEqual(crop.shape, (256, 256, 3))

    def test_async_drops_result_from_replaced_model(self):
        self.register("fake_hs")
        modules.globals.swap_model = "fake_hs"
        first = face_swapper.get_face_swapper()
        live = face_swapper.AsyncLiveSwapper()
        self.addCleanup(live.close)
        source = _face()
        frame = _gradient_frame()
        crop = np.zeros((256, 256, 3), np.uint8)
        with live._lock:
            live._result = (source, crop, first)
        face_swapper.reset_face_swapper()
        second = face_swapper.get_face_swapper()
        self.assertIsNot(first, second)
        with patch.object(face_swapper, "paste_swapped_face") as paste:
            live.swap(source, _face(), frame)
        paste.assert_not_called()


if __name__ == "__main__":
    unittest.main()
