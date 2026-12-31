"""Face swap models besides inswapper: HyperSwap and Ghost (FaceFusion's ONNX
exports), behind the small part of insightface's INSwapper interface that
face_swapper.py uses.

The models are downloaded on first use into the app data folder. Benchmarks
on an RTX 3080 Ti (ms per face, source likeness as ArcFace cosine; inswapper
scores high partly because it was trained against the same ArcFace):

    inswapper_128_fp16  10 ms  0.88   128 px, soft
    hyperswap_1b_256    10 ms  0.78   256 px, sharp skin, teeth, glasses
    hyperswap_1c_256    10 ms  0.78   256 px
    ghost_2_256         17 ms  0.79   256 px, Apache-2.0 licence
"""

from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from modules import appdata
from modules.paths import MODELS_DIR

INSWAPPER = "inswapper"

# Five-point alignment templates (FaceFusion's face_helper), unit square.
ARCFACE_128 = np.array([
    [0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
    [0.38710391, 0.72160547], [0.61507734, 0.72034453],
], dtype=np.float32)
ARCFACE_112_V1 = np.array([
    [0.35473214, 0.45658929], [0.64526786, 0.45658929], [0.50000000, 0.61154464],
    [0.37913393, 0.77687500], [0.62086607, 0.77687500],
], dtype=np.float32)

_ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/"
_HF = "https://huggingface.co/facefusion/"


@dataclass(frozen=True)
class ModelFile:
    name: str
    release: str  # facefusion-assets release, e.g. "models-3.3.0"
    size: int
    sha256: str

    def urls(self) -> Tuple[str, ...]:
        return (
            f"{_ASSETS}{self.release}/{self.name}",
            f"{_HF}{self.release}/resolve/main/{self.name}",
            f"https://hf-mirror.com/facefusion/{self.release}/resolve/main/{self.name}",
        )


@dataclass(frozen=True)
class SwapModel:
    key: str
    label: str  # English UI text; translated through locales
    kind: str  # "hyperswap" or "ghost"
    template: np.ndarray
    size: int
    files: Tuple[ModelFile, ...]  # swap model first, then the embedding converter
    licence: str


_CROSSFACE_GHOST = ModelFile(
    "crossface_ghost.onnx", "models-3.4.0", 22083800,
    "9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957",
)

MODELS: Dict[str, SwapModel] = {
    m.key: m for m in (
        SwapModel(
            "hyperswap_1b_256", "HyperSwap 1B (sharp, 256px)", "hyperswap", ARCFACE_128, 256,
            (ModelFile("hyperswap_1b_256.onnx", "models-3.3.0", 402742682,
                       "5124031789c42f71b9558fb71954ef7aedb6da7ed9fac79293e23c61a792a73e"),),
            "ResearchRAIL (research / non-commercial)",
        ),
        SwapModel(
            "hyperswap_1c_256", "HyperSwap 1C (sharp, 256px)", "hyperswap", ARCFACE_128, 256,
            (ModelFile("hyperswap_1c_256.onnx", "models-3.3.0", 402742682,
                       "5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5"),),
            "ResearchRAIL (research / non-commercial)",
        ),
        SwapModel(
            "ghost_2_256", "Ghost 2 (256px, Apache-2.0)", "ghost", ARCFACE_112_V1, 256,
            (ModelFile("ghost_2_256.onnx", "models-3.0.0", 738727769,
                       "27ae9d0b174b22c0426393e8239ca8d75e6ff47ec5dc596b002b182832a9454e"),
             _CROSSFACE_GHOST),
            "Apache-2.0",
        ),
    )
}

# UI order; inswapper is the bundled default.
CHOICES: Tuple[Tuple[str, str], ...] = (
    (INSWAPPER, "InSwapper 128 (default)"),
) + tuple((m.key, m.label) for m in MODELS.values())


def model_dir() -> str:
    return os.path.join(appdata.DATA_DIR, "models")


def file_path(f: ModelFile) -> str:
    """Where the file is: the app's models folder if shipped there, else the
    app data folder (writable even when the app folder is not)."""
    bundled = os.path.join(MODELS_DIR, f.name)
    if os.path.isfile(bundled) and os.path.getsize(bundled) == f.size:
        return bundled
    return os.path.join(model_dir(), f.name)


def _complete(f: ModelFile) -> bool:
    path = file_path(f)
    return os.path.isfile(path) and os.path.getsize(path) == f.size


def is_downloaded(key: str) -> bool:
    if key == INSWAPPER:
        return True
    model = MODELS.get(key)
    return model is not None and all(_complete(f) for f in model.files)


def download_size(key: str) -> int:
    model = MODELS.get(key)
    if model is None:
        return 0
    return sum(f.size for f in model.files if not _complete(f))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_DOWNLOAD_LOCK = threading.Lock()


def download(key: str, progress: Optional[Callable[[int, int], None]] = None) -> None:
    """Fetch the model's missing files, checking size and SHA-256.

    progress(done, total) counts bytes across all missing files. Raises
    components.InstallError with a Chinese message on failure.
    """
    from modules import components

    model = MODELS[key]
    with _DOWNLOAD_LOCK:
        missing = [f for f in model.files if not _complete(f)]
        total = sum(f.size for f in missing)
        base = 0
        os.makedirs(model_dir(), exist_ok=True)
        for f in missing:
            dest = os.path.join(model_dir(), f.name)
            part = dest + ".part"

            def step(done: int, _total: int, base: int = base) -> None:
                if progress:
                    progress(base + done, total)

            try:
                components.download(f.urls(), part, step)
                if os.path.getsize(part) != f.size or _sha256(part) != f.sha256:
                    raise components.InstallError("下载的模型文件不完整或已损坏，请重试。")
                os.replace(part, dest)
            finally:
                if os.path.exists(part):
                    try:
                        os.remove(part)
                    except OSError:
                        pass
            base += f.size


def _cuda_providers(providers):
    out = []
    for p in providers:
        name = p[0] if isinstance(p, tuple) else p
        if name in ("CoreMLExecutionProvider", "TensorrtExecutionProvider"):
            continue  # untested with these models; CUDA/CPU cover Windows
        out.append(p)
    return out or ["CPUExecutionProvider"]


class OnnxSwapper:
    """HyperSwap / Ghost with the INSwapper calls face_swapper.py relies on:
    ``input_size``, ``get(img, target, source, paste_back=False)``, plus
    ``align`` and ``swap_aligned`` for the async live path."""

    def __init__(self, key: str, providers) -> None:
        import onnxruntime as ort

        self.model = MODELS[key]
        self.key = key
        size = self.model.size
        self.input_size = (size, size)
        providers = _cuda_providers(providers)
        self.session = ort.InferenceSession(file_path(self.model.files[0]), providers=providers)
        self._inputs = {i.name: i for i in self.session.get_inputs()}
        self._fp16 = {n: "float16" in i.type for n, i in self._inputs.items()}
        self._converter = None
        if self.model.kind == "ghost":
            self._converter = ort.InferenceSession(file_path(self.model.files[1]), providers=providers)
        self._template = self.model.template * size
        self._latent_cache: Tuple[int, Optional[np.ndarray]] = (0, None)

    # -- source -----------------------------------------------------------

    def latent(self, source_face) -> np.ndarray:
        """The model's identity input for source_face, cached per face object."""
        cached_id, cached = self._latent_cache
        if cached is not None and cached_id == id(source_face):
            return cached
        if self.model.kind == "hyperswap":
            latent = np.asarray(source_face.normed_embedding, dtype=np.float32).reshape(1, -1)
        else:
            raw = np.asarray(source_face.embedding, dtype=np.float32).reshape(-1, 512)
            latent = self._converter.run(None, {"input": raw})[0].reshape(1, -1).astype(np.float32)
        self._latent_cache = (id(source_face), latent)
        return latent

    # -- target -----------------------------------------------------------

    def align(self, img: np.ndarray, kps) -> Tuple[np.ndarray, np.ndarray]:
        kps = np.asarray(kps, dtype=np.float32)
        M = cv2.estimateAffinePartial2D(
            kps, self._template, method=cv2.RANSAC, ransacReprojThreshold=100
        )[0]
        aimg = cv2.warpAffine(img, M, self.input_size, borderMode=cv2.BORDER_REPLICATE,
                              flags=cv2.INTER_AREA)
        return aimg, M

    def swap_aligned(self, source_face, aimg: np.ndarray) -> np.ndarray:
        """BGR uint8 swapped crop for an aligned BGR crop."""
        x = cv2.dnn.blobFromImage(aimg, 1.0 / 127.5, self.input_size, (127.5,) * 3, swapRB=True)
        feed = {"source": self.latent(source_face), "target": x}
        for name, half in self._fp16.items():
            if half:
                feed[name] = feed[name].astype(np.float16)
        out = self.session.run(None, feed)[0][0].astype(np.float32)
        out = (out.transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1) * 255
        return np.ascontiguousarray(out[:, :, ::-1].astype(np.uint8))

    def get(self, img, target_face, source_face, paste_back: bool = False):
        if paste_back:
            raise NotImplementedError("face_swapper.py pastes back itself")
        aimg, M = self.align(img, target_face.kps)
        return self.swap_aligned(source_face, aimg), M
