"""Helpers for live selling streams: face library, presets, AI label, GPU check.

Kept free of Qt so it can be tested on its own; modules/ui.py wires it in.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import modules.globals
from modules import appdata

# Saved faces live in the data folder, so updates and reinstalls keep them.
FACES_DIR = os.path.join(appdata.DATA_DIR, "faces")

AI_LABEL_TEXT = "AI Avatar"


# ─── face library ────────────────────────────────────────────────────────


def list_faces(faces_dir: str = FACES_DIR) -> List[str]:
    """Image files in the face library, sorted by name."""
    if not os.path.isdir(faces_dir):
        return []
    names = [
        name for name in os.listdir(faces_dir)
        if name.lower().endswith(modules.globals.IMAGE_EXTENSIONS)
        and os.path.isfile(os.path.join(faces_dir, name))
    ]
    return [os.path.join(faces_dir, name) for name in sorted(names, key=str.lower)]


def add_face(path: str, faces_dir: str = FACES_DIR) -> str:
    """Copy an image into the face library and return the copy's path.

    A file that is already in the library is returned as is. A name that is
    taken by another file gets a numbered suffix.
    """
    os.makedirs(faces_dir, exist_ok=True)
    if os.path.dirname(os.path.abspath(path)) == os.path.abspath(faces_dir):
        return path
    base, ext = os.path.splitext(os.path.basename(path))
    target = os.path.join(faces_dir, base + ext.lower())
    counter = 2
    while os.path.exists(target):
        target = os.path.join(faces_dir, f"{base}-{counter}{ext.lower()}")
        counter += 1
    shutil.copy2(path, target)
    return target


# ─── presets ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Preset:
    name: str
    resolution: Tuple[int, int]
    det_size: int
    enhancer: str  # a choice of the enhancer combo box: None, GFPGAN, ...
    description: str


# Measured on an RTX 3080 Ti with a 30 fps feed through the live pipeline:
# Fast 29.8 fps, Smooth 29.7 fps, Smooth + GPEN-256 21.5 fps,
# + GFPGAN 13.7 fps, + GPEN-512 8.0 fps. HD therefore uses GPEN-256.
PRESETS: Sequence[Preset] = (
    Preset(
        "Fast", (960, 540), 320, "None",
        "960x540, light face detection, no enhancer: the steadiest frame "
        "rate, for weaker GPUs or a busy PC.",
    ),
    Preset(
        "Smooth (recommended)", (1280, 720), 640, "None",
        "1280x720, no enhancer: keeps up with a 30 fps webcam on an RTX "
        "3080 Ti. The best choice for TikTok LIVE.",
    ),
    Preset(
        "HD", (1280, 720), 640, "GPEN-256",
        "1280x720 with the GPEN-256 enhancer: a sharper face at about "
        "20 fps on an RTX 3080 Ti, a little less fluid. GFPGAN and "
        "GPEN-512 are sharper still but too slow for live (8-14 fps).",
    ),
)


def find_preset(name: str) -> Optional[Preset]:
    return next((p for p in PRESETS if p.name == name), None)


# ─── AI label ────────────────────────────────────────────────────────────


def draw_ai_label(frame: np.ndarray, text: str = AI_LABEL_TEXT) -> np.ndarray:
    """Return a copy of a BGR frame with a small label in the top-left corner.

    TikTok asks for realistic AI content to be disclosed; the label keeps
    that visible on the stream itself. The top-left corner stays clear of
    TikTok LIVE's comment and product areas at the bottom.
    """
    out = frame.copy()
    height, width = out.shape[:2]
    scale = max(0.4, min(width, height) / 900.0)
    thickness = max(1, round(scale * 2))
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    pad = max(4, round(8 * scale))
    x0, y0 = pad, pad
    x1, y1 = x0 + tw + 2 * pad, y0 + th + baseline + 2 * pad
    x1, y1 = min(x1, width), min(y1, height)
    roi = out[y0:y1, x0:x1]
    if roi.size:
        # Darken the box behind the text so it reads on any background.
        out[y0:y1, x0:x1] = (roi * 0.45).astype(np.uint8)
    cv2.putText(
        out, text, (x0 + pad, y0 + pad + th), cv2.FONT_HERSHEY_SIMPLEX,
        scale, (255, 255, 255), thickness, cv2.LINE_AA,
    )
    return out


# ─── GPU check ───────────────────────────────────────────────────────────


def gpu_problem() -> Optional[str]:
    """"no-cuda-device" if CUDA was asked for but no GPU answers, else None.

    onnxruntime-gpu lists the CUDA provider even without a usable driver, so
    ask PyTorch, whose wheel carries the same CUDA runtime, whether a device
    really answers.
    """
    if "CUDAExecutionProvider" not in modules.globals.execution_providers:
        return None  # started for CPU, DirectML, CoreML...: nothing to check
    try:
        import torch  # noqa: WPS433 - heavy, only needed here
    except Exception:
        return None  # cannot tell without torch; let onnxruntime decide
    try:
        if torch.cuda.is_available():
            return None
    except Exception:
        pass
    return "no-cuda-device"
