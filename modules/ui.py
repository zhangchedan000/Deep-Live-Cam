"""PySide6 UI for Deep-Live-Cam.

Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
        Returned object has .mainloop() that core.py calls.
    update_status(text)
        Thread-safe; routed through Qt signal when called off-UI.
    check_and_ignore_nsfw(target, destroy=None) -> bool
"""

from __future__ import annotations

import os
import platform
import queue
import sys
import tempfile
import threading
import time
import webbrowser
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QByteArray,
    QObject,
    QThread,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from live_translator import safe_json
from modules import app_settings, appdata, live_assist
from modules.capturer import get_video_frame, get_video_frame_total
from modules.face_analyser import (
    add_blank_map,
    detect_many_faces_fast,
    detect_one_face_fast,
    ensure_landmarks,
    get_source_face,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    has_valid_map,
    masking_needs_landmarks,
    reset_face_analyser,
    simplify_maps,
)
from modules.gettext import LanguageManager
from modules.gpu_processing import gpu_cvt_color, gpu_flip, gpu_resize
from modules.live_face_tracker import LiveFaceTracker
from modules.processors.frame.core import get_frame_processors_modules
from modules.utilities import (
    has_image_extension,
    is_image,
    is_video,
)
from modules import imread_unicode
from modules.video_capture import CameraIndex, VideoCapturer, get_windows_cameras

import json


# ─── constants ────────────────────────────────────────────────────────────

ROOT_HEIGHT = 810
ROOT_WIDTH = 500
FACE_LOST_LABELS = (("freeze", "冻结画面（推荐）"), ("cover", "遮挡画面"), ("off", "显示原画面"))
LIVE_WIDTH = 1360
LIVE_HEIGHT = 900

PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

POPUP_WIDTH = 750
POPUP_HEIGHT = 810
POPUP_SCROLL_WIDTH = 720
POPUP_SCROLL_HEIGHT = 700

POPUP_LIVE_WIDTH = 900
POPUP_LIVE_HEIGHT = 820
POPUP_LIVE_SCROLL_WIDTH = 870
POPUP_LIVE_SCROLL_HEIGHT = 700

MAPPER_PREVIEW_SIZE = 100
THUMBNAIL_SIZE = (640, 640)
SOURCE_PREVIEW_HEIGHT = 220  # the source face on the live page, left of the picture
SOURCE_PANEL_WIDTH = 260
# Share of the live column the picture gets: small before face swap starts
# (the subtitles get the room), big once it runs.
PREVIEW_SHARE_IDLE = 0.4
PREVIEW_SHARE_LIVE = 0.62


# ─── Simple view ─────────────────────────────────────────────────────────


def _checkbox_qss() -> str:
    """Tick boxes that read at a glance on the dark theme: blue with a white
    tick when on (Qt's default "on" was a faint grey box)."""
    from live_translator import theme

    check = theme._draw_icon("check_big", theme._check, 16)
    return f"""
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator, QCheckBox::indicator:unchecked {{
    width: 16px; height: 16px; border-radius: 4px; border: 2px solid #a9c0ff; background: #1b2030;
}}
QCheckBox::indicator:unchecked:hover {{ background: #2f4a8a; }}
QCheckBox::indicator:checked {{
    width: 16px; height: 16px; border-radius: 4px; border: 2px solid #5b8cff; background: #5b8cff;
    image: url("{check}");
}}
QCheckBox::indicator:checked:hover {{ background: #7aa2ff; border-color: #7aa2ff; }}
QCheckBox:checked {{ color: #ffffff; font-weight: 600; }}
"""


QSS = """
QWidget {
    color: #e8eaf1;
    font-family: "Segoe UI", "Noto Sans", Arial, sans-serif;
    font-size: 12px;
}
QMainWindow, QDialog, QWidget#simple, QWidget#mapper, QScrollArea, QStatusBar, QWidget#preview {
    background-color: #12141a;
}
QGroupBox {
    border: 1px solid #313647;
    border-radius: 6px;
    margin-top: 9px;
    padding-top: 4px;
    color: #5b8cff;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 5px;
    color: #7aa2ff;
}
QPushButton, QComboBox, QComboBox QAbstractItemView, QToolTip {
    background-color: #242836;
    selection-background-color: #2f4a8a;
    border: 1px solid #313647;
    border-radius: 4px;
    padding: 4px 8px;
}
QPushButton, QComboBox { min-height: 20px; }
QPushButton:hover, QComboBox:hover { border-color: #5a5a7a; background-color: #2b3040; }
QPushButton:focus, QComboBox:focus, QSlider:focus { border: 1px solid #5b8cff; }
QPushButton:pressed { background-color: #2f4a8a; }
QPushButton#primary { background-color: #4caf50; color: #101b11; font-weight: bold; }
QPushButton#primary:hover { background-color: #66c66a; }
QPushButton#primary:pressed { background-color: #409a44; }
QPushButton#exit { background: transparent; border: none; color: #b9c0d3; padding: 0 6px; }
QPushButton#exit:hover { color: #ffaaa5; background: #392735; }
QPushButton#icon { font-size: 17px; padding: 0; }
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled {
    color: #8f97aa;
    background: #2b3040;
}
QCheckBox { spacing: 7px; color: #eef2ff; }
QCheckBox::indicator { width: 16px; height: 16px; }
QCheckBox::indicator:unchecked {
    width: 14px; height: 14px;
    background: #1b2030;
    border: 1px solid #a9c0ff;
    border-radius: 2px;
}
QCheckBox::indicator:unchecked:hover { background: #2f4a8a; }
QSlider:horizontal { min-height: 18px; border: 1px solid transparent; }
QSlider::groove:horizontal { height: 4px; background: #313647; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #5b8cff;
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSlider::sub-page:horizontal { background: #5b8cff; border-radius: 2px; }
QLabel#imageDrop, QLabel#mappedFace {
    background: #242836;
    border: 1px solid #313647;
    border-radius: 8px;
    color: #b9c0d3;
    padding: 0;
}
QLabel#value { color: #a9c0ff; }
QLabel#linkLabel { color: #5b8cff; }
QStatusBar { border-top: 1px solid #313647; }
QStatusBar::item, QScrollArea { border: none; }
QScrollBar:vertical { background: #12141a; width: 8px; }
QScrollBar::handle:vertical { background: #50506d; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QWidget#translatorHost { background-color: #12141a; }
QTabWidget::pane { border: none; }
QTabBar { background: #12141a; qproperty-drawBase: 0; }
QTabBar::tab {
    background: transparent;
    color: #8f97aa;
    padding: 9px 18px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 13px;
}
QTabBar::tab:hover { color: #e8eaf1; }
QTabBar::tab:selected { color: #e8eaf1; border-bottom: 2px solid #5b8cff; font-weight: 600; }
QSpinBox, QLineEdit {
    background-color: #242836;
    border: 1px solid #313647;
    border-radius: 4px;
    padding: 3px 6px;
}
QProgressBar { background-color: #242836; border: none; border-radius: 3px; }
QProgressBar::chunk { background-color: #5b8cff; border-radius: 3px; }
"""


# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional["MainWindow"] = None
_PREVIEW: Optional["PreviewWindow"] = None
_WEBCAM_PREVIEW: Optional["WebcamPreviewWindow"] = None
# How long to wait quietly for a live-preview worker to notice the stop flag
# before saying so. Shutdown then keeps waiting: it has to finish.
WORKER_SHUTDOWN_GRACE_MS = 30000
# How long the face may go undetected before the live preview drops the last
# async swap result. A short detector miss keeps it, so the swap resumes at
# once instead of showing the real face for a whole inference.
ASYNC_SWAP_FACE_LOSS_GRACE_S = 0.5
_MAPPER: Optional["MapperDialog"] = None
_LIVE_MAPPER: Optional["LiveMapperDialog"] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None


def _(text: str) -> str:
    """Translate via LanguageManager; falls back to identity."""
    if _LANG is None:
        return text
    return _LANG._(text)


# Preserve original cwd state for file dialogs.
_RECENT_SOURCE_DIR: Optional[str] = None
_RECENT_TARGET_DIR: Optional[str] = None
_RECENT_OUTPUT_DIR: Optional[str] = None

# QFileDialog filter strings, built from the canonical extension sets in
# globals so every dialog stays in sync (no hand-copied lists to drift).
_IMAGE_FILE_FILTER = "Images (" + " ".join(
    f"*{ext}" for ext in modules.globals.IMAGE_EXTENSIONS
) + ")"
_MEDIA_FILE_FILTER = "Media (" + " ".join(
    f"*{ext}" for ext in (*modules.globals.IMAGE_EXTENSIONS, *modules.globals.VIDEO_EXTENSIONS)
) + ")"
_VIDEO_FILE_FILTER = "Videos (" + " ".join(
    f"*{ext}" for ext in modules.globals.VIDEO_EXTENSIONS
) + ")"


# ─── image utilities ─────────────────────────────────────────────────────


def fit_image_to_size(image, width: int, height: int):
    """BGR ndarray → BGR ndarray scaled to fit within (width, height)."""
    if width is None and height is None or width <= 0 or height <= 0:
        return image
    h, w = image.shape[:2]
    ratio_w = width / w
    ratio_h = height / h
    ratio = min(ratio_w, ratio_h)
    new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
    return gpu_resize(image, dsize=new_size)


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    """Zero-copy BGR ndarray → QPixmap."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _pil_to_qpixmap(image: Image.Image) -> QPixmap:
    """PIL.Image → QPixmap."""
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def render_image_preview(image_path: str, size: Tuple[int, int]) -> QPixmap:
    image = Image.open(image_path)
    if size:
        image = ImageOps.contain(ImageOps.exif_transpose(image), size, Image.LANCZOS)
    return _pil_to_qpixmap(image)


def render_video_preview(
    video_path: str, size: Tuple[int, int], frame_number: int = 0
) -> Optional[QPixmap]:
    capture = cv2.VideoCapture(video_path)
    try:
        if frame_number:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        has_frame, frame = capture.read()
        if not has_frame:
            return None
        image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.contain(image, size, Image.LANCZOS)
        return _pil_to_qpixmap(image)
    finally:
        capture.release()


def _live_running() -> bool:
    return _WEBCAM_PREVIEW is not None and not _WEBCAM_PREVIEW.finished


# ─── persistence ─────────────────────────────────────────────────────────


def save_switch_states():
    state = {
        "keep_fps": modules.globals.keep_fps,
        "keep_audio": modules.globals.keep_audio,
        "keep_frames": modules.globals.keep_frames,
        "many_faces": modules.globals.many_faces,
        "map_faces": modules.globals.map_faces,
        "poisson_blend": modules.globals.poisson_blend,
        "swap_model": modules.globals.swap_model,
        "face_lost_mode": modules.globals.face_lost_mode,
        "color_correction": modules.globals.color_correction,
        "nsfw_filter": modules.globals.nsfw_filter,
        "live_mirror": modules.globals.live_mirror,
        "live_resizable": modules.globals.live_resizable,
        "fp_ui": modules.globals.fp_ui,
        "show_fps": modules.globals.show_fps,
        "live_async_swap": modules.globals.live_async_swap,
        "mouth_mask": modules.globals.mouth_mask,
        "show_mouth_mask_box": modules.globals.show_mouth_mask_box,
        "mouth_mask_size": modules.globals.mouth_mask_size,
        "forehead_height": modules.globals.forehead_height,
        "capture_resolution": list(modules.globals.capture_resolution),
        "det_size": modules.globals.det_size,
        "virtual_camera": modules.globals.virtual_camera,
        "ai_label": modules.globals.ai_label,
        "source_path": modules.globals.source_path,
    }
    try:
        safe_json.write(appdata.path("switch_states.json"), state)
    except OSError:
        pass


def load_switch_states():
    try:
        state = safe_json.read(appdata.path("switch_states.json"))
        if not isinstance(state, dict):
            return
        modules.globals.keep_fps = state.get("keep_fps", True)
        modules.globals.keep_audio = state.get("keep_audio", True)
        modules.globals.keep_frames = state.get("keep_frames", False)
        modules.globals.many_faces = state.get("many_faces", False)
        modules.globals.map_faces = state.get("map_faces", False)
        modules.globals.poisson_blend = state.get("poisson_blend", False)
        from modules import swap_models
        swap_model = state.get("swap_model", swap_models.INSWAPPER)
        valid = {key for key, _label in swap_models.CHOICES}
        modules.globals.swap_model = swap_model if swap_model in valid else swap_models.INSWAPPER
        from modules import face_guard
        mode = state.get("face_lost_mode", face_guard.DEFAULT_MODE)
        modules.globals.face_lost_mode = mode if mode in face_guard.MODES else face_guard.DEFAULT_MODE
        modules.globals.color_correction = state.get("color_correction", False)
        modules.globals.nsfw_filter = state.get("nsfw_filter", False)
        modules.globals.live_mirror = state.get("live_mirror", False)
        modules.globals.live_resizable = state.get("live_resizable", False)
        modules.globals.fp_ui = state.get("fp_ui", {"face_enhancer": False})
        modules.globals.show_fps = state.get("show_fps", False)
        modules.globals.live_async_swap = state.get("live_async_swap", False)
        # Mouth mask always starts disabled (slider at 0) on launch,
        # regardless of the persisted value — enable it explicitly each session.
        modules.globals.mouth_mask_size = 0.0
        modules.globals.mouth_mask = False
        modules.globals.show_mouth_mask_box = False
        height = state.get("forehead_height", 1.0)
        modules.globals.forehead_height = (
            float(height) if type(height) in (int, float) and 0 <= height <= 1 else 1.0
        )
        # Validate persisted camera settings before trusting them — a hand-
        # edited/corrupt file shouldn't push a bad size into cv2/insightface.
        res = state.get("capture_resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    modules.globals.capture_resolution = (w, h)
            except (TypeError, ValueError):
                pass
        if state.get("det_size") in (160, 320, 640):
            modules.globals.det_size = int(state["det_size"])
        modules.globals.virtual_camera = bool(state.get("virtual_camera", True))
        modules.globals.ai_label = bool(state.get("ai_label", False))
        # Reopen the last source face, so a daily live start is one click.
        source = state.get("source_path")
        if (
            modules.globals.source_path is None
            and isinstance(source, str)
            and os.path.isfile(source)
        ):
            modules.globals.source_path = source
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        pass


# ─── thread-safe status bridge ───────────────────────────────────────────


class _UIBridge(QObject):
    """Single QObject that owns cross-thread signals."""

    statusChanged = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


# ─── public API ──────────────────────────────────────────────────────────


def _restore_geometry(widget: QWidget, key: str) -> bool:
    """Put widget back where and how big it was when last closed. Qt moves a
    window that would be off every screen (a monitor was unplugged) back on."""
    data = app_settings.load().get(key, "")
    if not data:
        return False
    try:
        return bool(widget.restoreGeometry(QByteArray.fromBase64(data.encode("ascii"))))
    except Exception:
        return False


def _save_geometry(widget: QWidget, key: str) -> None:
    try:
        app_settings.update(**{key: bytes(widget.saveGeometry().toBase64()).decode("ascii")})
    except OSError:
        pass


def update_status(text: str) -> None:
    """Thread-safe status update — uses signal if called off-UI thread."""
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        # On UI thread — flush events so the user sees the update during
        # long synchronous start() runs.
        _APP.processEvents()


def check_and_ignore_nsfw(target, destroy: Optional[Callable] = None) -> bool:
    from numpy import ndarray
    from modules.predicter import predict_frame, predict_image, predict_video

    check_nsfw = None
    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False


# ─── camera enumeration ─────────────────────────────────────────────────


# Our own output devices: picking one as the input would feed the swapped
# picture back into the swapper.
OWN_OUTPUT_CAMERAS = ("OBS Virtual Camera",)


def get_available_cameras() -> Tuple[List[CameraIndex], List[str]]:
    if platform.system() == "Windows":
        indices, names = get_windows_cameras()
        kept = [(i, n) for i, n in zip(indices, names) if n not in OWN_OUTPUT_CAMERAS]
        if len(kept) < len(names):
            if not kept:
                return [], ["No cameras found"]
            indices, names = [i for i, _n in kept], [n for _i, n in kept]
        return indices, names

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    # Linux probe
    indices: List[CameraIndex] = []
    names: List[str] = []
    for i in range(10):
        cap = cv2.VideoCapture(f"/dev/video{i}")
        if cap.isOpened():
            indices.append(i)
            names.append(f"Camera {i}")
            cap.release()
    return (indices, names) if names else ([], ["No cameras found"])


# ─── main window ─────────────────────────────────────────────────────────


class _MediaGroup(QGroupBox):
    """Accept one local file anywhere in the source or target panel."""

    dropped = Signal(str)

    def __init__(self, title: str, allow_video: bool = False):
        super().__init__(title)
        self.setAcceptDrops(True)
        self.allow_video = allow_video

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            path = urls[0].toLocalFile()
            if is_image(path) or (self.allow_video and is_video(path)):
                event.acceptProposedAction()

    def dropEvent(self, event):
        self.dropped.emit(event.mimeData().urls()[0].toLocalFile())
        event.acceptProposedAction()


class _MediaLabel(QLabel):
    """Fit the thumbnail to its panel without cropping or distorting the selection."""

    def __init__(self, placeholder: str, video: bool):
        super().__init__()
        self.setObjectName("imageDrop")
        self.setAccessibleName(placeholder)
        self.setMinimumSize(140, 120)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._placeholder = placeholder
        self._allow_video = video
        self._pixmap = QPixmap()

    def setPixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        bounds = self.rect().adjusted(5, 5, -5, -5)
        if not self._pixmap.isNull():
            size = self._pixmap.size().scaled(bounds.size(), Qt.AspectRatioMode.KeepAspectRatio)
            bounds.setSize(size)
            bounds.moveCenter(self.rect().center())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(bounds, self._pixmap)
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#91afff"), 2))
        painter.translate(bounds.center())
        if self._allow_video:
            painter.drawRoundedRect(-17, -27, 34, 26, 4, 4)
            painter.drawEllipse(-11, -22, 4, 4)
            painter.drawLine(-16, -6, -6, -13)
            painter.drawLine(-6, -13, -2, -10)
            painter.drawLine(-2, -10, 7, -19)
            painter.drawLine(7, -19, 16, -10)
        else:
            painter.drawEllipse(-7, -29, 14, 14)
            painter.drawArc(-14, -11, 28, 22, 0, 180 * 16)
        painter.resetTransform()
        painter.setPen(QColor("#c0c7dd"))
        bounds.setTop(bounds.center().y() + 10)
        painter.drawText(bounds, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop |
                         Qt.TextFlag.TextWordWrap, self._placeholder)


class _SwapModelSignals(QObject):
    progress = Signal(int, int)
    finished = Signal(str, str)  # model key, error text ("" on success)


class _ComboBox(QComboBox):
    def wheelEvent(self, event):
        # Let scrolling reach the surrounding settings panel.
        event.ignore()


class _Slider(QSlider):
    def wheelEvent(self, event):
        event.ignore()


class _Switch(QCheckBox):
    def __init__(self, text: str, initial: bool, tooltip: str = ""):
        super().__init__(text)
        self.setChecked(initial)
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


class MainWindow(QMainWindow):
    def __init__(self, start_cb: Callable, destroy_cb: Callable):
        super().__init__()
        load_switch_states()
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb

        self.setWindowTitle(
            f"{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}"
        )
        self.setMinimumSize(900, 640)
        avail = self.screen().availableGeometry()
        self.resize(min(LIVE_WIDTH, avail.width() - 40), min(LIVE_HEIGHT, avail.height() - 64))
        _restore_geometry(self, "main_geometry_v2")

        self._app_cfg = app_settings.load()
        modules.globals.vcam_delay_ms = self._app_cfg["vcam_delay_ms"]
        self._translator = None
        self._translator_error = None
        self._translator_parts: dict = {}
        self._preview = None

        source_group, target_group = self._build_image_row()
        assist_card = self._build_assist_card()
        camera_card = self._build_camera_card()
        swapper_card = self._build_swapper_card()
        enhancer_card = self._build_enhancer_card()
        masking_card = self._build_masking_card()
        action_card = self._build_action_card()
        live_page = self._build_live_page(source_group, assist_card, camera_card)
        offline_page = self._build_offline_page(target_group, action_card)
        advanced_page = self._build_advanced_page(
            [self._camera_adv_card, swapper_card, enhancer_card, masking_card]
        )
        self._build_tabs(live_page, offline_page, advanced_page)
        self._restore_source_preview()
        self._refresh_face_library()
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_live_status)
        self._status_timer.start(500)
        self._update_live_status()
        if self._app_cfg["translator_enabled"]:
            QTimer.singleShot(0, self._ensure_translator)

        self.statusBar().showMessage(_("Ready"))
        footer = QLabel("deeplivecam.net")
        footer.setObjectName("linkLabel")
        footer.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.mousePressEvent = lambda _e: webbrowser.open("https://deeplivecam.net")
        self.statusBar().addPermanentWidget(footer)
        self.btn_destroy = QPushButton(_("Exit"))
        self.btn_destroy.setObjectName("exit")
        self.btn_destroy.setToolTip(_("Stop processing and close the application"))
        self.btn_destroy.clicked.connect(self.close)
        self.statusBar().addPermanentWidget(self.btn_destroy)

    # ── pages: 直播 / 离线换脸 / 设置 ─────────────────────────────────────

    def _build_live_page(self, source_group, assist_card, camera_card) -> QWidget:
        """Everything a stream needs on one page: picture, face, voice, comments."""
        from live_translator import theme as translator_theme

        page = QWidget()
        page.setObjectName("livePage")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(10, 8, 10, 6)
        outer.setSpacing(6)

        # Status lights and the two big buttons.
        bar_holder = QWidget()
        bar_holder.setStyleSheet(translator_theme.stylesheet())
        bar = QHBoxLayout(bar_holder)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(8)
        self.pill_camera, self.pill_face, self.pill_vcam = QLabel(), QLabel(), QLabel()
        for pill in (self.pill_camera, self.pill_face, self.pill_vcam):
            pill.setObjectName("pill")
            bar.addWidget(pill)
        self._translator_header_slot = QHBoxLayout()
        self._translator_header_slot.setContentsMargins(0, 0, 0, 0)
        bar.addLayout(self._translator_header_slot, 1)
        self.btn_go_live = QPushButton("一键开播")
        self.btn_go_live.setObjectName("primary")
        self.btn_go_live.setToolTip("同时开始换脸、语音翻译，并连接弹幕（填了 TikTok 用户名时）")
        self.btn_go_live.clicked.connect(self._on_go_live)
        self.btn_stop_all = QPushButton("全部停止")
        self.btn_stop_all.setToolTip("停止换脸、语音翻译和弹幕")
        self.btn_stop_all.clicked.connect(self._on_stop_all)
        self.btn_connect = QPushButton("对接直播软件")
        self.btn_connect.setToolTip("开播前检查，以及 TikTok LIVE Studio、OBS 等直播软件里该怎么选摄像头和麦克风")
        self.btn_connect.clicked.connect(self.show_live_connect)
        bar.addWidget(self.btn_connect)
        bar.addWidget(self.btn_go_live)
        bar.addWidget(self.btn_stop_all)
        outer.addWidget(bar_holder)
        self._translator_alert_slot = QVBoxLayout()
        self._translator_alert_slot.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self._translator_alert_slot)

        main = QSplitter(Qt.Orientation.Horizontal)
        main.setChildrenCollapsible(False)
        split = self.live_splitter = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)

        self.preview_host = QFrame()
        self.preview_host.setObjectName("previewHost")
        self.preview_host.setMinimumSize(320, 220)
        host_layout = QVBoxLayout(self.preview_host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_placeholder = QLabel(
            "换脸效果\n\n点「开始换脸」后，换好的画面显示在这里\n观众看到的画面和这里一样（另加对口型延迟）"
        )
        self.preview_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_placeholder.setObjectName("dropHint")
        host_layout.addWidget(self.preview_placeholder, 1)
        # The face you become on the left, the swapped picture on the right:
        # both in view at once, nothing opens in a separate window.
        picture_row = QWidget()
        picture_layout = QHBoxLayout(picture_row)
        picture_layout.setContentsMargins(0, 0, 0, 0)
        picture_layout.setSpacing(8)
        source_group.setFixedWidth(SOURCE_PANEL_WIDTH)
        picture_layout.addWidget(source_group)
        picture_layout.addWidget(self.preview_host, 1)
        self.picture_row = picture_row
        split.addWidget(picture_row)

        self.translator_area = QWidget()
        self.translator_area.setObjectName("translatorArea")
        self.translator_area.setStyleSheet(translator_theme.stylesheet())
        self.translator_area.setFont(translator_theme.base_font())
        area_layout = QVBoxLayout(self.translator_area)
        area_layout.setContentsMargins(0, 0, 0, 0)
        area_layout.setSpacing(6)
        split.addWidget(self.translator_area)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([520, 330])
        self.translator_area.setVisible(self._app_cfg["translator_enabled"])
        main.addWidget(split)

        # Right column: face settings above, the live comments below, both
        # always on screen. Going live shrinks the settings so the comments
        # (and the questions waiting for an answer) get the room.
        self.side_split = QSplitter(Qt.Orientation.Vertical)
        self.side_split.setChildrenCollapsible(False)
        self.side_split.setMinimumWidth(380)
        side = QScrollArea()
        side.setWidgetResizable(True)
        side_root = QWidget()
        side_root.setObjectName("simple")
        side_layout = QVBoxLayout(side_root)
        side_layout.setContentsMargins(4, 4, 4, 0)
        side_layout.setSpacing(5)
        side_layout.addWidget(camera_card)
        side_layout.addWidget(assist_card)
        side_layout.addStretch(1)
        side.setWidget(side_root)
        side.setMinimumHeight(140)
        self.side_settings = side
        self.side_split.addWidget(side)
        self.comments_host = QWidget()
        self.comments_host.setStyleSheet(translator_theme.stylesheet())
        self.comments_host.setFont(translator_theme.base_font())
        self.comments_host.setMinimumHeight(220)
        QVBoxLayout(self.comments_host).setContentsMargins(0, 4, 0, 0)
        self.side_split.addWidget(self.comments_host)
        self.comments_host.setVisible(self._app_cfg["translator_enabled"])
        self.side_split.setStretchFactor(0, 1)
        self.side_split.setStretchFactor(1, 1)
        self._side_live = None
        self._arrange_side(False)
        main.addWidget(self.side_split)
        main.setStretchFactor(0, 3)
        main.setStretchFactor(1, 0)
        main.setSizes([920, 420])
        split = main
        outer.addWidget(split, 1)
        return page

    def _build_offline_page(self, target_group, action_card) -> QWidget:
        page = QScrollArea()
        page.setWidgetResizable(True)
        root = QWidget()
        root.setObjectName("simple")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 8, 10, 8)
        hint = QLabel("给图片或视频换脸，源脸用「直播」页选好的那张。不影响直播。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(target_group, 1)
        row.addWidget(self.btn_swap, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(row, 1)
        layout.addWidget(action_card)
        page.setWidget(root)
        return page

    def _build_advanced_page(self, cards) -> QWidget:
        page = QScrollArea()
        page.setWidgetResizable(True)
        root = QWidget()
        root.setObjectName("simple")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        for card in cards:
            layout.addWidget(card)
        layout.addStretch(1)
        page.setWidget(root)
        return page

    def _build_tabs(self, live_page: QWidget, offline_page: QWidget, advanced_page: QWidget) -> None:
        from modules.settings_page import SettingsPage

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(live_page, "直播")
        self.tabs.addTab(offline_page, "离线换脸")
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setDocumentMode(True)
        self.settings_page = SettingsPage(self.close, is_live=_live_running)
        self.settings_page.translator_toggled.connect(self._set_translator_enabled)
        self.settings_tabs.addTab(self.settings_page, "常规")
        self.settings_tabs.addTab(advanced_page, "换脸高级")
        self._translator_host = QWidget()
        self._translator_host.setObjectName("translatorHost")
        QVBoxLayout(self._translator_host).setContentsMargins(0, 0, 0, 0)
        self.settings_tabs.addTab(self._translator_host, "直播同传")
        self.settings_tabs.setTabVisible(2, self._app_cfg["translator_enabled"])
        self.tabs.addTab(self.settings_tabs, "设置")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.settings_tabs.currentChanged.connect(lambda _i: self._on_tab_changed(self.tabs.currentIndex()))
        self.setCentralWidget(self.tabs)

    def _on_tab_changed(self, index: int) -> None:
        if self.tabs.widget(index) is self.settings_tabs:
            if self.settings_tabs.currentWidget() is self.settings_page:
                self.settings_page.refresh_devices()

    def _show_translator_settings(self) -> None:
        self.tabs.setCurrentWidget(self.settings_tabs)
        self.settings_tabs.setCurrentWidget(self._translator_host)

    def _ensure_translator(self) -> None:
        """Build the translator and put its live controls on the live page."""
        if self._translator is not None or self._translator_error is not None:
            return
        if not self._app_cfg["translator_enabled"]:
            return
        layout = self._translator_host.layout()
        try:
            from live_translator import theme as translator_theme
            from live_translator.ui import MainWindow as TranslatorWindow

            window = TranslatorWindow(embedded=True)
            window.setWindowFlags(Qt.WindowType.Widget)
            window.setMinimumSize(0, 0)
            window.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            window.setStyleSheet(translator_theme.stylesheet())
            window.setFont(translator_theme.base_font())
            parts = window.detach_live_parts()
            self._translator_header_slot.addWidget(parts["header"], 1)
            self._translator_alert_slot.addWidget(parts["alarm"])
            self._translator_alert_slot.addWidget(parts["banner"])
            area = self.translator_area.layout()
            area.addWidget(parts["control"])
            area.addWidget(parts["phrases"])
            area.addWidget(parts["subtitles"], 1)
            self.comments_host.layout().addWidget(parts["comments"], 1)
            self.comments_host.setVisible(True)
            window.page_requested.connect(self._show_translator_settings)
            layout.addWidget(window)
            window.show()
            self._translator = window
            self._translator_parts = parts
            self.translator_area.show()
        except Exception as exc:  # e.g. a missing audio driver: keep face swap usable
            import traceback

            traceback.print_exc()
            self._translator_error = exc
            label = QLabel(f"直播同传启动失败：{exc}\n\n可以在「设置」里先关闭直播同传，实时换脸不受影响。")
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.translator_area.layout().addWidget(label)
            self.translator_area.show()

    def _set_translator_enabled(self, on: bool) -> None:
        self._app_cfg["translator_enabled"] = on
        self.settings_tabs.setTabVisible(2, on)
        self.translator_area.setVisible(on)
        self.comments_host.setVisible(on)
        if on:
            self._ensure_translator()
        else:
            self._shutdown_translator()

    def _shutdown_translator(self) -> None:
        if self._translator is not None:
            try:
                self._translator.shutdown()
            except Exception:
                pass
            for widget in self._translator_parts.values():
                widget.setParent(None)
                widget.deleteLater()
            self._translator_parts = {}
            self._translator.setParent(None)
            self._translator.deleteLater()
            self._translator = None
        self._translator_error = None
        for layout in (self._translator_host.layout(), self.translator_area.layout(), self.comments_host.layout()):
            while layout.count():
                item = layout.takeAt(0)
                if item.widget() is not None:
                    item.widget().deleteLater()

    # ── live status lights and one-click start ──────────────────────────

    def _set_pill(self, pill: QLabel, name: str, state: str, text: str) -> None:
        from live_translator import theme as translator_theme

        color = translator_theme.STATE_COLORS.get(state, translator_theme.MUTED)
        pill.setText(f"<span style='color:{color};'>●</span>&nbsp; {name}：{text}")

    def _update_live_status(self) -> None:
        preview = _WEBCAM_PREVIEW
        running = preview is not None and not preview.finished
        if hasattr(self, "side_split"):
            self._arrange_side(running)
        if hasattr(self, "live_splitter"):
            self._arrange_main(running)
        if hasattr(self, "btn_live"):
            self.btn_live.setText("停止换脸" if running else "开始换脸")
            self.btn_live.setProperty("running", running)
        if not running:
            self._set_pill(self.pill_camera, "摄像头", "idle", "未开始")
            self._set_pill(self.pill_face, "换脸", "idle", "未开始")
            vcam_text = "开播时输出" if modules.globals.virtual_camera else "关"
            self._set_pill(self.pill_vcam, "虚拟摄像头", "idle", vcam_text)
            return
        st = preview.status()
        if st["reconnecting"]:
            self._set_pill(self.pill_camera, "摄像头", "reconnecting", "断开，重连中")
        else:
            w, h = st["size"]
            self._set_pill(self.pill_camera, "摄像头", "live", f"{w}x{h} · {st['fps']:.0f} 帧")
        if st["face_hidden"]:
            self._set_pill(self.pill_face, "换脸", "warning", "没检测到脸，已遮挡")
        elif st["face_found"]:
            self._set_pill(self.pill_face, "换脸", "live", "换脸中")
        else:
            self._set_pill(self.pill_face, "换脸", "connecting", "等待人脸")
        vcam = st["vcam"]
        if vcam is None:
            self._set_pill(self.pill_vcam, "虚拟摄像头", "idle", "关")
        elif not vcam[0]:
            self._set_pill(self.pill_vcam, "虚拟摄像头", "connecting", "启动中")
        elif vcam[1]:
            self._set_pill(self.pill_vcam, "虚拟摄像头", "live", "输出中")
        else:
            self._set_pill(self.pill_vcam, "虚拟摄像头", "fatal", "不可用")

    # ------------------------------------------------------------ live software
    def live_checks(self) -> list:
        """What to look at before going live, each wrong setting with a one-click fix."""
        from modules import components, live_connect

        translator = self._translator
        cfg = translator.live_config() if translator is not None else None
        inputs, outputs = translator.device_names() if translator is not None else ([], [])
        checks = live_connect.run_checks(
            source_face=modules.globals.source_path or "",
            virtual_camera=bool(modules.globals.virtual_camera),
            vcam_installed=components.obs_vcam_installed(),
            translator_on=translator is not None,
            cable_installed=components.vbcable_installed(),
            cfg=cfg,
            inputs=inputs,
            outputs=outputs,
            voice_problem=translator.voice_problem() if translator is not None else "",
            comment_problem=translator.comment_problem() if translator is not None else "",
            backup_problem=translator.backup_problem() if translator is not None else "",
        )
        cable_in = next((o for o in outputs if o.startswith(live_connect.CABLE_IN)), "")
        fixes = {
            "打开": self._fix_virtual_camera,
            f"改成 {live_connect.CABLE_IN}": lambda: translator.set_audio_devices(output_device=cable_in),
            "换成真麦克风": lambda: translator.set_audio_devices(input_device=live_connect.pick_microphone(inputs)),
            "换成已接上的麦克风": lambda: translator.set_audio_devices(
                input_device=live_connect.pick_microphone(inputs)),
            "关掉监听": lambda: translator.set_audio_devices(monitor_device=""),
        }
        for check in checks:
            if check.fix:
                check.action = fixes.get(check.fix)
        return checks

    def _fix_virtual_camera(self) -> None:
        self.sw_virtual_camera.setChecked(True)
        modules.globals.virtual_camera = True
        save_switch_states()
        if _live_running():  # the camera output is set up when Live starts
            self._stop_live()
            QTimer.singleShot(300, self._on_live)

    def show_live_connect(self, go_live: bool = False) -> bool:
        from modules.live_connect_ui import LiveConnectDialog

        dialog = LiveConnectDialog(self, self.live_checks, go_live=go_live)
        self._live_connect_dialog = dialog
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._live_connect_dialog = None
        return accepted

    def _arrange_side(self, live: bool) -> None:
        """Before going live the face settings get most of the column; once
        live, the comments do. Only on a change, so a user's drag sticks."""
        if live == self._side_live:
            return
        self._side_live = live
        total = max(self.side_split.height(), 760)
        settings = int(total * (0.25 if live else 0.4))
        self.side_split.setSizes([settings, total - settings])

    def _arrange_main(self, live: bool) -> None:
        """No picture yet: the preview shrinks and the subtitles get the room.
        Face swap running: the picture is big again. Only on a change."""
        if live == getattr(self, "_main_live", None):
            return
        self._main_live = live
        if self.translator_area.isHidden():  # no translator: the picture keeps the column
            return
        total = max(self.live_splitter.height(), 700)
        preview = int(total * (PREVIEW_SHARE_LIVE if live else PREVIEW_SHARE_IDLE))
        self.live_splitter.setSizes([preview, total - preview])

    def _on_go_live(self) -> None:
        from modules import live_connect

        if live_connect.blocking(self.live_checks()) and not self.show_live_connect(go_live=True):
            return
        if not _live_running():
            self._on_live()
        if self._translator is not None:
            self._translator.start_translation()
            self._translator.start_comments()
        self._update_live_status()

    def _on_stop_all(self) -> None:
        self._stop_live()
        if self._translator is not None:
            self._translator.stop_translation()
            self._translator.stop_comments()
        self._update_live_status()

    def _stop_live(self) -> None:
        preview = _WEBCAM_PREVIEW
        if preview is not None:
            preview.close()

    def _on_preview_closed(self) -> None:
        # Runs from inside the preview's own closeEvent: only hide it now and
        # delete it once that event has returned. Reparenting it here would
        # turn it into a native top-level window mid-close.
        preview = self._preview
        if preview is not None:
            preview.hide()
            layout = self.preview_host.layout()
            QTimer.singleShot(0, lambda p=preview: (layout.removeWidget(p), p.deleteLater()))
        self._preview = None
        self.preview_placeholder.show()
        self._update_live_status()

    def startup_checks(self) -> None:
        """After the window shows: install OBS if it is missing, offer
        VB-CABLE when the translator is on, then look for updates."""
        if sys.platform == "win32":
            from modules import components

            if not components.obs_vcam_installed():
                self.set_status("没有找到 OBS 虚拟摄像头，正在自动下载安装（约 150 MB）…")
                self.settings_page.install("obs", quiet=True)
            if (
                self._app_cfg["translator_enabled"]
                and not self._app_cfg["vbcable_declined"]
                and not components.vbcable_installed()
            ):
                QTimer.singleShot(1500, self._offer_vbcable)
        QTimer.singleShot(3000, lambda: self.settings_page.check_update(manual=False))

    def _offer_vbcable(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("直播同传需要虚拟声卡")
        box.setText(
            "直播同传要把英文语音送进直播软件，需要安装免费的虚拟声卡 VB-CABLE（约 1 MB）。\n\n"
            "现在安装吗？Windows 会弹出两次确认，都点「是 / 安装」。装完需要重启一次电脑。"
        )
        yes = box.addButton("现在安装", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("以后再说", QMessageBox.ButtonRole.RejectRole)
        never = box.addButton("不再提醒", QMessageBox.ButtonRole.DestructiveRole)
        box.exec()
        if box.clickedButton() is yes:
            self.settings_page.install("vbcable")
        elif box.clickedButton() is never:
            self._app_cfg = app_settings.update(vbcable_declined=True)

    def _restore_source_preview(self) -> None:
        """Show the source face restored from the last session, if any."""
        global _RECENT_SOURCE_DIR
        path = modules.globals.source_path
        if not path:
            return
        try:
            self.source_label.setPixmap(render_image_preview(path, THUMBNAIL_SIZE))
        except (OSError, ValueError):
            modules.globals.source_path = None
            return
        _RECENT_SOURCE_DIR = os.path.dirname(path)

    def _build_image_row(self):

        def panel(title, placeholder, button_text, select, load, allow_video=False):
            group = _MediaGroup(_(title), allow_video)
            group.dropped.connect(load)
            layout = QVBoxLayout(group)
            label = _MediaLabel(_(placeholder), allow_video)
            layout.addWidget(label, 1)
            buttons = QHBoxLayout()
            button = QPushButton(_(button_text))
            button.clicked.connect(select)
            buttons.addWidget(button, 1)
            layout.addLayout(buttons)
            return group, label, button, buttons

        source, self.source_label, self.btn_select_source, buttons = panel(
            "Source Face", "Drop a face image", "Select a face",
            self._on_select_source, self._load_source,
        )
        self.btn_select_source.setToolTip(_("Choose the source face image to swap onto the target"))
        # On the live page this is the one check of who you will look like: keep it big.
        self.source_label.setMinimumSize(140, SOURCE_PREVIEW_HEIGHT)
        self.btn_random_face = QPushButton("✨")
        self.btn_random_face.setObjectName("icon")
        self.btn_random_face.setFixedSize(40, 30)
        self.btn_random_face.setToolTip(_("Get a random face from thispersondoesnotexist.com"))
        self.btn_random_face.clicked.connect(self._on_random_face)
        buttons.addWidget(self.btn_random_face)

        self.btn_swap = QPushButton("↔")
        self.btn_swap.setObjectName("icon")
        self.btn_swap.setFixedSize(36, 30)
        self.btn_swap.setToolTip(_("Swap source and target images"))
        self.btn_swap.clicked.connect(self._on_swap_paths)

        target, self.target_label, self.btn_select_target, _buttons = panel(
            "Target Face", "Drop an image or video", "Select a target",
            self._on_select_target, self._load_target, allow_video=True,
        )
        self.btn_select_target.setToolTip(_("Choose the target image or video to apply face swap to"))
        return source, target

    def _switch(self, field, label, tip):
        switch = _Switch(_(label), getattr(modules.globals, field), _(tip))

        def apply(checked):
            setattr(modules.globals, field, checked)
            save_switch_states()

        switch.toggled.connect(apply)
        return switch

    def _build_swapper_card(self) -> QGroupBox:
        card = QGroupBox(_("Face Swapper"))
        layout = QVBoxLayout(card)
        grid = QGridLayout()
        grid.setVerticalSpacing(5)
        layout.addLayout(self._build_swap_model_row())
        layout.addLayout(grid)

        self.sw_map_faces = _Switch(
            _("Map faces"), modules.globals.map_faces,
            _("Manually assign which source face maps to which target face")
        )
        self.sw_map_faces.toggled.connect(self._on_map_faces_toggled)
        self.sw_many_faces = self._switch(
            "many_faces", "Many faces", "Swap every detected face, not just the primary one"
        )
        self.sw_poisson = self._switch(
            "poisson_blend", "Poisson Blend", "Blend face edges smoothly using Poisson blending"
        )
        self.sw_color_fix = self._switch(
            "color_correction", "Fix Blueish Cam", "Fix blue/green color cast from some webcams"
        )
        items = [self.sw_map_faces, self.sw_many_faces, self.sw_poisson, self.sw_color_fix]
        for i, widget in enumerate(items):
            grid.addWidget(widget, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        self.s_transparency = self._add_slider(
            layout, "Opacity", 100, round(modules.globals.opacity * 100),
            lambda n: self._on_transparency_change(n / 100),
            "Blend between original and swapped face (0% = original, 100% = fully swapped)",
        )
        self.s_transparency.valueChanged.connect(self._style_opacity)
        self._style_opacity(self.s_transparency.value())
        self.s_sharpness = self._add_slider(
            layout, "Sharpness", 50, round(modules.globals.sharpness * 10),
            lambda n: self._on_sharpness_change(n / 10), "Sharpen the enhanced face output",
            display=lambda n: f"{n / 10:.1f}",
        )
        return card

    def _build_swap_model_row(self) -> QHBoxLayout:
        from modules import swap_models

        row = QHBoxLayout()
        label = QLabel(_("Swap model"))
        label.setMinimumWidth(85)
        row.addWidget(label)
        self.cb_swap_model = _ComboBox()
        label.setBuddy(self.cb_swap_model)
        for key, text in swap_models.CHOICES:
            self.cb_swap_model.addItem(_(text), key)
            model = swap_models.MODELS.get(key)
            if model is not None:
                index = self.cb_swap_model.count() - 1
                self.cb_swap_model.setItemData(
                    index, _("Licence:") + " " + model.licence, Qt.ToolTipRole
                )
        self._select_swap_model(modules.globals.swap_model)
        self.cb_swap_model.setToolTip(_(
            "InSwapper is the original 128px model. HyperSwap swaps at 256px "
            "for sharper skin, teeth and glasses at the same speed; it is "
            "downloaded once (about 400 MB) when you first choose it."
        ))
        self.cb_swap_model.currentIndexChanged.connect(self._on_swap_model_change)
        row.addWidget(self.cb_swap_model, 1)
        self._swap_signals = _SwapModelSignals()
        self._swap_signals.progress.connect(self._on_swap_model_progress)
        self._swap_signals.finished.connect(self._on_swap_model_downloaded)
        return row

    def _select_swap_model(self, key: str) -> None:
        index = self.cb_swap_model.findData(key)
        self.cb_swap_model.blockSignals(True)
        self.cb_swap_model.setCurrentIndex(max(index, 0))
        self.cb_swap_model.blockSignals(False)

    def _on_swap_model_change(self, index: int) -> None:
        from modules import swap_models

        key = self.cb_swap_model.itemData(index)
        if key == modules.globals.swap_model:
            return
        if swap_models.is_downloaded(key):
            self._apply_swap_model(key)
            return
        megabytes = round(swap_models.download_size(key) / 1e6)
        answer = QMessageBox.question(
            self, _("Swap model"),
            _("This model needs a one-time download of about {mb} MB. Download it now?").format(
                mb=megabytes
            ),
        )
        if answer != QMessageBox.Yes:
            self._select_swap_model(modules.globals.swap_model)
            return
        self.cb_swap_model.setEnabled(False)
        signals = self._swap_signals

        def work() -> None:
            try:
                swap_models.download(key, lambda done, total: signals.progress.emit(done, total))
            except Exception as exc:  # InstallError carries a Chinese message
                signals.finished.emit(key, str(exc) or repr(exc))
                return
            signals.finished.emit(key, "")

        threading.Thread(target=work, name="DLC.SWAP-MODEL-DOWNLOAD", daemon=True).start()

    def _on_swap_model_progress(self, done: int, total: int) -> None:
        percent = int(done * 100 / total) if total else 0
        _emit_status(_("Downloading swap model...") + f" {percent}%  ({done >> 20}/{total >> 20} MB)")

    def _on_swap_model_downloaded(self, key: str, error: str) -> None:
        self.cb_swap_model.setEnabled(True)
        if error:
            self._select_swap_model(modules.globals.swap_model)
            _emit_status(_("Swap model download failed"))
            QMessageBox.warning(self, _("Swap model"), error)
            return
        self._apply_swap_model(key)

    def _apply_swap_model(self, key: str) -> None:
        from modules.processors.frame import face_swapper

        modules.globals.swap_model = key
        self._select_swap_model(key)
        save_switch_states()
        face_swapper.reset_face_swapper()
        # Load it now so a running live preview picks it up within a moment.
        threading.Thread(
            target=face_swapper.get_face_swapper, name="DLC.SWAP-MODEL-LOAD", daemon=True
        ).start()
        _emit_status(_("Swap model switched:") + " " + self.cb_swap_model.currentText())

    def _style_opacity(self, percent: int) -> None:
        color = QColor.fromHsv(round(122 * percent / 100), 145, 207).name()
        self.s_transparency.setStyleSheet(
            f"QSlider::handle:horizontal, QSlider::sub-page:horizontal {{ background: {color}; }}"
        )

    def _build_enhancer_card(self) -> QGroupBox:
        card = QGroupBox(_("Face Enhancer"))
        layout = QHBoxLayout(card)
        label = QLabel(_("Model"))
        label.setMinimumWidth(85)
        layout.addWidget(label)
        self.cb_enhancer = _ComboBox()
        label.setBuddy(self.cb_enhancer)
        self.cb_enhancer.addItems(["None", "GFPGAN", "GPEN-512", "GPEN-256"])
        initial = "None"
        if modules.globals.fp_ui.get("face_enhancer", False):
            initial = "GFPGAN"
        elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            initial = "GPEN-512"
        elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
            initial = "GPEN-256"
        self.cb_enhancer.setCurrentText(initial)
        self.cb_enhancer.currentTextChanged.connect(self._on_enhancer_change)
        self.cb_enhancer.setToolTip(_("Select a face enhancement model (None = no enhancement)"))
        layout.addWidget(self.cb_enhancer, 1)
        return card

    def _add_slider(self, layout, title, maximum, initial, change, tip, display=lambda n: f"{n}%"):
        row = QHBoxLayout()
        label = QLabel(_(title))
        label.setMinimumWidth(85)
        slider = _Slider(Qt.Orientation.Horizontal)
        label.setToolTip(_(tip))
        slider.setRange(0, maximum)
        slider.setValue(initial)
        slider.setAccessibleName(_(title))
        slider.setToolTip(_(tip))
        value = QLabel(display(initial))
        value.setObjectName("value")
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        value.setFixedWidth(40)
        slider.valueChanged.connect(lambda n: value.setText(display(n)))
        slider.valueChanged.connect(change)
        slider.valueChanged.connect(self._schedule_preview)
        row.addWidget(label)
        row.addWidget(slider, 1)
        row.addWidget(value)
        layout.addLayout(row)
        return slider

    def _build_masking_card(self) -> QGroupBox:
        card = QGroupBox(_("Face Masking"))
        layout = QVBoxLayout(card)
        self.s_mouth = self._add_slider(
            layout, "Mouth Mask", 100, 0, self._on_mouth_mask_change,
            "0 = use swapped mouth, 100 = expose original mouth to chin area",
        )
        self.s_mouth.sliderPressed.connect(self._on_mouth_mask_pressed)
        self.s_mouth.sliderReleased.connect(self._on_mouth_mask_released)
        self.s_forehead = self._add_slider(
            layout, "Forehead", 100, round(100 * (1 - modules.globals.forehead_height)),
            self._on_forehead_change, "Move right to keep more of the original hairline and forehead.",
        )
        self.s_forehead.sliderReleased.connect(save_switch_states)
        return card

    def _build_action_card(self) -> QGroupBox:
        card = QGroupBox(_("Video Swapping"))
        layout = QVBoxLayout(card)
        options = QHBoxLayout()
        self.sw_keep_fps = self._switch("keep_fps", "Keep fps", "Output video keeps the original frame rate")
        self.sw_keep_audio = self._switch("keep_audio", "Keep audio", "Copy the audio track to the output")
        self.sw_keep_frames = self._switch("keep_frames", "Keep frames", "Keep extracted frames after processing")
        for option in (self.sw_keep_fps, self.sw_keep_audio, self.sw_keep_frames):
            options.addWidget(option, 1)
        layout.addLayout(options)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.btn_start = QPushButton(_("Start"))
        self.btn_start.setObjectName("primary")
        self.btn_start.setToolTip(_("Begin processing the target image/video with selected face"))
        self.btn_start.clicked.connect(self._on_start)

        self.btn_preview = QPushButton(_("Preview"))
        self.btn_preview.setToolTip(_("Show/hide a preview of the processed output"))
        self.btn_preview.clicked.connect(self._on_toggle_preview)

        row.addWidget(self.btn_start, 1)
        row.addWidget(self.btn_preview, 1)
        return card

    def _build_assist_card(self) -> QGroupBox:
        card = QGroupBox(_("Live Assistant"))
        grid = QGridLayout(card)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        grid.addWidget(QLabel(_("Face library:")), 0, 0)
        self.cb_faces = _ComboBox()
        self.cb_faces.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.cb_faces.setToolTip(_(
            "Faces saved in the faces folder. Pick one to use it as the source face."
        ))
        self.cb_faces.activated.connect(self._on_face_library_pick)
        grid.addWidget(self.cb_faces, 0, 1, 1, 2)
        self.btn_add_face = QPushButton(_("Save face"))
        self.btn_add_face.setToolTip(_("Save the current source face to the face library"))
        self.btn_add_face.clicked.connect(self._on_add_face)
        grid.addWidget(self.btn_add_face, 0, 3)
        self.btn_faces_folder = QPushButton("📁")
        self.btn_faces_folder.setObjectName("icon")
        self.btn_faces_folder.setFixedSize(36, 30)
        self.btn_faces_folder.setToolTip(_("Open the face library folder"))
        self.btn_faces_folder.clicked.connect(self._on_open_faces_folder)
        grid.addWidget(self.btn_faces_folder, 0, 4)

        grid.addWidget(QLabel(_("Preset:")), 1, 0)
        self.cb_preset = _ComboBox()
        self.cb_preset.addItem(_("Choose a preset..."), "")
        for preset in live_assist.PRESETS:
            self.cb_preset.addItem(_(preset.name), preset.name)
            self.cb_preset.setItemData(
                self.cb_preset.count() - 1, _(preset.description), Qt.ItemDataRole.ToolTipRole
            )
        self.cb_preset.setToolTip(_(
            "Sets resolution, detection size and enhancer in one go. "
            "Applies on next Live start."
        ))
        self.cb_preset.activated.connect(self._on_preset_pick)
        grid.addWidget(self.cb_preset, 1, 1, 1, 4)

        self.sw_ai_label = self._switch(
            "ai_label", "AI label on stream",
            "Show a small \"AI Avatar\" label in the top-left corner of the Live "
            "picture and the virtual camera. TikTok asks for realistic AI "
            "content to be disclosed.",
        )
        grid.addWidget(self.sw_ai_label, 2, 0, 1, 5)
        grid.setColumnStretch(1, 1)
        return card

    def _refresh_face_library(self) -> None:
        current = modules.globals.source_path
        self.cb_faces.clear()
        faces = live_assist.list_faces()
        if not faces:
            self.cb_faces.addItem(_("Empty: select a face, then Save face"), "")
            self.cb_faces.setEnabled(False)
            return
        self.cb_faces.setEnabled(True)
        self.cb_faces.addItem(_("Pick a saved face..."), "")
        for path in faces:
            self.cb_faces.addItem(os.path.splitext(os.path.basename(path))[0], path)
        for i in range(self.cb_faces.count()):
            data = self.cb_faces.itemData(i)
            if data and current and os.path.abspath(data) == os.path.abspath(current):
                self.cb_faces.setCurrentIndex(i)
                break

    def _on_face_library_pick(self, index: int) -> None:
        path = self.cb_faces.itemData(index)
        if path:
            self._load_source(path)

    def _on_add_face(self) -> None:
        path = modules.globals.source_path
        if not path or not os.path.isfile(path):
            update_status("Please select a source image first")
            return
        try:
            saved = live_assist.add_face(path)
        except OSError as exc:
            self.set_status(_("Could not save the face:") + f" {exc}")
            return
        modules.globals.source_path = saved
        save_switch_states()
        self._refresh_face_library()
        self.set_status(_("Saved to face library:") + f" {os.path.basename(saved)}")

    def _on_open_faces_folder(self) -> None:
        os.makedirs(live_assist.FACES_DIR, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(live_assist.FACES_DIR)  # type: ignore[attr-defined]
        else:
            webbrowser.open("file://" + live_assist.FACES_DIR)

    def _on_preset_pick(self, index: int) -> None:
        preset = live_assist.find_preset(self.cb_preset.itemData(index) or "")
        if preset is None:
            return
        res_idx = next(
            (i for i, (_l, wh) in enumerate(self._resolution_options) if wh == preset.resolution),
            None,
        )
        if res_idx is not None:
            self.cb_resolution.setCurrentIndex(res_idx)
        if preset.det_size in self._det_size_options:
            self.cb_det_size.setCurrentIndex(self._det_size_options.index(preset.det_size))
        self.cb_enhancer.setCurrentText(preset.enhancer)
        self.set_status(_("Preset applied (next Live start):") + f" {_(preset.name)}")

    def _build_camera_card(self) -> QGroupBox:
        """The live page's camera card: camera, the swap button, the switches a
        stream needs. Everything else goes to a card on the settings page."""
        card = QGroupBox("摄像头和换脸")
        grid = QGridLayout(card)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        adv = self._camera_adv_card = QGroupBox("直播画面（高级）")
        adv_grid = QGridLayout(adv)
        adv_grid.setHorizontalSpacing(8)
        adv_grid.setVerticalSpacing(6)

        self.cb_camera = _ComboBox()
        self.cb_camera.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.cb_camera.setToolTip(_("Select which camera to use for live mode"))
        grid.addWidget(self.cb_camera, 0, 0, 1, 4)

        self.btn_refresh = QPushButton("⟳")
        self.btn_refresh.setObjectName("icon")
        self.btn_refresh.setFixedSize(32, 30)
        self.btn_refresh.setToolTip(_("Refresh cameras"))
        self.btn_refresh.clicked.connect(self._refresh_cameras)
        grid.addWidget(self.btn_refresh, 0, 4, alignment=Qt.AlignmentFlag.AlignRight)

        self.btn_live = QPushButton("开始换脸")
        self.btn_live.setObjectName("primary")
        self.btn_live.setToolTip(_("Start real-time face swap using webcam"))
        self.btn_live.clicked.connect(self._on_live_toggle)
        self._refresh_cameras()

        adv_grid.addWidget(QLabel(_("Resolution:")), 1, 0)
        self.cb_resolution = _ComboBox()
        # 640x480 is native on virtually every webcam and the safest 30fps
        # mode on USB 2.0. Higher tiers are 16:9 and useful when the camera
        # supports them natively (DSLR + capture card, USB 3.0 webcams).
        self._resolution_options = [
            ("640 x 480", (640, 480)),
            ("960 x 540 (qHD)", (960, 540)),
            ("1280 x 720 (HD)", (1280, 720)),
            ("1920 x 1080 (FHD)", (1920, 1080)),
        ]
        for label, _wh in self._resolution_options:
            self.cb_resolution.addItem(label)
        cur = tuple(modules.globals.capture_resolution)
        idx = next((i for i, (_, wh) in enumerate(self._resolution_options) if wh == cur), 0)
        self.cb_resolution.setCurrentIndex(idx)
        self.cb_resolution.currentIndexChanged.connect(self._on_resolution_change)
        self.cb_resolution.setToolTip(_(
            "Requested webcam resolution. Camera may negotiate to its "
            "nearest supported size — actual size printed in console as "
            "'[VideoCapturer] WxH @ FPS'. Applies on next Live start.\n\n"
            "640x480 is native on virtually every webcam and the safest "
            "30fps choice. qHD often works too. HD/FHD typically drop to "
            "~10fps on USB 2.0 webcams due to isochronous bandwidth limits."
        ))
        adv_grid.addWidget(self.cb_resolution, 1, 1)
        adv_grid.addWidget(QLabel(_("Det size:")), 1, 2)
        self.cb_det_size = _ComboBox()
        self._det_size_options = [160, 320, 640]
        for v in self._det_size_options:
            self.cb_det_size.addItem(f"{v} x {v}")
        cur_det = int(getattr(modules.globals, 'det_size', modules.globals.DEFAULT_DET_SIZE))
        # Normalize to a valid option first so .index() can never raise: fall back
        # to the default size, then to the last (highest) option if even that is
        # somehow missing.
        if cur_det not in self._det_size_options:
            cur_det = (modules.globals.DEFAULT_DET_SIZE
                       if modules.globals.DEFAULT_DET_SIZE in self._det_size_options
                       else self._det_size_options[-1])
        idx = self._det_size_options.index(cur_det)
        self.cb_det_size.setCurrentIndex(idx)
        self.cb_det_size.currentIndexChanged.connect(self._on_det_size_change)
        self.cb_det_size.setToolTip(_(
            "Face detection input resolution. Lower = faster, less accurate at "
            "distance. Changes take effect on next face analyser init."
        ))
        adv_grid.addWidget(self.cb_det_size, 1, 3, 1, 2)

        self.sw_async_swap = self._switch(
            "live_async_swap", "Async swap",
            "Run the swap model in the background so the live preview stays "
            "responsive when the model is slow (CPU, Apple Silicon, older "
            "GPUs). The face follows the head's position on every frame, but "
            "expressions update only as fast as the model runs — on a slow "
            "CPU the face can lag a second or more behind the preview. "
            "Single-face mode only: not used with Many faces or Map faces.",
        )
        self.sw_show_fps = self._switch("show_fps", "Show FPS", "Display the frame rate in Live")
        self.sw_virtual_camera = self._switch(
            "virtual_camera", "Virtual camera output",
            "Also send the swapped Live picture to the OBS Virtual Camera, so "
            "TikTok LIVE Studio, Zoom or a browser can pick it as a webcam. "
            "Needs OBS Studio 30 or later installed (it does not have to be "
            "running; do not start OBS's own virtual camera at the same time). "
            "Applies on next Live start.",
        )
        toggles = QHBoxLayout()
        toggles.addWidget(self.sw_show_fps, 1)
        toggles.addWidget(self.sw_async_swap, 1)
        adv_grid.addLayout(toggles, 2, 0, 1, 5)
        self.cb_face_lost = _ComboBox()
        for key, label in FACE_LOST_LABELS:
            self.cb_face_lost.addItem(label, key)
        self.cb_face_lost.setCurrentIndex(max(0, self.cb_face_lost.findData(modules.globals.face_lost_mode)))
        self.cb_face_lost.setToolTip(
            "低头、转身、手挡住脸时，模型找不到你的脸。\n"
            "冻结画面：先停在上一帧换好脸的画面，超过 2 秒改成马赛克，观众始终看不到你的真脸。\n"
            "遮挡画面：马上打马赛克。\n"
            "显示原画面：不做处理（会露出真脸）。"
        )
        self.cb_face_lost.currentIndexChanged.connect(self._on_face_lost_change)
        grid.addWidget(QLabel("没检测到脸时："), 3, 0)
        grid.addWidget(self.cb_face_lost, 3, 1, 1, 4)
        grid.addWidget(self.sw_virtual_camera, 2, 0, 1, 5)
        delay_row = QHBoxLayout()
        delay_label = QLabel(_("Lip-sync delay:"))
        self.sp_vcam_delay = QSpinBox()
        self.sp_vcam_delay.setRange(0, 3000)
        self.sp_vcam_delay.setSingleStep(100)
        self.sp_vcam_delay.setSuffix(" ms")
        self.sp_vcam_delay.setValue(modules.globals.vcam_delay_ms)
        tip = _(
            "Holds the virtual camera picture back so the lips match the "
            "translated voice, which comes 1-3 s later. Your own preview is "
            "not delayed. 0 = off. Start with 2000 ms when the live translator is on."
        )
        delay_label.setToolTip(tip)
        self.sp_vcam_delay.setToolTip(tip)
        self.sp_vcam_delay.valueChanged.connect(self._on_vcam_delay)
        delay_row.setContentsMargins(24, 0, 0, 0)
        delay_row.addWidget(delay_label)
        delay_row.addWidget(self.sp_vcam_delay)
        delay_row.addStretch(1)
        grid.addLayout(delay_row, 4, 0, 1, 5)
        grid.addWidget(self.btn_live, 5, 0, 1, 5)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(3, 1)
        adv_grid.setColumnStretch(1, 2)
        adv_grid.setColumnStretch(3, 1)
        return card

    def _on_face_lost_change(self, index: int) -> None:
        mode = self.cb_face_lost.itemData(index)
        if mode:
            modules.globals.face_lost_mode = mode
            save_switch_states()

    def _on_vcam_delay(self, value: int) -> None:
        modules.globals.vcam_delay_ms = int(value)
        self._app_cfg = app_settings.update(vcam_delay_ms=int(value))

    def _refresh_cameras(self) -> None:
        previous = self.cb_camera.currentText()
        self._camera_indices, names = get_available_cameras()
        self.cb_camera.clear()
        self.cb_camera.addItems(names if self._camera_indices else [_("No cameras found")])
        self.cb_camera.setCurrentText(previous)
        self.cb_camera.setEnabled(bool(self._camera_indices))
        self.btn_live.setEnabled(bool(self._camera_indices))

    def _on_resolution_change(self, idx: int) -> None:
        if 0 <= idx < len(self._resolution_options):
            _label, wh = self._resolution_options[idx]
            modules.globals.capture_resolution = wh
            save_switch_states()
            # Pre-translate the static template; append the dynamic size after
            # so the message still participates in localization (update_status
            # only translates whole-string keys).
            update_status(
                _("Capture resolution set (applies on next Live start):")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            save_switch_states()
            update_status(
                _("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    # ── slot handlers ────────────────────────────────────────────────────

    def set_status(self, text: str) -> None:
        self.statusBar().showMessage(text)
        self.statusBar().setToolTip(text)

    def _on_select_source(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a source image"), _RECENT_SOURCE_DIR or "", _IMAGE_FILE_FILTER,
        )
        if path:
            self._load_source(path)

    def _load_source(self, path: str) -> None:
        global _RECENT_SOURCE_DIR
        try:
            pixmap = render_image_preview(path, THUMBNAIL_SIZE)
        except (OSError, ValueError):
            self.set_status(_("Could not read source image"))
            return
        if _PREVIEW is not None:
            _PREVIEW.hide()
        modules.globals.source_path = path
        _RECENT_SOURCE_DIR = os.path.dirname(path)
        self.source_label.setPixmap(pixmap)
        save_switch_states()
        if hasattr(self, "cb_faces"):
            self._refresh_face_library()

    def _on_select_target(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a target image or video"), _RECENT_TARGET_DIR or "", _MEDIA_FILE_FILTER,
        )
        if path:
            self._load_target(path)

    def _load_target(self, path: str) -> None:
        global _RECENT_TARGET_DIR
        try:
            render = render_video_preview if is_video(path) else render_image_preview
            pixmap = render(path, THUMBNAIL_SIZE)
        except (OSError, ValueError, cv2.error):
            pixmap = None
        if pixmap is None:
            self.set_status(_("Could not read target image or video"))
            return
        if _PREVIEW is not None:
            _PREVIEW.hide()
        modules.globals.target_path = path
        _RECENT_TARGET_DIR = os.path.dirname(path)
        self.target_label.setPixmap(pixmap)

    def _on_random_face(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        try:
            response = requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            # Download into a staging file and validate there. Writing straight
            # to temp_path would destroy the image currently in use whenever a
            # later fetch comes back bad, and content-type alone does not prove
            # the bytes decode.
            try:
                with open(staging_path, "wb") as f:
                    f.write(response.content)
                pixmap = render_image_preview(staging_path, THUMBNAIL_SIZE)
                if imread_unicode(staging_path) is None:
                    raise ValueError("downloaded image could not be decoded")
                os.replace(staging_path, temp_path)
            except Exception:
                try:
                    os.remove(staging_path)
                except OSError:
                    pass
                raise
            modules.globals.source_path = temp_path
            self.source_label.setPixmap(pixmap)
        except Exception as exc:
            print(f"Failed to fetch random face: {exc}")

    def _on_swap_paths(self) -> None:
        global _RECENT_SOURCE_DIR, _RECENT_TARGET_DIR
        sp = modules.globals.source_path
        tp = modules.globals.target_path
        if not (sp and tp and is_image(sp) and is_image(tp)):
            return
        modules.globals.source_path, modules.globals.target_path = tp, sp
        _RECENT_SOURCE_DIR = os.path.dirname(tp)
        _RECENT_TARGET_DIR = os.path.dirname(sp)
        if _PREVIEW is not None:
            _PREVIEW.hide()
        self.source_label.setPixmap(render_image_preview(tp, THUMBNAIL_SIZE))
        self.target_label.setPixmap(render_image_preview(sp, THUMBNAIL_SIZE))

    def _on_map_faces_toggled(self, value: bool) -> None:
        modules.globals.map_faces = value
        save_switch_states()
        if not value:
            close_mapper_window()

    def _on_enhancer_change(self, choice: str) -> None:
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
        }
        for key in ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"):
            _update_tumbler(key, False)
        selected = key_map.get(choice)
        if selected:
            _update_tumbler(selected, True)
        save_switch_states()

    def _on_transparency_change(self, value: float) -> None:
        modules.globals.opacity = value
        pct = round(value * 100)
        if pct == 0:
            update_status("Transparency set to 0% - Face swapping disabled.")
        elif pct == 100:
            modules.globals.face_swapper_enabled = True
            update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            update_status(f"Transparency set to {pct}%")

    def _on_sharpness_change(self, value: float) -> None:
        modules.globals.sharpness = value
        update_status(f"Sharpness set to {value:.1f}")

    def _on_forehead_change(self, percent: int) -> None:
        modules.globals.forehead_height = (100 - percent) / 100
        if not self.s_forehead.isSliderDown():
            save_switch_states()

    def _schedule_preview(self) -> None:
        if _PREVIEW is not None and _PREVIEW.isVisible():
            _PREVIEW.refresh_timer.start()

    def _on_mouth_mask_change(self, value: float) -> None:
        modules.globals.mouth_mask_size = value
        modules.globals.mouth_mask = value > 0
        if value <= 0:
            modules.globals.show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        modules.globals.show_mouth_mask_box = False
        self._schedule_preview()

    def _on_start(self) -> None:
        if _MAPPER is not None and _MAPPER.isVisible():
            update_status("Please complete pop-up or close it.")
            return
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            if is_image(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_video()
            if modules.globals.source_target_map:
                _open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
            else:
                update_status("No faces found in target")
        else:
            self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        global _RECENT_OUTPUT_DIR
        if is_image(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save image output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.png"),
                _IMAGE_FILE_FILTER,
            )
        elif is_video(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save video output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.mp4"),
                _VIDEO_FILE_FILTER,
            )
        else:
            return
        if path:
            modules.globals.output_path = path
            _RECENT_OUTPUT_DIR = os.path.dirname(path)
            self._start_cb()

    def _on_toggle_preview(self) -> None:
        if _PREVIEW is None:
            return
        if _PREVIEW.isVisible():
            _PREVIEW.hide()
        elif modules.globals.source_path and modules.globals.target_path:
            _PREVIEW.init_for_target()
            _PREVIEW.refresh_frame(0)
            _PREVIEW.show()

    def _on_live_toggle(self) -> None:
        if _live_running():
            self._stop_live()
        else:
            self._on_live()

    def _on_live(self) -> None:
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            update_status("No camera available")
            return
        camera_index = self._camera_indices[idx]
        if _LIVE_MAPPER is not None and _LIVE_MAPPER.isVisible():
            update_status("Source x Target Mapper is already open.")
            _LIVE_MAPPER.raise_()
            return
        if not modules.globals.map_faces:
            if modules.globals.source_path is None:
                update_status("Please select a source image first")
                return
            from modules.face_analyser import get_face_analyser
            from modules.processors.frame.face_swapper import get_face_swapper
            get_face_analyser()
            get_face_swapper()
            self.preview_placeholder.hide()
            preview = _open_webcam_preview(camera_index, self.preview_host)
            if preview.finished:
                self.preview_placeholder.show()
            else:
                self._preview = preview
                preview.closed.connect(self._on_preview_closed)
            self._update_live_status()
        else:
            modules.globals.source_target_map = []
            _open_live_mapper_dialog(camera_index, modules.globals.source_target_map)

    def closeEvent(self, event):
        _save_geometry(self, "main_geometry_v2")
        self._status_timer.stop()
        self._stop_live()
        self._shutdown_translator()
        # Treat OS-level close as Destroy click
        self._destroy_cb()
        event.accept()


def _update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value
    save_switch_states()
    # If we're currently in a live preview, refresh frame processors so
    # toggling enhancers takes effect immediately.
    if _live_running():
        get_frame_processors_modules(modules.globals.frame_processors)


# ─── preview window (still-image / video scrub) ──────────────────────────


class PreviewWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("preview")
        self.setWindowTitle(_("Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self.refresh_frame)
        layout.addWidget(self._slider)
        # Coalesce slider drags so file inference only runs after a pause.
        self.refresh_timer = QTimer(self, interval=150, singleShot=True)
        self.refresh_timer.timeout.connect(self._refresh_visible_frame)

    def _refresh_visible_frame(self) -> None:
        if self.isVisible():
            self.refresh_frame(self._slider.value())

    def init_for_target(self) -> None:
        if is_image(modules.globals.target_path):
            self._slider.hide()
        elif is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self._slider.setRange(0, max(0, total - 1))
            self._slider.setValue(0)
            self._slider.show()

    def refresh_frame(self, frame_number: int = 0) -> None:
        self.refresh_timer.stop()
        if not (modules.globals.source_path and modules.globals.target_path):
            return
        update_status("Processing...")
        if is_image(modules.globals.target_path):
            temp_frame = imread_unicode(modules.globals.target_path)
        else:
            # The scrubber is zero-based and get_video_frame is one-based.
            temp_frame = get_video_frame(modules.globals.target_path, frame_number + 1)
        if temp_frame is None:
            update_status("Could not read target frame")
            return
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        source_frame = imread_unicode(modules.globals.source_path)
        if source_frame is None:
            update_status(
                f"Could not read source image: {modules.globals.source_path}"
            )
            return
        from modules.processors.frame.core import get_frame_processors_modules as _gfpm
        for fp in _gfpm(modules.globals.frame_processors):
            temp_frame = fp.process_frame(get_source_face(source_frame), temp_frame)
        # Fit to current widget size while preserving aspect ratio.
        h, w = temp_frame.shape[:2]
        bound_w = min(PREVIEW_MAX_WIDTH, max(self.width(), PREVIEW_DEFAULT_WIDTH))
        bound_h = min(PREVIEW_MAX_HEIGHT, max(self.height(), PREVIEW_DEFAULT_HEIGHT))
        ratio = min(bound_w / w, bound_h / h)
        new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        temp_frame = cv2.resize(temp_frame, new_size, interpolation=cv2.INTER_LANCZOS4)
        self._image_label.setPixmap(_bgr_to_qpixmap(temp_frame))
        update_status("Processing succeed!")


# ─── webcam preview window ───────────────────────────────────────────────


CAMERA_RETRY_S = 1.0


def reconnecting_frame(width: int, height: int) -> np.ndarray:
    """Shown, and sent to viewers, while a dropped camera is reopened."""
    frame = np.full((max(height, 1), max(width, 1), 3), 28, dtype=np.uint8)
    text = "Be right back"
    scale = max(width, 320) / 640
    (tw, th), _base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(frame, text, ((width - tw) // 2, (height + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (220, 220, 220), 2, cv2.LINE_AA)
    return frame


class _CaptureWorker(QThread):
    """Reads frames from the camera into a bounded queue. Drops on overflow.

    When the camera stops delivering (a phone camera's Wi-Fi drops, a USB
    cable is pulled) it is reopened every CAMERA_RETRY_S through ``reopen``,
    and a "be right back" frame goes out meanwhile instead of the stream
    freezing or the preview closing.
    """

    def __init__(self, cap, capture_queue: queue.Queue, stop_event: threading.Event,
                 reopen: Optional[Callable[[], object]] = None):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event
        self._reopen = reopen
        self.reconnects = 0
        self.reconnecting = False

    @property
    def cap(self):
        return self._cap

    def _reconnect(self) -> bool:
        width = int(getattr(self._cap, "actual_width", 0) or 1280)
        height = int(getattr(self._cap, "actual_height", 0) or 720)
        placeholder = reconnecting_frame(width, height)
        update_status("Camera disconnected, reconnecting...")
        self.reconnecting = True
        try:
            self._cap.release()
        except Exception:
            pass
        while not self._stop.is_set():
            self._put(placeholder)
            if self._stop.wait(CAMERA_RETRY_S):
                return False
            try:
                cap = self._reopen()
            except Exception as exc:
                print(f"[webcam] Reconnect failed: {exc}")
                cap = None
            if cap is not None:
                self._cap = cap
                self.reconnects += 1
                self.reconnecting = False
                update_status("Camera reconnected")
                return True
        return False

    def _put(self, frame) -> None:
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                pass

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                ret, frame = self._cap.read()
            except Exception:
                ret, frame = False, None
            if not ret:
                if self._reopen is None or not self._reconnect():
                    self._stop.set()
                    break
                continue
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass


class _ProcessingWorker(QThread):
    """Pulls raw frames, runs detect/swap/enhance, pushes processed frames."""

    def __init__(self, capture_queue, processed_queue, stop_event, camera_fps: float):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps
        # Read by the UI thread for the status lights.
        self.fps = 0.0
        self.face_hidden = False
        self.face_found = False

    def run(self) -> None:
        frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
        async_swapper = None
        face_lost_at = None
        source_image = None
        last_source_path = None
        reported_source_error = None
        prev_time = time.time()
        fps_update_interval = 0.5
        frame_count = 0
        fps = 0.0
        det_count = 0
        cached_target_face = None
        cached_many_faces = None
        det_interval = max(1, round(self._fps * 0.08))
        tracker = LiveFaceTracker()
        mirrored = modules.globals.live_mirror
        from modules.face_guard import FaceLostGuard

        guard = FaceLostGuard(modules.globals.face_lost_mode)
        guarded_source = None

        while not self._stop.is_set():
            try:
                frame = self._cq.get(timeout=0.05)
            except queue.Empty:
                continue

            temp_frame = frame
            if mirrored != modules.globals.live_mirror:
                mirrored = modules.globals.live_mirror
                tracker.reset()
                cached_many_faces = None
                if async_swapper is not None:
                    async_swapper.clear()
            if mirrored:
                temp_frame = gpu_flip(temp_frame, 1)

            if not modules.globals.map_faces:
                source_path = modules.globals.source_path
                if not source_path:
                    # Clearing the selection also invalidates cached and
                    # in-flight swaps before processing another frame.
                    source_image = None
                    last_source_path = None
                    reported_source_error = None
                    if async_swapper is not None:
                        async_swapper.clear()
                elif source_path != last_source_path:
                    source_frame = imread_unicode(source_path)
                    if source_frame is None:
                        # Clear the cached path along with the image. It keeps
                        # a source that is only transiently unreadable (still
                        # being written, on a volume that just went away) from
                        # being given up on, and it keeps a bad pick from
                        # sticking: with the path cached, A -> unreadable B -> A
                        # never reloaded A, so swapping stayed off. Retrying
                        # every frame is cheap; the message is reported once per
                        # path so it cannot flood the status line.
                        source_image = None
                        last_source_path = None
                        if reported_source_error != source_path:
                            reported_source_error = source_path
                            update_status(
                                f"Could not read source image: {source_path}"
                            )
                    else:
                        last_source_path = source_path
                        reported_source_error = None
                        source_image = get_source_face(source_frame)

                det_count += 1
                refresh = det_count % det_interval == 0
                if modules.globals.many_faces:
                    tracker.reset()
                    cached_target_face = None
                    if refresh:
                        cached_many_faces = detect_many_faces_fast(temp_frame)
                else:
                    cached_many_faces = None
                    cached_target_face = tracker.update(temp_frame, detect_one_face_fast, refresh)

                cached_faces = None
                if cached_many_faces:
                    cached_faces = cached_many_faces
                elif cached_target_face is not None:
                    cached_faces = [cached_target_face]

                # Fast detection skips landmarks. Attach them once per detection
                # cycle while either mask needs them.
                if cached_faces and masking_needs_landmarks():
                    ensure_landmarks(temp_frame, cached_faces)

                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
                        if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
                        if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-SWAPPER":
                        swapped_bboxes = []
                        if modules.globals.many_faces and cached_many_faces:
                            result = temp_frame.copy()
                            for t_face in cached_many_faces:
                                result = fp.swap_face(source_image, t_face, result)
                                if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                    swapped_bboxes.append(t_face.bbox.astype(int))
                            temp_frame = result
                        elif cached_target_face is not None:
                            if modules.globals.live_async_swap:
                                if async_swapper is None:
                                    async_swapper = fp.AsyncLiveSwapper()
                                temp_frame = async_swapper.swap(
                                    source_image, cached_target_face, temp_frame
                                )
                            else:
                                temp_frame = fp.swap_face(
                                    source_image, cached_target_face, temp_frame
                                )
                            if (
                                hasattr(cached_target_face, "bbox")
                                and cached_target_face.bbox is not None
                            ):
                                swapped_bboxes.append(cached_target_face.bbox.astype(int))
                        temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
                    else:
                        temp_frame = fp.process_frame(source_image, temp_frame)

                # Once the face has been gone for a while, or async swap is
                # switched off, the last async result is stale.
                if cached_target_face is not None:
                    face_lost_at = None
                elif face_lost_at is None:
                    face_lost_at = time.monotonic()
                if async_swapper is not None and (
                    not modules.globals.live_async_swap
                    or (
                        face_lost_at is not None
                        and time.monotonic() - face_lost_at > ASYNC_SWAP_FACE_LOSS_GRACE_S
                    )
                ):
                    async_swapper.clear()

                # Never show the real face while a swap is wanted but no face
                # was found in this frame.
                if source_image is not guarded_source:
                    guarded_source = source_image
                    guard.reset()
                if source_image is not None and any(
                    fp.NAME == "DLC.FACE-SWAPPER" for fp in frame_processors
                ):
                    swapped = cached_target_face is not None or bool(cached_many_faces)
                    temp_frame = guard.filter(
                        temp_frame, swapped, time.monotonic(), modules.globals.face_lost_mode
                    )
                    self.face_found = swapped
                    self.face_hidden = guard.hiding
                else:
                    self.face_found = cached_target_face is not None or bool(cached_many_faces)
                    self.face_hidden = False
            else:
                modules.globals.target_path = None
                # Single-face state goes stale while map-faces runs: resume
                # from a fresh detection and a fresh async result.
                tracker.reset()
                cached_target_face = None
                cached_many_faces = None
                if async_swapper is not None:
                    async_swapper.clear()
                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame_v2(temp_frame)
                    elif fp.NAME in ("DLC.FACE-ENHANCER-GPEN256", "DLC.FACE-ENHANCER-GPEN512"):
                        fp_key = fp.NAME.split(".")[-1].lower().replace("-", "_")
                        if modules.globals.fp_ui.get(fp_key, False):
                            temp_frame = fp.process_frame_v2(temp_frame)
                    else:
                        temp_frame = fp.process_frame_v2(temp_frame)

            current_time = time.time()
            frame_count += 1
            if current_time - prev_time >= fps_update_interval:
                fps = frame_count / (current_time - prev_time)
                self.fps = fps
                frame_count = 0
                prev_time = current_time

            if modules.globals.show_fps:
                cv2.putText(
                    temp_frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
                )

            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._pq.put_nowait(temp_frame)
                except queue.Full:
                    pass

        if async_swapper is not None:
            async_swapper.close()


class WebcamPreviewWindow(QWidget):
    """The live preview: a window of its own, or embedded in the live page
    when a parent is given. ``closed`` fires once it has shut down."""

    closed = Signal()

    def __init__(self, camera_index: CameraIndex, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.embedded = parent is not None
        self.finished = False
        self.setObjectName("preview")
        self.setWindowTitle("Live Preview")
        if not self.embedded:
            self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
            _restore_geometry(self, "live_preview_geometry")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        self._cap = VideoCapturer(camera_index)
        req_w, req_h = modules.globals.capture_resolution
        if not self._cap.start(req_w, req_h, 60):
            update_status("Failed to start camera")
            QTimer.singleShot(0, self.close)
            return

        camera_fps = self._cap.actual_fps
        print(
            f"[webcam] Camera running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        self._capture_queue: queue.Queue = queue.Queue(maxsize=2)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()

        def reopen():
            cap = VideoCapturer(camera_index)
            return cap if cap.start(req_w, req_h, 60) else None

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event, reopen
        )
        self._processing_worker = _ProcessingWorker(
            self._capture_queue, self._processed_queue, self._stop_event, camera_fps
        )
        self._capture_worker.start()
        self._processing_worker.start()

        self._vcam = None
        if modules.globals.virtual_camera:
            from modules.virtual_camera import DelayLine, VirtualCameraOutput

            self._vcam = VirtualCameraOutput(camera_fps)
            self._vcam_reported = False
            self._vcam_delay = DelayLine(modules.globals.vcam_delay_ms, max(camera_fps or 30.0, 1.0))

        # Poll at ~2x camera fps so we never block but also don't burn CPU.
        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.close()
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        if modules.globals.ai_label:
            bgr_frame = live_assist.draw_ai_label(bgr_frame)
        if self._vcam is not None:
            self._send_to_virtual_camera(bgr_frame)
        bgr_frame = fit_image_to_size(bgr_frame, self.width(), self.height())
        self._image_label.setPixmap(_bgr_to_qpixmap(bgr_frame))

    def _send_to_virtual_camera(self, bgr_frame: np.ndarray) -> None:
        # Lip-sync delay for the translated voice. Only the virtual camera is
        # delayed: the streamer's own preview stays live.
        self._vcam_delay.set_delay(modules.globals.vcam_delay_ms)
        bgr_frame = self._vcam_delay.push(bgr_frame, time.monotonic())
        if bgr_frame is None:
            return
        ok = self._vcam.send(bgr_frame)
        if self._vcam_reported:
            return
        self._vcam_reported = True
        if ok:
            device = self._vcam.device or "virtual camera"
            print(f"[webcam] Sending live frames to {device}")
            update_status(_("Virtual camera on:") + f" {device}")
        else:
            print(f"[webcam] Virtual camera unavailable: {self._vcam.error}")
            update_status(
                _("Virtual camera unavailable, is OBS Studio 30+ installed?")
                + f" ({self._vcam.error})"
            )
            _show_notice(
                self,
                _("Virtual camera unavailable"),
                _(
                    "The swapped picture could not be sent to the OBS Virtual "
                    "Camera. Install OBS Studio 30 or later from "
                    "<a href=\"https://obsproject.com/\">obsproject.com</a> "
                    "(it does not have to be running), restart the computer, "
                    "and make sure OBS's own virtual camera is stopped. "
                    "Live preview keeps working meanwhile."
                ),
            )

    def status(self) -> dict:
        """For the status lights: camera, face and virtual camera state."""
        capture = getattr(self, "_capture_worker", None)
        processing = getattr(self, "_processing_worker", None)
        cap = capture.cap if capture is not None else getattr(self, "_cap", None)
        vcam = getattr(self, "_vcam", None)
        return {
            "running": not self.finished and processing is not None,
            "reconnecting": bool(capture is not None and capture.reconnecting),
            "size": (int(getattr(cap, "actual_width", 0) or 0), int(getattr(cap, "actual_height", 0) or 0)),
            "fps": processing.fps if processing is not None else 0.0,
            "face_found": bool(processing is not None and processing.face_found),
            "face_hidden": bool(processing is not None and processing.face_hidden),
            "vcam": None if vcam is None else (getattr(self, "_vcam_reported", False), bool(getattr(vcam, "device", None)), getattr(vcam, "error", None)),
        }

    def closeEvent(self, event) -> None:
        if self.finished:
            event.accept()
            return
        self.finished = True
        if not self.embedded:
            _save_geometry(self, "live_preview_geometry")
        # __init__ can bail out before these exist (e.g. the camera fails to open),
        # and closeEvent still runs.
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        # Shutdown has to actually complete. Qt aborts the process when a
        # running QThread is destroyed, and holding a straggler in a module
        # global only moves that abort to interpreter exit. Both loops re-check
        # the stop flag between bounded operations (a camera read, a 50ms queue
        # get, one inference), so waiting terminates; a first-time model load
        # is simply slow, which is what the grace period absorbs quietly.
        for name in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, name, None)
            if worker is None:
                continue
            if not worker.wait(WORKER_SHUTDOWN_GRACE_MS):
                print(
                    f"[webcam] still waiting for {name[1:]} to stop...",
                    flush=True,
                )
                worker.wait()
        vcam = getattr(self, "_vcam", None)
        if vcam is not None:
            vcam.close()
        # Only now: releasing the capture while the capture thread could still
        # be inside cap.read() is not safe.
        worker = getattr(self, "_capture_worker", None)
        # After a reconnect the worker holds a newer capture than self._cap.
        cap = worker.cap if worker is not None else getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        global _WEBCAM_PREVIEW
        if _WEBCAM_PREVIEW is self:
            _WEBCAM_PREVIEW = None
        event.accept()
        self.closed.emit()


def _show_notice(parent: Optional[QWidget], title: str, html: str) -> None:
    """A non-blocking warning box with clickable links."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.RichText)
    box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    box.setText(html)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    box.show()


def _check_gpu(parent: QWidget) -> None:
    if live_assist.gpu_problem() is None:
        return
    _show_notice(
        parent,
        _("Graphics card not in use"),
        _(
            "No NVIDIA GPU answered, so face swapping runs on the CPU and "
            "Live will be very slow. Install the latest NVIDIA driver from "
            "<a href=\"https://www.nvidia.com/drivers/\">nvidia.com/drivers</a> "
            "(it must support CUDA 13.2), restart the computer and open the "
            "app again."
        ),
    )


def _open_webcam_preview(camera_index: CameraIndex, host: Optional[QWidget] = None) -> "WebcamPreviewWindow":
    """Start the live preview, inside ``host``'s layout when given."""
    global _WEBCAM_PREVIEW
    if _WEBCAM_PREVIEW is not None:
        _WEBCAM_PREVIEW.close()
    preview = WebcamPreviewWindow(camera_index, host)
    if host is not None and host.layout() is not None and not preview.finished:
        host.layout().addWidget(preview, 1)
    # The camera may have failed in __init__ (it then closes itself).
    _WEBCAM_PREVIEW = None if preview.finished else preview
    preview.show()
    return preview


# ─── mapper dialogs (image/video + live) ────────────────────────────────


def _make_thumb(cv2_img: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(cv2_img, cv2.COLOR_BGR2RGB)
    size = MAPPER_PREVIEW_SIZE - 6
    image = ImageOps.contain(Image.fromarray(rgb), (size, size), Image.LANCZOS)
    return _pil_to_qpixmap(image)


def _mapped_face(item: dict, kind: str, row: int) -> QLabel:
    label = QLabel(f"{kind[0].upper()}-{row}")
    label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setObjectName("mappedFace")
    if kind in item:
        label.setPixmap(_make_thumb(item[kind]["cv2"]))
    return label


class MapperDialog(QDialog):
    """Source × Target mapper for image / video processing."""

    def __init__(self, start_cb: Callable, mapping: list):
        super().__init__(_MAIN)
        self._start_cb = start_cb
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_WIDTH, min(POPUP_HEIGHT, self.screen().availableGeometry().height() - 64))
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_submit = QPushButton(_("Submit"))
        btn_submit.setObjectName("primary")
        btn_submit.clicked.connect(self._on_submit)
        layout.addWidget(btn_submit, alignment=Qt.AlignmentFlag.AlignCenter)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn = QPushButton(_("Select source image"))
            btn.setFixedWidth(200)
            btn.clicked.connect(lambda _c, n=row: self._select_source(n))
            grid.addWidget(btn, row, 0)

            grid.addWidget(_mapped_face(item, "source", row), row, 1)

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            grid.addWidget(_mapped_face(item, "target", row), row, 3)

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_source(self, row: int) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_source_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row]["source"] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_submit(self) -> None:
        if has_valid_map():
            self.accept()
            _MAIN._select_output_and_start()
        else:
            self.set_status("Atleast 1 source with target is required!")


class LiveMapperDialog(QDialog):
    """Source × Target mapper for live webcam mode."""

    def __init__(self, camera_index: CameraIndex, mapping: list):
        super().__init__(_MAIN)
        self._camera_index = camera_index
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_LIVE_WIDTH, min(POPUP_LIVE_HEIGHT, self.screen().availableGeometry().height() - 64))
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_row = QHBoxLayout()
        for text, slot in (
            (_("Add"), self._on_add),
            (_("Clear"), self._on_clear),
            (_("Submit"), self._on_submit),
        ):
            b = QPushButton(text)
            if slot == self._on_submit:
                b.setObjectName("primary")
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn_s = QPushButton(_("Select source image"))
            btn_s.setFixedWidth(200)
            btn_s.clicked.connect(lambda _c, n=row: self._select_face(n, "source"))
            grid.addWidget(btn_s, row, 0)

            grid.addWidget(_mapped_face(item, "source", row), row, 1)

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            btn_t = QPushButton(_("Select target image"))
            btn_t.setFixedWidth(200)
            btn_t.clicked.connect(lambda _c, n=row: self._select_face(n, "target"))
            grid.addWidget(btn_t, row, 3)

            grid.addWidget(_mapped_face(item, "target", row), row, 4)

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_face(self, row: int, kind: str) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_source_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row][kind] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_add(self) -> None:
        add_blank_map()
        self._rebuild()
        self.set_status("Please provide mapping!")

    def _on_clear(self) -> None:
        for item in self._map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild()
        self.set_status("All mappings cleared!")

    def _on_submit(self) -> None:
        if has_valid_map():
            simplify_maps()
            self.set_status("Mappings successfully submitted!")
            self.accept()
            _open_webcam_preview(self._camera_index)
        else:
            self.set_status("At least 1 source with target is required!")


def _open_mapper_dialog(start_cb: Callable, mapping: list) -> None:
    global _MAPPER
    close_mapper_window()
    _MAPPER = MapperDialog(start_cb, mapping)
    _MAPPER.show()


def _open_live_mapper_dialog(camera_index: CameraIndex, mapping: list) -> None:
    global _LIVE_MAPPER
    close_mapper_window()
    _LIVE_MAPPER = LiveMapperDialog(camera_index, mapping)
    _LIVE_MAPPER.show()


def close_mapper_window() -> None:
    global _MAPPER, _LIVE_MAPPER
    if _MAPPER is not None:
        _MAPPER.close()
        _MAPPER = None
    if _LIVE_MAPPER is not None:
        _LIVE_MAPPER.close()
        _LIVE_MAPPER = None


# ─── entry point ─────────────────────────────────────────────────────────


def _close_live_windows() -> None:
    """Close every window that owns worker threads, so the threads stop."""
    for win in (_WEBCAM_PREVIEW, _LIVE_MAPPER):
        if win is None:
            continue
        try:
            win.close()
        except Exception:
            pass


class _Window:
    """Thin wrapper exposing .mainloop() for core.py compatibility."""

    def __init__(self, app: QApplication, main_window: MainWindow):
        self._app = app
        self._main = main_window

    def mainloop(self) -> None:
        self._main.show()
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _PREVIEW, _LANG, _BRIDGE

    _LANG = LanguageManager(lang)
    if QApplication.instance() is None:
        _APP = QApplication(sys.argv)
    else:
        _APP = QApplication.instance()
    _APP.setStyle("Fusion")
    _APP.setStyleSheet(QSS + _checkbox_qss())
    icon = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "app_icon.png")
    if os.path.isfile(icon):
        from PySide6.QtGui import QIcon

        _APP.setWindowIcon(QIcon(icon))

    _BRIDGE = _UIBridge()
    def _destroy_with_cleanup(*args, **kwargs):
        # core.destroy() ends in a bare quit(), which raises SystemExit and tears
        # the interpreter down without unwinding Qt. Destroying a running QThread
        # is fatal in Qt, so stop the live-preview workers before that happens.
        _close_live_windows()
        return destroy(*args, **kwargs)

    _MAIN = MainWindow(start, _destroy_with_cleanup)
    _PREVIEW = PreviewWindow()

    # Route status updates onto the UI thread regardless of caller.
    _BRIDGE.statusChanged.connect(_MAIN.set_status)
    QTimer.singleShot(800, lambda: _check_gpu(_MAIN))
    QTimer.singleShot(1500, _MAIN.startup_checks)

    return _Window(_APP, _MAIN)
