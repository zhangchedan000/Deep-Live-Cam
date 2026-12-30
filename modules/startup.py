"""Start-up chores of the installed app, run before anything heavy loads."""

from __future__ import annotations

import faulthandler
import os
import shutil
import sys
import time
import traceback

from modules import appdata
from modules.paths import ROOT_DIR

LOG_NAME = "app.log"
KEEP_LOGS = 5
_log_file = None


def setup_windowed_logging() -> None:
    """Without a console (pythonw.exe) print() has nowhere to go: send
    stdout/stderr to logs/app.log, keep the last few runs, and show an
    unexpected error in a dialog instead of vanishing silently."""
    global _log_file
    if sys.stdout is not None and sys.stderr is not None:
        # A console (Start.bat) on a non-UTF-8 code page must not crash on a
        # Chinese status message.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(errors="backslashreplace")
            except (AttributeError, ValueError):
                pass
        return
    folder = appdata.log_dir()
    current = os.path.join(folder, LOG_NAME)
    try:
        for i in range(KEEP_LOGS - 1, 0, -1):  # app.log -> app.1.log -> ...
            src = current if i == 1 else os.path.join(folder, f"app.{i - 1}.log")
            dst = os.path.join(folder, f"app.{i}.log")
            if os.path.exists(src):
                os.replace(src, dst)
    except OSError:
        pass
    _log_file = open(current, "a", encoding="utf-8", buffering=1, errors="replace")
    _log_file.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    sys.stdout = sys.stderr = _log_file
    faulthandler.enable(_log_file)
    sys.excepthook = _show_crash


def _show_crash(exc_type, exc, tb) -> None:
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    print(text, flush=True)
    if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
        return
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is not None:
            QMessageBox.critical(
                None, "Deep-Live-Cam 出错了",
                f"{exc_type.__name__}: {exc}\n\n详细信息已写入日志：\n{os.path.join(appdata.log_dir(), LOG_NAME)}",
            )
            return
    except Exception:
        pass
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, f"{exc}\n\n日志：{appdata.log_dir()}", "Deep-Live-Cam 启动失败", 0x10)


def install_insightface_models(app_dir: str = ROOT_DIR) -> bool:
    """insightface only looks for its face detector in ~/.insightface.
    The installer ships it in models/buffalo_l: copy it there once."""
    src = os.path.join(app_dir, "models", "buffalo_l")
    dst = os.path.join(os.path.expanduser("~"), ".insightface", "models", "buffalo_l")
    if not os.path.isdir(src):
        return False
    try:
        os.makedirs(dst, exist_ok=True)
        copied = False
        for name in os.listdir(src):
            target = os.path.join(dst, name)
            if name.endswith(".onnx") and not os.path.exists(target):
                shutil.copy2(os.path.join(src, name), target)
                copied = True
        return copied
    except OSError as exc:
        print(f"[startup] could not copy face detector models: {exc}")
        return False
