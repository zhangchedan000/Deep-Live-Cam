"""Where the app keeps its own data: settings, the face library and logs.

The installed app lives in a folder that an update or an uninstall replaces,
so on Windows the data goes to %APPDATA%\\DeepLiveCam instead, where it
survives both. Elsewhere it stays next to the code, as before. DLC_DATA_DIR
overrides the location (tests use it).
"""

from __future__ import annotations

import os
import shutil
import sys

from modules.paths import ROOT_DIR

APP_NAME = "DeepLiveCam"


def _default_dir() -> str:
    override = os.environ.get("DLC_DATA_DIR")
    if override:
        return override
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return os.path.join(os.environ["APPDATA"], APP_NAME)
    return ROOT_DIR


DATA_DIR = _default_dir()


def path(*parts: str) -> str:
    """A path inside the data folder. The folder is created on first use."""
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, *parts)


def log_dir() -> str:
    folder = path("logs")
    os.makedirs(folder, exist_ok=True)
    return folder


def migrate_legacy(app_dir: str = ROOT_DIR) -> list[str]:
    """Bring settings and saved faces over from a portable copy's own folder.

    Only fills gaps: nothing already in the data folder is overwritten.
    Returns what was copied.
    """
    if os.path.abspath(DATA_DIR) == os.path.abspath(app_dir):
        return []
    copied: list[str] = []
    try:
        old = os.path.join(app_dir, "switch_states.json")
        new = path("switch_states.json")
        if os.path.isfile(old) and not os.path.exists(new):
            shutil.copy2(old, new)
            copied.append(new)
        old_faces = os.path.join(app_dir, "faces")
        if os.path.isdir(old_faces):
            new_faces = path("faces")
            os.makedirs(new_faces, exist_ok=True)
            for name in os.listdir(old_faces):
                src = os.path.join(old_faces, name)
                dst = os.path.join(new_faces, name)
                if os.path.isfile(src) and not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    copied.append(dst)
    except OSError:
        pass
    return copied
