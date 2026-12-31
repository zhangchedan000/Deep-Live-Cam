"""App-wide settings of the merged app (feature switches, updates).

Stored as JSON in the data folder. The GitHub token is encrypted with the
Windows user's own key (DPAPI): the file copied to another PC or account
cannot be decrypted there.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from typing import Any, Dict

from modules import appdata

FILE_NAME = "app_settings.json"

DEFAULTS: Dict[str, Any] = {
    "translator_enabled": True,
    "auto_check_update": True,
    "github_token": "",  # encrypted, see protect()/unprotect()
    "vcam_delay_ms": 0,
    "vbcable_declined": False,
    "main_geometry": "",  # QWidget.saveGeometry(), base64 (old narrow layout, unused)
    "main_geometry_v2": "",  # the window since the one-page live layout
    "live_preview_geometry": "",
}


def _file() -> str:
    return appdata.path(FILE_NAME)


def load() -> Dict[str, Any]:
    data = dict(DEFAULTS)
    try:
        with open(_file(), "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        if isinstance(stored, dict):
            for key, default in DEFAULTS.items():
                value = stored.get(key, default)
                if type(value) is type(default):  # bool is not taken for int
                    data[key] = value
    except (OSError, ValueError):
        pass
    data["vcam_delay_ms"] = max(0, min(3000, int(data["vcam_delay_ms"])))
    return data


def save(data: Dict[str, Any]) -> None:
    tmp = _file() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({k: data.get(k, v) for k, v in DEFAULTS.items()}, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, _file())


def update(**changes: Any) -> Dict[str, Any]:
    data = load()
    data.update(changes)
    save(data)
    return data


# ─── token encryption ────────────────────────────────────────────────────

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def _crypt(func_name: str, raw: bytes) -> bytes:
        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        buf = ctypes.create_string_buffer(raw, len(raw))
        blob_in = _Blob(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        blob_out = _Blob()
        func = getattr(crypt32, func_name)
        ok = func(ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out))
        if not ok:
            raise OSError(ctypes.GetLastError(), func_name + " failed")
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            kernel32.LocalFree(blob_out.pbData)

    def protect(text: str) -> str:
        if not text:
            return ""
        return "dpapi:" + base64.b64encode(_crypt("CryptProtectData", text.encode("utf-8"))).decode("ascii")

    def unprotect(stored: str) -> str:
        if not stored:
            return ""
        if stored.startswith("dpapi:"):
            try:
                return _crypt("CryptUnprotectData", base64.b64decode(stored[6:])).decode("utf-8")
            except (OSError, ValueError):
                return ""  # made on another PC or account
        return ""

else:  # development on Linux/macOS: no OS key store, keep it readable

    def protect(text: str) -> str:
        return ("plain:" + text) if text else ""

    def unprotect(stored: str) -> str:
        return stored[6:] if stored.startswith("plain:") else ""


def get_token() -> str:
    return unprotect(load()["github_token"])


def set_token(token: str) -> None:
    update(github_token=protect(token.strip()))
