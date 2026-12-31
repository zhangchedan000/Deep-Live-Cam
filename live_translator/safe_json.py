"""Settings files that survive a crash or a power cut mid-save.

write(): the new content goes to a .tmp file first (flushed to disk), the
current file, if it is valid, becomes the .bak, then the .tmp takes its
place. read(): the file, or the .bak when the file is missing or broken.
So a half-written or corrupted settings file never loses everything.
"""

from __future__ import annotations

import json
import os
from typing import Any


def _parse(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _valid(path: str) -> bool:
    try:
        _parse(path)
        return True
    except (OSError, ValueError):
        return False


def read(path: str) -> Any:
    """The stored data, from the backup if need be; None when there is none."""
    path = os.fspath(path)
    for candidate in (path, path + ".bak"):
        try:
            return _parse(candidate)
        except (OSError, ValueError):
            continue
    return None


def write(path: str, data: Any, **dump_args: Any) -> None:
    path = os.fspath(path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, **dump_args)
        handle.flush()
        os.fsync(handle.fileno())
    if _valid(path):
        os.replace(path, path + ".bak")
    os.replace(tmp, path)
