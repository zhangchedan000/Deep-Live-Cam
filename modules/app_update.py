"""In-app updates from the GitHub releases of this repository.

A release carries:
- update.json  {"version", "runtime", "size", "sha256", "notes"}
- DeepLiveCam-update.zip  the program code only (a few MB)
- the full installer, for when the runtime (Python packages, models) changed

The code package is only applied when its "runtime" matches this install's;
otherwise the user is pointed at the full installer. Downloads are checked
against the size and SHA-256 in update.json before anything is replaced.

The repository may be private: then a GitHub token with read access to it
is needed, which the user enters in Settings (see app_settings).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from modules.paths import ROOT_DIR

REPO = "zhangchedan000/Deep-Live-Cam"
API = f"https://api.github.com/repos/{REPO}"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
MANIFEST_NAME = "update.json"
PACKAGE_NAME = "DeepLiveCam-update.zip"
# What a code package may contain. Anything else in it is ignored.
UPDATABLE = ("run.py", "modules/", "live_translator/", "locales/", "assets/", "使用说明.txt", "Start.bat")

try:
    from modules._build import RUNTIME, VERSION  # written by the build
except Exception:  # running from a source checkout
    VERSION = "dev"
    RUNTIME = "dev"


class UpdateError(Exception):
    """A message for the user (Chinese, shown as is)."""


@dataclass
class Release:
    version: str
    runtime: str
    notes: str
    size: int
    sha256: str
    package_url: str  # API URL of the code package asset
    page_url: str


def parse_version(text: str) -> Optional[Tuple[int, ...]]:
    match = re.fullmatch(r"v?(\d+(?:\.\d+)*)", (text or "").strip())
    return tuple(int(p) for p in match.group(1).split(".")) if match else None


def is_newer(remote: str, local: str = VERSION) -> bool:
    r, l = parse_version(remote), parse_version(local)
    return r is not None and (l is None or r > l)


def _headers(token: str, raw: bool = False) -> dict:
    headers = {
        "Accept": "application/octet-stream" if raw else "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "DeepLiveCam-updater",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _explain(status: int, token: str) -> str:
    if status == 401:
        return "GitHub 密钥无效或已过期，请到「设置 → 软件更新」重新填写。"
    if status in (403, 429):
        return "GitHub 暂时限制了访问次数，请过一会儿再试。"
    if status == 404:
        if not token:
            return "找不到更新。仓库如果是私有的，需要在「设置 → 软件更新」里填 GitHub 密钥。"
        return "找不到更新：密钥可能没有这个仓库的读取权限，或者还没有发布过版本。"
    return f"检查更新失败（GitHub 返回 {status}）。"


def fetch_latest(token: str = "", client=None) -> Release:
    import httpx

    own = client is None
    client = client or httpx.Client(timeout=20.0, follow_redirects=True)
    try:
        try:
            resp = client.get(f"{API}/releases/latest", headers=_headers(token))
        except httpx.HTTPError as exc:
            raise UpdateError(f"连不上 GitHub：{exc}") from exc
        if resp.status_code != 200:
            raise UpdateError(_explain(resp.status_code, token))
        release = resp.json()
        assets = {a.get("name"): a for a in release.get("assets", [])}
        if MANIFEST_NAME not in assets or PACKAGE_NAME not in assets:
            raise UpdateError("最新版本里没有更新包，请到发布页下载完整安装包。")
        try:
            mresp = client.get(assets[MANIFEST_NAME]["url"], headers=_headers(token, raw=True))
            mresp.raise_for_status()
            manifest = json.loads(mresp.content.decode("utf-8"))
        except (httpx.HTTPError, ValueError) as exc:
            raise UpdateError(f"读取更新信息失败：{exc}") from exc
        return Release(
            version=str(manifest.get("version") or release.get("tag_name", "")),
            runtime=str(manifest.get("runtime", "")),
            notes=str(manifest.get("notes") or release.get("body") or ""),
            size=int(manifest.get("size", 0)),
            sha256=str(manifest.get("sha256", "")).lower(),
            package_url=assets[PACKAGE_NAME]["url"],
            page_url=release.get("html_url") or RELEASES_PAGE,
        )
    finally:
        if own:
            client.close()


def needs_full_installer(release: Release, runtime: str = RUNTIME) -> bool:
    return runtime == "dev" or release.runtime != runtime


def download(release: Release, dest: str, token: str = "", progress: Optional[Callable[[int, int], None]] = None,
             client=None) -> str:
    """Download the code package to dest and verify it. Raises UpdateError."""
    import httpx

    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(30.0, read=60.0), follow_redirects=True)
    digest = hashlib.sha256()
    done = 0
    try:
        # GitHub answers with a redirect to its file storage; httpx drops the
        # token on a redirect to another host.
        with client.stream("GET", release.package_url, headers=_headers(token, raw=True)) as resp:
            if resp.status_code != 200:
                raise UpdateError(_explain(resp.status_code, token))
            with open(dest, "wb") as handle:
                for chunk in resp.iter_bytes(1 << 16):
                    handle.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, release.size)
    except httpx.HTTPError as exc:
        raise UpdateError(f"下载更新失败：{exc}") from exc
    finally:
        if own:
            client.close()
    if release.size and done != release.size:
        raise UpdateError("更新包没有下载完整，请重试。")
    if release.sha256 and digest.hexdigest() != release.sha256:
        raise UpdateError("更新包校验失败，为安全起见没有安装。请重试。")
    return dest


def _wanted(name: str) -> bool:
    if name.startswith("/") or ".." in name.split("/"):
        return False
    return any(name == p or (p.endswith("/") and name.startswith(p)) for p in UPDATABLE)


def apply(package: str, app_dir: str = ROOT_DIR) -> int:
    """Copy the package's files over the app. Rolls back if a copy fails.

    Python does not lock .py files, so this works while the app runs; the
    new code takes effect after the restart. Returns the number of files.
    """
    staging = tempfile.mkdtemp(prefix="dlc-update-")
    backup = tempfile.mkdtemp(prefix="dlc-backup-")
    replaced: list[tuple[str, Optional[str]]] = []
    try:
        try:
            with zipfile.ZipFile(package) as zf:
                names = [n for n in zf.namelist() if not n.endswith("/") and _wanted(n)]
                if "run.py" not in names or not any(n.startswith("modules/") for n in names):
                    raise UpdateError("更新包内容不完整，没有安装。")
                for name in names:
                    zf.extract(name, staging)
        except zipfile.BadZipFile as exc:
            raise UpdateError("更新包损坏，没有安装。") from exc
        try:
            for name in names:
                target = os.path.join(app_dir, *name.split("/"))
                saved = None
                if os.path.exists(target):
                    saved = os.path.join(backup, *name.split("/"))
                    os.makedirs(os.path.dirname(saved), exist_ok=True)
                    shutil.copy2(target, saved)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                replaced.append((target, saved))
                shutil.copy2(os.path.join(staging, *name.split("/")), target)
        except OSError as exc:
            for target, saved in reversed(replaced):
                try:
                    if saved:
                        shutil.copy2(saved, target)
                    else:
                        os.remove(target)
                except OSError:
                    pass
            raise UpdateError(f"写入新文件失败，已恢复原来的版本：{exc}") from exc
        return len(names)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)


def restart(app_dir: str = ROOT_DIR) -> None:
    """Start a fresh copy of the app. The caller then quits."""
    launcher = os.path.join(app_dir, "DeepLiveCam.exe")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    if os.path.isfile(launcher):
        subprocess.Popen([launcher], cwd=app_dir, creationflags=flags, close_fds=True)
    else:
        subprocess.Popen([sys.executable, os.path.join(app_dir, "run.py"), *sys.argv[1:]], cwd=app_dir,
                         creationflags=flags, close_fds=True)
