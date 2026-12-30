"""Third-party drivers the live setup needs, found and installed on demand.

- OBS Studio provides "OBS Virtual Camera", the camera TikTok LIVE Studio
  picks up for the swapped picture.
- VB-CABLE provides the virtual microphone the live translator speaks into.

Both are downloaded from their publishers, checked for a valid digital
signature from that publisher, and installed with the Windows admin prompt
(UAC). Nothing here runs anywhere but Windows.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from typing import Callable, Optional, Sequence

OBS_VERSION = "33.1.0"
OBS_URLS = (
    f"https://github.com/obsproject/obs-studio/releases/download/{OBS_VERSION}/"
    f"OBS-Studio-{OBS_VERSION}-Windows-x64-Installer.exe",
    f"https://cdn-fastly.obsproject.com/downloads/OBS-Studio-{OBS_VERSION}-Windows-x64-Installer.exe",
)
OBS_SIGNER = "OBS Project"
OBS_PAGE = "https://obsproject.com/download"
# COM class OBS registers for its DirectShow virtual camera.
OBS_VCAM_CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"

VBCABLE_URLS = ("https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack45.zip",)
VBCABLE_SIGNER = "BUREL VINCENT"
VBCABLE_PAGE = "https://vb-audio.com/Cable/"
_MEDIA_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e96c-e325-11ce-bfc1-08002be10318}"

Progress = Callable[[int, int], None]  # (bytes done, bytes total or 0)


CANCELLED_TEXT = "你在 Windows 的权限确认框里点了「否」，这次没有安装。"


class InstallError(Exception):
    """A message for the user (Chinese, shown as is)."""


class Cancelled(InstallError):
    """The user said no at the Windows admin prompt."""


# ─── detection ───────────────────────────────────────────────────────────


def obs_vcam_installed() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"CLSID\{OBS_VCAM_CLSID}\InprocServer32") as key:
            dll, _ = winreg.QueryValueEx(key, "")
    except OSError:
        return False
    return bool(dll) and os.path.isfile(os.path.expandvars(dll))


def vbcable_installed() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _MEDIA_CLASS)
    except OSError:
        return False
    with root:
        index = 0
        while True:
            try:
                name = winreg.EnumKey(root, index)
            except OSError:
                return False
            index += 1
            try:
                with winreg.OpenKey(root, name) as sub:
                    desc, _ = winreg.QueryValueEx(sub, "DriverDesc")
            except OSError:
                continue
            if "VB-Audio Virtual Cable" in str(desc):
                return True


# ─── download and checks ─────────────────────────────────────────────────


def download(urls: Sequence[str], dest: str, progress: Optional[Progress] = None) -> str:
    """Fetch the first URL that works into dest. Raises InstallError."""
    import httpx

    errors = []
    for url in urls:
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(30.0, read=60.0)) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                done = 0
                with open(dest, "wb") as handle:
                    for chunk in resp.iter_bytes(1 << 16):
                        handle.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
            if total and done != total:
                raise OSError(f"incomplete download {done}/{total}")
            return dest
        except (httpx.HTTPError, OSError) as exc:
            errors.append(f"{url}: {exc}")
    raise InstallError("下载失败，请检查网络后重试。\n" + "\n".join(errors))


def signer_of(path: str) -> str:
    """Subject of a valid Authenticode signature, or "" if it is not valid."""
    if sys.platform != "win32":
        return ""
    script = (
        "$s = Get-AuthenticodeSignature -LiteralPath $env:DLC_SIGNED_FILE; "
        "if ($s.Status -eq 'Valid') { $s.SignerCertificate.Subject }"
    )
    env = dict(os.environ, DLC_SIGNED_FILE=path)
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=60, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


def check_signer(path: str, expected: str) -> None:
    subject = signer_of(path)
    if expected.lower() not in subject.lower():
        raise InstallError("下载的安装文件没有通过数字签名检查，为安全起见没有安装。请稍后重试。")


def run_elevated(exe: str, args: str = "", cwd: Optional[str] = None, timeout_s: int = 900) -> int:
    """Run exe with the admin prompt and wait. Returns its exit code."""
    if sys.platform != "win32":
        raise InstallError("只支持 Windows")
    import ctypes
    from ctypes import wintypes

    class SHELLEXECUTEINFOW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND),
            ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
            ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
            ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
            ("dwHotKey", wintypes.DWORD), ("hIconOrMonitor", wintypes.HANDLE), ("hProcess", wintypes.HANDLE),
        ]

    SEE_MASK_NOCLOSEPROCESS = 0x40
    info = SHELLEXECUTEINFOW()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = SEE_MASK_NOCLOSEPROCESS
    info.lpVerb = "runas"
    info.lpFile = exe
    info.lpParameters = args
    info.lpDirectory = cwd
    info.nShow = 1
    shell32 = ctypes.windll.shell32
    kernel32 = ctypes.windll.kernel32
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        err = ctypes.GetLastError()
        if err == 1223:  # ERROR_CANCELLED
            raise Cancelled(CANCELLED_TEXT)
        raise InstallError(f"无法启动安装程序（错误 {err}）")
    try:
        if kernel32.WaitForSingleObject(info.hProcess, timeout_s * 1000) != 0:
            raise InstallError("安装等待超时")
        code = wintypes.DWORD()
        kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
        return int(code.value)
    finally:
        kernel32.CloseHandle(info.hProcess)


# ─── installers ──────────────────────────────────────────────────────────


def install_obs(progress: Optional[Progress] = None, work_dir: Optional[str] = None) -> None:
    work = work_dir or tempfile.mkdtemp(prefix="dlc-obs-")
    exe = download(OBS_URLS, os.path.join(work, f"OBS-Studio-{OBS_VERSION}-Installer.exe"), progress)
    check_signer(exe, OBS_SIGNER)
    run_elevated(exe, "/S")
    if not obs_vcam_installed():
        raise InstallError("OBS 安装程序已结束，但没有找到 OBS 虚拟摄像头。请到 OBS 官网手动安装。")


def install_vbcable(progress: Optional[Progress] = None, work_dir: Optional[str] = None) -> None:
    work = work_dir or tempfile.mkdtemp(prefix="dlc-vbcable-")
    archive = download(VBCABLE_URLS, os.path.join(work, "VBCABLE_Driver_Pack.zip"), progress)
    target = os.path.join(work, "pack")
    try:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
    except (zipfile.BadZipFile, OSError) as exc:
        raise InstallError(f"虚拟声卡安装包解压失败：{exc}") from exc
    exe = os.path.join(target, "VBCABLE_Setup_x64.exe")
    if not os.path.isfile(exe):
        raise InstallError("虚拟声卡安装包里没有找到安装程序")
    check_signer(exe, VBCABLE_SIGNER)
    # -i install, -h no window. Windows still asks once to trust the driver.
    run_elevated(exe, "-i -h", cwd=target)
    if not vbcable_installed():
        raise InstallError("虚拟声卡没有装上。如果弹出过「是否安装此设备软件」，需要点「安装」。")
