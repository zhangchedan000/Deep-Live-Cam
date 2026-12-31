"""Hooking the app up to live streaming software, and the checks before going live.

The swapped picture leaves through the OBS Virtual Camera and the English
voice through the VB-CABLE virtual sound card, so every streaming app is set
up the same way: camera "OBS Virtual Camera", microphone "CABLE Output".
This module finds which of those apps are installed and checks, before going
live, the settings that silently break a stream (no source face, the English
voice going to the speakers, a microphone that is not plugged in).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

VCAM_NAME = "OBS Virtual Camera"
CABLE_OUT = "CABLE Output"  # what streaming apps pick as their microphone
CABLE_IN = "CABLE Input"  # where the translator plays the English voice


@dataclass
class Software:
    key: str
    name: str
    match: tuple[str, ...]  # substrings of the installed program's display name
    page: str
    steps: tuple[str, ...]
    exe: str = ""  # filled in when it is installed


SOFTWARE = (
    Software(
        "tiktok", "TikTok LIVE Studio", ("tiktok live studio",), "https://www.tiktok.com/studio/download",
        (
            f"添加素材 → 摄像头，选择「{VCAM_NAME}」（不要选手机或电脑自带摄像头，那是没换脸的原画面）。",
            f"设置 → 音频 → 麦克风，选择「{CABLE_OUT} (VB-Audio Virtual Cable)」，观众听到的就是英文配音。",
            "画面比例按你的直播间选竖屏或横屏；画面不清楚时到本软件「设置 → 换脸高级」把分辨率调到 1280x720 或更高。",
            "先在本软件点「一键开播」，看到上面三个灯都是绿的，再在 LIVE Studio 里点「开始直播」。",
        ),
    ),
    Software(
        "obs", "OBS Studio", ("obs studio",), "https://obsproject.com/download",
        (
            f"来源 → + → 视频采集设备，设备选「{VCAM_NAME}」。",
            f"来源 → + → 音频输入采集，设备选「{CABLE_OUT} (VB-Audio Virtual Cable)」；混音器里把你自己的麦克风静音，"
            "否则观众会同时听到中文原声。",
            "不要点 OBS 右下角的「启动虚拟摄像机」，那个摄像头已经由本软件在用。",
            "OBS 推流到 TikTok 需要在 TikTok 后台拿推流地址和密钥（有开播权限的账号才有）。",
        ),
    ),
    Software(
        "streamlabs", "Streamlabs Desktop", ("streamlabs",), "https://streamlabs.com/streamlabs-live-streaming-software",
        (
            f"Sources → + → Video Capture Device，选「{VCAM_NAME}」。",
            f"Sources → + → Audio Input Capture，选「{CABLE_OUT} (VB-Audio Virtual Cable)」，并把自己的麦克风静音。",
        ),
    ),
    Software(
        "douyin", "抖音/快手直播伴侣", ("直播伴侣",), "",
        (
            f"添加素材 → 摄像头，选择「{VCAM_NAME}」。",
            f"麦克风选择「{CABLE_OUT} (VB-Audio Virtual Cable)」。",
        ),
    ),
)

OTHER_STEPS = (
    f"任何能选摄像头和麦克风的软件都能用（Zoom、浏览器里的网页直播等）：摄像头选「{VCAM_NAME}」，麦克风选「{CABLE_OUT}」。",
    "只能抓窗口、选不了摄像头的软件：用「窗口捕获」抓本软件直播页上的画面（效果差一些，鼠标别挡在画面上）。",
    "你自己要听英文配音：在「设置 → 直播同传 → 设置」里把「同时监听」选成耳机（别选音箱，会被麦克风再收进去）。",
)


def _registry_programs() -> list[tuple[str, str]]:
    """(display name, exe path or "") of installed programs, from the uninstall keys."""
    if sys.platform != "win32":
        return []
    import winreg

    found = []
    roots = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, path in roots:
        try:
            root = winreg.OpenKey(hive, path)
        except OSError:
            continue
        with root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                try:
                    with winreg.OpenKey(root, winreg.EnumKey(root, i)) as key:
                        name = str(winreg.QueryValueEx(key, "DisplayName")[0])
                        exe = ""
                        for value in ("DisplayIcon", "InstallLocation"):
                            try:
                                exe = str(winreg.QueryValueEx(key, value)[0])
                            except OSError:
                                continue
                            if exe:
                                break
                except OSError:
                    continue
                found.append((name, _exe_from(exe)))
    return found


def _exe_from(value: str) -> str:
    value = value.strip().strip('"')
    if "," in value and not os.path.exists(value):
        value = value.rsplit(",", 1)[0].strip().strip('"')
    if value.lower().endswith(".exe") and os.path.exists(value):
        return value
    return ""


def detect(programs: Optional[list[tuple[str, str]]] = None) -> list[Software]:
    """The streaming apps, each with exe set when installed (exe "-" when installed but not launchable)."""
    programs = _registry_programs() if programs is None else programs
    result = []
    for soft in SOFTWARE:
        exe = ""
        for name, path in programs:
            if any(m in name.lower() for m in soft.match):
                exe = path or exe or "-"
                if path:
                    break
        result.append(Software(soft.key, soft.name, soft.match, soft.page, soft.steps, exe))
    return result


def launch(soft: Software) -> bool:
    if not soft.exe or soft.exe == "-" or sys.platform != "win32":
        return False
    try:
        os.startfile(soft.exe)  # type: ignore[attr-defined]
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- checks


@dataclass
class Check:
    level: str  # "ok", "warning" (works but not for streaming) or "error" (will not work)
    text: str
    fix: str = ""  # label of the one-click fix, if there is one
    action: Optional[Callable[[], None]] = field(default=None, repr=False)


def pick_microphone(inputs: list[str]) -> str:
    """A real microphone: not a virtual cable and not the phone camera's mic, when there is a choice."""
    from live_translator import audio

    real = [n for n in inputs if not audio.looks_like_virtual_cable(n)]
    preferred = [n for n in real if "iriun" not in n.lower() and "webcam" not in n.lower()]
    return (preferred or real or [""])[0]


def run_checks(
    *,
    source_face: str,
    virtual_camera: bool,
    vcam_installed: bool,
    translator_on: bool,
    cable_installed: bool,
    cfg: Optional[dict],
    inputs: list[str],
    outputs: list[str],
    voice_problem: str = "",
    comment_problem: str = "",
    backup_problem: str = "",
) -> list[Check]:
    """Everything to look at before going live; no side effects."""
    checks: list[Check] = []
    if source_face and os.path.isfile(source_face):
        checks.append(Check("ok", "换脸照片已选好"))
    else:
        checks.append(Check("error", "还没选要换成的脸：在「换脸设置」里点「选择换脸照片」"))
    if not vcam_installed:
        checks.append(Check("error", "没有 OBS 虚拟摄像头，直播软件收不到换脸画面：到「设置 → 常规」安装 OBS"))
    elif not virtual_camera:
        checks.append(Check("error", f"「输出到虚拟摄像头」没打开，直播软件的「{VCAM_NAME}」会是黑屏", "打开"))
    else:
        checks.append(Check("ok", f"换脸画面会送到「{VCAM_NAME}」"))
    if not translator_on or cfg is None:
        return checks
    if not cable_installed:
        checks.append(Check("error", "没有虚拟声卡 VB-CABLE，英文配音进不了直播软件：到「设置 → 常规」安装（装完重启电脑）"))
    output = cfg.get("output_device", "")
    if output.startswith(CABLE_IN):
        checks.append(Check("ok", f"英文配音会送到「{CABLE_IN}」，直播软件麦克风选「{CABLE_OUT}」"))
    elif any(o.startswith(CABLE_IN) for o in outputs):
        where = output or "系统默认扬声器"
        checks.append(Check("error", f"英文配音现在播到「{where}」，观众听不到", f"改成 {CABLE_IN}"))
    mic = cfg.get("input_device", "")
    from live_translator import audio

    if mic and audio.looks_like_virtual_cable(mic):
        checks.append(Check("error", f"翻译的麦克风选成了虚拟声卡「{mic}」，收不到你说话", "换成真麦克风"))
    elif mic and mic not in inputs:
        checks.append(Check("error", f"翻译的麦克风「{mic}」现在没接上", "换成已接上的麦克风"))
    elif not inputs:
        checks.append(Check("error", "电脑上没有找到任何麦克风"))
    else:
        checks.append(Check("ok", f"翻译用麦克风：{mic or inputs[0] + '（系统默认）'}"))
    monitor = cfg.get("monitor_device", "")
    if monitor and audio.looks_like_virtual_cable(monitor):
        checks.append(Check("warning", f"「同时监听」选成了「{monitor}」，英文会重复送进直播软件", "关掉监听"))
    if voice_problem:
        checks.append(Check("error", f"同传账号没填好：{voice_problem}"))
    if comment_problem:
        checks.append(Check("warning", f"弹幕：{comment_problem}"))
    if not cfg.get("voice_backup_provider"):
        checks.append(Check("warning", "没设置备用翻译服务：主服务断了就没有英文了（「设置 → 直播同传 → 设置」里选备用服务）"))
    elif backup_problem:
        checks.append(Check("warning", f"备用翻译服务还用不了，主服务断了不会自动切换：{backup_problem}"))
    return checks


def blocking(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.level == "error"]
