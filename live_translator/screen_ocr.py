"""屏幕识别弹幕：TikTokLive 连不上时，直接"看"直播软件里的评论区。

每秒截一次你框选的屏幕区域（比如 TikTok LIVE Studio 的评论列表），用 Windows 自带的
文字识别（OCR）读出每一行，只把新出现的行当成新评论交给 CommentPipeline 去翻译。

- 文字识别用 Windows 10/11 自带的 Windows.Media.Ocr，不用下载模型，也不上传截图。
  它要求系统装了英语（或其他拉丁文字语言）的识别组件，中文系统一般需要在
  “设置 → 时间和语言 → 语言和区域”里添加“English (United States)”。
- 评论区在滚动，同一条评论会出现在很多帧里，还会因为识别误差每次差一两个字母，
  LineTracker 负责把这些都当成同一条，只报一次。
"""

from __future__ import annotations

import asyncio
import collections
import difflib
import re
import sys
import time
from typing import Callable

# 不是评论的固定文字（直播软件界面上的按钮、提示），识别出来直接丢掉
UI_NOISE = {
    "comments", "comment", "say something", "say something...", "add comment", "add comment...",
    "live chat", "chat", "send", "viewers", "top viewers", "gifts", "rankings",
}
JOINED = re.compile(r"^(?P<name>.{1,40}?)\s+(joined|joined the live|is watching|followed the host|followed|shared the live)\.?$",
                    re.IGNORECASE)
# "name: text"; OCR can turn an underscore in the name into a space ("carlos t: ...")
NAME_SPLIT = re.compile(r"^(?P<name>[^\s:：]{1,24}(?: [^\s:：]{1,12})?)\s*[:：]\s*(?P<text>.+)$")
# OCR often turns the colon after a user name into a full stop: "Jenny_B. hi".
# Only trusted when the name looks like a handle (has _ or a digit).
NAME_DOT = re.compile(r"^(?P<name>[A-Za-z][\w.]{0,28}[_\d][\w]*)\.\s+(?P<text>.+)$")
FULLWIDTH = str.maketrans({"，": ",", "：": ":", "？": "?", "！": "!", "。": ".", "；": ";", "“": '"', "”": '"', "’": "'"})
OCR_CAPABILITY = "Language.OCR~~~en-US~0.0.1.0"


def clean_line(line: str) -> str:
    """Fix what the Chinese OCR engine typically gets wrong on English text."""
    line = " ".join(line.translate(FULLWIDTH).split())
    if not re.search(r"[\u4e00-\u9fff]{2}", line):  # an English line: 丨/| standing alone is the word I
        line = re.sub(r"(?<![^\s,])[丨|](?![^\s,])", "I", line)
        line = re.sub(r"(?<=[A-Za-z0-9 ])Q$", "?", line)  # "TexasQ" -> "Texas?"
    return line.replace(" ,", ",").replace(" ?", "?")


def normalize(line: str) -> str:
    """比较用：小写、去掉标点和多余空格。OCR 常把 l/I/1、O/0 认混，这里也统一掉。"""
    text = line.lower().translate(str.maketrans({"0": "o", "1": "l", "|": "l", "i": "l"}))
    text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text)
    return " ".join(text.split())


def parse_line(line: str) -> tuple[str, str, str] | None:
    """把识别出的一行变成 (类型, 名字, 内容)。不是评论的返回 None。"""
    line = clean_line(line)
    if len(line) < 2 or not re.search(r"[A-Za-z\u00c0-\u024f\u4e00-\u9fff]", line):
        return None
    if line.lower().strip(" .…:") in UI_NOISE:
        return None
    joined = JOINED.match(line)
    if joined:
        verb = joined.group(2).lower()
        return ("follow", joined.group("name"), "") if verb.startswith("followed") else None
    split = NAME_SPLIT.match(line) or NAME_DOT.match(line)
    if split:
        return "comment", split.group("name"), split.group("text").strip()
    return "comment", "", line


class LineTracker:
    """记住最近报过的行，挡掉重复（包括识别误差造成的"差不多一样"）。"""

    def __init__(self, history: int = 400, similarity: float = 0.86):
        self.similarity = similarity
        self._recent: collections.deque[str] = collections.deque(maxlen=history)
        self._recent_set: set[str] = set()
        self._first = True

    def _seen(self, key: str) -> bool:
        if key in self._recent_set:
            return True
        if len(key) < 6:
            return False  # 太短的（hi、lol）没法模糊比较，只认完全相同
        matcher = difflib.SequenceMatcher(None, key, "")
        for old in self._recent:
            if abs(len(old) - len(key)) > max(3, len(key) // 5):
                continue
            matcher.set_seq2(old)
            if matcher.quick_ratio() >= self.similarity and matcher.ratio() >= self.similarity:
                return True
        return False

    def _remember(self, key: str) -> None:
        if len(self._recent) == self._recent.maxlen:
            self._recent_set.discard(self._recent[0])
        self._recent.append(key)
        self._recent_set.add(key)

    def feed(self, lines: list[str], skip_existing: bool = True) -> list[str]:
        """传入这一帧识别出的所有行（从上到下），返回新出现的行。

        第一帧（刚开始识别时屏幕上已经有的评论）只记住、不报，免得一开始刷出一大堆旧评论。
        """
        fresh = []
        for line in lines:
            key = normalize(line)
            if not key or self._seen(key):
                continue
            self._remember(key)
            fresh.append(line)
        if self._first:
            self._first = False
            if skip_existing:
                return []
        return fresh


class OcrUnavailable(Exception):
    pass


def english_ocr_installed() -> bool:
    """True when Windows has the English OCR component (much better on English comments)."""
    if sys.platform != "win32":
        return False
    try:
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine

        return bool(OcrEngine.is_language_supported(Language("en-US")))
    except Exception:
        return False


def install_english_ocr() -> bool:
    """Start installing the English OCR component; Windows asks the user to confirm (UAC).

    Returns False when the request could not be started (or was declined).
    """
    if sys.platform != "win32":
        return False
    import ctypes

    command = (
        "-NoProfile -WindowStyle Hidden -Command "
        f"\"Add-WindowsCapability -Online -Name '{OCR_CAPABILITY}'\""
    )
    result = ctypes.windll.shell32.ShellExecuteW(None, "runas", "powershell.exe", command, None, 0)
    return int(result) > 32


class WindowsOcr:
    """Windows 自带的文字识别。"""

    def __init__(self, language: str = "en-US"):
        if sys.platform != "win32":
            raise OcrUnavailable("屏幕识别弹幕只支持 Windows 10/11。")
        try:
            from winrt.windows.globalization import Language
            from winrt.windows.media.ocr import OcrEngine
        except Exception as exc:
            raise OcrUnavailable(f"文字识别组件加载失败：{exc}") from exc
        engine = None
        try:
            if OcrEngine.is_language_supported(Language(language)):
                engine = OcrEngine.try_create_from_language(Language(language))
        except Exception:
            engine = None
        if engine is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            raise OcrUnavailable(
                "Windows 没有装英文文字识别组件。请到“设置 → 时间和语言 → 语言和区域 → 添加语言”"
                "添加 English (United States)，装好后重新连接弹幕。"
            )
        self.engine = engine
        self.max_side = int(getattr(OcrEngine, "max_image_dimension", 10000) or 10000)

    async def recognize(self, image) -> list[str]:
        """image：PIL 图片。返回从上到下的每一行文字。"""
        from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.storage.streams import DataWriter

        image = prepare(image, self.max_side)
        bgra = image.convert("RGBA").tobytes("raw", "BGRA")
        writer = DataWriter()
        writer.write_bytes(bgra)
        bitmap = SoftwareBitmap(BitmapPixelFormat.BGRA8, image.width, image.height, BitmapAlphaMode.PREMULTIPLIED)
        bitmap.copy_from_buffer(writer.detach_buffer())
        result = await self.engine.recognize_async(bitmap)
        lines = []
        for line in result.lines:
            words = list(line.words)
            top = min((w.bounding_rect.y for w in words), default=0.0)
            lines.append((top, line.text))
        lines.sort(key=lambda item: item[0])
        return [text for _, text in lines]


def prepare(image, max_side: int = 10000):
    """小字放大到便于识别的尺寸。评论文字一般只有十几像素高，放大两倍识别率明显更好。"""
    from PIL import Image

    scale = 2 if max(image.size) * 2 <= max_side else 1
    if scale != 1:
        image = image.resize((image.width * scale, image.height * scale), Image.LANCZOS)
    return image


def grab(region: list[int]):
    """截取屏幕上的一块（x, y, 宽, 高，按整个虚拟桌面的坐标）。"""
    from PIL import ImageGrab

    x, y, w, h = (int(v) for v in region)
    return ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)


def valid_region(region) -> bool:
    return (
        isinstance(region, (list, tuple)) and len(region) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in region)
        and region[2] >= 40 and region[3] >= 40
    )


class ScreenSource:
    """CommentPipeline 的评论来源：屏幕识别。接口和 TikTokSource 一样。"""

    def __init__(self, region, interval: float = 1.0, ocr_factory: Callable | None = None,
                 grabber: Callable | None = None):
        self.region = list(region or [])
        self.interval = max(0.3, float(interval or 1.0))
        self._ocr_factory = ocr_factory or WindowsOcr
        self._grab = grabber or grab
        self._stop: asyncio.Event | None = None
        self._stop_requested = False
        self.tracker = LineTracker()

    def stop(self) -> None:
        self._stop_requested = True
        if self._stop is not None:
            self._stop.set()

    async def run(self, on_item, on_status, skip_existing: bool = True) -> None:
        self._stop = asyncio.Event()
        if self._stop_requested:
            self._stop.set()
        if not valid_region(self.region):
            on_status("fatal", "还没有框选弹幕区域：点「框选弹幕区域」，在屏幕上拖出直播软件的评论列表。")
            return
        try:
            ocr = self._ocr_factory()
        except OcrUnavailable as exc:
            on_status("fatal", str(exc))
            return
        on_status("live", "正在识别屏幕上的弹幕（每秒一次）")
        failing = False
        first = True
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                image = await asyncio.to_thread(self._grab, self.region)
                lines = await ocr.recognize(image)
                if failing:
                    failing = False
                    on_status("live", "正在识别屏幕上的弹幕（每秒一次）")
                for line in self.tracker.feed(lines, skip_existing=skip_existing and first):
                    parsed = parse_line(line)
                    if parsed:
                        on_item(*parsed)
                first = False
            except Exception as exc:
                if not failing:
                    failing = True
                    on_status("reconnecting", f"屏幕识别出错（{type(exc).__name__}），稍后重试…")
            wait = max(0.05, self.interval - (time.monotonic() - started))
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=wait)
            except asyncio.TimeoutError:
                pass
        on_status("stopped", "弹幕已停止")


class AutoSource:
    """先用 TikTok 直连；连不上（出错或超过 grace 秒没连上）就换成屏幕识别，直到停止。"""

    def __init__(self, primary, screen: ScreenSource, grace: float = 30.0):
        self.primary = primary
        self.screen = screen
        self.grace = grace
        self.switched = False
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True
        self.primary.stop()
        self.screen.stop()

    async def run(self, on_item, on_status) -> None:
        state = {"down_since": time.monotonic(), "switch": False, "reason": ""}
        primary_task: asyncio.Task | None = None

        def primary_status(kind: str, message: str) -> None:
            if kind == "live":
                state["down_since"] = None
            elif kind in ("connecting", "reconnecting") and state["down_since"] is None:
                state["down_since"] = time.monotonic()
            if kind == "fatal":
                state["switch"], state["reason"] = True, message
                return
            if kind == "stopped" and state["switch"]:
                return
            on_status(kind, message)

        primary_task = asyncio.create_task(self.primary.run(on_item, primary_status))
        while not primary_task.done():
            down = state["down_since"]
            if down is not None and time.monotonic() - down >= self.grace:
                state["switch"], state["reason"] = True, f"{self.grace:.0f} 秒没连上"
            if state["switch"]:
                break
            await asyncio.wait({primary_task}, timeout=0.5)
        if not primary_task.done():
            self.primary.stop()
            await asyncio.gather(primary_task, return_exceptions=True)
        if self._stopped or not state["switch"]:
            return  # 用户点了停止：直连自己已经报过"已停止"
        if not valid_region(self.screen.region):
            on_status("fatal", f"TikTok 直连失败（{state['reason']}），也没有框选弹幕区域，没法改用屏幕识别。")
            return
        self.switched = True
        on_status("warning", f"TikTok 直连失败（{state['reason'].splitlines()[0][:60]}），已改用屏幕识别弹幕。")
        # 直连失败后才开始识别：屏幕上已有的评论也要显示，不跳过
        await self.screen.run(on_item, on_status, skip_existing=False)
