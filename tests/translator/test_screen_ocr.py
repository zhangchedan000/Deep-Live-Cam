"""Screen-capture comment source: parsing, de-duplication, the auto fallback."""

import asyncio

import pytest

from live_translator import config, engine, screen_ocr
from live_translator.screen_ocr import AutoSource, LineTracker, ScreenSource, parse_line


def test_parse_line_splits_name_and_skips_interface_text():
    assert parse_line("mike_77: how much is this?") == ("comment", "mike_77", "how much is this?")
    assert parse_line("does it come in blue") == ("comment", "", "does it come in blue")
    assert parse_line("Sarah followed the host") == ("follow", "Sarah", "")
    assert parse_line("jenny joined") is None
    assert parse_line("Say something...") is None
    assert parse_line("12") is None
    assert parse_line("•") is None


def test_tracker_skips_what_was_on_screen_and_ocr_jitter():
    tracker = LineTracker()
    assert tracker.feed(["old one: hello", "old two: nice"]) == []  # already there when we started
    # The list scrolls: old lines move up, one new line appears. OCR misreads a letter.
    assert tracker.feed(["old two: nlce", "anna: where do you ship from?"]) == ["anna: where do you ship from?"]
    assert tracker.feed(["anna: where do you shlp from?", "bob: lol"]) == ["bob: lol"]
    assert tracker.feed(["bob: lol", "carl: wow"]) == ["carl: wow"]
    # Same short text later from someone else still counts once while remembered.
    assert tracker.feed(["dan: lol"]) == ["dan: lol"]


def test_tracker_can_report_existing_lines():
    assert LineTracker().feed(["a: first comment"], skip_existing=False) == ["a: first comment"]


class FakeOcr:
    def __init__(self, frames):
        self.frames = list(frames)

    async def recognize(self, image):
        return self.frames.pop(0) if self.frames else []


def _run_source(source, until_items, timeout=3.0):
    items, statuses = [], []

    async def main():
        task = asyncio.create_task(source.run(lambda *a: items.append(a), lambda k, m: statuses.append((k, m))))
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while loop.time() < end and len(items) < until_items and not task.done():
            await asyncio.sleep(0.02)
        source.stop()
        await asyncio.wait_for(task, 3)

    asyncio.run(main())
    return items, statuses


def test_screen_source_reports_new_comments_only():
    frames = [["a: old"], ["a: old", "b: is it cotton?"], ["b: is it cotton?", "c: hi"]]
    source = ScreenSource([0, 0, 300, 400], interval=0.3, ocr_factory=lambda: FakeOcr(frames),
                          grabber=lambda region: object())
    items, statuses = _run_source(source, 2)
    assert items == [("comment", "b", "is it cotton?"), ("comment", "c", "hi")]
    assert statuses[0][0] == "live" and statuses[-1][0] == "stopped"


def test_screen_source_needs_a_region_and_ocr():
    _, statuses = _run_source(ScreenSource([]), 1)
    assert statuses[-1][0] == "fatal" and "框选" in statuses[-1][1]

    def no_ocr():
        raise screen_ocr.OcrUnavailable("没有英文识别组件")

    _, statuses = _run_source(ScreenSource([0, 0, 100, 100], ocr_factory=no_ocr), 1)
    assert statuses[-1] == ("fatal", "没有英文识别组件")


class FakeTikTok:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self._stop = None

    def stop(self):
        if self._stop is not None:
            self._stop.set()

    async def run(self, on_item, on_status):
        self._stop = asyncio.Event()
        on_status("connecting", "正在连接…")
        if self.behaviour == "fatal":
            on_status("fatal", "找不到 TikTok 用户")
            return
        if self.behaviour == "live":
            on_status("live", "已连上")
            on_item("comment", "tt", "from tiktok")
        await self._stop.wait()
        on_status("stopped", "弹幕已停止")


def _screen(frames=([["z: on screen"]])):
    return ScreenSource([0, 0, 300, 300], interval=0.3, ocr_factory=lambda: FakeOcr(list(frames)),
                        grabber=lambda region: object())


def test_auto_switches_to_screen_when_tiktok_fails():
    source = AutoSource(FakeTikTok("fatal"), _screen())
    items, statuses = _run_source(source, 1)
    assert source.switched and items == [("comment", "z", "on screen")]  # existing lines shown
    kinds = [k for k, _ in statuses]
    assert "fatal" not in kinds and "warning" in kinds and kinds[-1] == "stopped"


def test_auto_switches_after_grace_when_tiktok_never_connects():
    source = AutoSource(FakeTikTok("hang"), _screen(), grace=0.2)
    items, _ = _run_source(source, 1)
    assert source.switched and items


def test_auto_keeps_tiktok_when_it_works():
    source = AutoSource(FakeTikTok("live"), _screen(), grace=0.2)
    items, statuses = _run_source(source, 1, timeout=0.6)
    assert not source.switched and items == [("comment", "tt", "from tiktok")]
    assert [k for k, _ in statuses].count("stopped") == 1


def test_auto_without_region_reports_why():
    source = AutoSource(FakeTikTok("fatal"), ScreenSource([]))
    _, statuses = _run_source(source, 1)
    assert statuses[-1][0] == "fatal" and "框选" in statuses[-1][1]


@pytest.mark.parametrize("cfg, kind, problem", [
    ({"comment_source": "tiktok", "tiktok_username": "me"}, "TikTokSource", ""),
    ({"comment_source": "tiktok"}, "TikTokSource", "用户名"),
    ({"comment_source": "screen", "ocr_region": [0, 0, 200, 300]}, "ScreenSource", ""),
    ({"comment_source": "screen"}, "ScreenSource", "框选"),
    ({"comment_source": "auto", "tiktok_username": "me"}, "AutoSource", ""),
    ({"comment_source": "auto", "ocr_region": [0, 0, 200, 300]}, "ScreenSource", ""),
    ({"comment_source": "auto"}, "AutoSource", "框选"),
])
def test_source_choice(cfg, kind, problem):
    cfg = dict(config.DEFAULTS, **cfg)
    found = engine.comment_source_problem(cfg)
    assert (problem in found) if problem else found == ""
    if not found:
        assert type(engine.make_comment_source(cfg)).__name__ == kind


def test_region_picker_returns_the_dragged_rectangle():
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from live_translator.region_picker import RegionPicker

    QApplication.instance() or QApplication([])
    picker = RegionPicker()
    picked, cancelled = [], []
    picker.picked.connect(picked.append)
    picker.cancelled.connect(lambda: cancelled.append(True))
    picker.show()
    origin = picker.geometry().topLeft()
    QTest.mousePress(picker, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    QTest.mouseMove(picker, QPoint(15, 15))
    QTest.mouseRelease(picker, Qt.MouseButton.LeftButton, pos=QPoint(20, 20))
    assert picked == [] and picker.isVisible()  # too small: keep picking
    QTest.mousePress(picker, Qt.MouseButton.LeftButton, pos=QPoint(100, 50))
    QTest.mouseMove(picker, QPoint(200, 200))
    QTest.mouseRelease(picker, Qt.MouseButton.LeftButton, pos=QPoint(400, 450))
    x, y, w, h = picked[0]
    assert (x - origin.x(), y - origin.y()) == (100, 50) and abs(w - 300) <= 1 and abs(h - 400) <= 1
    assert not cancelled

    second = RegionPicker()
    second.cancelled.connect(lambda: cancelled.append(True))
    second.show()
    QTest.keyClick(second, Qt.Key.Key_Escape)
    assert cancelled == [True]


class TestOcrCleanup:
    """What the Chinese OCR engine produced on the streaming PC from English comments."""

    def test_question_mark_read_as_q(self):
        assert screen_ocr.parse_line("mike77: how much is shipping to TexasQ") == (
            "comment", "mike77", "how much is shipping to Texas?")

    def test_colon_read_as_full_stop(self):
        assert screen_ocr.parse_line("Jenny_B. does it come in size MQ") == (
            "comment", "Jenny_B", "does it come in size M?")

    def test_plain_sentence_with_full_stop_is_not_a_name(self):
        assert screen_ocr.parse_line("Hi. how are you") == ("comment", "", "Hi. how are you")

    def test_underscore_read_as_space_and_vertical_bar_as_i(self):
        assert screen_ocr.parse_line("carlos t: this looks great ， 丨 just ordered two") == (
            "comment", "carlos t", "this looks great, I just ordered two")

    def test_chinese_line_untouched(self):
        assert screen_ocr.clean_line("大家好丨谢谢") == "大家好丨谢谢"

    def test_english_ocr_not_offered_off_windows(self):
        assert not screen_ocr.english_ocr_installed()
        assert not screen_ocr.install_english_ocr()
