"""Voice translation fails over to the backup provider."""

import asyncio
import time

import pytest
from PySide6.QtWidgets import QApplication

from live_translator import audio, config, engine as engine_mod, voice_providers
from live_translator.engine import Engine
from tests.translator.test_engine import FakeCapture, FakePlayer


class FakeClient:
    """behaviour: "fatal" (bad key), "down" (keeps reconnecting) or "ok"."""

    behaviours: dict = {}
    made: list = []

    def __init__(self, cfg, on_event, on_status):
        self.provider = voice_providers.provider_of(cfg)
        self.on_status = on_status
        self.input_rate = 16000
        self.sent_bytes = 0
        self._stop = None
        self._loop = None
        FakeClient.made.append(self.provider)

    def feed(self, pcm):
        self.sent_bytes += len(pcm)

    def reconfigure(self, cfg):
        pass

    def stop(self):
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._stop.set)
            except RuntimeError:
                pass

    async def run(self):
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        behaviour = self.behaviours[self.provider]
        self.on_status("connecting", "正在连接翻译服务…")
        if behaviour == "fatal":
            self.on_status("fatal", "连接被拒绝：API Key 无效")
            return
        if behaviour == "down":
            while not self._stop.is_set():
                self.on_status("reconnecting", "网络不通（OSError），1 秒后自动重连…")
                try:
                    await asyncio.wait_for(self._stop.wait(), 0.05)
                except asyncio.TimeoutError:
                    pass
        else:
            self.on_status("live", "翻译中")
            await self._stop.wait()
        self.on_status("stopped", "已停止")


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    mic = {"index": 0, "name": "Mic", "rate": 48000, "channels": 1}
    cable = {"index": 1, "name": "CABLE Input", "rate": 48000, "channels": 2}
    monkeypatch.setattr(audio, "list_devices", lambda rescan=False: ([mic], [cable]))
    monkeypatch.setattr(audio, "Player", FakePlayer)
    monkeypatch.setattr(audio, "Capture", FakeCapture)
    monkeypatch.setattr(config, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(voice_providers, "make_client", FakeClient)
    monkeypatch.setattr(engine_mod, "FAILOVER_AFTER_S", 0.2)
    FakeClient.made = []
    return QApplication.instance() or QApplication([])


def _cfg(**extra):
    cfg = dict(config.DEFAULTS, api_key="k", workspace_id="w", openai_key="sk-x", input_device="Mic",
               output_device="CABLE Input")
    cfg.update(extra)
    return cfg


def _run(app, engine, until, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline and not until():
        app.processEvents()
        time.sleep(0.01)


def _collect(engine):
    events = {"status": [], "failed_over": []}
    engine.status.connect(lambda s, m: events["status"].append(s))
    engine.failed_over.connect(lambda key, text: events["failed_over"].append((key, text)))
    return events


def test_bad_key_switches_to_backup_without_reporting_fatal(fakes):
    FakeClient.behaviours = {"aliyun": "fatal", "openai": "ok"}
    engine = Engine()
    events = _collect(engine)
    engine.start(_cfg(voice_backup_provider="openai"))
    _run(fakes, engine, lambda: "live" in events["status"])
    try:
        assert FakeClient.made == ["aliyun", "openai"]
        assert "fatal" not in events["status"] and events["status"][-1] == "live"
        key, text = events["failed_over"][0]
        assert key == "openai" and "OpenAI" in text and "阿里云" in text
        assert engine.is_running()
    finally:
        engine.stop()
        engine.wait(5)
    fakes.processEvents()
    assert events["status"][-1] == "stopped"


def test_long_outage_switches_to_backup(fakes):
    FakeClient.behaviours = {"aliyun": "down", "openai": "ok"}
    engine = Engine()
    events = _collect(engine)
    engine.start(_cfg(voice_backup_provider="openai"))
    _run(fakes, engine, lambda: "live" in events["status"])
    try:
        assert FakeClient.made == ["aliyun", "openai"] and events["failed_over"]
    finally:
        engine.stop()
        engine.wait(5)


def test_backup_failing_too_is_reported_and_not_switched_back(fakes):
    FakeClient.behaviours = {"aliyun": "fatal", "openai": "fatal"}
    engine = Engine()
    events = _collect(engine)
    engine.start(_cfg(voice_backup_provider="openai"))
    _run(fakes, engine, lambda: "fatal" in events["status"])
    engine.wait(5)
    fakes.processEvents()
    assert FakeClient.made == ["aliyun", "openai"]
    assert events["status"][-1] == "fatal" and len(events["failed_over"]) == 1


@pytest.mark.parametrize("extra", [
    {},  # no backup chosen
    {"voice_backup_provider": "openai", "openai_key": ""},  # backup has no key
    {"voice_backup_provider": "aliyun"},  # same as the primary
])
def test_no_usable_backup_reports_the_error(fakes, extra):
    FakeClient.behaviours = {"aliyun": "fatal", "openai": "ok"}
    engine = Engine()
    events = _collect(engine)
    engine.start(_cfg(**extra))
    _run(fakes, engine, lambda: "fatal" in events["status"])
    engine.wait(5)
    fakes.processEvents()
    assert FakeClient.made == ["aliyun"] and events["status"][-1] == "fatal" and not events["failed_over"]


def test_backup_chosen_while_running_is_used(fakes):
    FakeClient.behaviours = {"aliyun": "down", "openai": "ok"}
    engine_mod.FAILOVER_AFTER_S = 0.4
    engine = Engine()
    events = _collect(engine)
    engine.start(_cfg())
    _run(fakes, engine, lambda: "reconnecting" in events["status"])
    engine.update_settings(_cfg(voice_backup_provider="openai"))
    _run(fakes, engine, lambda: "live" in events["status"])
    try:
        assert FakeClient.made == ["aliyun", "openai"]
    finally:
        engine.stop()
        engine.wait(5)


def test_gpt_comment_translation_uses_the_openai_key():
    from live_translator import comments

    cfg = dict(config.DEFAULTS)
    assert comments.provider_problem(cfg, "openai") == "还没有填写 OpenAI 的 API Key"
    cfg["openai_key"] = "sk-x"
    assert comments.provider_problem(cfg, "openai") == ""
    translator = comments.make_translator("openai", cfg, None, comments.Cache())
    assert translator.endpoint() == (comments.OPENAI_CHAT_URL, "sk-x", comments.OPENAI_TEXT_MODEL)
    cfg["openai_text_model"] = "gpt-next-mini"
    assert translator.endpoint()[2] == "gpt-next-mini"
    assert "OpenAI GPT" in comments.PROVIDER_NAMES["openai"]
