"""Checks before going live, and the window that hooks the app up to streaming software."""

import pytest

from modules import live_connect
from modules.live_connect import run_checks
from tests.test_app_shell import _main_window, data_dir  # noqa: F401  (fixture)

MIC = "麦克风 (JBL PS3500)"
INPUTS = [MIC, "麦克风 (Iriun Webcam)", "CABLE Output (VB-Audio Virtual Cable)"]
OUTPUTS = ["CABLE Input (VB-Audio Virtual Cable)", "扬声器 (JBL PS3500)"]


@pytest.fixture
def face(tmp_path):
    path = tmp_path / "face.jpg"
    path.write_bytes(b"x")
    return str(path)


def good_cfg(**changes):
    cfg = {"input_device": MIC, "output_device": OUTPUTS[0], "monitor_device": "",
           "voice_backup_provider": "openai"}
    cfg.update(changes)
    return cfg


def checks_for(face, cfg=None, **changes):
    args = dict(source_face=face, virtual_camera=True, vcam_installed=True, translator_on=True,
                cable_installed=True, cfg=cfg if cfg is not None else good_cfg(), inputs=INPUTS, outputs=OUTPUTS)
    args.update(changes)
    return run_checks(**args)


def test_everything_set_up_has_no_problems(face):
    checks = checks_for(face)
    assert [c.level for c in checks] == ["ok"] * len(checks)


def test_english_going_to_the_speakers_is_an_error_with_a_fix(face):
    """What the streaming PC actually had: the stream would have been silent."""
    checks = checks_for(face, good_cfg(output_device="扬声器 (JBL PS3500)"))
    [bad] = live_connect.blocking(checks)
    assert "扬声器" in bad.text and bad.fix == "改成 CABLE Input"


def test_unplugged_microphone_is_an_error(face):
    [bad] = live_connect.blocking(checks_for(face, good_cfg(input_device="麦克风 (3- S21)")))
    assert "没接上" in bad.text and bad.fix


def test_cable_as_microphone_and_monitor(face):
    checks = checks_for(face, good_cfg(input_device=INPUTS[2], monitor_device=OUTPUTS[0]))
    assert [c.fix for c in checks if c.level != "ok"] == ["换成真麦克风", "关掉监听"]


def test_no_face_no_vcam(face):
    errors = live_connect.blocking(checks_for("", virtual_camera=False))
    assert [e.fix for e in errors] == ["", "打开"]
    assert "OBS" in live_connect.blocking(checks_for(face, vcam_installed=False))[0].text


def test_without_translator_only_the_picture_is_checked(face):
    checks = checks_for(face, translator_on=False, cfg=None)
    assert len(checks) == 2 and all(c.level == "ok" for c in checks)


def test_account_and_backup_problems(face):
    checks = checks_for(face, good_cfg(voice_backup_provider=""), voice_problem="请先填写 API Key")
    assert [c.level for c in checks if c.level != "ok"] == ["error", "warning"]


def test_pick_microphone_prefers_a_real_one():
    assert live_connect.pick_microphone(INPUTS) == MIC
    assert live_connect.pick_microphone(["CABLE Output", "麦克风 (Iriun Webcam)"]) == "麦克风 (Iriun Webcam)"
    assert live_connect.pick_microphone([]) == ""


def test_detect_installed_software():
    found = {s.key: s.exe for s in live_connect.detect([("OBS Studio", "C:/obs/obs64.exe"),
                                                        ("TikTok LIVE Studio 0.80", ""), ("Steam", "")])}
    assert found == {"tiktok": "-", "obs": "C:/obs/obs64.exe", "streamlabs": "", "douyin": ""}


def test_dialog_fix_button_reruns_checks(face):
    from PySide6.QtWidgets import QApplication, QPushButton

    from modules.live_connect_ui import LiveConnectDialog

    QApplication.instance() or QApplication([])
    state = {"output": "扬声器 (JBL PS3500)"}

    def checks():
        found = checks_for(face, good_cfg(output_device=state["output"]))
        for c in found:
            if c.fix:
                c.action = lambda: state.update(output=OUTPUTS[0])
        return found

    dialog = LiveConnectDialog(None, checks, go_live=True, software=live_connect.detect([]))
    try:
        assert dialog.anyway_btn.text() == "仍然开播"
        [fix] = [b for b in dialog.findChildren(QPushButton) if b.text() == "改成 CABLE Input"]
        fix.click()
        assert state["output"] == OUTPUTS[0]
        assert not live_connect.blocking(dialog.checks)
        assert dialog.anyway_btn.text() == "开播"
        assert dialog.tabs.count() == len(live_connect.SOFTWARE) + 1
    finally:
        dialog.deleteLater()


def test_go_live_stops_when_the_user_backs_out(data_dir, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])
    window = _main_window(ui)
    started = []
    try:
        monkeypatch.setattr(window, "_on_live", lambda: started.append("face"))
        monkeypatch.setattr(window, "show_live_connect", lambda go_live=False: False)
        window._on_go_live()  # offscreen Linux: no OBS camera, no face -> errors
        assert started == []
        monkeypatch.setattr(window, "show_live_connect", lambda go_live=False: True)
        window._on_go_live()
        assert started == ["face"]
    finally:
        window.deleteLater()


def test_backup_chosen_but_without_a_key_is_still_flagged(face):
    checks = checks_for(face, backup_problem="请先填写 OpenAI 的 API Key。")
    [warn] = [c for c in checks if c.level != "ok"]
    assert warn.level == "warning" and "OpenAI" in warn.text
