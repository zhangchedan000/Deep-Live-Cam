"""Merged app: data folder, settings, lip-sync delay, updater, tabs."""

import hashlib
import io
import json
import os
import zipfile

import httpx
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    from modules import appdata

    folder = tmp_path / "data"
    monkeypatch.setattr(appdata, "DATA_DIR", str(folder))
    return folder


# ── data folder and settings ──────────────────────────────────────────────


def test_migrate_legacy_fills_gaps_only(tmp_path, data_dir):
    from modules import appdata

    app = tmp_path / "app"
    (app / "faces").mkdir(parents=True)
    (app / "switch_states.json").write_text('{"a": 1}')
    (app / "faces" / "one.jpg").write_bytes(b"x")
    data_dir.mkdir()
    (data_dir / "faces").mkdir()
    (data_dir / "faces" / "one.jpg").write_bytes(b"keep")
    copied = appdata.migrate_legacy(str(app))
    assert (data_dir / "switch_states.json").read_text() == '{"a": 1}'
    assert (data_dir / "faces" / "one.jpg").read_bytes() == b"keep"
    assert len(copied) == 1


def test_settings_roundtrip_and_validation(data_dir):
    from modules import app_settings

    assert app_settings.load()["translator_enabled"] is True
    app_settings.update(translator_enabled=False, vcam_delay_ms=99999)
    cfg = app_settings.load()
    assert cfg["translator_enabled"] is False
    assert cfg["vcam_delay_ms"] == 3000
    (data_dir / app_settings.FILE_NAME).write_text('{"vcam_delay_ms": true, "auto_check_update": "x"}')
    cfg = app_settings.load()
    assert cfg["vcam_delay_ms"] == 0 and cfg["auto_check_update"] is True


def test_token_is_not_stored_in_clear_text_on_windows(data_dir):
    from modules import app_settings

    app_settings.set_token("  github_pat_secret  ")
    assert app_settings.get_token() == "github_pat_secret"
    stored = json.loads((data_dir / app_settings.FILE_NAME).read_text())["github_token"]
    if os.name == "nt":
        assert "github_pat_secret" not in stored


# ── lip-sync delay ────────────────────────────────────────────────────────


def test_delay_line_holds_frames_back():
    from modules.virtual_camera import DelayLine

    line = DelayLine(1000, max_fps=8)
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(40)]
    out = [line.push(f, i * 0.125) for i, f in enumerate(frames)]  # exact in binary
    assert all(o is None for o in out[:8])
    assert int(out[8][0, 0, 0]) == 0 and int(out[20][0, 0, 0]) == 12
    assert len(line._frames) <= 10  # bounded memory
    line.set_delay(0)
    assert line.push(frames[39], 9.9) is frames[39]


# ── updater ───────────────────────────────────────────────────────────────


def _package(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _client(package: bytes, status=200, runtime="rt1"):
    manifest = {"version": "v1.2.3", "runtime": runtime, "size": len(package),
                "sha256": hashlib.sha256(package).hexdigest(), "notes": "fixes"}
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/releases/latest"):
            if status != 200:
                return httpx.Response(status)
            return httpx.Response(200, json={"tag_name": "v1.2.3", "html_url": "https://x/rel", "assets": [
                {"name": "update.json", "url": "https://api.github.com/a/1"},
                {"name": "DeepLiveCam-update.zip", "url": "https://api.github.com/a/2"},
            ]})
        if request.url.path == "/a/1":
            return httpx.Response(200, content=json.dumps(manifest).encode())
        if request.url.path == "/a/2":
            return httpx.Response(200, content=package)
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_fetch_download_and_apply(tmp_path):
    from modules import app_update

    package = _package({"run.py": "new", "modules/x.py": "x = 2", "python/evil.dll": "no", "../up.txt": "no"})
    client, seen = _client(package)
    release = app_update.fetch_latest("tok", client=client)
    assert release.version == "v1.2.3" and release.runtime == "rt1"
    assert seen[0].headers["Authorization"] == "Bearer tok"
    assert app_update.is_newer(release.version, "v1.2.2")
    assert not app_update.is_newer(release.version, "v1.2.3")
    assert not app_update.needs_full_installer(release, runtime="rt1")
    assert app_update.needs_full_installer(release, runtime="rt0")
    dest = tmp_path / "pkg.zip"
    app_update.download(release, str(dest), "tok", client=client)
    app = tmp_path / "app"
    (app / "modules").mkdir(parents=True)
    (app / "run.py").write_text("old")
    assert app_update.apply(str(dest), str(app)) == 2
    assert (app / "run.py").read_text() == "new"
    assert (app / "modules" / "x.py").read_text() == "x = 2"
    assert not (app / "python").exists() and not (tmp_path / "up.txt").exists()


def test_corrupt_download_is_rejected(tmp_path):
    from modules import app_update

    client, _ = _client(_package({"run.py": "new", "modules/x.py": ""}))
    release = app_update.fetch_latest(client=client)
    release.sha256 = "0" * 64
    with pytest.raises(app_update.UpdateError, match="校验"):
        app_update.download(release, str(tmp_path / "p.zip"), client=client)


@pytest.mark.parametrize("status,token,needle", [(401, "t", "过期"), (404, "", "私有"), (404, "t", "权限")])
def test_errors_are_explained(status, token, needle):
    from modules import app_update

    client, _ = _client(b"", status=status)
    with pytest.raises(app_update.UpdateError, match=needle):
        app_update.fetch_latest(token, client=client)


def test_failed_apply_rolls_back(tmp_path, monkeypatch):
    from modules import app_update

    pkg = tmp_path / "p.zip"
    pkg.write_bytes(_package({"run.py": "new", "modules/a.py": "a", "modules/b.py": "b"}))
    app = tmp_path / "app"
    (app / "modules").mkdir(parents=True)
    (app / "run.py").write_text("old")
    real_copy = app_update.shutil.copy2
    calls = {"n": 0}

    def flaky(src, dst, *a, **k):
        if str(dst).endswith("b.py") and "dlc-update" in str(src):
            raise OSError("disk full")
        calls["n"] += 1
        return real_copy(src, dst, *a, **k)

    monkeypatch.setattr(app_update.shutil, "copy2", flaky)
    with pytest.raises(app_update.UpdateError, match="恢复"):
        app_update.apply(str(pkg), str(app))
    assert (app / "run.py").read_text() == "old"
    assert not (app / "modules" / "a.py").exists()


# ── window tabs ───────────────────────────────────────────────────────────


def _main_window(ui):
    from unittest.mock import patch

    with patch.object(ui, "get_available_cameras", return_value=([0], ["Camera"])), \
            patch.object(ui, "load_switch_states"):
        return ui.MainWindow(lambda: None, lambda: None)


def test_live_page_holds_face_swap_and_translator(data_dir, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])
    window = _main_window(ui)
    try:
        assert [window.tabs.tabText(i) for i in range(3)] == ["直播", "离线换脸", "设置"]
        assert window._translator is None  # built right after the window shows
        window._ensure_translator()
        tr = window._translator
        assert tr is not None and tr.embedded
        # Its live controls sit on the live page; its tabs keep only settings.
        assert window.translator_area.isAncestorOf(tr.start_btn)
        assert window.comments_host.isAncestorOf(tr.comment_btn)
        assert tr.tabs.indexOf(tr.live_page) == -1 and tr.tabs.tabText(0) == "术语表"
        assert window.tabs.widget(0).isAncestorOf(window.btn_live)
        assert window.btn_live.text() == "开始换脸"
        # A settings page the translator asks for opens under 设置.
        tr.show_tab(tr._voice_page)
        assert window.tabs.currentWidget() is window.settings_tabs
        assert window.settings_tabs.currentWidget() is window._translator_host

        window.settings_page.cb_translator.setChecked(False)
        assert window._translator is None and not window.settings_tabs.isTabVisible(2)
        assert window.translator_area.layout().count() == 0
        from modules import app_settings

        assert app_settings.load()["translator_enabled"] is False
        window.settings_page.cb_translator.setChecked(True)
        assert window._translator is not None
        window.sp_vcam_delay.setValue(1500)
        assert ui.modules.globals.vcam_delay_ms == 1500
        assert app_settings.load()["vcam_delay_ms"] == 1500
    finally:
        window._shutdown_translator()
        ui.modules.globals.vcam_delay_ms = 0
        window.deleteLater()


def test_face_lost_mode_is_chosen_on_the_live_page(data_dir, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])
    saved = []
    monkeypatch.setattr(ui, "save_switch_states", lambda: saved.append(ui.modules.globals.face_lost_mode))
    monkeypatch.setattr(ui.modules.globals, "face_lost_mode", "freeze")
    window = _main_window(ui)
    try:
        assert window.cb_face_lost.currentData() == "freeze"
        window.cb_face_lost.setCurrentIndex(window.cb_face_lost.findData("cover"))
        assert ui.modules.globals.face_lost_mode == "cover" and saved[-1] == "cover"
    finally:
        window._shutdown_translator()
        window.deleteLater()


def test_status_lights_follow_the_preview(data_dir, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])
    window = _main_window(ui)

    class FakePreview:
        finished = False

        def __init__(self, st):
            self.st = st

        def status(self):
            return self.st

    base = {"running": True, "reconnecting": False, "size": (1280, 720), "fps": 29.6,
            "face_found": True, "face_hidden": False, "vcam": (True, True, None)}
    try:
        window._update_live_status()
        assert "未开始" in window.pill_camera.text()
        monkeypatch.setattr(ui, "_WEBCAM_PREVIEW", FakePreview(dict(base)))
        window._update_live_status()
        assert "1280x720 · 30 帧" in window.pill_camera.text()
        assert "换脸中" in window.pill_face.text() and "输出中" in window.pill_vcam.text()
        assert window.btn_live.text() == "停止换脸"
        monkeypatch.setattr(ui, "_WEBCAM_PREVIEW", FakePreview(dict(base, reconnecting=True, face_found=False,
                                                                     face_hidden=True, vcam=(True, False, "x"))))
        window._update_live_status()
        assert "重连" in window.pill_camera.text() and "遮挡" in window.pill_face.text()
        assert "不可用" in window.pill_vcam.text()
    finally:
        monkeypatch.setattr(ui, "_WEBCAM_PREVIEW", None)
        window._shutdown_translator()
        window.deleteLater()


def test_go_live_starts_everything_and_stop_all_stops_it(data_dir, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])
    window = _main_window(ui)
    calls = []

    class FakeTranslator:
        def start_translation(self):
            calls.append("voice on")

        def start_comments(self):
            calls.append("comments on")

        def stop_translation(self):
            calls.append("voice off")

        def stop_comments(self):
            calls.append("comments off")

        def shutdown(self):
            pass

    try:
        window._translator = None
        monkeypatch.setattr(window, "live_checks", lambda: [])
        monkeypatch.setattr(window, "_on_live", lambda: calls.append("face on"))
        monkeypatch.setattr(window, "_stop_live", lambda: calls.append("face off"))
        window._translator = FakeTranslator()
        window._on_go_live()
        window._on_stop_all()
        assert calls == ["face on", "voice on", "comments on", "face off", "voice off", "comments off"]
    finally:
        window._translator = None
        window.deleteLater()


def test_main_window_remembers_its_size(data_dir, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])
    window = _main_window(ui)
    try:
        window.resize(900, 690)
        window.close()
    finally:
        window._shutdown_translator()
        window.deleteLater()
    from modules import app_settings

    assert app_settings.load()["main_geometry_v2"]
    again = _main_window(ui)
    try:
        assert (again.width(), again.height()) == (900, 690)
    finally:
        again._shutdown_translator()
        again.deleteLater()


def test_own_virtual_camera_is_not_offered_as_input(monkeypatch):
    import modules.ui as ui

    monkeypatch.setattr(ui.platform, "system", lambda: "Windows")
    monkeypatch.setattr(ui, "get_windows_cameras",
                        lambda: (["iriun", "obs"], ["Iriun Webcam", "OBS Virtual Camera"]))
    assert ui.get_available_cameras() == (["iriun"], ["Iriun Webcam"])
    monkeypatch.setattr(ui, "get_windows_cameras", lambda: (["obs"], ["OBS Virtual Camera"]))
    assert ui.get_available_cameras() == ([], ["No cameras found"])


def test_source_face_preview_is_big_on_the_live_page(data_dir):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    app = QApplication.instance() or QApplication([])
    window = _main_window(ui)
    try:
        window.resize(1360, 900)
        window.show()
        app.processEvents()
        assert window.source_label.height() >= ui.SOURCE_PREVIEW_HEIGHT
    finally:
        window.deleteLater()


def test_comments_sit_under_the_face_settings_and_grow_when_live(data_dir):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    app = QApplication.instance() or QApplication([])
    window = _main_window(ui)
    try:
        window.resize(1360, 900)
        window.show()
        app.processEvents()
        assert window.side_split.indexOf(window.comments_host) == 1
        idle_settings, _ = window.side_split.sizes()
        window._arrange_side(True)
        settings, comments = window.side_split.sizes()
        assert comments > settings
        assert settings < idle_settings  # going live gives the comments more room
    finally:
        window.deleteLater()


def test_checked_box_is_styled(data_dir):
    import modules.ui as ui

    qss = ui._checkbox_qss()
    assert "indicator:checked" in qss and "image: url(" in qss


def test_source_face_sits_left_of_the_picture(data_dir):
    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    app = QApplication.instance() or QApplication([])
    window = _main_window(ui)
    try:
        window.resize(1360, 900)
        window.show()
        app.processEvents()
        row = window.picture_row.layout()
        source = window.source_label.parentWidget()
        assert row.indexOf(source) == 0 and row.indexOf(window.preview_host) == 1
        assert window.live_splitter.indexOf(window.picture_row) == 0
        assert source.x() < window.preview_host.x()
    finally:
        window.deleteLater()
