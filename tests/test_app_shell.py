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


def test_translator_tab_switch(data_dir, monkeypatch):
    from unittest.mock import patch

    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])
    with patch.object(ui, "get_available_cameras", return_value=([0], ["Camera"])), \
            patch.object(ui, "load_switch_states"):
        window = ui.MainWindow(lambda: None, lambda: None)
    try:
        assert [window.tabs.tabText(i) for i in range(3)] == ["实时换脸", "直播同传", "设置"]
        assert window._translator is None  # built only when opened
        window.tabs.setCurrentIndex(1)
        assert window._translator is not None and window._translator.embedded
        window.settings_page.cb_translator.setChecked(False)
        assert not window.tabs.isTabVisible(1) and window._translator is None
        from modules import app_settings

        assert app_settings.load()["translator_enabled"] is False
        window.sp_vcam_delay.setValue(1500)
        assert ui.modules.globals.vcam_delay_ms == 1500
        assert app_settings.load()["vcam_delay_ms"] == 1500
    finally:
        window._shutdown_translator()
        ui.modules.globals.vcam_delay_ms = 0
        window.deleteLater()


def test_main_window_remembers_its_size(data_dir, monkeypatch):
    from unittest.mock import patch

    from PySide6.QtWidgets import QApplication

    import modules.ui as ui

    QApplication.instance() or QApplication([])

    def make():
        with patch.object(ui, "get_available_cameras", return_value=([0], ["Camera"])), \
                patch.object(ui, "load_switch_states"):
            return ui.MainWindow(lambda: None, lambda: None)

    window = make()
    try:
        window.resize(700, 600)
        # The translator tab enlarges the window; the user's size is kept.
        window.tabs.setCurrentIndex(1)
        window.close()
    finally:
        window._shutdown_translator()
        window.deleteLater()
    from modules import app_settings

    assert app_settings.load()["main_geometry"]
    again = make()
    try:
        assert (again.width(), again.height()) == (700, 600)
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
