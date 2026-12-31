"""Settings survive a broken or half-written file."""

import json

from live_translator import safe_json


def test_write_keeps_the_previous_good_file_as_backup(tmp_path):
    path = str(tmp_path / "settings.json")
    assert safe_json.read(path) is None
    safe_json.write(path, {"v": 1})
    safe_json.write(path, {"v": 2})
    assert safe_json.read(path) == {"v": 2}
    assert json.loads((tmp_path / "settings.json.bak").read_text()) == {"v": 1}
    assert not (tmp_path / "settings.json.tmp").exists()


def test_broken_file_falls_back_to_backup_and_is_not_backed_up(tmp_path):
    path = str(tmp_path / "settings.json")
    safe_json.write(path, {"v": 1})
    safe_json.write(path, {"v": 2})
    (tmp_path / "settings.json").write_text('{"v": 3', encoding="utf-8")  # power cut mid-write
    assert safe_json.read(path) == {"v": 1}
    safe_json.write(path, {"v": 4})  # the broken file must not overwrite the good backup
    assert json.loads((tmp_path / "settings.json.bak").read_text()) == {"v": 1}
    assert safe_json.read(path) == {"v": 4}


def test_missing_file_uses_backup(tmp_path):
    path = str(tmp_path / "settings.json")
    safe_json.write(path, {"v": 1})
    safe_json.write(path, {"v": 2})
    (tmp_path / "settings.json").unlink()
    assert safe_json.read(path) == {"v": 1}


def test_all_three_settings_files_recover(tmp_path, monkeypatch):
    from live_translator import config
    from modules import app_settings, appdata

    monkeypatch.setattr(appdata, "path", lambda name: str(tmp_path / name))
    app_settings.update(vcam_delay_ms=1200)
    app_settings.update(vcam_delay_ms=1500)
    (tmp_path / app_settings.FILE_NAME).write_text("garbage", encoding="utf-8")
    assert app_settings.load()["vcam_delay_ms"] == 1200

    cfg_path = tmp_path / "config.json"
    cfg = dict(config.DEFAULTS, tiktok_username="first")
    config.save(cfg, cfg_path)
    config.save(dict(cfg, tiktok_username="second"), cfg_path)
    cfg_path.write_text("{", encoding="utf-8")
    assert config.load(cfg_path)["tiktok_username"] == "first"

    import modules.globals
    import modules.ui as ui

    monkeypatch.setattr(ui.appdata, "path", lambda name: str(tmp_path / name))
    monkeypatch.setattr(modules.globals, "face_lost_mode", "cover")
    ui.save_switch_states()
    monkeypatch.setattr(modules.globals, "face_lost_mode", "off")
    ui.save_switch_states()
    (tmp_path / "switch_states.json").write_text("{bad", encoding="utf-8")
    monkeypatch.setattr(modules.globals, "face_lost_mode", "freeze")
    ui.load_switch_states()
    assert modules.globals.face_lost_mode == "cover"
