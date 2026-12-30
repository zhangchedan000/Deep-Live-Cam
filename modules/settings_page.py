"""The 设置 tab of the merged app: feature switches, virtual devices,
software updates and where data is kept."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from modules import app_settings, app_update, appdata, components

CANCELLED_TEXT = components.CANCELLED_TEXT
TOKEN_HELP = "https://github.com/settings/personal-access-tokens/new"

COMPONENTS = {
    "obs": ("OBS 虚拟摄像头", "把换好脸的画面送给 TikTok LIVE Studio", components.obs_vcam_installed,
            components.install_obs, components.OBS_PAGE),
    "vbcable": ("VB-CABLE 虚拟声卡", "把直播同传的英文语音送给直播软件", components.vbcable_installed,
                components.install_vbcable, components.VBCABLE_PAGE),
}


class _Signals(QObject):
    progress = Signal(str, int, int)  # task, done, total
    finished = Signal(str, bool, str, object)  # task, ok, message, result


def _run(signals: _Signals, task: str, fn: Callable, *args) -> None:
    """Run fn in a thread; report through signals on the UI thread."""

    def worker() -> None:
        try:
            result = fn(*args)
        except (components.InstallError, app_update.UpdateError) as exc:
            signals.finished.emit(task, False, str(exc), None)
        except Exception as exc:  # keep the UI alive whatever happens
            signals.finished.emit(task, False, f"出错了：{exc}", None)
        else:
            signals.finished.emit(task, True, "", result)

    threading.Thread(target=worker, name=f"dlc-{task}", daemon=True).start()


def _card(title: str) -> tuple[QGroupBox, QVBoxLayout]:
    box = QGroupBox(title)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(10, 12, 10, 10)
    layout.setSpacing(6)
    return box, layout


def _note(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color:#8f97aa;")
    label.setOpenExternalLinks(True)
    return label


class SettingsPage(QScrollArea):
    """translator_toggled(bool) asks the host to show or hide the translator.
    quit_for_restart() asks it to close so an update can restart the app."""

    translator_toggled = Signal(bool)

    def __init__(self, quit_for_restart: Callable[[], None], is_live: Callable[[], bool] = lambda: False):
        super().__init__()
        self.setWidgetResizable(True)
        self._quit = quit_for_restart
        self._is_live = is_live
        self._signals = _Signals(self)
        self._signals.progress.connect(self._on_progress)
        self._signals.finished.connect(self._on_finished)
        self._busy: set[str] = set()
        self._release: Optional[app_update.Release] = None
        self.cfg = app_settings.load()

        root = QWidget()
        root.setObjectName("simple")
        self.setWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)
        layout.addWidget(self._build_features())
        layout.addWidget(self._build_devices())
        layout.addWidget(self._build_update())
        layout.addWidget(self._build_data())
        layout.addStretch(1)
        self.refresh_devices()

    # ── feature switches ────────────────────────────────────────────────
    def _build_features(self) -> QGroupBox:
        box, layout = _card("功能开关")
        self.cb_translator = QCheckBox("直播同传（中文语音实时翻译成英文、弹幕翻译成中文）")
        self.cb_translator.setChecked(self.cfg["translator_enabled"])
        self.cb_translator.toggled.connect(self._on_translator_toggled)
        layout.addWidget(self.cb_translator)
        layout.addWidget(_note("关掉后「直播同传」页面隐藏，翻译和弹幕都会停止，不占用资源。实时换脸不受影响。"))
        return box

    def _on_translator_toggled(self, on: bool) -> None:
        self.cfg = app_settings.update(translator_enabled=on)
        self.refresh_devices()
        self.translator_toggled.emit(on)

    # ── virtual devices ─────────────────────────────────────────────────
    def _build_devices(self) -> QGroupBox:
        box, layout = _card("虚拟设备")
        self._device_rows = {}
        for key, (name, purpose, _detect, _install, _page) in COMPONENTS.items():
            row = QHBoxLayout()
            title = QLabel(f"<b>{name}</b>　<span style='color:#8f97aa'>{purpose}</span>")
            status = QLabel()
            button = QPushButton("安装")
            button.clicked.connect(lambda _=False, k=key: self.install(k))
            row.addWidget(title, 1)
            row.addWidget(status)
            row.addWidget(button)
            layout.addLayout(row)
            self._device_rows[key] = (status, button)
        self.device_progress = QProgressBar()
        self.device_progress.setTextVisible(False)
        self.device_progress.setMaximumHeight(6)
        self.device_progress.hide()
        layout.addWidget(self.device_progress)
        self.device_status = _note(
            "软件打开时会自动检查，缺少的会自动下载安装。安装时 Windows 会弹出权限确认，点「是」即可。"
            "虚拟声卡装完需要重启一次电脑。"
        )
        layout.addWidget(self.device_status)
        layout.addWidget(_note(
            "应急办法：虚拟摄像头用不了时，可以在 TikTok LIVE Studio 里添加「窗口捕获」，选择换脸的预览窗口"
            "（预览窗口不要最小化）。"
        ))
        return box

    def refresh_devices(self) -> None:
        for key, (status, button) in self._device_rows.items():
            needed = key != "vbcable" or self.cb_translator.isChecked()
            if key in self._busy:
                status.setText("正在安装…")
                status.setStyleSheet("color:#f2a93b;")
                button.setEnabled(False)
                continue
            installed = COMPONENTS[key][2]()
            if installed:
                status.setText("✓ 已安装")
                status.setStyleSheet("color:#35c27a;")
            elif sys.platform != "win32":
                status.setText("仅限 Windows")
                status.setStyleSheet("color:#8f97aa;")
            else:
                status.setText("未安装" if needed else "未安装（同传关闭时不需要）")
                status.setStyleSheet("color:#f0625d;" if needed else "color:#8f97aa;")
            button.setVisible(not installed and sys.platform == "win32")
            button.setEnabled(True)

    def install(self, key: str, quiet: bool = False) -> None:
        """Download and install a component in the background."""
        if key in self._busy or COMPONENTS[key][2]():
            return
        self._busy.add(key)
        self._quiet_install = quiet
        self.device_progress.setRange(0, 0)
        self.device_progress.show()
        self.device_status.setText(f"正在下载 {COMPONENTS[key][0]}…")
        self.refresh_devices()
        work = tempfile.mkdtemp(prefix=f"dlc-{key}-")

        def progress(done: int, total: int) -> None:
            self._signals.progress.emit(key, done, total)

        _run(self._signals, key, COMPONENTS[key][3], progress, work)

    # ── updates ─────────────────────────────────────────────────────────
    def _build_update(self) -> QGroupBox:
        box, layout = _card("软件更新")
        row = QHBoxLayout()
        self.version_label = QLabel(f"当前版本：{app_update.VERSION}")
        self.btn_check = QPushButton("检查更新")
        self.btn_check.clicked.connect(lambda: self.check_update(manual=True))
        self.btn_update = QPushButton("立即更新")
        self.btn_update.setObjectName("primary")
        self.btn_update.clicked.connect(self.start_update)
        self.btn_update.hide()
        self.cb_auto = QCheckBox("打开软件时自动检查")
        self.cb_auto.setChecked(self.cfg["auto_check_update"])
        self.cb_auto.toggled.connect(lambda on: app_settings.update(auto_check_update=on))
        row.addWidget(self.version_label)
        row.addWidget(self.btn_check)
        row.addWidget(self.btn_update)
        row.addStretch(1)
        row.addWidget(self.cb_auto)
        layout.addLayout(row)

        token_row = QHBoxLayout()
        token_row.addWidget(QLabel("GitHub 密钥："))
        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.token_edit.setPlaceholderText("仓库是私有的才需要填，github_pat_ 开头")
        self.token_edit.setText(app_settings.unprotect(self.cfg["github_token"]))
        btn_save = QPushButton("保存")
        btn_save.clicked.connect(self._save_token)
        btn_test = QPushButton("测试连接")
        btn_test.clicked.connect(lambda: (self._save_token(), self.check_update(manual=True)))
        token_row.addWidget(self.token_edit, 1)
        token_row.addWidget(btn_save)
        token_row.addWidget(btn_test)
        layout.addLayout(token_row)
        layout.addWidget(_note(
            f"密钥在 GitHub 的 <a href='{TOKEN_HELP}'>Fine-grained token</a> 页面生成：Repository access 只选 "
            "Deep-Live-Cam，权限只给 Contents: Read-only。密钥加密保存在这台电脑上，最长一年有效，过期后重新生成填进来即可。"
        ))
        self.update_progress = QProgressBar()
        self.update_progress.setTextVisible(False)
        self.update_progress.setMaximumHeight(6)
        self.update_progress.hide()
        layout.addWidget(self.update_progress)
        self.update_status = _note("更新只下载几 MB 的程序文件，设置、人脸库都会保留。")
        layout.addWidget(self.update_status)
        return box

    def _save_token(self) -> None:
        app_settings.set_token(self.token_edit.text())
        self.cfg = app_settings.load()
        self.update_status.setText("密钥已保存。")

    def check_update(self, manual: bool = False) -> None:
        if "check" in self._busy:
            return
        if not manual and (not self.cfg["auto_check_update"] or app_update.parse_version(app_update.VERSION) is None):
            return
        self._busy.add("check")
        self._manual_check = manual
        self.btn_check.setEnabled(False)
        self.update_status.setText("正在检查更新…")
        _run(self._signals, "check", app_update.fetch_latest, app_settings.get_token())

    def _on_checked(self, ok: bool, message: str, release) -> None:
        self.btn_check.setEnabled(True)
        if not ok:
            self.update_status.setText(message if self._manual_check else f"自动检查更新失败：{message}")
            return
        if not app_update.is_newer(release.version):
            self.update_status.setText(f"已经是最新版本（{app_update.VERSION}）。连接正常。")
            return
        self._release = release
        if app_update.needs_full_installer(release):
            self.update_status.setText(
                f"有新版本 {release.version}，这次更新了运行库，需要下载完整安装包："
                f"<a href='{release.page_url}'>打开下载页</a>"
            )
            return
        self.btn_update.show()
        self.update_status.setText(f"有新版本 {release.version}。" + (f"更新内容：{release.notes[:300]}" if release.notes else ""))
        if not self._manual_check:
            box = QMessageBox(QMessageBox.Icon.Information, "发现新版本",
                              f"发现新版本 {release.version}（当前 {app_update.VERSION}）。\n\n"
                              + (release.notes[:500] + "\n\n" if release.notes else "")
                              + "现在更新吗？更新只需要几秒钟，软件会自动重新打开。",
                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            if box.exec() == QMessageBox.StandardButton.Yes:
                self.start_update()

    def start_update(self) -> None:
        if self._release is None or "update" in self._busy:
            return
        if self._is_live() and QMessageBox.question(
            self, "更新", "正在实时换脸。更新时软件会关闭并重新打开，直播画面会中断。现在更新吗？"
        ) != QMessageBox.StandardButton.Yes:
            return
        self._busy.add("update")
        self.btn_update.setEnabled(False)
        self.update_progress.setRange(0, max(1, self._release.size))
        self.update_progress.show()
        self.update_status.setText("正在下载更新…")
        release, token = self._release, app_settings.get_token()
        dest = os.path.join(tempfile.mkdtemp(prefix="dlc-pkg-"), app_update.PACKAGE_NAME)

        def job():
            app_update.download(release, dest, token, lambda d, t: self._signals.progress.emit("update", d, t))
            return app_update.apply(dest)

        _run(self._signals, "update", job)

    # ── data folder ─────────────────────────────────────────────────────
    def _build_data(self) -> QGroupBox:
        box, layout = _card("文件保存位置")
        layout.addWidget(_note(
            f"设置、人脸库、日志：{appdata.DATA_DIR}<br>直播同传的设置和日志在它自己的「设置」页里查看。"
            "卸载或更新软件都不会删除这些文件。"
        ))
        row = QHBoxLayout()
        for text, folder in (("打开数据文件夹", lambda: appdata.DATA_DIR), ("打开日志文件夹", appdata.log_dir)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, f=folder: _open_folder(f()))
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        return box

    # ── worker results ──────────────────────────────────────────────────
    def _on_progress(self, task: str, done: int, total: int) -> None:
        bar = self.update_progress if task == "update" else self.device_progress
        if total > 0:
            bar.setRange(0, total)
            bar.setValue(min(done, total))
            if task != "update":
                self.device_status.setText(
                    f"正在下载 {COMPONENTS[task][0]}… {done / 1048576:.0f} / {total / 1048576:.0f} MB"
                )
        if task != "update" and total and done >= total:
            bar.setRange(0, 0)
            self.device_status.setText(f"正在安装 {COMPONENTS[task][0]}，请在 Windows 弹出的确认框里点「是」…")

    def _on_finished(self, task: str, ok: bool, message: str, result) -> None:
        self._busy.discard(task)
        if task == "check":
            self._on_checked(ok, message, result)
            return
        if task == "update":
            self.update_progress.hide()
            self.btn_update.setEnabled(True)
            if not ok:
                self.update_status.setText(message)
                return
            self.update_status.setText("更新完成，正在重新打开…")
            try:
                app_update.restart()
            except OSError as exc:
                self.update_status.setText(f"已更新，但没能自动重新打开：{exc}。请手动重新打开软件。")
                return
            QTimer.singleShot(300, self._quit)
            return
        name, _purpose, _detect, _install, page = COMPONENTS[task]
        self.device_progress.hide()
        self.refresh_devices()
        if ok:
            extra = "请重启电脑后再使用直播同传。" if task == "vbcable" else ""
            self.device_status.setText(f"✓ {name} 安装完成。{extra}")
            QMessageBox.information(self, "安装完成", f"{name} 安装完成。{extra}")
        else:
            self.device_status.setText(f"{name} 没有装上：{message}")
            # A "no" at the admin prompt during the automatic check is an answer,
            # not an error: no dialog then, the next start asks again.
            if not (getattr(self, "_quiet_install", False) and message == CANCELLED_TEXT):
                box = QMessageBox(QMessageBox.Icon.Warning, f"{name} 没有装上",
                                  f"{message}\n\n下次打开软件会再试一次，也可以到官网手动下载安装：", parent=self)
                box.setInformativeText(f"<a href='{page}'>{page}</a>")
                box.setTextFormat(Qt.TextFormat.PlainText)
                box.exec()


def _open_folder(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(folder)  # type: ignore[attr-defined]
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

