"""The "对接直播软件" window: checks before going live, and how to set up each streaming app."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from modules import live_connect
from modules.live_connect import CABLE_OUT, VCAM_NAME, Check, Software

ICONS = {"ok": ("✓", "#3fb950"), "warning": ("!", "#d29922"), "error": ("✕", "#f85149")}


class LiveConnectDialog(QDialog):
    """checks_fn returns fresh checks (with fix actions); called again after every fix.

    With go_live=True the footer asks whether to go live anyway; exec() then
    returns Accepted for "仍然开播".
    """

    def __init__(self, parent, checks_fn: Callable[[], list[Check]], go_live: bool = False,
                 software: list[Software] | None = None):
        super().__init__(parent)
        self.setWindowTitle("开播前检查" if go_live else "对接直播软件")
        self.resize(880, 640)
        self._checks_fn = checks_fn
        self.software = software if software is not None else live_connect.detect()
        layout = QVBoxLayout(self)

        head = QHBoxLayout()
        title = QLabel("<b>开播前检查</b>")
        head.addWidget(title)
        head.addStretch(1)
        self.recheck_btn = QPushButton("重新检查")
        self.recheck_btn.clicked.connect(self.refresh)
        head.addWidget(self.recheck_btn)
        layout.addLayout(head)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.check_box = QVBoxLayout()
        check_holder = QFrame()
        check_holder.setObjectName("card")
        check_holder.setLayout(self.check_box)
        layout.addWidget(check_holder)

        layout.addWidget(QLabel(
            f"<b>在直播软件里怎么选</b>　摄像头选「{VCAM_NAME}」，麦克风选「{CABLE_OUT}」，所有直播软件都一样。"))
        self.tabs = QTabWidget()
        for soft in self.software:
            label = soft.name + ("（已安装）" if soft.exe else "")
            self.tabs.addTab(self._software_tab(soft), label)
        self.tabs.addTab(self._steps_tab(live_connect.OTHER_STEPS, []), "其他软件")
        installed = [i for i, s in enumerate(self.software) if s.exe]
        if installed:
            self.tabs.setCurrentIndex(installed[0])
        layout.addWidget(self.tabs, 1)

        foot = QHBoxLayout()
        foot.addStretch(1)
        if go_live:
            self.anyway_btn = QPushButton("仍然开播")
            self.anyway_btn.clicked.connect(self.accept)
            back = QPushButton("先不开播")
            back.clicked.connect(self.reject)
            foot.addWidget(back)
            foot.addWidget(self.anyway_btn)
        else:
            close = QPushButton("关闭")
            close.clicked.connect(self.reject)
            foot.addWidget(close)
        layout.addLayout(foot)
        self.refresh()

    # ------------------------------------------------------------ checks
    def refresh(self) -> None:
        while self.check_box.count():
            item = self.check_box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.checks = self._checks_fn()
        for check in self.checks:
            self.check_box.addWidget(self._check_row(check))
        errors = live_connect.blocking(self.checks)
        warnings = [c for c in self.checks if c.level == "warning"]
        if errors:
            self.summary.setText(f"<span style='color:#f85149'>有 {len(errors)} 个问题会让直播出错，"
                                 "能一键改的点右边按钮。</span>")
        elif warnings:
            self.summary.setText("可以开播。下面有几条建议，不改也能播。")
        else:
            self.summary.setText("<span style='color:#3fb950'>全部正常，可以开播。</span>")
        if hasattr(self, "anyway_btn"):
            self.anyway_btn.setText("仍然开播" if errors else "开播")

    def _check_row(self, check: Check) -> QWidget:
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 2, 0, 2)
        mark, color = ICONS[check.level]
        icon = QLabel(f"<b style='color:{color}'>{mark}</b>")
        icon.setFixedWidth(18)
        text = QLabel(check.text)
        text.setWordWrap(True)
        line.addWidget(icon)
        line.addWidget(text, 1)
        if check.fix and check.action is not None:
            button = QPushButton(check.fix)

            def run(_=False, action=check.action):
                action()
                self.refresh()

            button.clicked.connect(run)
            line.addWidget(button)
        return row

    # ------------------------------------------------------------ software
    def _software_tab(self, soft: Software) -> QWidget:
        buttons = []
        if soft.exe and soft.exe != "-":
            open_btn = QPushButton(f"打开 {soft.name}")
            open_btn.clicked.connect(lambda _=False, s=soft: live_connect.launch(s))
            buttons.append(open_btn)
        elif not soft.exe and soft.page:
            get_btn = QPushButton("去官网下载")
            get_btn.clicked.connect(lambda _=False, url=soft.page: QDesktopServices.openUrl(QUrl(url)))
            buttons.append(get_btn)
        return self._steps_tab(soft.steps, buttons)

    def _steps_tab(self, steps, buttons: list[QPushButton]) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        for number, step in enumerate(steps, 1):
            label = QLabel(f"{number}. {step}")
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(label)
        layout.addStretch(1)
        row = QHBoxLayout()
        for button in buttons:
            row.addWidget(button)
        for text, value in (("复制摄像头名", VCAM_NAME), ("复制麦克风名", CABLE_OUT)):
            copy = QPushButton(text)
            copy.clicked.connect(lambda _=False, v=value: QGuiApplication.clipboard().setText(v))
            row.addWidget(copy)
        row.addStretch(1)
        layout.addLayout(row)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # follow the dark theme instead of the default white viewport
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        scroll.setWidget(page)
        return scroll
