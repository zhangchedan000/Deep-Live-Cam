"""在屏幕上拖一个框，选出屏幕识别弹幕要读的区域。

盖一层半透明的全屏遮罩（覆盖所有显示器），按住左键拖出评论列表的范围，松开即选定；
按 Esc 或右键取消。结果是整个虚拟桌面坐标下的 [x, y, 宽, 高]，和截图用的坐标一致。
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

MIN_SIZE = 40


def virtual_desktop() -> QRect:
    rect = QRect()
    for screen in QGuiApplication.screens():
        rect = rect.united(screen.geometry())
    return rect


class RegionPicker(QWidget):
    picked = Signal(list)  # [x, y, 宽, 高]
    cancelled = Signal()

    def __init__(self, current: list | None = None):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(virtual_desktop())
        self._origin: QPoint | None = None
        self._rect = QRect()
        if current and len(current) == 4:
            x, y, w, h = (int(v) for v in current)
            self._rect = QRect(QPoint(x, y) - self.geometry().topLeft(), QRect(0, 0, w, h).size())
        self._done = False

    def rect_on_desktop(self) -> list[int]:
        r = self._rect.normalized().translated(self.geometry().topLeft())
        return [r.x(), r.y(), r.width(), r.height()]

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 110))
        r = self._rect.normalized()
        if not r.isEmpty():
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(r, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setPen(QPen(QColor("#4f8cff"), 2))
            painter.drawRect(r)
        painter.setPen(QColor("white"))
        font = painter.font()
        font.setPointSize(14)
        painter.setFont(font)
        tip = "按住鼠标左键，拖出直播软件的评论列表范围，松开就选好了。Esc 或右键取消。"
        screen = QGuiApplication.primaryScreen().geometry().translated(-self.geometry().topLeft())
        painter.drawText(QRect(screen.x(), screen.y() + 40, screen.width(), 40), Qt.AlignmentFlag.AlignCenter, tip)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self._cancel()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._rect = QRect(self._origin, self._origin)
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._origin is not None:
            self._rect = QRect(self._origin, event.position().toPoint())
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._origin is None:
            return
        self._rect = QRect(self._origin, event.position().toPoint())
        self._origin = None
        r = self._rect.normalized()
        if r.width() < MIN_SIZE or r.height() < MIN_SIZE:
            self.update()  # 太小，多半是误点：继续选
            return
        self._done = True
        self.picked.emit(self.rect_on_desktop())
        self.close()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()

    def _cancel(self) -> None:
        self._done = True
        self.cancelled.emit()
        self.close()

    def closeEvent(self, event) -> None:
        if not self._done:
            self._done = True
            self.cancelled.emit()
        super().closeEvent(event)
