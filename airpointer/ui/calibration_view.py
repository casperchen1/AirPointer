"""Full-screen five-point calibration, followed by three check points."""
from __future__ import annotations

import time

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from ..calibration import (CHECK_TARGETS, MAX_MEAN_ERROR, TARGETS, Calibration, CalibrationError,
                           DwellSampler, mean_error)
from .theme import INK, LINE, MUTED, ORANGE, PAPER, RED, draw_camera, font

PROBLEMS = {
    "bad_shape": "校正點的位置對不起來。請只移動食指，依序指向每個點，再試一次。",
    "too_small": "手指移動的範圍太小，游標會抖得很厲害。請把動作放大一點，再試一次。",
}


class CalibrationView(QWidget):
    """quick=True halves the dwell time and skips the check points."""

    finished = pyqtSignal(object)         # Calibration, or None when cancelled

    def __init__(self, worker, cfg, screen, quick: bool = False):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("AirPointer 校正")
        self.worker, self.cfg, self.quick = worker, cfg, quick
        self.setGeometry(screen.geometry())
        self._screen_aspect = screen.geometry().width() / screen.geometry().height()
        self._timer = QTimer(self, interval=16, timeout=self._tick)
        self._restart()
        self._timer.start()

    def _restart(self) -> None:
        self.sampler = DwellSampler(dwell=.5 if self.quick else 1.0, settle=.4 if self.quick else .7)
        self.points, self.checks = [], []
        self.calibration: Calibration | None = None
        self.problem, self.error, self._last = "", None, 0
        self.stage = "points"              # points -> checks -> result
        self.update()

    @property
    def _targets(self):
        return TARGETS if self.stage == "points" else CHECK_TARGETS

    @property
    def _recorded(self):
        return self.points if self.stage == "points" else self.checks

    def _tick(self) -> None:
        self.update()
        if not self.worker.running:
            self._finish(None)
            return
        snap = self.worker.latest
        if self.stage == "result" or snap is None or snap.number == self._last:
            return
        self._last = snap.number
        hand = snap.frame.main
        mean = self.sampler.update(hand.pointer(self.cfg.ray_gain) if hand else None, snap.time)
        if mean is None:
            return
        self._recorded.append(mean)
        if len(self._recorded) == len(self._targets):
            self._next_stage()

    def _next_stage(self) -> None:
        if self.stage == "points":
            try:
                self.calibration = Calibration.fit(
                    self.points, ray_gain=self.cfg.ray_gain, dominant_hand=self.cfg.dominant_hand,
                    camera_index=self.cfg.camera_index, screen_index=self.cfg.screen_index)
            except CalibrationError as e:
                self.problem, self.stage = PROBLEMS.get(e.reason, PROBLEMS["bad_shape"]), "result"
                return
            if self.quick:
                self._finish(self.calibration)
            else:
                self.stage = "checks"
            return
        self.error = mean_error(self.calibration, self.checks, CHECK_TARGETS, self._screen_aspect)
        self.calibration.mean_error = self.error
        self.stage = "result"

    def _finish(self, calibration) -> None:
        self._timer.stop()
        self.finished.emit(calibration)
        self.close()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self._finish(None)
        elif self.stage == "result":
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.calibration:
                self._finish(self.calibration)
            elif e.key() == Qt.Key.Key_R:
                self._restart()

    # -- drawing ------------------------------------------------------------------------------

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(PAPER))
        if self.stage == "result":
            self._paint_result(p)
        else:
            self._paint_targets(p)

    def _line(self, p, y, text, size, colour=INK, bold=False):
        p.setFont(font(size, bold))
        p.setPen(QColor(colour))
        p.drawText(QRectF(0, y, self.width(), size * 1.6), Qt.AlignmentFlag.AlignCenter, text)

    def _paint_targets(self, p) -> None:
        w, h, done = self.width(), self.height(), len(self._recorded)
        snap = self.worker.latest
        hand = snap is not None and snap.frame.main is not None
        checking = self.stage == "checks"

        title = "測試準確度：用食指指向亮起的點" if checking else "用食指指向亮起的點，停住不動"
        side = "右手" if self.cfg.dominant_hand == "Right" else "左手"
        if not hand:
            hint, colour = f"看不到你的{side}，請把{side}舉到鏡頭前", RED
        elif checking:
            hint, colour = "這次不會顯示游標，照感覺指就好", MUTED
        else:
            hint, colour = "動作小一點沒關係，舒服就好，手肘可以靠著桌面", MUTED
        self._line(p, h * .17, title, 30, bold=True)
        self._line(p, h * .17 + 52, hint, 18, colour)
        self._line(p, h * .88, f"第 {done + 1} 點，共 {len(self._targets)} 點　　Esc 取消", 15, MUTED)

        if snap is not None:
            size = min(w * .17, 280)
            draw_camera(p, QRectF(w / 2 - size / 2, h * .62, size, size * 9 / 16), snap)

        for i, (x, y) in enumerate(self._targets):
            c = QPointF(x * w, y * h)
            if i < done:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(INK))
                p.drawEllipse(c, 6, 6)
            elif i > done:
                p.setPen(QPen(QColor(LINE), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(c, 12, 12)
            else:
                left = 1 - self.sampler.progress
                p.setPen(QPen(QColor(LINE), 6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(c, 38, 38)
                p.setPen(QPen(QColor(ORANGE), 6, cap=Qt.PenCapStyle.RoundCap))
                p.drawArc(QRectF(c.x() - 38, c.y() - 38, 76, 76), 90 * 16, int(-360 * 16 * (1 - left)))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(ORANGE))
                r = 9 + 11 * left          # shrinks while recording, drawing the eye to its centre
                p.drawEllipse(c, r, r)

    def _paint_result(self, p) -> None:
        h = self.height()
        if self.problem:
            self._line(p, h * .36, "校正沒有成功", 34, bold=True)
            self._line(p, h * .36 + 64, self.problem, 18, MUTED)
            self._line(p, h * .36 + 130, "按 R 重新校正　　Esc 取消", 18)
            return
        good = self.error <= MAX_MEAN_ERROR
        self._line(p, h * .34, "校正完成" if good else "誤差偏大，建議重新校正", 34, bold=True)
        self._line(p, h * .34 + 64, f"平均誤差 {self.error * h:.0f} 像素（螢幕高度的 {self.error:.1%}）", 20,
                   MUTED if good else RED)
        keys = "按 Enter 開始使用　　R 重新校正" if good else "按 R 重新校正　　Enter 仍要使用"
        self._line(p, h * .34 + 130, f"{keys}　　Esc 取消", 18)
