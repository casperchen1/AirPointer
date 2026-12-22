"""Main window: live view on the left; control, gestures, settings and evaluation on the right."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QMainWindow, QScrollArea, QSlider,
                             QTabWidget, QVBoxLayout, QWidget)

from ..calibration import Calibration
from ..config import Config
from ..evaluation import Results
from ..worker import Worker
from .calibration_view import CalibrationView
from .evaluation_view import EvaluationTab, FittsView
from .gesture_dialog import GestureDialog
from .overlay import Overlay
from .theme import BLUE, INK, ORANGE, button, draw_camera, font, gesture_name, label, screen_rect, screens

HOTKEYS = {"<ctrl>+<alt>+a": "toggle", "<ctrl>+<alt>+c": "recalibrate"}
ERRORS = {
    "camera_open": "打不開攝影機。請確認沒有其他程式正在使用它，並檢查系統的攝影機權限，或到「設定」換一台。",
    "camera_read": "攝影機中斷了。請檢查連接線，再重新開啟。",
    "model_missing": "缺少手部偵測模型。請照 README 的安裝步驟下載 hand_landmarker.task。",
    "unexpected": "追蹤意外停止了。詳細原因在終端機的訊息裡，請重新開啟攝影機。",
}
GESTURE_HELP = [("拇指＋食指捏合", "左鍵點擊，快速兩次是雙擊"), ("拇指＋食指捏住不放", "拖曳，放開就放下"),
                ("拇指＋中指捏合", "右鍵"), ("食指中指併攏，上下移動", "滾動頁面"), ("握拳", "鎖定游標")]


class CameraPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.snap = None
        self.message = "攝影機尚未開啟"
        self.setMinimumWidth(480)

    def resizeEvent(self, e):
        self.setFixedHeight(round(self.width() * 9 / 16))
        super().resizeEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect())
        if self.snap is not None:
            draw_camera(p, area, self.snap)
            return
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(INK))
        p.drawRoundedRect(area, 10, 10)
        p.setFont(font(16))
        p.setPen(QColor("#C9CDD8"))
        p.drawText(area.adjusted(40, 0, -40, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)


class MainWindow(QMainWindow):
    hotkey = pyqtSignal(str)             # emitted from pynput's thread, delivered on ours

    def __init__(self, data_dir: Path, make_source, make_mouse, global_hotkeys: bool = True):
        """make_source(camera_index) opens a hand source; make_mouse(rect, yields) an output."""
        super().__init__()
        self.setWindowTitle("AirPointer")
        self.resize(1180, 700)
        self.data_dir, self.make_source, self.make_mouse = data_dir, make_source, make_mouse
        self.cfg = Config.load(data_dir / "config.json")
        if self.cfg.screen_index >= len(screens()):
            self.cfg.screen_index = 0
        self.calibration = Calibration.load(data_dir / "calibration.json")
        self._drop_stale_calibration()
        self.worker: Worker | None = None
        self.overlay = Overlay()
        self._full_screen: QWidget | None = None      # calibration or pointing test, while open
        self._resume = False
        self.results = Results(data_dir / "results")

        self._build()
        self._save_timer = QTimer(self, singleShot=True, interval=250, timeout=self._apply_config)
        self._poll = QTimer(self, interval=33, timeout=self._refresh)
        self._poll.start()
        self._listener = None
        if global_hotkeys:
            self._listen()
        self.hotkey.connect(lambda name: {"toggle": self.toggle, "recalibrate": self.quick_calibrate}[name]())
        self._refresh()

    # -- layout -------------------------------------------------------------------------------

    def _build(self) -> None:
        self.camera = CameraPanel()
        self.camera_button = button("開啟攝影機", self.toggle_camera)
        self.state = label("", "title", wrap=False)
        self.detail = label("", "muted")
        self.main_chip, self.helper_chip = label("", wrap=False), label("", wrap=False)
        chips = QHBoxLayout()
        chips.setSpacing(20)
        chips.addWidget(self.main_chip)
        chips.addWidget(self.helper_chip)
        chips.addStretch()
        chips.addWidget(self.camera_button)
        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.camera)
        left.addLayout(chips)
        left.addSpacing(10)
        left.addLayout(_gesture_help())
        left.addStretch()

        self.evaluation = EvaluationTab(self.results)
        self.evaluation.run_test.connect(self.run_fitts)
        self.tabs = QTabWidget()
        self.tabs.setFixedWidth(480)
        for widget, title in ((self._control_tab(), "控制"), (self._gesture_tab(), "自訂手勢"),
                              (self._settings_tab(), "設定"), (self.evaluation, "評估")):
            self.tabs.addTab(widget, title)

        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(24, 24, 24, 24)
        row.setSpacing(28)
        row.addLayout(left, 1)
        row.addWidget(self.tabs)
        self.setCentralWidget(page)

    def _control_tab(self) -> QWidget:
        self.toggle_button = button("", self.toggle, "primary")
        self.calibrate_button = button("校正", self.calibrate)
        self.quick_button = button("快速重新校正", self.quick_calibrate)
        self.calibration_text = label("", "muted")
        box = _column()
        box.addWidget(self.state)
        box.addWidget(self.detail)
        box.addSpacing(4)
        box.addWidget(self.toggle_button)
        box.addSpacing(16)
        box.addWidget(label("校正", "section"))
        box.addWidget(self.calibration_text)
        row = QHBoxLayout()
        row.addWidget(self.calibrate_button)
        row.addWidget(self.quick_button)
        row.addStretch()
        box.addLayout(row)
        box.addSpacing(16)
        box.addWidget(label("隨時可用的快捷鍵", "section"))
        box.addWidget(label("Ctrl + Alt + A　開始或停止控制\nCtrl + Alt + C　快速重新校正", "muted"))
        return _page(box)

    def _gesture_tab(self) -> QWidget:
        box = _column()
        box.addWidget(label("自訂手勢", "section"))
        box.addWidget(label("錄下副手的一個姿勢，就能用它觸發快捷鍵，例如複製或切換視窗。", "muted"))
        self.custom_list = QVBoxLayout()
        box.addLayout(self.custom_list)
        self.add_gesture_button = button("新增手勢", self.add_gesture)
        row = QHBoxLayout()
        row.addWidget(self.add_gesture_button)
        row.addStretch()
        box.addLayout(row)
        self._fill_custom()
        return _page(box)

    def _settings_tab(self) -> QWidget:
        box = _column()
        box.addWidget(label("裝置", "section"))
        box.addLayout(self._choice("指向的手", "dominant_hand", [("右手", "Right"), ("左手", "Left")]))
        box.addLayout(self._choice("攝影機", "camera_index", [(f"攝影機 {i + 1}", i) for i in range(4)]))
        box.addLayout(self._choice("控制的螢幕", "screen_index", [
            (f"螢幕 {i + 1}（{screen_rect(s)[2]}×{screen_rect(s)[3]}）", i) for i, s in enumerate(screens())]))
        box.addSpacing(12)
        box.addWidget(label("游標", "section"))
        box.addLayout(self._slider("移動幅度", "sensitivity", .3, 1.5, "小", "大"))
        box.addWidget(label("手移動一段距離時，游標走多遠。調小後手要移動得更多，抖動也會等比例變小。如果游標到不了螢幕邊緣，就調大一點。不需要重新校正。", "muted"))
        box.addLayout(self._slider("平滑程度", "smoothing", 0, 1, "跟手", "穩定"))
        box.addLayout(self._slider("靜止範圍", "dead_zone", 0, .02, "小", "大"))
        box.addLayout(self._slider("沿手指方向延伸", "ray_gain", 0, 2, "關閉", "強"))
        box.addWidget(label("延伸會把指尖沿手指方向往外推，手動得更少，但抖動也會放大。調整後需要重新校正。", "muted"))
        box.addSpacing(12)
        box.addWidget(label("手勢", "section"))
        box.addLayout(self._slider("捏合靈敏度", "pinch_threshold", .12, .4, "要捏緊", "靠近就算"))
        box.addLayout(self._slider("多久變成拖曳", "hold_time", .2, 1, "短", "長"))
        box.addLayout(self._slider("滾動速度", "scroll_speed", 3, 30, "慢", "快"))
        box.addWidget(self._check("反向滾動（內容跟著手移動）", "natural_scroll"))
        box.addWidget(self._check("握拳切換鎖定，不用一直握著", "fist_toggles"))
        box.addSpacing(12)
        box.addWidget(label("安全", "section"))
        box.addWidget(self._check("移動實體滑鼠時暫停 AirPointer", "yield_to_mouse"))
        return _page(box)

    def _choice(self, text: str, key: str, options) -> QHBoxLayout:
        w = QComboBox()
        w.setAccessibleName(text)
        for name, value in options:
            w.addItem(name, value)
        w.setCurrentIndex(max(0, w.findData(getattr(self.cfg, key))))
        w.currentIndexChanged.connect(lambda: self._change(key, w.currentData()))
        row = QHBoxLayout()
        name = label(text, wrap=False)
        name.setFixedWidth(120)
        row.addWidget(name)
        row.addWidget(w, 1)
        return row

    def _slider(self, text: str, key: str, low: float, high: float, left: str, right: str) -> QHBoxLayout:
        w = QSlider(Qt.Orientation.Horizontal)
        w.setAccessibleName(text)
        w.setRange(0, 100)
        w.setValue(round((getattr(self.cfg, key) - low) / (high - low) * 100))
        w.valueChanged.connect(lambda v: self._change(key, round(low + (high - low) * v / 100, 5)))
        row = QHBoxLayout()
        for i, (part, role, width) in enumerate(((text, "", 120), (left, "muted", 46), (right, "muted", 60))):
            name = label(part, role, wrap=False)
            name.setFixedWidth(width)
            if i == 1:
                name.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if i == 2:
                row.addWidget(w, 1)
            row.addWidget(name)
        return row

    def _check(self, text: str, key: str) -> QCheckBox:
        w = QCheckBox(text)
        w.setChecked(getattr(self.cfg, key))
        w.toggled.connect(lambda on: self._change(key, on))
        return w

    def _fill_custom(self) -> None:
        while (item := self.custom_list.takeAt(0)) is not None:
            item.widget().hide()
            item.widget().deleteLater()
        if not self.cfg.custom_gestures:
            self.custom_list.addWidget(label("還沒有自訂手勢。", "muted"))
        for c in self.cfg.custom_gestures:
            line = QWidget()
            row = QHBoxLayout(line)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(label(c["name"], wrap=False))
            row.addWidget(label(c["keys"], "muted", wrap=False), 1)
            row.addWidget(button("刪除", lambda name=c["name"]: self._remove_gesture(name)))
            self.custom_list.addWidget(line)

    # -- configuration ------------------------------------------------------------------------

    def _change(self, key: str, value) -> None:
        self.cfg = replace(self.cfg, **{key: value})
        self._save_timer.start()                     # sliders fire constantly; apply once they rest

    def _drop_stale_calibration(self) -> None:
        if self.calibration and not self.calibration.matches(self.cfg):
            self.calibration = None

    def _apply_config(self) -> None:
        self._save_timer.stop()
        self.cfg.save(self.data_dir / "config.json")
        self._drop_stale_calibration()
        if self.worker is None:
            return
        if self._opened_camera != self.cfg.camera_index:
            self._close_camera()
            self._open_camera()
            return
        self.worker.configure(self.cfg, self.calibration, self._aspect())
        self.worker.mouse.rect = self._rect()
        self.worker.mouse.yield_to_mouse = self.cfg.yield_to_mouse

    def _screen(self):
        return screens()[min(self.cfg.screen_index, len(screens()) - 1)]

    def _rect(self):
        return screen_rect(self._screen())

    def _aspect(self) -> float:
        _, _, w, h = self._rect()
        return w / h

    # -- actions ------------------------------------------------------------------------------

    @property
    def tracking(self) -> bool:
        return self.worker is not None and self.worker.running and self.worker.latest is not None

    def toggle_camera(self) -> None:
        if self.worker is None:
            self._open_camera()
        else:
            self._close_camera()
            self.camera.message = "攝影機尚未開啟"
        self._refresh()

    def _open_camera(self) -> None:
        self._opened_camera = index = self.cfg.camera_index
        self.worker = Worker(lambda: self.make_source(index), self.make_mouse(self._rect(), self.cfg.yield_to_mouse),
                             self.cfg, self.calibration, self._aspect())
        self.camera.message = "正在開啟攝影機…"
        self.worker.start()

    def _close_camera(self) -> None:
        if self.worker:
            self.worker.stop()
            self.worker = None

    def toggle(self) -> None:
        if not self.tracking or self._full_screen:
            return
        if self.calibration is None:
            self.calibrate()
        else:
            self.worker.set_active(not self.worker.active)
            self._refresh()

    def calibrate(self, quick: bool = False) -> None:
        if not self.tracking or self._full_screen:
            return
        if self._save_timer.isActive():
            self._apply_config()
            if not self.tracking:
                return
        self._resume = self.worker.active
        self.worker.set_active(False)
        view = CalibrationView(self.worker, self.cfg, self._screen(), quick)
        view.finished.connect(self._calibrated)
        self._show_full_screen(view)

    def quick_calibrate(self) -> None:
        self.calibrate(quick=True)

    def _show_full_screen(self, view: QWidget) -> None:
        self._full_screen = view
        view.showFullScreen()
        view.raise_()
        view.activateWindow()

    def _calibrated(self, calibration) -> None:
        self._full_screen = None
        if calibration is not None:
            self.calibration = calibration
            calibration.save(self.data_dir / "calibration.json")
        if self.worker is None:
            return
        if calibration is not None:
            self.worker.configure(self.cfg, calibration, self._aspect())
        if calibration is not None or self._resume:
            self.worker.set_active(True)

    def add_gesture(self) -> None:
        if not self.tracking or self._full_screen:
            return
        self.worker.set_active(False)
        dialog = GestureDialog(self.worker, self.cfg, self)
        if dialog.exec():
            self._change("custom_gestures", [*self.cfg.custom_gestures, dialog.result_gesture])
            self._fill_custom()

    def _remove_gesture(self, name: str) -> None:
        self._change("custom_gestures", [c for c in self.cfg.custom_gestures if c["name"] != name])
        self._fill_custom()

    def run_fitts(self, participant: str, device: str) -> None:
        if self._full_screen:
            return
        if device == "airpointer" and not (self.tracking and self.calibration):
            self.evaluation.message.setText("請先開啟攝影機並完成校正，再測試 AirPointer。")
            return
        self._resume = self.worker is not None and self.worker.active
        if self.worker:
            self.worker.set_active(device == "airpointer")
        view = FittsView(self._screen(), participant, device)
        view.finished.connect(self._tested)
        self._show_full_screen(view)

    def _tested(self, trials) -> None:
        self._full_screen = None
        if self.worker:
            self.worker.set_active(self._resume)
        if trials:
            self.results.add_trials(trials)
            self.evaluation.message.setText(f"已儲存 {len(trials)} 次點擊。")
            self.evaluation.refresh()
        else:
            self.evaluation.message.setText("測試已取消，沒有儲存資料。")

    # -- live state ---------------------------------------------------------------------------

    def _refresh(self) -> None:
        if self.worker and not self.worker.running and self.worker.error:
            self.camera.message = ERRORS[self.worker.error]
            self.worker = None
        snap = self.worker.latest if self.worker else None
        self.camera.snap = snap
        self.camera.update()
        self.overlay.refresh(snap)

        on = snap is not None
        active = on and self.worker.active
        self.camera_button.setText("關閉攝影機" if self.worker else "開啟攝影機")
        main = "看不到" if not (on and snap.frame.main) else "追蹤中"
        helper = "看不到" if not (on and snap.frame.helper) else gesture_name(snap.frame.gesture, snap.frame.dragging)
        self.main_chip.setText(f'<span style="color:{ORANGE}">●</span> 主手：{main}')
        self.helper_chip.setText(f'<span style="color:{BLUE}">●</span> 副手：{helper}')

        if not on:
            state, detail = "尚未開始", "先按畫面下方的「開啟攝影機」。影像只在這台電腦上處理，不會儲存。"
        elif active:
            state, detail = "控制中", f"每秒 {snap.fps:.0f} 幀"
        elif self.calibration is None:
            state, detail = "需要校正", "依序指向螢幕上的 5 個點，再測試 3 個點。"
        else:
            state, detail = "準備好了", f"每秒 {snap.fps:.0f} 幀"
        self.state.setText(state)
        self.detail.setText(detail)
        self.toggle_button.setText("停止控制" if active else "校正並開始" if self.calibration is None else "開始控制游標")
        for b in (self.toggle_button, self.calibrate_button, self.quick_button, self.add_gesture_button):
            b.setEnabled(on)
        c = self.calibration
        self.calibration_text.setText(
            "尚未校正。" if c is None else "已快速校正，沒有測量誤差。" if c.mean_error is None
            else f"已校正，平均誤差是螢幕高度的 {c.mean_error:.1%}。")

    def _listen(self) -> None:
        from pynput import keyboard
        self._listener = keyboard.GlobalHotKeys(
            {keys: (lambda n=name: self.hotkey.emit(n)) for keys, name in HOTKEYS.items()})
        self._listener.start()

    def closeEvent(self, e):
        if self._save_timer.isActive():
            self._apply_config()
        if self._full_screen:
            self._full_screen.close()
        self._close_camera()
        self._poll.stop()
        self.overlay.close()
        if self._listener:
            self._listener.stop()
        super().closeEvent(e)


def _gesture_help() -> QGridLayout:
    grid = QGridLayout()
    grid.setVerticalSpacing(6)
    grid.setHorizontalSpacing(24)
    grid.setColumnStretch(1, 1)
    for i, (gesture, effect) in enumerate(GESTURE_HELP):
        grid.addWidget(label(gesture, wrap=False), i, 0)
        grid.addWidget(label(effect, "muted", wrap=False), i, 1)
    return grid


def _column() -> QVBoxLayout:
    box = QVBoxLayout()
    box.setSpacing(10)
    return box


def _page(box: QVBoxLayout) -> QScrollArea:
    box.setContentsMargins(4, 18, 16, 18)
    box.addStretch()
    inner = QWidget()
    inner.setLayout(box)
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(inner)
    return area
