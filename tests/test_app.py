"""The real window, worker and calibration, driven by a scripted hand. Nothing touches the OS mouse."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from test_core import to_camera

from airpointer.engine import Event, Frame
from airpointer.evaluation import Results, Trial, ring, summarise, sus_score
from airpointer.mouse import NullMouse, SystemMouse
from airpointer.tracker import SourceError, make_hand
from airpointer.ui.main_window import MainWindow
from airpointer.ui import theme


class ScriptedSource:
    """Points wherever the test says, with a little jitter. Runs faster than real time."""

    at, pose, main = (.5, .5), "open", True
    SPEED = 8

    def __init__(self, *_):
        self.n, self.rng = 0, np.random.default_rng(0)

    def read(self):
        time.sleep(1 / 30 / self.SPEED)
        self.n += 1
        cls = type(self)
        tip = make_hand("point", (0, 0)).xy[8]
        hands = [make_hand(cls.pose, (.4, .7), side="Left")]
        if cls.main:
            hands.append(make_hand("point", to_camera(*cls.at) - tip + self.rng.normal(0, .0008, 2)))
        return np.zeros((720, 1280, 3), np.uint8), hands, self.n / 30

    def close(self):
        pass


@pytest.fixture(scope="session")
def app():
    a = QApplication.instance() or QApplication([])
    theme.apply(a)
    return a


@pytest.fixture
def window(app, tmp_path):
    ScriptedSource.at, ScriptedSource.pose, ScriptedSource.main = (.5, .5), "open", True
    w = MainWindow(tmp_path, ScriptedSource, NullMouse, global_hotkeys=False)
    w.show()
    yield w
    w.close()


def wait(condition, seconds=8):
    end = time.time() + seconds
    while time.time() < end:
        QApplication.processEvents()
        if condition():
            return
        time.sleep(.002)
    raise AssertionError("timed out")


def follow(window):
    """Keep pointing at whichever calibration target is lit, like a user would."""
    view = window._full_screen
    if view is not None and view.stage != "result":
        ScriptedSource.at = view._targets[min(len(view._recorded), len(view._targets) - 1)]
    return view


def calibrate(window):
    window.toggle_camera()
    wait(lambda: window.tracking)
    window.toggle()                                   # no calibration yet, so this opens it
    assert window._full_screen is not None
    wait(lambda: follow(window).stage == "result", 20)


def test_calibrate_then_control(window, tmp_path):
    calibrate(window)
    view = window._full_screen
    assert view.error < .03
    QTest.keyClick(view, Qt.Key.Key_Return)
    wait(lambda: window.worker.active)
    ScriptedSource.at = (.25, .75)
    wait(lambda: (c := window.worker.latest.frame.cursor) and np.allclose(c, (.25, .75), atol=.02))
    ScriptedSource.pose = "left"
    wait(lambda: window.worker.latest.frame.dragging)
    ScriptedSource.pose = "open"
    wait(lambda: ("up", "") in window.worker.mouse.log)
    assert (tmp_path / "calibration.json").exists()

    window.quick_calibrate()
    wait(lambda: follow(window) is None, 15)
    assert window.worker.active and window.calibration.mean_error is None


def test_changing_hands_discards_the_calibration(window):
    calibrate(window)
    QTest.keyClick(window._full_screen, Qt.Key.Key_Return)
    window._change("dominant_hand", "Left")
    wait(lambda: window.calibration is None)
    assert not window.worker.active


def test_escape_cancels_calibration(window):
    window.toggle_camera()
    wait(lambda: window.tracking)
    window.calibrate()
    QTest.keyClick(window._full_screen, Qt.Key.Key_Escape)
    assert window._full_screen is None and window.calibration is None and not window.worker.active


def test_camera_failure_is_explained(window):
    def broken(_):
        raise SourceError("camera_open")
    window.make_source = broken
    window.toggle_camera()
    wait(lambda: window.worker is None)
    assert "打不開攝影機" in window.camera.message


def test_fitts_run_saves_results(window):
    window.run_fitts("P01", "mouse")
    view = window._full_screen
    while window._full_screen is not None:
        x, y = view.targets[view.step]
        point = QPointF(view.width() / 2 + x * view.height(), view.height() / 2 + y * view.height())
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point.toPoint())
    trials = window.results.trials()
    assert len(trials) == 55 and all(t.hit for t in trials)
    assert window.evaluation.table.item(1, 3).text() == "55"


def test_airpointer_test_needs_calibration(window):
    window.run_fitts("P01", "airpointer")
    assert window._full_screen is None and "校正" in window.evaluation.message.text()


# -- operating system output, with the OS replaced ---------------------------------------------

class FakeController:
    def __init__(self):
        self.position, self.calls = (0, 0), []

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name, self.position))


@pytest.fixture
def mouse():
    m = SystemMouse((100, 0, 1001, 501))
    m._mouse = FakeController()
    return m


def test_mouse_moves_before_pressing_and_releases_before_moving(mouse):
    mouse.apply(Frame(cursor=(.5, .5), events=[Event("down", amount=1)]))
    mouse.apply(Frame(cursor=(1, 1), events=[Event("up")]))
    assert mouse._mouse.calls == [("press", (600, 250)), ("release", (600, 250))]
    assert mouse._mouse.position == (1100, 500)


def test_click_goes_to_the_aim_point_and_the_cursor_returns(mouse):
    mouse.apply(Frame(cursor=(1, 1), events=[Event("click", amount=1, at=(.5, .5))]))
    assert mouse._mouse.calls == [("press", (600, 250)), ("release", (600, 250))]
    assert mouse._mouse.position == (1100, 500)
    mouse.apply(Frame(cursor=(1, 1)))
    assert not mouse.yielding                 # the detour is not mistaken for the real mouse


def test_cursor_glides_between_camera_frames(mouse, monkeypatch):
    now = [10.0]
    monkeypatch.setattr("airpointer.mouse.time.perf_counter", lambda: now[0])
    mouse.apply(Frame(cursor=(0, 0)), over=.04)              # the first position is taken at once
    mouse.apply(Frame(cursor=(1, 1)), over=.04)
    xs = []
    for _ in range(5):
        mouse.glide()
        xs.append(mouse._mouse.position[0])
        now[0] += .01
    assert xs == [100, 350, 600, 850, 1100]
    # A click in mid-glide returns to where the cursor was, not to the end of the glide.
    mouse.apply(Frame(cursor=(0, 0), events=[Event("click", amount=1, at=(.5, .5))]), over=.04)
    assert mouse._mouse.position == (1100, 500)
    # The user's own mouse is never fought.
    mouse._mouse.position = (300, 300)
    now[0] += .02
    mouse.glide()
    assert mouse._mouse.position == (300, 300)
    mouse.apply(Frame(cursor=(0, 0)), over=.04)
    mouse.glide()
    assert mouse.yielding and mouse._mouse.position == (300, 300)


def test_real_mouse_takes_over_and_drops_the_drag(mouse):
    mouse.apply(Frame(cursor=(.5, .5), events=[Event("down", amount=1)]))
    mouse._mouse.position = (300, 300)
    mouse.apply(Frame(cursor=(.6, .6)))
    assert mouse.yielding and mouse._mouse.position == (300, 300)
    assert [c[0] for c in mouse._mouse.calls] == ["press", "release"]


def test_slow_double_click_adds_the_missing_click(mouse):
    mouse.apply(Frame(cursor=(.5, .5), events=[Event("down", amount=1)]))
    mouse.apply(Frame(events=[Event("up")]))
    mouse._last_down -= 5
    mouse.apply(Frame(events=[Event("down", amount=2)]))
    assert [c[0] for c in mouse._mouse.calls] == ["press", "release", "click", "press"]


# -- evaluation maths --------------------------------------------------------------------------

def test_ring_targets_are_nearly_opposite():
    pts = np.array(ring(.6))
    gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert len(set(map(tuple, pts.round(6)))) == 11 and np.allclose(gaps, gaps[0]) and .58 < gaps[0] <= .6


def test_throughput_matches_a_hand_calculation():
    # One axis, distance 1, endpoint SD exactly .05, one second each.
    offsets = np.array([-1, 0, 1]) * .05
    trials = [Trial("P", "mouse", "s", 1, .2, 0, 0, 1, 0, 1 + o, 0, 1.0, 1) for o in offsets]
    s = summarise(trials)
    assert s["throughput"] == pytest.approx(np.log2(1 / (4.133 * .05) + 1))
    assert s["error_rate"] == 0 and np.isnan(summarise([])["time"])


def test_sus():
    assert sus_score([5, 1] * 5) == 100 and sus_score([1, 5] * 5) == 0 and sus_score([3] * 10) == 50
    with pytest.raises(ValueError):
        sus_score([3] * 9)


def test_results_survive_chinese_notes(tmp_path):
    r = Results(tmp_path)
    r.add_scenario("P01", "瀏覽網頁", "mouse", 12.34, "完成", "手有點痠，但可以")
    r.add_scenario("P01", "瀏覽網頁", "mouse", 5, "失敗", "")
    rows = r._read("scenarios.csv")
    assert len(rows) == 2 and rows[0]["note"] == "手有點痠，但可以" and rows[0]["participant"] == "P01"
