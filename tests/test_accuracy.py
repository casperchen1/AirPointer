"""Pointing accuracy: camera capture thread, nine-point calibration, robust dwell sampling."""
import threading
import time

import numpy as np
import pytest

from airpointer import tracker
from airpointer.calibration import TARGETS, Calibration, DwellSampler, mean_error
from airpointer.tracker import CameraSource, SourceError

from test_core import DT, to_camera

# -- capture thread ------------------------------------------------------------------------


class FakeCapture:
    """Delivers numbered frames at a fixed rate, like a webcam; fails after `fail_after`."""

    def __init__(self, period=.005, fail_after=None):
        self.period, self.fail_after, self.count, self.props = period, fail_after, 0, {}
        self.released = threading.Event()

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value

    def get(self, prop):
        return self.props.get(prop, 0)

    def read(self):
        time.sleep(self.period)
        if self.fail_after is not None and self.count >= self.fail_after:
            return False, None
        self.count += 1
        return True, np.full((4, 6, 3), self.count, np.uint8)

    def getBackendName(self):
        return "DSHOW"

    def release(self):
        self.released.set()


class Uncompressed(FakeCapture):
    """Ignores MJPG, like many USB 2 webcams."""

    def set(self, prop, value):
        if prop != tracker.cv2.CAP_PROP_FOURCC:
            super().set(prop, value)


class FakeDetector:
    def detect(self, frame, t):
        time.sleep(.02)                      # slower than the camera, like MediaPipe on a CPU
        return []

    def close(self):
        pass


@pytest.fixture
def camera(monkeypatch):
    def make(**kw):
        cap = FakeCapture(**kw)
        monkeypatch.setattr(tracker.cv2, "VideoCapture", lambda *a: cap)
        monkeypatch.setattr(tracker, "HandDetector", FakeDetector)
        monkeypatch.setattr(CameraSource, "MAX_MISSES", 3)
        return CameraSource(0), cap
    return make


def test_reads_skip_to_the_newest_frame(camera):
    source, cap = camera()
    try:
        seen, stamps = [], []
        for _ in range(8):
            frame, _, t = source.read()
            seen.append(int(frame[0, 0, 0]))
            stamps.append(t)
        assert seen == sorted(set(seen))                    # never the same frame twice
        assert seen[-1] - seen[0] > len(seen)               # stale frames were dropped
        assert np.all(np.diff(stamps) > 0)
        assert cap.props[tracker.cv2.CAP_PROP_FPS] == CameraSource.FPS
    finally:
        source.close()
    assert cap.released.is_set()


def test_a_dead_camera_raises(camera):
    source, _ = camera(fail_after=2)
    try:
        with pytest.raises(SourceError) as e:
            for _ in range(10):
                source.read()
        assert e.value.reason == "camera_read"
    finally:
        source.close()


def test_uncompressed_cameras_drop_to_640x480(camera, monkeypatch):
    cap = Uncompressed()
    monkeypatch.setattr(tracker.cv2, "VideoCapture", lambda *a: cap)
    monkeypatch.setattr(tracker, "HandDetector", FakeDetector)
    CameraSource(0).close()
    assert (cap.props[tracker.cv2.CAP_PROP_FRAME_WIDTH], cap.props[tracker.cv2.CAP_PROP_FRAME_HEIGHT]) == (640, 480)


@pytest.mark.parametrize("period, capped", [(.1, True), (.01, False)])
def test_slow_cameras_get_a_shorter_exposure_and_it_is_undone(camera, period, capped):
    source, cap = camera(period=period)
    try:
        end = time.perf_counter() + 2.0           # 5 warm-up frames, then a 1 s measurement
        while time.perf_counter() < end:
            source.read()
        assert source._exposure_capped == capped
        assert (tracker.cv2.CAP_PROP_EXPOSURE in cap.props) == capped
    finally:
        source.close()
    assert cap.props.get(tracker.cv2.CAP_PROP_AUTO_EXPOSURE) == .75     # auto at start, and again after


def test_falls_back_to_30_fps_when_60_costs_resolution(monkeypatch):
    class Shrinks(FakeCapture):
        def get(self, prop):
            if prop == tracker.cv2.CAP_PROP_FRAME_WIDTH and self.props.get(tracker.cv2.CAP_PROP_FPS) == 60:
                return 640
            return super().get(prop)
    cap = Shrinks()
    monkeypatch.setattr(tracker.cv2, "VideoCapture", lambda *a: cap)
    monkeypatch.setattr(tracker, "HandDetector", FakeDetector)
    source = CameraSource(0)
    source.close()
    assert cap.props[tracker.cv2.CAP_PROP_FPS] == 30


# -- calibration ---------------------------------------------------------------------------

def test_nine_points_beat_five_under_the_same_noise():
    rng = np.random.default_rng(3)
    probe = [(x, y) for x in np.linspace(.05, .95, 7) for y in np.linspace(.05, .95, 7)]
    cam = [to_camera(*p) for p in probe]
    errors = {5: [], 9: []}
    for _ in range(40):
        noisy = [to_camera(*t) + rng.normal(0, .003, 2) for t in TARGETS]
        for n in errors:
            errors[n].append(mean_error(Calibration.fit(noisy[:n], TARGETS[:n]), cam, probe, 16 / 9))
    assert len(TARGETS) == 9
    assert np.mean(errors[9]) < np.mean(errors[5]) * .85


def test_dwell_ignores_a_glitched_frame():
    s, t, result = DwellSampler(dwell=1, settle=0), 0.0, None
    for i in range(60):
        t += DT
        glitch = i == 40                                     # one wild frame, still inside the radius
        result = s.update((.5 + (.019 if glitch else 0), .5), t) if result is None else result
    assert result == pytest.approx((.5, .5), abs=1e-9)
