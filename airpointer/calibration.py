"""Nine-point calibration: camera coordinates -> screen coordinates through a homography.

Camera points use the units of hands.Hand.xy. Screen points are normalised to 0..1, so
a calibration does not depend on resolution or display scaling.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

INSET = 0.08
# Corners first (fit() checks their shape), then the centre, then the middle of each edge.
# A homography has 8 unknowns: five points barely pin it down, so any error at one corner
# bends the whole mapping. Nine points let least squares average the hand's jitter out and
# keep the edges, where most of the screen is, accurate.
TARGETS = [(INSET, INSET), (1 - INSET, INSET), (1 - INSET, 1 - INSET), (INSET, 1 - INSET), (0.5, 0.5),
           (0.5, INSET), (1 - INSET, 0.5), (0.5, 1 - INSET), (INSET, 0.5)]
CHECK_TARGETS = [(0.3, 0.35), (0.7, 0.35), (0.5, 0.75)]
MAX_MEAN_ERROR = 0.08      # screen heights; above this we suggest recalibrating
MIN_AREA = 0.004           # of the camera image; smaller means jitter would dominate


class CalibrationError(ValueError):
    """The recorded points cannot give a usable mapping. `reason` is a short code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Calibration:
    H: np.ndarray
    ray_gain: float = 0.0
    dominant_hand: str = "Right"
    camera_index: int = 0
    screen_index: int = 0
    mean_error: float | None = None

    @classmethod
    def fit(cls, camera_pts, screen_pts=TARGETS, **meta) -> "Calibration":
        cam = np.asarray(camera_pts, float)
        scr = np.asarray(screen_pts, float)
        if len(cam) != len(scr) or len(cam) < 4:
            raise CalibrationError("too_few_points")
        corners = cam[:4]
        edges = np.roll(corners, -1, 0) - corners
        nxt = np.roll(edges, -1, 0)
        turns = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
        # Corners run clockwise on screen, so in the mirrored image every turn must be positive.
        if not (turns > 0).all():
            raise CalibrationError("bad_shape")
        x, y = corners.T
        if 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) < MIN_AREA:
            raise CalibrationError("too_small")
        H, _ = cv2.findHomography(cam, scr, 0)  # method 0: least squares over all points
        if H is None or not np.isfinite(H).all():
            raise CalibrationError("bad_shape")
        # H is only defined up to scale. Fix the sign so w is positive where the user points.
        H = H * np.sign(H[2] @ np.append(cam.mean(0), 1.0))
        return cls(H=H, **meta)

    def map(self, uv) -> np.ndarray:
        """Camera point -> normalised screen point, not clamped."""
        p = self.H @ np.array([uv[0], uv[1], 1.0])
        # Beyond the horizon w turns negative and would send the cursor to the opposite edge.
        # Flooring it keeps the direction right, and the caller clamps to the screen.
        return p[:2] / max(p[2], 1e-3)

    def matches(self, cfg) -> bool:
        """False when a setting changed that the stored matrix depends on."""
        return (self.ray_gain, self.dominant_hand, self.camera_index, self.screen_index) == (
            cfg.ray_gain, cfg.dominant_hand, cfg.camera_index, cfg.screen_index)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**self.__dict__, "H": self.H.tolist()}, indent=2), "utf-8")

    @classmethod
    def load(cls, path: Path) -> "Calibration | None":
        try:
            raw = json.loads(path.read_text("utf-8"))
            raw["H"] = np.array(raw["H"], float).reshape(3, 3)
            return cls(**raw)
        except (OSError, ValueError, KeyError, TypeError):
            return None


def mean_error(calibration: Calibration, camera_pts, screen_pts, aspect: float) -> float:
    """Mean distance between mapped and true points, in screen heights."""
    scale = np.array([aspect, 1.0])
    return float(np.mean([np.linalg.norm((calibration.map(c) - np.asarray(s)) * scale)
                          for c, s in zip(camera_pts, screen_pts)]))


class DwellSampler:
    """Decides when a fingertip has rested long enough, and averages it over that time.

    The average is a median: one frame where MediaPipe misplaces the fingertip would pull a
    mean off target, but barely moves a median.
    """

    def __init__(self, dwell: float = 1.0, settle: float = 0.6, radius: float = 0.02,
                 min_travel: float = 0.04):
        self.dwell, self.settle, self.radius, self.min_travel = dwell, settle, radius, min_travel
        self._previous: np.ndarray | None = None
        self.next_target()

    def next_target(self) -> None:
        self._samples: list[tuple[float, np.ndarray]] = []
        self._shown_at: float | None = None
        self.progress = 0.0

    def update(self, uv, t: float) -> np.ndarray | None:
        """Feed one frame (uv is None when no hand is visible). Returns the mean once done."""
        if self._shown_at is None:
            self._shown_at = t
        if uv is None:
            self._samples.clear()
            self.progress = 0.0
            return None
        uv = np.asarray(uv, float)
        # Without this, a finger still resting on the last target would be recorded for this one.
        still_there = self._previous is not None and np.linalg.norm(uv - self._previous) < self.min_travel
        if t - self._shown_at < self.settle or still_there:
            self._samples.clear()
            self.progress = 0.0
            return None
        self._samples.append((t, uv))
        centre = np.median([p for _, p in self._samples], axis=0)
        if np.linalg.norm(uv - centre) > self.radius:
            self._samples = [(t, uv)]
        self.progress = min(1.0, (t - self._samples[0][0]) / self.dwell)
        if self.progress < 1.0:
            return None
        self._previous = np.median([p for _, p in self._samples], axis=0)
        result = self._previous
        self.next_target()
        return result
