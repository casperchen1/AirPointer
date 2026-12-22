"""Cursor smoothing: One Euro Filter (Casiez et al., CHI 2012) plus a dead zone."""
from __future__ import annotations

import math

import numpy as np


class OneEuroFilter:
    """Low-pass filter whose cutoff rises with speed: steady when slow, prompt when fast.

    Speed below `noise_speed` is ignored. Detection noise alone looks like movement, and
    without this it raises the cutoff and lets itself through.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 3.0, d_cutoff: float = 1.0,
                 noise_speed: float = 0.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.noise_speed = noise_speed
        self.reset()

    def reset(self) -> None:
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, float)
        if self._x is None:
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x
        dt = t - self._t
        if dt <= 0:
            return self._x
        self._t = t
        a = self._alpha(self.d_cutoff, dt)
        self._dx = a * (x - self._x) / dt + (1 - a) * self._dx
        speed = max(0.0, float(np.linalg.norm(self._dx)) - self.noise_speed)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        return self._x


class DeadZone:
    """The output stays put until the input leaves a small circle, then trails on its edge.

    Trailing, rather than snapping to the input, avoids a visible jump when movement starts.
    """

    def __init__(self, radius: float):
        self.radius = radius
        self.reset()

    def reset(self) -> None:
        self._out = None

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if self._out is None:
            self._out = x
            return x
        delta = x - self._out
        dist = float(np.linalg.norm(delta))
        if dist > self.radius:
            self._out = self._out + delta * (1 - self.radius / dist)
        return self._out


class CursorSmoother:
    """Works in screen-height units so the feel is the same at every resolution."""

    def __init__(self, smoothing: float, dead_zone: float):
        # smoothing 0..1 maps to a minimum cutoff of 4 Hz .. 0.2 Hz
        self._euro = OneEuroFilter(min_cutoff=4.0 * 0.05 ** smoothing, beta=4.0, noise_speed=0.5 * smoothing)
        self._dead = DeadZone(dead_zone)

    def reset(self) -> None:
        self._euro.reset()
        self._dead.reset()

    def __call__(self, x, t: float) -> np.ndarray:
        return self._dead(self._euro(x, t))
