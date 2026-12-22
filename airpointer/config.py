"""User settings, saved as JSON in the data directory."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    # devices
    camera_index: int = 0
    screen_index: int = 0
    dominant_hand: str = "Right"      # the hand that points; the other one gestures

    # pointing (distances are fractions of the screen height)
    smoothing: float = 0.5            # 0 = most responsive, 1 = steadiest
    sensitivity: float = 1.0          # cursor travel per hand travel; 1 = exactly as calibrated
    dead_zone: float = 0.004
    ray_gain: float = 0.0             # extend the fingertip along the finger; changing it needs recalibration
    min_confidence: float = 0.6

    # gestures
    pinch_threshold: float = 0.25     # thumb-to-fingertip distance / palm size
    enter_frames: int = 3
    exit_frames: int = 2
    cooldown: float = 0.4             # right click and custom gestures
    hold_time: float = 0.35           # a pinch held longer than this becomes a drag
    double_click_time: float = 0.6
    scroll_speed: float = 12.0        # wheel notches per palm length of hand travel
    natural_scroll: bool = False
    fist_toggles: bool = False        # False: locked while the fist is held. True: each fist flips the lock
    custom_threshold: float = 0.2
    custom_gestures: list[dict] = field(default_factory=list)  # {name, keys, template}

    # safety
    yield_to_mouse: bool = True       # moving the real mouse suspends AirPointer briefly

    @classmethod
    def load(cls, path: Path) -> "Config":
        try:
            raw = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), "utf-8")
