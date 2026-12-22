import numpy as np
import pytest

from airpointer import gestures as g
from airpointer.calibration import TARGETS, Calibration, CalibrationError, DwellSampler, mean_error
from airpointer.config import Config
from airpointer.engine import Engine
from airpointer.filters import CursorSmoother, DeadZone, OneEuroFilter
from airpointer.hands import RoleAssigner
from airpointer.mouse import parse_keys
from airpointer.tracker import make_hand

DT = 1 / 30
# A plausible camera quad: small, skewed, mirrored orientation.
CORNERS = [(1.05, .30), (1.42, .33), (1.38, .55), (1.08, .52)]


def true_map():
    import cv2
    return cv2.getPerspectiveTransform(np.float32(TARGETS[:4]), np.float32(CORNERS))


def to_camera(x, y):
    p = true_map() @ (x, y, 1)
    return p[:2] / p[2]


def calibration(**kw):
    return Calibration.fit([to_camera(*t) for t in TARGETS], **kw)


def pointing_at(x, y):
    offset = make_hand("point", (0, 0)).xy[8]
    return make_hand("point", to_camera(x, y) - offset)


class Rig:
    """Runs the engine on synthetic hands."""

    def __init__(self, **cfg):
        self.engine, self.t = Engine(Config(**cfg), calibration()), 0.0
        self.events, self.frame = [], None
        self.raw, self.path = [], []

    def run(self, seconds, pose="open", at=(.5, .5), wrist=(.4, .7), main=True):
        for i in range(round(seconds / DT)):
            self.t += DT
            w = wrist(i * DT) if callable(wrist) else wrist
            hands = ([pointing_at(*at)] if main else []) + ([make_hand(pose, w, side="Left")] if pose else [])
            self.frame = self.engine.process(hands, self.t)
            self.events += [(e.kind, e.amount) for e in self.frame.events]
            self.raw += self.frame.events
            self.path.append(self.frame.cursor)
        return self


# -- calibration ---------------------------------------------------------------------------

def test_calibration_recovers_the_mapping():
    c = calibration()
    for p in [(.1, .9), (.5, .5), (.77, .21), (0, 0), (1, 1)]:
        assert c.map(to_camera(*p)) == pytest.approx(p, abs=1e-4)


def test_calibration_tolerates_noise():
    rng = np.random.default_rng(1)
    c = Calibration.fit([to_camera(*t) + rng.normal(0, .002, 2) for t in TARGETS])
    pts = [(.3, .3), (.7, .6)]
    assert mean_error(c, [to_camera(*p) for p in pts], pts, 16 / 9) < .04


def test_points_past_the_horizon_do_not_flip_sides():
    c = calibration()
    for k in range(1, 60):
        far = np.array(CORNERS[1]) + (k * .1, 0)
        assert c.map(far)[0] > .9


@pytest.mark.parametrize("pts, reason", [
    ([(.5, .5)] * 5, "bad_shape"),
    ([(.1, .1), (.2, .2), (.3, .3), (.4, .4), (.5, .5)], "bad_shape"),
    ([CORNERS[1], CORNERS[0], CORNERS[3], CORNERS[2], (1.2, .4)], "bad_shape"),
    ([(.5, .5), (.53, .5), (.53, .53), (.5, .53), (.515, .515)], "too_small"),
    ([(.1, .1)] * 3, "too_few_points"),
])
def test_bad_calibrations_are_rejected(pts, reason):
    with pytest.raises(CalibrationError) as e:
        Calibration.fit(pts, TARGETS[:len(pts)])
    assert e.value.reason == reason


def test_calibration_round_trip(tmp_path):
    c = calibration(ray_gain=.5)
    c.save(tmp_path / "c.json")
    again = Calibration.load(tmp_path / "c.json")
    assert np.allclose(c.H, again.H) and again.matches(Config(ray_gain=.5)) and not again.matches(Config())


def test_dwell_needs_the_finger_to_move_between_targets():
    s, t = DwellSampler(dwell=1, settle=.5), 0.0

    def hold(p, seconds):
        nonlocal t
        for _ in range(round(seconds / DT)):
            t += DT
            if (r := s.update(p, t)) is not None:
                return r
    assert hold((.5, .5), 2) == pytest.approx((.5, .5))
    assert hold((.5, .5), 3) is None
    assert hold((.8, .5), 2) == pytest.approx((.8, .5))


# -- smoothing -----------------------------------------------------------------------------

def test_filter_calms_jitter_and_follows_fast_motion():
    rng, f = np.random.default_rng(0), CursorSmoother(.5, 0)
    noisy = rng.normal(.5, .005, (300, 2))
    out = np.array([f(p, i * DT) for i, p in enumerate(noisy)])
    assert out[50:].std() < noisy[50:].std() * .5
    f = OneEuroFilter(1.3, 4)
    for i in range(30):
        y = f([i * .05], i * DT)              # 1.5 screen heights per second
    assert 29 * .05 - y[0] < .09              # under two frames behind


def test_noise_does_not_loosen_the_filter():
    """One camera pixel of noise at 480p, magnified 17 times by a small calibration area."""
    noisy = .5 + np.random.default_rng(0).normal(0, 17 / 1080, (1000, 2))
    def wobble(f):
        return np.array([f(p, i * DT) for i, p in enumerate(noisy)])[100:].std() * 1080
    steps = [wobble(CursorSmoother(s, .004)) for s in (0, .5, 1)]
    assert steps[0] > steps[1] > steps[2]
    assert steps[1] < wobble(OneEuroFilter(4 * .1 ** .5, 4)) * .75      # the previous default


def test_dead_zone_trails_without_jumping():
    d = DeadZone(.01)
    d([0, 0])
    assert d([.009, 0])[0] == 0
    assert d([.012, 0])[0] == pytest.approx(.002)


# -- gestures ------------------------------------------------------------------------------

@pytest.mark.parametrize("pose, expected", [
    ("open", g.NONE), ("point", g.NONE), ("left", g.LEFT), ("right", g.RIGHT), ("scroll", g.SCROLL), ("fist", g.FIST)])
@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("size", [.06, .13, .25])
def test_classification(pose, expected, side, size):
    assert g.classify(make_hand(pose, (.5, .7), size, side), Config()) == expected


def test_click():
    r = Rig().run(.5).run(.2, "left")
    assert r.events == []                     # sent whole when the pinch ends, so it cannot drag
    assert r.run(.5).events == [("click", 1)]


def test_one_frame_glitch_is_ignored():
    assert Rig().run(.5).run(DT * 2, "left").run(.5).events == []


def test_double_click_lands_on_the_same_spot():
    r = Rig().run(.5).run(.2, "left").run(.15, at=(.51, .5)).run(.2, "left", at=(.515, .5)).run(.3)
    assert r.events == [("click", 1), ("click", 2)]
    assert r.raw[0].at == r.raw[1].at


def test_slow_pinches_are_two_single_clicks():
    r = Rig().run(.5).run(.2, "left").run(1).run(.2, "left").run(.3)
    assert r.events == [("click", 1)] * 2


@pytest.mark.parametrize("pose", ["left", "right", "scroll"])
def test_helper_gestures_do_not_disturb_the_cursor(pose):
    """The path must be identical to the one the same hand draws with no gesture at all."""
    def sweep(helper):
        r = Rig().run(.5, at=(.2, .5))
        for i in range(60):
            r.run(DT, helper if 15 <= i < 45 else "open", at=(.2 + .01 * i, .5))
        return np.array(r.path)
    assert np.array_equal(sweep(pose), sweep("open"))


def test_click_lands_where_the_user_aimed():
    r = Rig().run(.8, at=(.3, .3)).run(.2, "left", at=(.5, .5)).run(.3, at=(.5, .5))
    assert r.events == [("click", 1)] and r.raw[0].at == pytest.approx((.3, .3), abs=.05)
    assert r.frame.cursor == pytest.approx((.5, .5), abs=.03)


def test_long_pinch_drags_from_where_it_began():
    r = Rig().run(.8, at=(.3, .3)).run(1, "left", at=(.7, .7))
    assert r.frame.dragging and r.frame.cursor == pytest.approx((.7, .7), abs=.03)
    assert r.raw[0].at == pytest.approx((.3, .3), abs=.05)
    assert r.run(.3).events == [("down", 1), ("up", 0)]


def test_drag_survives_a_short_dropout_but_not_a_long_one():
    r = Rig().run(.5).run(.6, "left").run(.2, None).run(.3, "left")
    assert r.events == [("down", 1)]
    assert r.run(.5, None).events == [("down", 1), ("up", 0)]


def test_right_click_fires_once():
    assert Rig().run(.5).run(1, "right").run(.3).events == [("right", 0)]


def test_scroll_direction():
    up = lambda t: (.4, .7 - .2 * t)
    r = Rig().run(.5).run(1, "scroll", at=(.8, .8), wrist=up)
    assert sum(a for k, a in r.events if k == "scroll") > 5
    r = Rig(natural_scroll=True).run(.5).run(1, "scroll", wrist=up)
    assert sum(a for k, a in r.events if k == "scroll") < -5


def test_ending_a_scroll_does_not_scroll():
    r = Rig().run(.5).run(.5, "scroll")
    assert r.run(.5, "open", wrist=(.4, .5)).events == []


def test_fist_locks_only_while_held():
    r = Rig().run(.5).run(.5, "fist", at=(.9, .9))
    assert r.frame.locked and r.frame.cursor is None
    r.run(.5, at=(.9, .9))
    assert not r.frame.locked and r.frame.cursor == pytest.approx((.9, .9), abs=.03)


def test_fist_toggle_blocks_clicks_while_locked():
    r = Rig(fist_toggles=True).run(.5).run(.3, "fist").run(.5).run(.3, "left").run(.3)
    assert r.frame.locked and r.events == []
    assert not r.run(.3, "fist").run(.3).frame.locked


def test_release_lets_go_of_the_button():
    r = Rig().run(.5).run(.6, "left")
    assert [e.kind for e in r.engine.release()] == ["up"] and r.engine.release() == []


def test_sensitivity_scales_travel_about_the_centre_and_still_reaches_the_edge():
    assert Rig(sensitivity=.5).run(1, at=(.9, .3)).frame.cursor == pytest.approx((.7, .4), abs=.02)
    assert Rig(sensitivity=.5).run(1, at=(.5, .5)).frame.cursor == pytest.approx((.5, .5), abs=.02)
    assert Rig(sensitivity=.5).run(2, at=(1.6, .5)).frame.cursor[0] == pytest.approx(1, abs=.01)


def test_low_confidence_holds_the_cursor():
    e = Engine(Config(), calibration())
    h = pointing_at(.5, .5)
    h.score = .4
    assert e.process([h], 0).cursor is None


def test_custom_gesture():
    cfg = Config()
    cfg.custom_gestures = [{"name": "three", "keys": "ctrl+c",
                            "template": g.make_template([make_hand("ok3", (.4, .7), side="Left")] * 10, cfg)}]
    e, seen = Engine(cfg, calibration()), []
    for i in range(60):
        pose = "ok3" if 15 < i < 45 else "open"
        seen += e.process([make_hand(pose, (.4, .7), .1, "Left")], i * DT).events
    assert [(x.kind, x.keys) for x in seen] == [("hotkey", "ctrl+c")]
    for pose, reason in (("left", "built_in"), ("ok3", "duplicate")):
        with pytest.raises(ValueError, match=reason):
            g.make_template([make_hand(pose, (.4, .7), side="Left")] * 10, cfg)


# -- roles ---------------------------------------------------------------------------------

def test_roles_ignore_briefly_swapped_labels():
    r = RoleAssigner()
    for i in range(60):
        a, b = make_hand("point", (1.3, .6)), make_hand("open", (.4, .7), side="Left")
        if 30 <= i < 34:
            a.side, b.side = "Left", "Right"
        main, helper = r.assign([a, b] if i % 2 else [b, a], "Right", i * DT)
        assert main is a and helper is b


def test_roles_recover_from_a_wrong_first_label():
    r = RoleAssigner()
    for i in range(40):
        a, b = make_hand("point", (1.3, .6)), make_hand("open", (.4, .7), side="Left")
        if i < 2:
            a.side, b.side = "Left", "Right"
        main, _ = r.assign([a, b], "Right", i * DT)
    assert main is a


def test_left_handed_and_single_hand():
    r = RoleAssigner()
    left = make_hand("point", (.4, .6), side="Left")
    assert r.assign([left], "Left", 0) == (left, None)
    assert RoleAssigner().assign([left], "Right", 0) == (None, left)


def test_parse_keys():
    assert len(parse_keys("Ctrl + Shift + T")) == 3
    for bad in ("", "ctrl+", "ctrl+banana"):
        with pytest.raises(ValueError):
            parse_keys(bad)


def test_config_ignores_unknown_and_broken_files(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"smoothing": 0.9, "old_setting": 1}')
    assert Config.load(p).smoothing == .9
    p.write_text("{oops")
    assert Config.load(p) == Config()
