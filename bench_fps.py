"""Compare the old (read, then detect) and new (threaded capture) camera loops on real hardware.

Usage: .venv\\Scripts\\python bench_fps.py [camera_index] [seconds]
Keep one or two hands in view while it runs. Frames stay in memory and are never saved.
"""
import statistics
import sys
import time

import airpointer  # noqa: F401  (sets camera env vars before cv2 loads)
import cv2

from airpointer.tracker import CameraSource, HandDetector


def old_loop(index: int, seconds: float):
    """The loop before this change: 30 FPS request, read and detect one after the other."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    det = HandDetector()
    try:
        return run(lambda: _old_read(cap, det), seconds)
    finally:
        cap.release()
        det.close()


def _old_read(cap, det):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera_read")
    t = time.perf_counter()
    frame = cv2.flip(frame, 1)
    return frame, det.detect(frame, t), t


def new_loop(index: int, seconds: float):
    src = CameraSource(index)
    try:
        cap = src._cap
        print(f"  camera reports {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
              f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} @ {cap.get(cv2.CAP_PROP_FPS):.0f} FPS")
        r = run(src.read, seconds)
        print(f"  exposure capped: {src._exposure_capped}")
        return r
    finally:
        src.close()


def run(read, seconds):
    for _ in range(10):                       # warm up the camera and the model
        read()
    stamps, lags, hands_seen = [], [], 0
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        _, hands, t = read()
        now = time.perf_counter()
        stamps.append(now)
        lags.append((now - t) * 1000)         # frame arrival -> hands ready
        hands_seen += bool(hands)
    gaps = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
    return {"fps": len(stamps) / seconds, "gap_ms": statistics.median(gaps),
            "lag_ms": statistics.median(lags), "hands_%": 100 * hands_seen / len(stamps)}


if __name__ == "__main__":
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 10
    print(f"Keep your hands in view. Each test runs {seconds:.0f} s.\n")
    for name, loop in [("old: read then detect, 30 FPS", old_loop), ("new: threaded capture, auto resolution + exposure", new_loop)]:
        print(name)
        r = loop(index, seconds)
        print(f"  {r['fps']:.1f} frames/s | median gap {r['gap_ms']:.1f} ms | "
              f"median frame->result {r['lag_ms']:.1f} ms | hands found in {r['hands_%']:.0f}% of frames\n")
