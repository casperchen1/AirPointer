"""AirPointer: point at the screen with one hand, click with the other."""
import os

# Windows Media Foundation takes over 30 seconds to open some webcams while this is on.
# OpenCV reads it once, so it must be set before anything imports cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
