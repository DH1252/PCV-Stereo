import os
import platform
import threading
import time
from collections import deque

WIN_BACKEND = "MSMF"  # "MSMF" or "DSHOW"

# Avoid slow MSMF startup on Windows; must be set before importing cv2
if platform.system() == "Windows" and WIN_BACKEND == "MSMF":
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

LEFT_CAM_ID = 1
RIGHT_CAM_ID = 0
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
FPS = 30
LOCK_FOCUS = True
MANUAL_FOCUS = 400

CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE_MM = 25.0
RECTIFY_ALPHA = 0.5
CALIB_FILE = "stereo_calib.npz"


def default_backend() -> int:
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_MSMF if WIN_BACKEND == "MSMF" else cv2.CAP_DSHOW
    return cv2.CAP_V4L2 if system == "Linux" else cv2.CAP_AVFOUNDATION


def open_camera(cam_id: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cam_id, default_backend())
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {cam_id}")

    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    if not (platform.system() == "Windows" and WIN_BACKEND == "DSHOW"):
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)

    cap.grab()  # Start stream before applying UVC focus lock
    if LOCK_FOCUS:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, MANUAL_FOCUS)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {cam_id}: {w}x{h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps ({cap.getBackendName()})")
    return cap


class CameraStream:
    """Background grabber that timestamps frames and drops identical duplicates."""

    def __init__(self, cap: cv2.VideoCapture, maxlen: int = 12):
        self.cap = cap
        self.buffer = deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        prev_sig = None
        while self.running:
            if not self.cap.grab():
                time.sleep(0.002)
                continue
            ts = time.monotonic()
            ok, frame = self.cap.retrieve()
            if not ok:
                continue
            sig = frame[::16, ::16]
            if prev_sig is not None and np.array_equal(sig, prev_sig):
                time.sleep(0.001)
                continue
            prev_sig = sig.copy()
            with self.lock:
                self.buffer.append((ts, frame))

    def snapshot(self) -> list:
        with self.lock:
            return list(self.buffer)

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.5)
        self.cap.release()


class StereoRig:
    """Dual camera rig bracketing each left frame between two consecutive right frames."""

    def __init__(self, left_id: int = LEFT_CAM_ID, right_id: int = RIGHT_CAM_ID):
        self.left = CameraStream(open_camera(left_id))
        self.right = CameraStream(open_camera(right_id))
        self._last_tl = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()

    def read_bracketed_pair(self, max_gap_ms: float = 120.0):
        """Returns (frame_l, frame_r0, frame_r1, alpha) or None if no new pair is ready."""
        buf_l = self.left.snapshot()
        buf_r = self.right.snapshot()
        if not buf_l or not buf_r:
            return None

        if len(buf_r) >= 2:
            for t_l, f_l in reversed(buf_l):
                if self._last_tl is not None and t_l <= self._last_tl:
                    break
                for i in range(len(buf_r) - 2, -1, -1):
                    t_r0, f_r0 = buf_r[i]
                    t_r1, f_r1 = buf_r[i + 1]
                    if t_r0 <= t_l <= t_r1 and 0.0 < (t_r1 - t_r0) <= max_gap_ms / 1000.0:
                        self._last_tl = t_l
                        return f_l, f_r0, f_r1, (t_l - t_r0) / (t_r1 - t_r0)

        t_l, f_l = buf_l[-1]
        if self._last_tl is not None and t_l <= self._last_tl:
            return None
        if (time.monotonic() - t_l) * 1000.0 >= max_gap_ms:
            _, f_r = min(buf_r, key=lambda item: abs(item[0] - t_l))
            self._last_tl = t_l
            return f_l, f_r, None, 0.0
        return None

    def release(self):
        self.left.stop()
        self.right.stop()
