from dataclasses import dataclass
import os
import cv2
import numpy as np


@dataclass
class StereoCalibration:
    calib_size: tuple[int, int]
    work_size: tuple[int, int]
    Q: np.ndarray
    map_l1: np.ndarray
    map_l2: np.ndarray
    map_r1: np.ndarray
    map_r2: np.ndarray
    valid_rect: np.ndarray

    def rectify_left(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, self.map_l1, self.map_l2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def rectify_right(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, self.map_r1, self.map_r2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def load_calibration(path: str, work_width: int = 640) -> StereoCalibration:
    if not os.path.isfile(path) and path == "stereo_calib.npz":
        parent = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", path))
        if os.path.isfile(parent):
            path = parent
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Calibration file not found: {path}")

    with np.load(path) as data:
        mx_l, my_l = data["map_l_x"], data["map_l_y"]
        mx_r, my_r = data["map_r_x"], data["map_r_y"]
        Q = data["Q"].astype(np.float64)
        calib_w, calib_h = int(data["img_size"][0]), int(data["img_size"][1])

    if mx_l.dtype != np.float32:
        mx_l, my_l = cv2.convertMaps(mx_l, my_l, cv2.CV_32FC1)
        mx_r, my_r = cv2.convertMaps(mx_r, my_r, cv2.CV_32FC1)

    scale = min(1.0, float(work_width) / calib_w)
    work_w = max(64, int(round(calib_w * scale / 4.0)) * 4)
    work_h = max(64, int(round(calib_h * scale / 4.0)) * 4)

    if (work_w, work_h) != (calib_w, calib_h):
        mx_l = cv2.resize(mx_l, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        my_l = cv2.resize(my_l, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        mx_r = cv2.resize(mx_r, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        my_r = cv2.resize(my_r, (work_w, work_h), interpolation=cv2.INTER_LINEAR)

    valid_rect = (mx_l >= 0.0) & (mx_l <= calib_w - 1) & (my_l >= 0.0) & (my_l <= calib_h - 1)
    map_l1, map_l2 = cv2.convertMaps(mx_l, my_l, cv2.CV_16SC2)
    map_r1, map_r2 = cv2.convertMaps(mx_r, my_r, cv2.CV_16SC2)

    sx, sy = work_w / float(calib_w), work_h / float(calib_h)
    Q[0, 3] *= sx
    Q[1, 3] *= sy
    Q[2, 3] *= sx
    Q[3, 3] *= sx

    return StereoCalibration(
        calib_size=(calib_w, calib_h),
        work_size=(work_w, work_h),
        Q=Q.astype(np.float32),
        map_l1=map_l1,
        map_l2=map_l2,
        map_r1=map_r1,
        map_r2=map_r2,
        valid_rect=valid_rect,
    )


def num_disparities_for_depth(Q: np.ndarray, width: int, min_depth_mm: float) -> int:
    req = abs((float(Q[2, 3]) / min_depth_mm - float(Q[3, 3])) / float(Q[3, 2]))
    nd = max(16, int(np.ceil(req / 16.0)) * 16)
    return min(nd, max(16, (int(width * 0.5) // 16) * 16))


class TemporalWarper:
    """Warps the closer bracketing right frame to t_L using DIS optical flow."""

    def __init__(self, flow_scale: float = 0.5):
        self.flow_scale = flow_scale
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._grid = None

    def warp(self, r0: np.ndarray, r1: np.ndarray, alpha: float) -> np.ndarray:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        if alpha <= 0.05:
            return r0
        if alpha >= 0.95:
            return r1

        base, other, beta = (r0, r1, alpha) if alpha <= 0.5 else (r1, r0, 1.0 - alpha)
        h, w = base.shape[:2]
        if self._grid is None or self._grid[0].shape != (h, w):
            self._grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

        g0 = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY) if base.ndim == 3 else base
        g1 = cv2.cvtColor(other, cv2.COLOR_BGR2GRAY) if other.ndim == 3 else other
        if self.flow_scale < 1.0:
            s0 = cv2.resize(g0, None, fx=self.flow_scale, fy=self.flow_scale, interpolation=cv2.INTER_AREA)
            s1 = cv2.resize(g1, None, fx=self.flow_scale, fy=self.flow_scale, interpolation=cv2.INTER_AREA)
            flow = cv2.resize(self.dis.calc(s0, s1, None), (w, h), interpolation=cv2.INTER_LINEAR) / self.flow_scale
        else:
            flow = self.dis.calc(g0, g1, None)

        map_x = self._grid[0] - beta * flow[..., 0]
        map_y = self._grid[1] - beta * flow[..., 1]
        return cv2.remap(base, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class StereoMatcher:
    """OpenCV StereoSGBM with CLAHE and optional ximgproc WLS filtering."""

    def __init__(self, num_disp: int, mode: str = "3way", block_size: int = 5):
        self.num_disp = num_disp
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        sgbm_mode = cv2.STEREO_SGBM_MODE_HH if mode == "hh" else cv2.STEREO_SGBM_MODE_SGBM_3WAY
        self.left_matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
            blockSize=block_size,
            P1=16 * block_size * block_size,
            P2=64 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=12,
            speckleWindowSize=100,
            speckleRange=2,
            preFilterCap=63,
            mode=sgbm_mode,
        )
        self.right_matcher = None
        self.wls = None
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "createDisparityWLSFilter"):
            self.right_matcher = cv2.ximgproc.createRightMatcher(self.left_matcher)
            self.wls = cv2.ximgproc.createDisparityWLSFilter(self.left_matcher)
            self.wls.setLambda(6000.0)
            self.wls.setSigmaColor(1.4)
            self.wls.setLRCthresh(24)

    def compute(self, rect_l: np.ndarray, rect_r: np.ndarray, use_wls: bool = True, valid_rect: np.ndarray = None) -> np.ndarray:
        h, w = rect_l.shape[:2]
        gl = self.clahe.apply(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY))
        gr = self.clahe.apply(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY))

        nd = self.num_disp
        # Pad left border so SGBM matches across the full width instead of leaving a num_disp dead zone
        dl = self.left_matcher.compute(
            cv2.copyMakeBorder(gl, 0, 0, nd, 0, cv2.BORDER_REPLICATE),
            cv2.copyMakeBorder(gr, 0, 0, nd, 0, cv2.BORDER_REPLICATE),
        )[:, nd:]

        if use_wls and self.wls is not None:
            dr = self.right_matcher.compute(
                cv2.copyMakeBorder(gr, 0, 0, 0, nd, cv2.BORDER_REPLICATE),
                cv2.copyMakeBorder(gl, 0, 0, 0, nd, cv2.BORDER_REPLICATE),
            )[:, :w]
            disp_i16 = self.wls.filter(dl, rect_l, disparity_map_right=dr, ROI=(0, 0, w, h))
        else:
            disp_i16 = dl

        disp = disp_i16.astype(np.float32) / 16.0
        # Reject invalid disparities and WLS zero-confidence INT16_MAX overflow pixels
        valid = np.isfinite(disp) & (disp >= 0.5) & (disp < float(nd))
        if valid_rect is not None:
            valid &= valid_rect
        return np.where(valid, disp, 0.0)


class DisparityStabilizer:
    """Motion-adaptive temporal EMA in disparity space (smooths static noise, snaps on motion)."""

    def __init__(self, alpha_min: float = 0.15, img_lo: float = 4.5, img_hi: float = 14.0):
        self.alpha_min = alpha_min
        self.img_lo = img_lo
        self.img_hi = img_hi
        self._prev_disp = None
        self._prev_gray = None
        self._kernel = np.ones((5, 5), np.uint8)

    def reset(self):
        self._prev_disp = None
        self._prev_gray = None

    def apply(self, disp: np.ndarray, rect_l: np.ndarray) -> np.ndarray:
        gray = cv2.boxFilter(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY).astype(np.float32), -1, (3, 3))
        if self._prev_disp is None or self._prev_disp.shape != disp.shape:
            self._prev_disp = disp.copy()
            self._prev_gray = gray
            return disp

        img_diff = cv2.boxFilter(np.abs(gray - self._prev_gray), -1, (5, 5))
        motion_img = np.clip((img_diff - self.img_lo) / (self.img_hi - self.img_lo), 0.0, 1.0)

        disp_diff = cv2.boxFilter(np.abs(disp - self._prev_disp), -1, (3, 3))
        disp_lo = np.maximum(4.0, 0.10 * self._prev_disp)
        motion_disp = np.clip((disp_diff - disp_lo) / disp_lo, 0.0, 1.0)

        motion = cv2.dilate(np.maximum(motion_img, motion_disp), self._kernel)

        alpha = self.alpha_min + (1.0 - self.alpha_min) * motion
        blended = alpha * disp + (1.0 - alpha) * self._prev_disp
        out = np.where((disp > 0.0) & (self._prev_disp > 0.0), blended, disp)
        self._prev_disp = out
        self._prev_gray = gray
        return out


def disparity_to_depth_mm(disp: np.ndarray, Q: np.ndarray, min_mm: float, max_mm: float) -> np.ndarray:
    denom = disp * float(Q[3, 2]) + float(Q[3, 3])
    safe = (disp > 0.0) & (np.abs(denom) > 1e-12)
    depth = np.zeros_like(disp, dtype=np.float32)
    depth[safe] = float(Q[2, 3]) / denom[safe]
    return np.where((depth >= min_mm) & (depth <= max_mm), depth, 0.0)


def colorize_depth(depth_mm: np.ndarray, min_mm: float, max_mm: float) -> np.ndarray:
    valid = depth_mm > 0.0
    log_min, log_max = np.log(min_mm), np.log(max_mm)
    clamped = np.clip(depth_mm, min_mm, max_mm)
    norm = 1.0 - np.clip((np.log(clamped) - log_min) / (log_max - log_min), 0.0, 1.0)
    color = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return color


def measure_xyz(cx: int, cy: int, disp: np.ndarray, depth_mm: np.ndarray, Q: np.ndarray) -> np.ndarray | None:
    """Median metric (X, Y, Z) in meters over a 5x5 patch around (cx, cy)."""
    h, w = disp.shape
    if not (2 <= cx < w - 2 and 2 <= cy < h - 2):
        return None
    pv = depth_mm[cy - 2 : cy + 3, cx - 2 : cx + 3] > 0.0
    if not np.any(pv):
        return None

    ys, xs = np.mgrid[cy - 2 : cy + 3, cx - 2 : cx + 3]
    xv = xs[pv].astype(np.float64)
    yv = ys[pv].astype(np.float64)
    dv = disp[cy - 2 : cy + 3, cx - 2 : cx + 3][pv].astype(np.float64)
    wv = dv * float(Q[3, 2]) + float(Q[3, 3])
    xyz_mm = np.stack(((xv + float(Q[0, 3])) / wv, (yv + float(Q[1, 3])) / wv, float(Q[2, 3]) / wv), axis=-1)
    return np.median(xyz_mm, axis=0) / 1000.0
