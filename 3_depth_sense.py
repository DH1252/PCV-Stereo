import argparse
from dataclasses import dataclass, field
import os
import time

from camera import CALIB_FILE, StereoRig
from stereo import (
    DisparityStabilizer,
    StereoMatcher,
    TemporalWarper,
    colorize_depth,
    disparity_to_depth_mm,
    load_calibration,
    measure_xyz,
    num_disparities_for_depth,
)
import cv2
import numpy as np


@dataclass
class UIState:
    point: tuple[int, int] | None = None
    ruler: list[tuple[int, int]] = field(default_factory=list)


def on_mouse(event, x, y, _flags, state: UIState):
    if event == cv2.EVENT_LBUTTONDOWN:
        state.point = (x, y)
    elif event == cv2.EVENT_RBUTTONDOWN:
        state.ruler = [(x, y)] if len(state.ruler) >= 2 else state.ruler + [(x, y)]
    elif event == cv2.EVENT_MBUTTONDOWN:
        state.point = None
        state.ruler.clear()


def draw_label(img: np.ndarray, text: str, org: tuple[int, int], color=(255, 255, 255)):
    h, w = img.shape[:2]
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    x = max(6, min(org[0], w - tw - 10))
    y = max(th + 8, min(org[1], h - bl - 6))
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + bl + 3), (15, 15, 15), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def draw_overlays(views, state: UIState, disp: np.ndarray, depth_mm: np.ndarray, Q: np.ndarray):
    if state.point is not None:
        cx, cy = state.point
        xyz = measure_xyz(cx, cy, disp, depth_mm, Q)
        text = f"Z={xyz[2]:.2f}m (X={xyz[0]:+.2f}, Y={xyz[1]:+.2f})" if xyz is not None else "Invalid depth"
        col = (255, 255, 255) if xyz is not None else (0, 120, 255)
        for img in views:
            cv2.circle(img, (cx, cy), 5, col, 2, cv2.LINE_AA)
            draw_label(img, text, (cx + 10, cy - 10), col)

    if state.ruler:
        pts_xyz = [measure_xyz(x, y, disp, depth_mm, Q) for x, y in state.ruler]
        for img in views:
            for i, (x, y) in enumerate(state.ruler):
                cv2.circle(img, (x, y), 5, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.putText(img, "A" if i == 0 else "B", (x + 7, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2, cv2.LINE_AA)
            if len(state.ruler) == 2:
                p0, p1 = state.ruler
                cv2.line(img, p0, p1, (0, 255, 255), 2, cv2.LINE_AA)
                if pts_xyz[0] is not None and pts_xyz[1] is not None:
                    d_m = float(np.linalg.norm(pts_xyz[1] - pts_xyz[0]))
                    dz_cm = (pts_xyz[1][2] - pts_xyz[0][2]) * 100.0
                    d_str = f"{d_m * 100.0:.1f}cm" if d_m < 1.0 else f"{d_m:.3f}m"
                    label, col = f"D={d_str} (dZ={dz_cm:+.1f}cm)", (0, 255, 255)
                else:
                    label, col = "Ruler: invalid depth", (0, 120, 255)
                draw_label(img, label, ((p0[0] + p1[0]) // 2 + 8, (p0[1] + p1[1]) // 2 - 8), col)


def main():
    parser = argparse.ArgumentParser(description="Real-time classical stereo depth sensing (OpenCV SGBM + WLS + DIS).")
    parser.add_argument("--calib", default=CALIB_FILE, help="Path to stereo_calib.npz.")
    parser.add_argument("--width", type=int, default=640, help="Working width in pixels.")
    parser.add_argument("--mode", choices=("3way", "hh"), default="3way", help="SGBM mode.")
    parser.add_argument("--min-depth", type=float, default=0.25, help="Minimum depth in meters.")
    parser.add_argument("--max-depth", type=float, default=20.0, help="Maximum depth in meters.")
    args = parser.parse_args()

    calib = load_calibration(args.calib, work_width=args.width)
    min_mm = max(50.0, args.min_depth * 1000.0)
    max_mm = max(min_mm + 100.0, args.max_depth * 1000.0)
    num_disp = num_disparities_for_depth(calib.Q, calib.work_size[0], min_mm)

    matcher = StereoMatcher(num_disp=num_disp, mode=args.mode)
    warper = TemporalWarper(flow_scale=0.5)
    stabilizer = DisparityStabilizer()
    print(f"Working size: {calib.work_size[0]}x{calib.work_size[1]} | numDisp={num_disp} | depth [{min_mm/1000:.2f}m, {max_mm/1000:.2f}m]")
    print("Controls: LClick=XYZ | RClick(x2)=3D ruler | MClick/'x'=clear | Space=freeze | 't'=warp | 'w'=WLS | 'f'=stab | 'e'=epipolar | 's'=save | 'q'=quit")

    state = UIState()
    use_warp = True
    use_wls = matcher.wls is not None
    use_stab = True
    frozen = False
    show_epipolar = False
    snap_idx = 0
    fps = 0.0
    prev_t = time.monotonic()
    rect_l = rect_r = disp = depth_mm = depth_bgr = None

    for win in ("Rectified Left", "Depth Map"):
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 640, 360)
        cv2.setMouseCallback(win, on_mouse, state)

    with StereoRig() as rig:
        try:
            while True:
                if not frozen:
                    pair = rig.read_bracketed_pair()
                    if pair is None:
                        time.sleep(0.001)
                        continue

                    frame_l, frame_r0, frame_r1, alpha = pair
                    fh, fw = frame_l.shape[:2]
                    if (fw, fh) != calib.calib_size:
                        raise RuntimeError(f"Frame size {fw}x{fh} != calibration {calib.calib_size[0]}x{calib.calib_size[1]}")

                    now = time.monotonic()
                    if now > prev_t:
                        inst = 1.0 / (now - prev_t)
                        fps = inst if fps == 0.0 else (0.85 * fps + 0.15 * inst)
                    prev_t = now

                    rect_l = calib.rectify_left(frame_l)
                    if use_warp and frame_r1 is not None:
                        rect_r = warper.warp(calib.rectify_right(frame_r0), calib.rectify_right(frame_r1), alpha)
                    else:
                        rect_r = calib.rectify_right(frame_r1 if (frame_r1 is not None and alpha > 0.5) else frame_r0)

                    disp = matcher.compute(rect_l, rect_r, use_wls=use_wls, valid_rect=calib.valid_rect)
                    if use_stab:
                        disp = stabilizer.apply(disp, rect_l)
                    depth_mm = disparity_to_depth_mm(disp, calib.Q, min_mm, max_mm)
                    depth_bgr = colorize_depth(depth_mm, min_mm, max_mm)

                vis_l = rect_l.copy()
                vis_d = depth_bgr.copy()
                prefix = "FROZEN" if frozen else f"{fps:.1f} fps"
                hud = f"{prefix} | Warp: {'ON' if use_warp else 'OFF'} | WLS: {'ON' if use_wls else 'OFF'} | Stab: {'ON' if use_stab else 'OFF'}"
                draw_label(vis_l, hud, (8, 22), (0, 220, 255) if frozen else (0, 255, 0))
                draw_overlays((vis_l, vis_d), state, disp, depth_mm, calib.Q)

                cv2.imshow("Rectified Left", vis_l)
                cv2.imshow("Depth Map", vis_d)

                if show_epipolar:
                    epi = np.hstack((rect_l, rect_r))
                    for y in range(0, epi.shape[0], 30):
                        cv2.line(epi, (0, y), (epi.shape[1], y), (0, 255, 0), 1)
                    cv2.imshow("Epipolar Check", epi)

                key = cv2.waitKey(15 if frozen else 1) & 0xFF
                if key == ord(" ") and rect_l is not None:
                    frozen = not frozen
                    if not frozen:
                        stabilizer.reset()
                        prev_t = time.monotonic()
                elif key == ord("t"):
                    use_warp = not use_warp
                elif key == ord("w") and matcher.wls is not None:
                    use_wls = not use_wls
                elif key == ord("f"):
                    use_stab = not use_stab
                    stabilizer.reset()
                elif key == ord("x"):
                    state.point = None
                    state.ruler.clear()
                elif key == ord("e"):
                    show_epipolar = not show_epipolar
                    if not show_epipolar:
                        cv2.destroyWindow("Epipolar Check")
                elif key == ord("s"):
                    os.makedirs("snapshots", exist_ok=True)
                    cv2.imwrite(f"snapshots/left_{snap_idx:03d}.png", rect_l)
                    cv2.imwrite(f"snapshots/depth_{snap_idx:03d}.png", vis_d)
                    np.save(f"snapshots/depth_mm_{snap_idx:03d}.npy", np.where(depth_mm > 0, depth_mm, np.nan))
                    print(f"Saved snapshot {snap_idx:03d}")
                    snap_idx += 1
                elif key == ord("q"):
                    break
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
