import argparse
import glob
import os
import time

from camera import CHESSBOARD_SIZE, StereoRig
from stereo import TemporalWarper
import cv2
import numpy as np

DETECT_SCALE = 0.5


def find_corners_fast(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
    ok, corners = cv2.findChessboardCorners(small, CHESSBOARD_SIZE, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK)
    return ok, (corners / DETECT_SCALE if ok else None)


def main():
    parser = argparse.ArgumentParser(description="Capture stereo calibration image pairs.")
    parser.add_argument("--out", default="calib_images", help="Output directory.")
    args = parser.parse_args()

    out_l = os.path.join(args.out, "left")
    out_r = os.path.join(args.out, "right")
    os.makedirs(out_l, exist_ok=True)
    os.makedirs(out_r, exist_ok=True)

    count = len(glob.glob(os.path.join(out_l, "*.png")))
    warper = TemporalWarper(flow_scale=0.5)
    use_warp = True
    print("Controls: 's' save pair | 't' toggle warp | 'q' quit")

    with StereoRig() as rig:
        try:
            while True:
                pair = rig.read_bracketed_pair()
                if pair is None:
                    time.sleep(0.002)
                    continue

                frame_l, frame_r0, frame_r1, alpha = pair
                if use_warp and frame_r1 is not None:
                    frame_r = warper.warp(frame_r0, frame_r1, alpha)
                else:
                    frame_r = frame_r1 if (frame_r1 is not None and alpha > 0.5) else frame_r0

                ok_l, cl = find_corners_fast(frame_l)
                ok_r, cr = find_corners_fast(frame_r)

                vis_l, vis_r = frame_l.copy(), frame_r.copy()
                if ok_l:
                    cv2.drawChessboardCorners(vis_l, CHESSBOARD_SIZE, cl, ok_l)
                if ok_r:
                    cv2.drawChessboardCorners(vis_r, CHESSBOARD_SIZE, cr, ok_r)

                preview = np.hstack((vis_l, vis_r))
                preview = cv2.resize(preview, (1280, int(round(preview.shape[0] * 1280.0 / preview.shape[1]))))
                ready = ok_l and ok_r
                status = f"Saved: {count} | Warp: {'ON' if use_warp else 'OFF'} | {'READY' if ready else 'NO BOARD'}"
                cv2.rectangle(preview, (0, 0), (preview.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(preview, status, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if ready else (0, 0, 255), 2, cv2.LINE_AA)
                cv2.imshow("Stereo Capture (Left | Right)", preview)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    if not ready:
                        print("Skipped: chessboard not detected in both views.")
                        continue
                    cv2.imwrite(os.path.join(out_l, f"{count:03d}.png"), frame_l)
                    cv2.imwrite(os.path.join(out_r, f"{count:03d}.png"), frame_r)
                    count += 1
                    print(f"Saved pair {count}")
                elif key == ord("t"):
                    use_warp = not use_warp
                elif key == ord("q"):
                    break
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
