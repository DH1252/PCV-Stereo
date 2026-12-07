import argparse
import glob
import os

from camera import CALIB_FILE, CHESSBOARD_SIZE, RECTIFY_ALPHA, SQUARE_SIZE_MM
import cv2
import numpy as np


def detect_corners(gray: np.ndarray):
    ok, corners = cv2.findChessboardCornersSB(gray, CHESSBOARD_SIZE, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if ok:
        return True, corners
    ok, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)
    if not ok:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return True, cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def align_corner_order(cl: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Flips right corners if detected 180 degrees reversed relative to left."""
    cols = CHESSBOARD_SIZE[0]
    a, b = cl.reshape(-1, 2), cr.reshape(-1, 2)
    if np.dot(a[cols - 1] - a[0], b[cols - 1] - b[0]) < 0 and np.dot(a[-cols] - a[0], b[-cols] - b[0]) < 0:
        return cr[::-1].copy()
    return cr


def main():
    parser = argparse.ArgumentParser(description="Calibrate stereo cameras and save rectification maps.")
    parser.add_argument("--images", default="calib_images", help="Directory with left/ and right/ PNGs.")
    parser.add_argument("--out", default=CALIB_FILE, help="Output .npz path.")
    args = parser.parse_args()

    left_files = sorted(glob.glob(os.path.join(args.images, "left", "*.png")))
    right_files = sorted(glob.glob(os.path.join(args.images, "right", "*.png")))
    if not left_files or len(left_files) != len(right_files):
        raise RuntimeError(f"Mismatched or missing calibration pairs in {args.images}")

    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : CHESSBOARD_SIZE[0], 0 : CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE_MM

    objpoints, pts_l, pts_r = [], [], []
    img_size = None
    for pl, pr in zip(left_files, right_files):
        gl = cv2.imread(pl, cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(pr, cv2.IMREAD_GRAYSCALE)
        if gl is None or gr is None:
            continue
        img_size = gl.shape[::-1]
        ok_l, cl = detect_corners(gl)
        ok_r, cr = detect_corners(gr)
        if ok_l and ok_r:
            objpoints.append(objp)
            pts_l.append(cl)
            pts_r.append(align_corner_order(cl, cr))
        else:
            print(f"Dropped: {os.path.basename(pl)}")

    print(f"Valid pairs: {len(objpoints)}/{len(left_files)} at {img_size}")
    if len(objpoints) < 10:
        raise RuntimeError("Need at least 10 valid pairs.")

    rms_l, k_l, dist_l, _, _ = cv2.calibrateCamera(objpoints, pts_l, img_size, None, None, flags=cv2.CALIB_FIX_K3)
    rms_r, k_r, dist_r, _, _ = cv2.calibrateCamera(objpoints, pts_r, img_size, None, None, flags=cv2.CALIB_FIX_K3)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 120, 1e-7)
    rms_s, k_l, dist_l, k_r, dist_r, R, T, _, _ = cv2.stereoCalibrate(
        objpoints,
        pts_l,
        pts_r,
        k_l,
        dist_l,
        k_r,
        dist_r,
        img_size,
        criteria=criteria,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3,
    )

    R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(
        k_l, dist_l, k_r, dist_r, img_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=RECTIFY_ALPHA
    )

    epi_y = np.concatenate([
        np.abs(
            cv2.undistortPoints(cl, k_l, dist_l, R=R1, P=P1).reshape(-1, 2)[:, 1]
            - cv2.undistortPoints(cr, k_r, dist_r, R=R2, P=P2).reshape(-1, 2)[:, 1]
        )
        for cl, cr in zip(pts_l, pts_r)
    ])

    print(f"Intrinsic RMS : L={rms_l:.4f} px | R={rms_r:.4f} px")
    print(f"Focal length  : L={k_l[0,0]:.1f} px | R={k_r[0,0]:.1f} px | rect={P1[0,0]:.1f} px")
    print(f"Stereo RMS    : {rms_s:.4f} px (target < 0.5 px)")
    print(f"Baseline ||T||: {np.linalg.norm(T):.2f} mm | T=({T[0,0]:.2f}, {T[1,0]:.2f}, {T[2,0]:.2f}) mm")
    print(f"Epipolar Y err: mean={np.mean(epi_y):.3f} px | p95={np.percentile(epi_y, 95):.3f} px")
    if T[0, 0] > 0:
        print("WARNING: Tx > 0 (LEFT_CAM_ID and RIGHT_CAM_ID appear swapped).")

    map_l_x, map_l_y = cv2.initUndistortRectifyMap(k_l, dist_l, R1, P1, img_size, cv2.CV_32FC1)
    map_r_x, map_r_y = cv2.initUndistortRectifyMap(k_r, dist_r, R2, P2, img_size, cv2.CV_32FC1)

    np.savez(
        args.out,
        map_l_x=map_l_x,
        map_l_y=map_l_y,
        map_r_x=map_r_x,
        map_r_y=map_r_y,
        K_l=k_l,
        dist_l=dist_l,
        K_r=k_r,
        dist_r=dist_r,
        Q=Q,
        R=R,
        T=T,
        img_size=np.array(img_size),
        roi_l=np.array(roi_l),
        roi_r=np.array(roi_r),
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
