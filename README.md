# Classical Stereo Depth

Pure OpenCV + NumPy stereo calibration and live metric depth estimation (SGBM + WLS + DIS optical-flow temporal warping) for dual unsynchronized USB webcams.

## Setup

```bash
pip install -r requirements.txt
```

Set `LEFT_CAM_ID`, `RIGHT_CAM_ID`, `CHESSBOARD_SIZE`, and `SQUARE_SIZE_MM` in `camera.py`.

## Usage

1. List cameras:
   ```bash
   python 0_list_cameras.py --preview
   ```

2. Capture 20–30 calibration pairs (include tilted 25–45° poses across the frame):
   ```bash
   python 1_capture_pairs.py
   ```
   Controls: `s` save pair, `t` toggle warp, `q` quit.

3. Calibrate:
   ```bash
   python 2_calibrate_stereo.py
   ```

4. Run live depth sensing:
   ```bash
   python 3_depth_sense.py
   ```
   Options: `--calib`, `--width 640`, `--mode 3way|hh`, `--min-depth 0.25`, `--max-depth 20.0`.

   Controls: `Left-Click` XYZ, `Right-Click` (x2) 3D ruler, `Middle-Click`/`x` clear, `t` warp, `w` WLS, `f` stabilizer, `e` epipolar check, `s` snapshot, `q` quit.
