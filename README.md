# Tugas PCV Stereo Camera

OpenCV + Numpy Stereo Camera rectification dengan SGBM (Semi-Global Block Matching) + WLS (Weighted Least Squares) + DIS (Dense Inverse Search) Optical Flow Temporal Warping

![Gambar 1](1.png)
![Gambar 2](2.png)
![Gambar 3](3.png)
![Gambar 4](4.png)
![Gambar 5](5.png)
Video: https://drive.google.com/drive/folders/1oeoI7UJS8WApFfIpoQJkajAXdbTguMkD?usp=sharing
## Setup

```bash
pip install -r requirements.txt
```

Setting `LEFT_CAM_ID`, `RIGHT_CAM_ID`, `CHESSBOARD_SIZE`, dan `SQUARE_SIZE_MM` di `camera.py`.

## Usage

1. Daftar Kamera:
   ```bash
   python 0_list_cameras.py --preview
   ```

2. Capture pasangan gambar untuk kalibrasi:
   ```bash
   python 1_capture_pairs.py
   ```
   Controls: `s` save pair, `t` toggle warp, `q` quit.

3. Kalibrasi:
   ```bash
   python 2_calibrate_stereo.py
   ```

4. Depth Sensing dan pengukuran:
   ```bash
   python 3_depth_sense.py
   ```
   Options: `--calib`, `--width 640`, `--mode 3way|hh`, `--min-depth 0.25`, `--max-depth 20.0`.

   Controls: `Left-Click` XYZ, `Right-Click` (x2) 3D ruler, `Middle-Click`/`x` clear, `Space` freeze, `t` warp, `w` WLS, `f` stabilizer, `e` epipolar check, `s` snapshot, `q` quit.

## Alur
### Step 1: Kalibrasi
1_capture_pairs.py mengsinkronkan dan mengambil pasangan gambar \
\
2_calibrate_stereo.py mendeteksi chessboard kalibrasi, Mengoreksi untuk jarak fokal dan pusat masing-masing kamera, Mengoreksi untuk distorsi lens, Mengoreksi untuk rotasi dan translasi kamera kiri terhadap kamera kanan, dan Rektifikasi gambar.
### Step 2: Depth Sensing
Menggunakan Temporal Warping, karena kamera USB tidak bisa sinkron maka menggunakan Temporal Warping untuk menstabilkan gambar yang telah di rektifikasi, lalu gambar di ekualisasi kontrasnya dengan CLAHE dan menggunakan algoritma SGBM untuk stereo matching, lalu WLS digunakan untuk mengurangi noise, kemudian menggunakan Disparity Stabilization untuk menstabilkan data kedalaman.

