import argparse
import math
import platform

from camera import LEFT_CAM_ID, RIGHT_CAM_ID, WIN_BACKEND
import cv2
import numpy as np


def list_cameras(backend: int, max_index: int = 8) -> list[tuple[int, str]]:
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        cams = [(int(c.index), c.name or "Camera") for c in enumerate_cameras(backend)]
        if cams:
            return cams
    except Exception:
        pass

    cams = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            cams.append((idx, "Camera"))
            cap.release()
    return cams


def preview_cameras(cams: list[tuple[int, str]], backend: int):
    caps = []
    for idx, name in cams:
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        caps.append((idx, name, cap))

    if not caps:
        print("No cameras opened for preview.")
        return

    cols = min(2, len(caps))
    rows = math.ceil(len(caps) / cols)
    try:
        while True:
            tiles = []
            for idx, name, cap in caps:
                ok, frame = cap.read()
                tile = cv2.resize(frame, (480, 270)) if ok else np.zeros((270, 480, 3), dtype=np.uint8)
                tag = " [LEFT]" if idx == LEFT_CAM_ID else (" [RIGHT]" if idx == RIGHT_CAM_ID else "")
                cv2.rectangle(tile, (0, 0), (480, 30), (0, 0, 0), -1)
                cv2.putText(tile, f"ID {idx}{tag}: {name}"[:52], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                tiles.append(tile)
            while len(tiles) < rows * cols:
                tiles.append(np.zeros((270, 480, 3), dtype=np.uint8))
            grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
            cv2.imshow("Cameras (q to quit)", grid)
            if (cv2.waitKey(10) & 0xFF) == ord("q"):
                break
    finally:
        for _, _, cap in caps:
            cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="List connected cameras.")
    parser.add_argument("--backend", choices=("msmf", "dshow"), default=WIN_BACKEND.lower())
    parser.add_argument("--preview", action="store_true", help="Show live preview grid.")
    args = parser.parse_args()

    backend = (cv2.CAP_MSMF if args.backend == "msmf" else cv2.CAP_DSHOW) if platform.system() == "Windows" else cv2.CAP_ANY
    cams = list_cameras(backend)
    for idx, name in cams:
        tag = " [LEFT]" if idx == LEFT_CAM_ID else (" [RIGHT]" if idx == RIGHT_CAM_ID else "")
        print(f"  [{idx}] {name}{tag}")

    if args.preview and cams:
        preview_cameras(cams, backend)


if __name__ == "__main__":
    main()
