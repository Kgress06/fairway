import sys

import cv2

MAX_INDEX_TO_CHECK = 6
CAPTURE_BACKEND = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW

print("Scanning camera indices...")
for i in range(MAX_INDEX_TO_CHECK):
    cap = cv2.VideoCapture(i, CAPTURE_BACKEND)
    if cap.isOpened():
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"  index {i}: opened, default {w}x{h} @ {fps:.1f}fps")
        cap.release()
    else:
        print(f"  index {i}: not available")
print("Done. Use the index that matches your GoPro's default resolution in main.py's CAMERA_INDEX.")