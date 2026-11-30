"""Live Real-Time YOLOv11 Detection Runner for CAM-04 (Dholakpur Institute).

Plays `cam04_dholakpur/video-2.mp4` (or an RTSP/webcam source) in a live
OpenCV window, running YOLOv11 car + bike detection frame-by-frame and
continuously updating `cam04_dholakpur/live_status.json`.

Press ESC or Q to quit.
"""

import json
import sys
import cv2
from ultralytics import YOLO
from detect_and_export import (
    LIVE_STATUS_JSON,
    MODEL_PATH,
    VIDEO_PATH,
    load_bays,
    process_frame,
)


def run_live(source: str | int = str(VIDEO_PATH), loop: bool = True) -> None:
    """Run live detection loop and display annotated frames."""
    bays = load_bays()
    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video/stream source: {source}")

    win = "CAM-04 Live Detection | Dholakpur Institute (ESC/Q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            if loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        vis, status = process_frame(model, frame, bays)
        if frame_count % 5 == 0:
            LIVE_STATUS_JSON.write_text(json.dumps(status, indent=2), encoding="utf-8")

        cv2.imshow(win, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else str(VIDEO_PATH)
    run_live(src)
